"""End-to-end video analysis pipeline connecting CV, tactical analytics, ML xG, replay splicing, and broadcast HUD."""

from __future__ import annotations

import copy
import csv
import json
import logging
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.config import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    SET_PIECE_STATIONARY_SPEED_KMH,
    TEAM_NAMES_DEFAULT,
)
from src.cv.homography import PitchHomographyEstimator
from src.rendering.broadcast_hud import BroadcastHUDRenderer
from src.schemas import (
    BallFrameState,
    FrameTelemetry,
    PlayerMatchStats,
    SetPieceReport,
    ShotEvent,
    TrackedPlayerFrame,
)
from src.tactics.live_metrics import LiveBiomechanicsAndTacticsEngine
from src.tactics.player_ratings import PlayerRatingsAndStatsAggregator
from src.tactics.set_piece_analyzer import SetPieceAnalyzer
from src.tactics.shot_replay_analyzer import ShotAndReplayAnalyzer
from src.utils_io import H264VideoWriter

logger = logging.getLogger(__name__)


def _extract_player_contour_hsv(
    frame_bgr: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
) -> list[tuple[int, int]]:
    """Extract a real silhouette contour from frame pixels using HSV green-grass subtraction."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, int(math.floor(bbox_xyxy[0])) - 3)
    y1 = max(0, int(math.floor(bbox_xyxy[1])) - 3)
    x2 = min(w, int(math.ceil(bbox_xyxy[2])) + 3)
    y2 = min(h, int(math.ceil(bbox_xyxy[3])) + 3)
    if x2 - x1 < 6 or y2 - y1 < 6:
        return []

    roi = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Exclude green grass turf while keeping white shorts/sleeves and vivid kits intact
    grass_mask = cv2.inRange(
        hsv,
        np.array([34, 48, 35], dtype=np.uint8),
        np.array([86, 255, 255], dtype=np.uint8),
    )
    fg_mask = cv2.bitwise_not(grass_mask)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k, iterations=1)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, k, iterations=1)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < 55.0:
        return []

    peri = cv2.arcLength(best, True)
    approx = cv2.approxPolyDP(best, max(0.8, 0.014 * peri), True)
    return [(int(pt[0][0] + x1), int(pt[0][1] + y1)) for pt in approx]


def _load_xg_predictor() -> Any:
    """Lazy-load trained PremierLeagueXGPredictor or return None (triggers analytic fallback)."""
    try:
        from src.data_ml.xg_model import DEFAULT_MODEL_PATH, PremierLeagueXGPredictor

        if Path(DEFAULT_MODEL_PATH).exists():
            return PremierLeagueXGPredictor(DEFAULT_MODEL_PATH)
        logger.info("Trained xG bundle not found at %s; using analytic fallback.", DEFAULT_MODEL_PATH)
        return None
    except Exception as exc:
        logger.info("ML xG model unavailable (%s); using analytic fallback.", exc)
        return None


def _init_identity_stack(
    fps: float,
    device: str,
    home_club: str | None,
    away_club: str | None,
    enable_reid: bool,
    enable_ocr: bool,
    init_reid_manager: bool = True,
) -> tuple[Any | None, Any | None]:
    """Lazily instantiate SquadRosterResolver and optionally PlayerReIDAndOCRManager."""
    resolver: Any | None = None
    if home_club or away_club:
        try:
            from src.data_ml.roster_resolver import SquadRosterResolver

            resolver = SquadRosterResolver(home_club=home_club, away_club=away_club)
        except Exception as exc:
            logger.warning("SquadRosterResolver unavailable (%s); continuing without roster resolution.", exc)

    reid_mgr: Any | None = None
    if init_reid_manager:
        try:
            from src.cv.reid_ocr import PlayerReIDAndOCRManager

            reid_mgr = PlayerReIDAndOCRManager(
                fps=fps,
                device=device,
                roster_resolver=resolver,
                enable_reid=enable_reid,
                enable_ocr=enable_ocr,
            )
        except Exception as exc:
            logger.warning("PlayerReIDAndOCRManager unavailable (%s); continuing with raw track IDs.", exc)
    return resolver, reid_mgr


def _resolve_roster_name(
    resolver: Any | None,
    team_id: int,
    jersey_number: int | None,
) -> str | None:
    """Resolve player name from a roster resolver across common lookup signatures."""
    if resolver is None or jersey_number is None or jersey_number <= 0:
        return None
    if team_id not in (0, 1):
        return None
    for method_name in ("resolve_player", "resolve", "lookup"):
        fn = getattr(resolver, method_name, None)
        if not callable(fn):
            continue
        try:
            res = fn(team_id, int(jersey_number))
        except TypeError:
            try:
                res = fn(team_id=team_id, jersey_number=int(jersey_number))
            except Exception:
                continue
        except Exception:
            continue
        if isinstance(res, str) and res.strip():
            return res.strip()
        if isinstance(res, dict):
            name = res.get("player_name") or res.get("name") or res.get("full_name")
            if name and str(name).strip():
                return str(name).strip()
        if res is not None:
            for attr in ("player_name", "name", "full_name"):
                val = getattr(res, attr, None)
                if val and str(val).strip():
                    return str(val).strip()
    return None


def _export_players_csv(players: list[PlayerMatchStats], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "track_id",
        "team_id",
        "jersey_number",
        "player_name",
        "display_name",
        "reid_merges",
        "total_distance_m",
        "high_intensity_m",
        "sprint_count",
        "top_speed_kmh",
        "area_covered_m2",
        "touches",
        "passes_attempted",
        "passes_completed",
        "pass_accuracy_pct",
        "shots_total",
        "shots_on_target",
        "shots_off_target",
        "shot_accuracy_pct",
        "xg_total",
        "interceptions",
        "mistakes_total",
        "live_rating",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in players:
            d = p.to_dict()
            writer.writerow({k: d.get(k, "") for k in fieldnames})


def _to_relative_path(video_path: str) -> str:
    """Prefer workspace-relative paths for OpenCV native C++ loaders on Windows."""
    p = Path(video_path)
    if not p.is_absolute():
        return str(p).replace("\\", "/")
    try:
        rel = p.resolve().relative_to(Path.cwd().resolve())
        return str(rel).replace("\\", "/")
    except Exception:
        return str(video_path)


class MatchVideoAnalyzer:
    """Orchestrates live YOLO or calibrated tracking, tactical analytics, replay splicing, and H.264 rendering."""

    def __init__(self, team_names: dict[int, str] | None = None) -> None:
        self.team_names: dict[int, str] = dict(TEAM_NAMES_DEFAULT if team_names is None else team_names)

    def _build_tactical_engines(self, fps: float) -> dict[str, Any]:
        xg_obj = _load_xg_predictor()
        xg_fn = xg_obj.predict_from_features if xg_obj is not None else None
        return {
            "bio": LiveBiomechanicsAndTacticsEngine(fps=fps),
            "shot": ShotAndReplayAnalyzer(fps=fps, xg_predictor=xg_fn),
            "set_piece": SetPieceAnalyzer(fps=fps),
            "stats": PlayerRatingsAndStatsAggregator(),
            "xg_model": xg_obj,
        }

    @staticmethod
    def _init_live_cv(
        use_fine_tuned_player: bool,
        device: str = "auto",
        backend: str = "pytorch",
        precision: str = "auto",
    ) -> dict[str, Any]:
        from src.cv.detector_tracker import FootballDetectorTracker
        from src.cv.team_classifier import JerseyTeamClassifier

        detector = FootballDetectorTracker(
            use_fine_tuned_player=use_fine_tuned_player,
            device=device,
            backend=backend,
            precision=precision,
            extract_contours=False,
        )
        classifier = JerseyTeamClassifier()
        homography = PitchHomographyEstimator(
            device=device,
            backend=backend,
            precision=precision,
        )
        return {"detector": detector, "classifier": classifier, "homography": homography}

    @staticmethod
    def _reset_transient_on_cut(engines: dict[str, Any]) -> None:
        """Reset transient position/velocity/hold buffers on broadcast camera cut without losing stats."""
        bio: LiveBiomechanicsAndTacticsEngine = engines["bio"]
        bio._raw_buf.clear()
        bio._prev_raw_xy.clear()
        bio._prev_smooth_xy.clear()
        bio._prev_ema_xy.clear()
        bio._last_t.clear()
        bio._outlier_streak.clear()
        bio._ball_prev_xy = None
        bio._ball_prev_t = None
        bio._ball_speed_mps = 0.0
        bio._ball_speed_kmh = 0.0
        bio._ball_vel_mps = (0.0, 0.0)
        bio._ball_seg_dist_m = 0.0

        shot_eng: ShotAndReplayAnalyzer = engines["shot"]
        shot_eng._prev_ball_xy = None
        shot_eng._prev_ball_t = None
        shot_eng._prev_ball_speed_kmh = 0.0

        sp_eng: SetPieceAnalyzer = engines["set_piece"]
        sp_eng._stationary_start_t = None
        sp_eng._stationary_kind = None

    @staticmethod
    def _splice_replay(
        writer: H264VideoWriter,
        hud: BroadcastHUDRenderer,
        shot: ShotEvent,
        frame_buffer: deque[tuple[np.ndarray, FrameTelemetry, Any]],
    ) -> int:
        """Write 0.5x slow-motion replay + 30-frame tactical freeze-frame into the output MP4."""
        start_f = shot.frame_idx - 25
        end_f = shot.frame_idx + 4
        clip = [item for item in frame_buffer if start_f <= item[1].frame_idx <= end_f]
        if not clip:
            return 0

        written = 0
        hud.reset_trails()

        # 1. Slow-motion 0.5x pass (each frame written twice)
        for raw_b, tel_b, hom_b in clip:
            replay_tel = copy.deepcopy(tel_b)
            replay_tel.mode = "REPLAY_ANALYSIS"
            replay_tel.active_shot = shot
            replay_tel.active_set_piece = None
            rendered = hud.render_frame(
                raw_b,
                replay_tel,
                hom_b,
                replay_banner="TACTICAL REPLAY - 0.5x SLOW-MO",
                freeze_frame=False,
            )
            writer.write(rendered)
            writer.write(rendered)
            written += 2

        # 2. Tactical freeze-frame (30 frames = 1.2s at 25 FPS) right at shot.frame_idx
        peak_raw, peak_tel, peak_hom = min(clip, key=lambda item: abs(item[1].frame_idx - shot.frame_idx))
        for _ in range(30):
            freeze_tel = copy.deepcopy(peak_tel)
            freeze_tel.mode = "REPLAY_ANALYSIS"
            freeze_tel.active_shot = shot
            freeze_tel.active_set_piece = None
            freeze_img = hud.render_frame(
                peak_raw,
                freeze_tel,
                peak_hom,
                replay_banner="TACTICAL REPLAY - PHASE BREAKDOWN",
                freeze_frame=True,
            )
            writer.write(freeze_img)
            written += 1

        hud.reset_trails()
        return written

    @staticmethod
    def _record_events_and_sync_stats(
        stats_eng: PlayerRatingsAndStatsAggregator,
        bio_eng: LiveBiomechanicsAndTacticsEngine,
        players: list[TrackedPlayerFrame],
        bio_events: list[dict[str, Any]],
        new_shot: ShotEvent | None,
        new_sp: SetPieceReport | None,
    ) -> dict[str, Any]:
        for ev in bio_events:
            ev_type = ev.get("type")
            if ev_type == "TOUCH":
                stats_eng.record_touch(int(ev["player_id"]), int(ev["team_id"]))
            elif ev_type == "PASS_COMPLETED":
                stats_eng.record_pass(int(ev["passer_id"]), int(ev["passer_team"]), completed=True)
            elif ev_type == "TURNOVER":
                stats_eng.record_pass(int(ev["passer_id"]), int(ev["passer_team"]), completed=False)
                stats_eng.record_interception(int(ev["interceptor_id"]), int(ev["interceptor_team"]))

        if new_shot is not None:
            stats_eng.record_shot(new_shot)
            for m in new_shot.mistakes:
                stats_eng.record_mistake(m)

        if new_sp is not None:
            for m in new_sp.mistakes:
                stats_eng.record_mistake(m)

        for pl in players:
            if pl.role == "REF":
                continue
            kin = bio_eng.get_player_kinematics(pl.track_id)
            stats_eng.sync_kinematics(
                pl.track_id,
                pl.team_id,
                kin,
                jersey_number=pl.jersey_number,
                player_name=pl.player_name,
            )

        rating_map = stats_eng.get_rating_map()
        for pl in players:
            if pl.track_id in rating_map:
                pl.live_rating = rating_map[pl.track_id]

        return stats_eng.get_team_summary()

    def analyze_video(
        self,
        video_path: str,
        output_video_path: str,
        summary_json_path: str,
        players_csv_path: str,
        max_frames: int | None = None,
        calib_json_path: str | None = None,
        use_fine_tuned_player: bool = True,
        progress_cb: Callable[[int, int, str], None] | None = None,
        device: str = "auto",
        backend: str = "pytorch",
        precision: str = "auto",
        batch_size: int = 0,
        home_club: str | None = None,
        away_club: str | None = None,
        enable_reid: bool = True,
        enable_ocr: bool = True,
    ) -> dict[str, Any]:
        """Run end-to-end video analysis, render broadcast H.264 MP4, and export JSON/CSV reports."""
        cap_path = _to_relative_path(video_path)
        cap = cv2.VideoCapture(cap_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Failed to open input video: {cap_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        total_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        limit = min(total_reported, max_frames) if (max_frames and total_reported > 0) else (max_frames or total_reported)

        # Configure calibrated showcase mode vs live YOLO mode
        calib_data: dict[str, Any] | None = None
        calib_homography: PitchHomographyEstimator | None = None
        gt_frames_map: dict[int, dict[str, Any]] = {}
        team_names = dict(self.team_names)
        defending_goal_override: dict[int, float] | None = None
        run_mode = "live_yolo"

        if calib_json_path is not None and Path(calib_json_path).exists():
            with open(calib_json_path, "r", encoding="utf-8") as f:
                calib_data = json.load(f)
            if "team_names" in calib_data:
                team_names = {int(k): str(v) for k, v in calib_data["team_names"].items()}
            if "homography_src_px" in calib_data and "homography_dst_m" in calib_data:
                calib_homography = PitchHomographyEstimator(pitch_model_path=None)
                calib_homography.set_calibration_points(
                    calib_data["homography_src_px"],
                    calib_data["homography_dst_m"],
                )
            if "defending_goal_x" in calib_data and "attacking_team" in calib_data:
                att = int(calib_data["attacking_team"])
                def_gx = float(calib_data["defending_goal_x"])
                defending_goal_override = {att: PITCH_LENGTH_M - def_gx, 1 - att: def_gx}
            if calib_data.get("ground_truth_frames"):
                run_mode = "calibrated_showcase"
                gt_frames_map = {int(item["frame_idx"]): item for item in calib_data["ground_truth_frames"]}

        engines = self._build_tactical_engines(fps=fps)
        bio_eng: LiveBiomechanicsAndTacticsEngine = engines["bio"]
        shot_eng: ShotAndReplayAnalyzer = engines["shot"]
        sp_eng: SetPieceAnalyzer = engines["set_piece"]
        stats_eng: PlayerRatingsAndStatsAggregator = engines["stats"]

        live_cv = (
            self._init_live_cv(
                use_fine_tuned_player=use_fine_tuned_player,
                device=device,
                backend=backend,
                precision=precision,
            )
            if run_mode == "live_yolo"
            else None
        )

        hw_info: dict[str, Any] = {}
        if live_cv is not None:
            det_obj = live_cv["detector"]
            if hasattr(det_obj, "hardware_info"):
                try:
                    hw_info = dict(det_obj.hardware_info())
                except Exception as exc:
                    logger.debug("detector.hardware_info() failed: %s", exc)
            resolved_dev = str(hw_info.get("device") or getattr(det_obj, "device", device))
            if batch_size > 0:
                effective_batch_size = int(batch_size)
            elif resolved_dev.startswith("cuda"):
                effective_batch_size = int(hw_info.get("recommended_batch_size", 4) or 4)
            else:
                effective_batch_size = 1
            logger.info(
                "Live CV initialized: device=%s backend=%s precision=%s batch_size=%d",
                resolved_dev,
                hw_info.get("backend", getattr(det_obj, "backend", backend)),
                hw_info.get("precision", getattr(det_obj, "precision", precision)),
                effective_batch_size,
            )
            roster_resolver, reid_mgr = _init_identity_stack(
                fps=fps,
                device=resolved_dev,
                home_club=home_club,
                away_club=away_club,
                enable_reid=enable_reid,
                enable_ocr=enable_ocr,
                init_reid_manager=True,
            )
        else:
            effective_batch_size = 1
            roster_resolver, reid_mgr = _init_identity_stack(
                fps=fps,
                device="cpu",
                home_club=home_club,
                away_club=away_club,
                enable_reid=enable_reid,
                enable_ocr=enable_ocr,
                init_reid_manager=False,
            )

        hud = BroadcastHUDRenderer(team_names=team_names)
        showcase_raw_tracks: set[int] = set()

        frame_buffer: deque[tuple[np.ndarray, FrameTelemetry, Any]] = deque(maxlen=90)
        pending_replays: dict[int, ShotEvent] = {}
        recorded_shots: dict[int, ShotEvent] = {}
        recorded_set_pieces: dict[int, SetPieceReport] = {}
        frame_series: list[dict[str, Any]] = []
        player_trajectories: dict[str, list[list[float]]] = {}

        # Overlay persistence for crisp broadcast readability
        held_shot: ShotEvent | None = None
        held_shot_until_frame: int = -1
        held_set_piece: SetPieceReport | None = None

        replay_events_inserted = 0
        peak_ball_speed_kmh = 0.0
        line_h_samples: list[float] = []
        back_w_samples: list[float] = []
        prev_phase: str | None = None
        last_telemetry: FrameTelemetry | None = None
        frames_processed = 0

        out_mp4 = Path(output_video_path)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)

        t_start = time.perf_counter()
        with H264VideoWriter(out_mp4, fps=fps, quality=8) as writer:
            frame_idx = 0
            while True:
                if max_frames is not None and frame_idx >= max_frames:
                    break

                if run_mode == "live_yolo" and effective_batch_size > 1:
                    remaining = (max_frames - frame_idx) if max_frames is not None else effective_batch_size
                    to_read = min(effective_batch_size, remaining)
                    batch_frames: list[np.ndarray] = []
                    for _ in range(to_read):
                        ok, f_bgr = cap.read()
                        if not ok:
                            break
                        batch_frames.append(f_bgr)
                    if not batch_frames:
                        break
                    assert live_cv is not None
                    det = live_cv["detector"]
                    if len(batch_frames) > 1:
                        batch_det_outs = det.process_batch(batch_frames)
                    else:
                        batch_det_outs = [det.process_frame(batch_frames[0])]
                    frame_items: list[tuple[np.ndarray, dict[str, Any] | None]] = list(
                        zip(batch_frames, batch_det_outs)
                    )
                else:
                    ok, f_bgr = cap.read()
                    if not ok:
                        break
                    frame_items = [(f_bgr, None)]

                for frame_bgr, precomputed_det_out in frame_items:
                    timestamp_s = frame_idx / fps
                    homography_obj: PitchHomographyEstimator | None = calib_homography

                    if run_mode == "calibrated_showcase" and frame_idx in gt_frames_map:
                        gt = gt_frames_map[frame_idx]
                        cur_phase = gt.get("phase")
                        if prev_phase is not None and cur_phase != prev_phase:
                            hud.reset_trails()
                            self._reset_transient_on_cut(engines)
                            held_shot = None
                            held_shot_until_frame = -1
                            held_set_piece = None
                        prev_phase = cur_phase

                        players: list[TrackedPlayerFrame] = []
                        for gp in gt.get("players", []):
                            bbox = tuple(float(v) for v in gp["bbox_xyxy"])
                            # Real HSV grass-subtraction silhouette contours from rendered frames
                            contour = _extract_player_contour_hsv(frame_bgr, bbox)  # type: ignore[arg-type]
                            tid = int(gp["track_id"])
                            p_team = int(gp["team_id"])
                            p_role = str(gp["role"])
                            if p_role != "REF":
                                showcase_raw_tracks.add(tid)
                            j_raw = gp.get("jersey_number")
                            j_num = int(j_raw) if (j_raw is not None and int(j_raw) > 0) else None
                            p_name = _resolve_roster_name(roster_resolver, p_team, j_num)
                            id_conf = 1.0 if p_name else (0.9 if j_num else 0.0)
                            players.append(
                                TrackedPlayerFrame(
                                    track_id=tid,
                                    team_id=p_team,
                                    role=p_role,
                                    bbox_xyxy=bbox,  # type: ignore[arg-type]
                                    foot_px=(float(gp["foot_px"][0]), float(gp["foot_px"][1])),
                                    pitch_xy_m=(float(gp["pitch_xy_m"][0]), float(gp["pitch_xy_m"][1])),
                                    contour_px=contour,
                                    raw_track_id=tid,
                                    jersey_number=j_num,
                                    player_name=p_name,
                                    identity_confidence=id_conf,
                                )
                            )
                        gb = gt.get("ball", {})
                        ball_pitch_xy_m = (
                            (float(gb["pitch_xy_m"][0]), float(gb["pitch_xy_m"][1]))
                            if gb.get("pitch_xy_m")
                            else None
                        )
                        ball_bbox_xyxy = tuple(float(v) for v in gb["bbox_xyxy"]) if gb.get("bbox_xyxy") else None
                        ball_center_px = (
                            (float(gb["center_px"][0]), float(gb["center_px"][1]))
                            if gb.get("center_px")
                            else None
                        )
                        ball_is_interp = False
                    else:
                        # Live YOLO11-seg + fine-tuned soccer detector + ByteTrack + CIE Lab + 32-kp homography
                        assert live_cv is not None
                        det = live_cv["detector"]
                        clf = live_cv["classifier"]
                        hom: PitchHomographyEstimator = live_cv["homography"]

                        hom.update(frame_bgr, frame_idx=frame_idx)
                        homography_obj = hom

                        det_out = precomputed_det_out if precomputed_det_out is not None else det.process_frame(frame_bgr)
                        raw_players = det_out.get("players", [])
                        ball_dict = det_out.get("ball", {})

                        # Project player feet first so GK heuristic in classifier has pitch coordinates
                        pitch_coords_map: dict[int, tuple[float, float]] = {}
                        if hom.is_calibrated and raw_players:
                            feet = np.array([rp["foot_px"] for rp in raw_players], dtype=np.float64)
                            proj = hom.px_to_meters(feet)
                            for rp, pm in zip(raw_players, proj):
                                pitch_coords_map[int(rp["track_id"])] = (
                                    float(np.clip(pm[0], 0.0, PITCH_LENGTH_M)),
                                    float(np.clip(pm[1], 0.0, PITCH_WIDTH_M)),
                                )

                        classified = clf.classify_players(
                            frame_bgr,
                            raw_players,
                            pitch_coords_m=pitch_coords_map if pitch_coords_map else None,
                        )
                        if reid_mgr is not None:
                            try:
                                classified, merges = reid_mgr.update(
                                    frame_idx,
                                    frame_bgr,
                                    classified,
                                    pitch_coords_m=pitch_coords_map if pitch_coords_map else None,
                                )
                            except Exception as exc:
                                logger.warning(
                                    "Re-ID/OCR update failed at frame %d (%s); using raw classifications.",
                                    frame_idx,
                                    exc,
                                )
                                merges = []
                            for src_id, dst_id in merges:
                                stats_eng.merge_identities(int(src_id), int(dst_id))

                        players = []
                        for cp in classified:
                            tid = int(cp["track_id"])
                            raw_tid = int(cp["raw_track_id"]) if cp.get("raw_track_id") is not None else tid
                            pm_xy = pitch_coords_map.get(
                                raw_tid,
                                pitch_coords_map.get(tid, (PITCH_LENGTH_M / 2.0, PITCH_WIDTH_M / 2.0)),
                            )
                            j_raw = cp.get("jersey_number")
                            j_num = int(j_raw) if (j_raw is not None and int(j_raw) > 0) else None
                            p_name_raw = cp.get("player_name")
                            p_name = str(p_name_raw).strip() if p_name_raw else None
                            id_conf = float(cp.get("identity_confidence", 0.0) or 0.0)
                            players.append(
                                TrackedPlayerFrame(
                                    track_id=tid,
                                    team_id=int(cp.get("team_id", 0)),
                                    role=str(cp.get("role", "PLAYER")),
                                    bbox_xyxy=tuple(float(v) for v in cp["bbox_xyxy"]),  # type: ignore[arg-type]
                                    foot_px=(float(cp["foot_px"][0]), float(cp["foot_px"][1])),
                                    pitch_xy_m=pm_xy,
                                    contour_px=list(cp.get("contour_px", [])),
                                    raw_track_id=raw_tid,
                                    jersey_number=j_num,
                                    player_name=p_name,
                                    identity_confidence=id_conf,
                                )
                            )

                        ball_center_raw = ball_dict.get("center_px")
                        ball_bbox_raw = ball_dict.get("bbox_xyxy")
                        ball_is_interp = bool(ball_dict.get("is_interpolated", False))
                        ball_center_px = (
                            (float(ball_center_raw[0]), float(ball_center_raw[1]))
                            if ball_center_raw is not None
                            else None
                        )
                        ball_bbox_xyxy = tuple(float(v) for v in ball_bbox_raw) if ball_bbox_raw is not None else None
                        ball_pitch_xy_m = None
                        if ball_center_px is not None and hom.is_calibrated:
                            bp = hom.px_to_meters([ball_center_px])[0]
                            ball_pitch_xy_m = (
                                float(np.clip(bp[0], 0.0, PITCH_LENGTH_M)),
                                float(np.clip(bp[1], 0.0, PITCH_WIDTH_M)),
                            )

                    # 1. Biomechanics, ball kinematics, possession, events, defensive lines
                    bio_out = bio_eng.update(
                        frame_idx=frame_idx,
                        timestamp_s=timestamp_s,
                        players=players,
                        ball_pitch_xy_m=ball_pitch_xy_m,
                        ball_bbox_xyxy=ball_bbox_xyxy,  # type: ignore[arg-type]
                        ball_center_px=ball_center_px,
                        ball_is_interpolated=ball_is_interp,
                        defending_goal_x=defending_goal_override,
                    )
                    players = bio_out["players"]
                    ball: BallFrameState = bio_out["ball"]
                    ball_vel_mps = bio_out["ball_velocity_mps"]
                    team_lines = bio_out["team_lines"]
                    inter_links = bio_out["inter_player_links"]
                    possession_pct = bio_out["possession_pct"]
                    bio_events = bio_out["events"]
                    goals_map = bio_out["defending_goal_x"]

                    # 2. Shot detection and tactical root-cause replay diagnosis
                    new_shot = shot_eng.update(
                        frame_idx=frame_idx,
                        timestamp_s=timestamp_s,
                        players=players,
                        ball=ball,
                        ball_velocity_mps=ball_vel_mps,
                        team_lines=team_lines,
                        defending_goal_x=goals_map,
                    )
                    if new_shot is not None:
                        recorded_shots[new_shot.shot_id] = new_shot
                        pending_replays[new_shot.frame_idx + 12] = new_shot
                        held_shot = new_shot
                        held_shot_until_frame = frame_idx + 32
                        held_set_piece = None

                    # 3. Set-piece detection (only when not inside active shot hold)
                    new_sp = sp_eng.update(
                        frame_idx=frame_idx,
                        timestamp_s=timestamp_s,
                        players=players,
                        ball=ball,
                        defending_goal_x=goals_map,
                    )
                    if new_sp is not None:
                        recorded_set_pieces[new_sp.event_id] = new_sp
                        held_set_piece = new_sp

                    # Clear held overlays once phase moves on
                    if held_shot is not None and frame_idx > held_shot_until_frame:
                        held_shot = None
                    if held_set_piece is not None and ball.speed_kmh >= SET_PIECE_STATIONARY_SPEED_KMH:
                        held_set_piece = None

                    # 4. Sync events, kinematics & ratings
                    team_summary = self._record_events_and_sync_stats(
                        stats_eng=stats_eng,
                        bio_eng=bio_eng,
                        players=players,
                        bio_events=bio_events,
                        new_shot=new_shot,
                        new_sp=new_sp,
                    )

                    # Choose HUD mode
                    if held_shot is not None:
                        mode_str = "SHOT_MODE"
                    elif held_set_piece is not None:
                        mode_str = (
                            "SET_PIECE_CORNER"
                            if held_set_piece.set_piece_type == "CORNER"
                            else "SET_PIECE_FOUL"
                        )
                    else:
                        mode_str = "LIVE_OPEN_PLAY"

                    telemetry = FrameTelemetry(
                        frame_idx=frame_idx,
                        timestamp_s=timestamp_s,
                        mode=mode_str,
                        players=players,
                        ball=ball,
                        team_lines=team_lines,
                        inter_player_links=inter_links,
                        possession_pct=possession_pct,
                        cumulative_xg=team_summary["cumulative_xg"],
                        shots_on_target=team_summary["shots_on_target"],
                        shots_off_target=team_summary["shots_off_target"],
                        active_shot=held_shot,
                        active_set_piece=held_set_piece if held_shot is None else None,
                    )
                    last_telemetry = telemetry

                    # Rolling buffer for slow-mo tactical replays
                    frame_buffer.append((frame_bgr.copy(), copy.deepcopy(telemetry), homography_obj))

                    # Downsampled trajectories for Streamlit heatmaps
                    if frame_idx % 2 == 0:
                        for pl in players:
                            if pl.role == "REF":
                                continue
                            player_trajectories.setdefault(str(pl.track_id), []).append(
                                [round(float(pl.pitch_xy_m[0]), 2), round(float(pl.pitch_xy_m[1]), 2)]
                            )

                    l0 = team_lines.get(0)
                    l1 = team_lines.get(1)
                    primary = l1 or l0
                    if primary is not None:
                        line_h_samples.append(primary.line_height_m)
                        back_w_samples.append(primary.back_line_width_m)
                    peak_ball_speed_kmh = max(peak_ball_speed_kmh, float(ball.speed_kmh))

                    frame_series.append(
                        {
                            "frame_idx": frame_idx,
                            "timestamp_s": round(timestamp_s, 3),
                            "mode": telemetry.mode,
                            "line_height_team_0_m": round(l0.line_height_m, 2) if l0 else None,
                            "line_height_team_1_m": round(l1.line_height_m, 2) if l1 else None,
                            "back_line_width_team_0_m": round(l0.back_line_width_m, 2) if l0 else None,
                            "back_line_width_team_1_m": round(l1.back_line_width_m, 2) if l1 else None,
                            "ball_speed_kmh": round(float(ball.speed_kmh), 2),
                            "ball_speed_mps": round(float(ball.speed_mps), 2),
                            "possession_a_pct": round(float(possession_pct[0]), 1),
                            "possession_b_pct": round(float(possession_pct[1]), 1),
                            "xg_a": round(float(telemetry.cumulative_xg[0]), 3),
                            "xg_b": round(float(telemetry.cumulative_xg[1]), 3),
                        }
                    )

                    # Render main broadcast frame
                    rendered_frame = hud.render_frame(frame_bgr, telemetry, homography_obj)
                    writer.write(rendered_frame)

                    # Splice triggered slow-mo replay + freeze-frame at shot.frame_idx + 12
                    if frame_idx in pending_replays:
                        shot_to_replay = pending_replays.pop(frame_idx)
                        self._splice_replay(writer, hud, shot_to_replay, frame_buffer)
                        replay_events_inserted += 1

                    frames_processed += 1
                    frame_idx += 1
                    if progress_cb is not None:
                        progress_cb(
                            frames_processed,
                            max(limit, frames_processed),
                            f"Analyzing frame {frames_processed}/{limit or '?'}",
                        )

            # Flush any trailing shot replay if clip ends right after the shot
            for _trig, shot_to_replay in list(pending_replays.items()):
                if frames_processed - 1 >= shot_to_replay.frame_idx + 4:
                    self._splice_replay(writer, hud, shot_to_replay, frame_buffer)
                    replay_events_inserted += 1

            output_frames = writer.frame_count

        cap.release()
        elapsed_s = time.perf_counter() - t_start

        players_stats = stats_eng.get_all_stats()
        _export_players_csv(players_stats, Path(players_csv_path))

        leaderboard = stats_eng.get_most_mistakes_leaderboard()
        most_mistakes = [
            {
                "track_id": p.track_id,
                "team_id": p.team_id,
                "display_name": p.display_name,
                "mistakes_total": p.mistakes_total,
                "mistakes_breakdown": p.mistakes_breakdown,
                "live_rating": round(p.live_rating, 2),
            }
            for p in leaderboard
            if p.mistakes_total > 0
        ]

        shots_list = [s.to_dict() for s in sorted(recorded_shots.values(), key=lambda x: x.frame_idx)]
        sp_list = [sp.to_dict() for sp in sorted(recorded_set_pieces.values(), key=lambda x: x.frame_idx)]
        total_mistakes = sum(len(s.get("mistakes", [])) for s in shots_list) + sum(
            len(sp.get("mistakes", [])) for sp in sp_list
        )

        if live_cv is not None:
            det_obj = live_cv["detector"]
            hw_meta: dict[str, Any] = {
                "device": str(hw_info.get("device") or getattr(det_obj, "device", device)),
                "device_name": str(
                    hw_info.get("device_name")
                    or hw_info.get("name")
                    or getattr(det_obj, "device", device)
                ),
                "backend": str(hw_info.get("backend") or getattr(det_obj, "backend", backend)),
                "precision": str(hw_info.get("precision") or getattr(det_obj, "precision", precision)),
                "batch_size": effective_batch_size,
                "elapsed_s": round(elapsed_s, 2),
                "processing_fps": round(frames_processed / max(elapsed_s, 1e-6), 2),
            }
        else:
            hw_meta = {
                "device": "cpu",
                "device_name": "CPU (Calibrated Showcase)",
                "backend": "calibrated_showcase",
                "precision": "fp32",
                "batch_size": 1,
                "elapsed_s": round(elapsed_s, 2),
                "processing_fps": round(frames_processed / max(elapsed_s, 1e-6), 2),
            }

        identity_summary: dict[str, Any]
        if reid_mgr is not None:
            try:
                identity_summary = dict(reid_mgr.get_summary())
            except Exception as exc:
                logger.warning("Failed to collect Re-ID/OCR summary (%s); using aggregated counts.", exc)
                identity_summary = {
                    "raw_tracks_seen": len(players_stats),
                    "canonical_identities": len(players_stats),
                    "reid_merges": sum(p.reid_merges for p in players_stats),
                    "confirmed_jerseys": len({(p.team_id, p.jersey_number) for p in players_stats if p.jersey_number}),
                    "resolved_players": sum(1 for p in players_stats if p.player_name),
                }
        else:
            identity_summary = {
                "raw_tracks_seen": len(showcase_raw_tracks) if run_mode == "calibrated_showcase" else len(players_stats),
                "canonical_identities": len(players_stats),
                "reid_merges": sum(p.reid_merges for p in players_stats),
                "confirmed_jerseys": len({(p.team_id, p.jersey_number) for p in players_stats if p.jersey_number}),
                "resolved_players": sum(1 for p in players_stats if p.player_name),
            }

        summary: dict[str, Any] = {
            "metadata": {
                "video_path": cap_path,
                "output_video_path": str(Path(output_video_path).as_posix()),
                "players_csv_path": str(Path(players_csv_path).as_posix()),
                "mode": run_mode,
                "fps": round(fps, 2),
                "width": width,
                "height": height,
                "total_source_frames": frames_processed,
                "output_frames": output_frames,
                "duration_s": round(output_frames / fps, 2),
                "replay_events_inserted": replay_events_inserted,
                "team_names": {str(k): v for k, v in team_names.items()},
                "xg_model_loaded": engines["xg_model"] is not None,
                "hardware": hw_meta,
                "identity": identity_summary,
            },
            "kpis": {
                "possession_pct": [round(last_telemetry.possession_pct[0], 1), round(last_telemetry.possession_pct[1], 1)]
                if last_telemetry
                else [50.0, 50.0],
                "cumulative_xg": [round(last_telemetry.cumulative_xg[0], 3), round(last_telemetry.cumulative_xg[1], 3)]
                if last_telemetry
                else [0.0, 0.0],
                "shots_total": len(shots_list),
                "shots_on_target": list(last_telemetry.shots_on_target) if last_telemetry else [0, 0],
                "shots_off_target": list(last_telemetry.shots_off_target) if last_telemetry else [0, 0],
                "avg_line_height_m": round(float(np.mean(line_h_samples)), 2) if line_h_samples else 0.0,
                "avg_back_line_width_m": round(float(np.mean(back_w_samples)), 2) if back_w_samples else 0.0,
                "peak_ball_speed_kmh": round(peak_ball_speed_kmh, 2),
                "set_pieces_detected": len(sp_list),
                "total_mistakes": total_mistakes,
            },
            "frame_series": frame_series,
            "shots": shots_list,
            "set_pieces": sp_list,
            "players": [p.to_dict() for p in players_stats],
            "most_mistakes": most_mistakes,
            "player_trajectories": player_trajectories,
        }

        sum_path = Path(summary_json_path)
        sum_path.parent.mkdir(parents=True, exist_ok=True)
        with open(sum_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        return summary
