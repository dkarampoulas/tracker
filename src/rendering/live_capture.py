"""Real-time screen/camera/stream capture and tactical overlay engine."""

from __future__ import annotations

import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    SET_PIECE_STATIONARY_SPEED_KMH,
    TEAM_NAMES_DEFAULT,
)
from src.cv.detector_tracker import FootballDetectorTracker
from src.cv.homography import PitchHomographyEstimator
from src.cv.team_classifier import JerseyTeamClassifier
from src.rendering.broadcast_hud import BroadcastHUDRenderer
from src.rendering.video_pipeline import _init_identity_stack, _load_xg_predictor, _to_relative_path
from src.schemas import BallFrameState, FrameTelemetry, SetPieceReport, ShotEvent, TrackedPlayerFrame
from src.tactics.live_metrics import LiveBiomechanicsAndTacticsEngine
from src.tactics.player_ratings import PlayerRatingsAndStatsAggregator
from src.tactics.set_piece_analyzer import SetPieceAnalyzer
from src.tactics.shot_replay_analyzer import ShotAndReplayAnalyzer
from src.utils_io import H264VideoWriter

logger = logging.getLogger(__name__)

_LIVE_URL_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://", "rtmp://", "udp://")
_SHOT_HOLD_SECONDS = 4.0
_TELEMETRY_EXPORT_INTERVAL_S = 0.5
_MAX_PLAYER_VEL_PX = 45.0
_WINDOW_TITLE = "Premier League Live Tactical Overlay"


def parse_region(region_str: str) -> tuple[int, int, int, int]:
    """Parse 'left,top,width,height' string into a validated integer 4-tuple."""
    cleaned = region_str.strip().strip("()")
    parts = [p.strip() for p in cleaned.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 comma-separated integers (left,top,width,height), got: {region_str!r}")
    try:
        left, top, width, height = (int(p) for p in parts)
    except ValueError as exc:
        raise ValueError(f"Region values must be integers, got: {region_str!r}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"Region width and height must be positive, got width={width}, height={height}")
    return (left, top, width, height)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via a sibling temp file and os.replace."""
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        for attempt in range(3):
            try:
                os.replace(tmp_name, path)
                return
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.02)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _shift_players(
    players: list[dict[str, Any]],
    velocities_px: dict[int, tuple[float, float]],
    frame_w: int,
    frame_h: int,
) -> list[dict[str, Any]]:
    """Shift cached player detections forward by one frame using smoothed pixel velocities."""
    shifted: list[dict[str, Any]] = []
    max_x = float(max(0, frame_w - 1))
    max_y = float(max(0, frame_h - 1))

    for p in players:
        tid = int(p["track_id"])
        vx, vy = velocities_px.get(tid, (0.0, 0.0))
        x1, y1, x2, y2 = (float(v) for v in p["bbox_xyxy"])
        nx1 = float(np.clip(x1 + vx, 0.0, max_x))
        ny1 = float(np.clip(y1 + vy, 0.0, max_y))
        nx2 = float(np.clip(x2 + vx, nx1 + 1.0 if nx1 < max_x else nx1, float(frame_w)))
        ny2 = float(np.clip(y2 + vy, ny1 + 1.0 if ny1 < max_y else ny1, float(frame_h)))

        fx, fy = float(p["foot_px"][0]), float(p["foot_px"][1])
        nfx = float(np.clip(fx + vx, 0.0, max_x))
        nfy = float(np.clip(fy + vy, 0.0, max_y))

        new_contour = [
            (
                int(np.clip(round(float(cx) + vx), 0, max(0, frame_w - 1))),
                int(np.clip(round(float(cy) + vy), 0, max(0, frame_h - 1))),
            )
            for cx, cy in p.get("contour_px", [])
        ]

        updated = dict(p)
        updated["bbox_xyxy"] = (nx1, ny1, nx2, ny2)
        updated["foot_px"] = (nfx, nfy)
        updated["contour_px"] = new_contour
        shifted.append(updated)

    return shifted


class _FrameSource:
    """Uniform frame reader supporting screen capture (mss with PIL fallback) and OpenCV VideoCapture."""

    def __init__(self, source: str | int, region: tuple[int, int, int, int] | None) -> None:
        self.source = source
        self.region = region
        self.is_screen = isinstance(source, str) and source.strip().lower() == "screen"
        self.is_live = self.is_screen
        self.source_label = "screen" if self.is_screen else str(source)
        self.reported_fps: float = 25.0

        self._sct: Any = None
        self._use_pil_fallback = False
        self._cap: cv2.VideoCapture | None = None
        self._monitor: dict[str, int] | None = None
        self._pil_bbox: tuple[int, int, int, int] | None = None

        if self.is_screen:
            self._init_screen_capture(region)
        else:
            self._init_cv_capture(source)

    def _init_screen_capture(self, region: tuple[int, int, int, int] | None) -> None:
        if region is not None:
            left, top, width, height = region
            self._monitor = {"left": int(left), "top": int(top), "width": int(width), "height": int(height)}
            self._pil_bbox = (int(left), int(top), int(left + width), int(top + height))
        try:
            import mss

            self._sct = mss.mss()
            if self._monitor is None:
                mon = self._sct.monitors[1] if len(self._sct.monitors) > 1 else self._sct.monitors[0]
                self._monitor = {
                    "left": int(mon["left"]),
                    "top": int(mon["top"]),
                    "width": int(mon["width"]),
                    "height": int(mon["height"]),
                }
                self._pil_bbox = (
                    self._monitor["left"],
                    self._monitor["top"],
                    self._monitor["left"] + self._monitor["width"],
                    self._monitor["top"] + self._monitor["height"],
                )
        except Exception as exc:
            logger.warning("mss initialization failed (%s); falling back to PIL.ImageGrab.", exc)
            self._sct = None
            self._use_pil_fallback = True
            if self._pil_bbox is None:
                self._pil_bbox = (0, 0, 1280, 720)

    def _init_cv_capture(self, source: str | int) -> None:
        if isinstance(source, int):
            cap_arg: str | int = source
            self.is_live = True
        else:
            src_str = str(source).strip()
            if src_str.isdigit():
                cap_arg = int(src_str)
                self.is_live = True
            elif src_str.lower().startswith(_LIVE_URL_PREFIXES):
                cap_arg = src_str
                self.is_live = True
            else:
                cap_arg = _to_relative_path(src_str)
                self.is_live = False

        cap = cv2.VideoCapture(cap_arg)
        if not cap.isOpened():
            raise FileNotFoundError(f"Failed to open video source: {source}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if 1.0 <= fps <= 240.0:
            self.reported_fps = fps
        else:
            self.reported_fps = 25.0
        self._cap = cap

    def _grab_pil(self) -> np.ndarray:
        from PIL import ImageGrab

        img = ImageGrab.grab(bbox=self._pil_bbox)
        return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.is_screen:
            if not self._use_pil_fallback and self._sct is not None and self._monitor is not None:
                try:
                    raw = np.asarray(self._sct.grab(self._monitor))
                    return True, np.ascontiguousarray(raw[:, :, :3])
                except Exception as exc:
                    logger.warning("mss grab failed (%s); switching to PIL.ImageGrab fallback.", exc)
                    self._use_pil_fallback = True
            try:
                return True, self._grab_pil()
            except Exception as exc:
                logger.error("PIL.ImageGrab failed: %s", exc)
                return False, None

        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None


class LiveMatchOverlayEngine:
    """Runs frame-strided tracking, tactical analytics, HUD rendering, and rolling JSON telemetry."""

    def __init__(
        self,
        team_names: dict[int, str] | None = None,
        detect_every: int = 2,
        imgsz: int = 640,
        use_fine_tuned_player: bool = False,
        telemetry_json_path: str | Path = "outputs/live_telemetry.json",
        device: str = "auto",
        backend: str = "pytorch",
        precision: str = "auto",
        home_club: str | None = None,
        away_club: str | None = None,
        enable_reid: bool = True,
        enable_ocr: bool = True,
    ) -> None:
        self.team_names: dict[int, str] = dict(TEAM_NAMES_DEFAULT if team_names is None else team_names)
        self.detect_every = max(1, int(detect_every))
        self.imgsz = int(imgsz)
        self.use_fine_tuned_player = bool(use_fine_tuned_player)
        self.telemetry_json_path = Path(telemetry_json_path)
        self.device = str(device)
        self.backend = str(backend)
        self.precision = str(precision)
        self.home_club = home_club
        self.away_club = away_club
        self.enable_reid = bool(enable_reid)
        self.enable_ocr = bool(enable_ocr)

    def _build_pipeline_components(self, fps: float) -> dict[str, Any]:
        xg_obj = _load_xg_predictor()
        xg_fn = xg_obj.predict_from_features if xg_obj is not None else None
        detector = FootballDetectorTracker(
            imgsz=self.imgsz,
            use_fine_tuned_player=self.use_fine_tuned_player,
            device=self.device,
            backend=self.backend,
            precision=self.precision,
            extract_contours=False,
        )
        resolved_dev = str(getattr(detector, "device", self.device))
        roster_resolver, reid_mgr = _init_identity_stack(
            fps=fps,
            device=resolved_dev,
            home_club=self.home_club,
            away_club=self.away_club,
            enable_reid=self.enable_reid,
            enable_ocr=self.enable_ocr,
            init_reid_manager=True,
        )
        return {
            "detector": detector,
            "classifier": JerseyTeamClassifier(),
            "homography": PitchHomographyEstimator(
                device=self.device,
                backend=self.backend,
                precision=self.precision,
            ),
            "roster_resolver": roster_resolver,
            "reid_mgr": reid_mgr,
            "bio": LiveBiomechanicsAndTacticsEngine(fps=fps),
            "shot": ShotAndReplayAnalyzer(fps=fps, xg_predictor=xg_fn),
            "set_piece": SetPieceAnalyzer(fps=fps),
            "stats": PlayerRatingsAndStatsAggregator(),
            "hud": BroadcastHUDRenderer(team_names=self.team_names),
            "xg_model": xg_obj,
        }

    @staticmethod
    def _update_velocities(
        prev_foot_px: dict[int, tuple[float, float, int]],
        velocities_px: dict[int, tuple[float, float]],
        raw_players: list[dict[str, Any]],
        frame_idx: int,
    ) -> None:
        for p in raw_players:
            tid = int(p["track_id"])
            fx, fy = float(p["foot_px"][0]), float(p["foot_px"][1])
            prev = prev_foot_px.get(tid)
            if prev is not None:
                dt_frames = max(1, frame_idx - prev[2])
                vx = float(np.clip((fx - prev[0]) / dt_frames, -_MAX_PLAYER_VEL_PX, _MAX_PLAYER_VEL_PX))
                vy = float(np.clip((fy - prev[1]) / dt_frames, -_MAX_PLAYER_VEL_PX, _MAX_PLAYER_VEL_PX))
                old = velocities_px.get(tid)
                if old is not None:
                    vx = 0.6 * vx + 0.4 * old[0]
                    vy = 0.6 * vy + 0.4 * old[1]
                velocities_px[tid] = (vx, vy)
            else:
                velocities_px.setdefault(tid, (0.0, 0.0))
            prev_foot_px[tid] = (fx, fy, frame_idx)

    @staticmethod
    def _sync_events_and_stats(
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

    @staticmethod
    def _build_telemetry_payload(
        source_label: str,
        frames_processed: int,
        elapsed_wall_s: float,
        last_telemetry: FrameTelemetry | None,
        latest_shot: ShotEvent | None,
        latest_set_piece: SetPieceReport | None,
        stats_eng: PlayerRatingsAndStatsAggregator,
        hardware_info: dict[str, Any] | None = None,
        identity_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        eff_fps = frames_processed / elapsed_wall_s if elapsed_wall_s > 1e-6 else 0.0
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
        ][:5]

        if last_telemetry is not None:
            l0 = last_telemetry.team_lines.get(0)
            l1 = last_telemetry.team_lines.get(1)
            line_height_m: dict[str, float | None] = {
                "0": round(l0.line_height_m, 2) if l0 else None,
                "1": round(l1.line_height_m, 2) if l1 else None,
            }
            back_line_width_m: dict[str, float | None] = {
                "0": round(l0.back_line_width_m, 2) if l0 else None,
                "1": round(l1.back_line_width_m, 2) if l1 else None,
            }
            mode = last_telemetry.mode
            possession_pct = [round(last_telemetry.possession_pct[0], 1), round(last_telemetry.possession_pct[1], 1)]
            cumulative_xg = [round(last_telemetry.cumulative_xg[0], 3), round(last_telemetry.cumulative_xg[1], 3)]
            shots_on_target = [int(last_telemetry.shots_on_target[0]), int(last_telemetry.shots_on_target[1])]
            shots_off_target = [int(last_telemetry.shots_off_target[0]), int(last_telemetry.shots_off_target[1])]
            ball_speed_kmh = round(float(last_telemetry.ball.speed_kmh), 2)
            ball_speed_mps = round(float(last_telemetry.ball.speed_mps), 2)
        else:
            line_height_m = {"0": None, "1": None}
            back_line_width_m = {"0": None, "1": None}
            mode = "LIVE_OPEN_PLAY"
            possession_pct = [50.0, 50.0]
            cumulative_xg = [0.0, 0.0]
            shots_on_target = [0, 0]
            shots_off_target = [0, 0]
            ball_speed_kmh = 0.0
            ball_speed_mps = 0.0

        hw = hardware_info or {}
        if identity_summary is None:
            all_stats = stats_eng.get_all_stats()
            identity_summary = {
                "raw_tracks_seen": len(all_stats),
                "canonical_identities": len(all_stats),
                "reid_merges": sum(p.reid_merges for p in all_stats),
                "confirmed_jerseys": len({(p.team_id, p.jersey_number) for p in all_stats if p.jersey_number}),
                "resolved_players": sum(1 for p in all_stats if p.player_name),
            }
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source": source_label,
            "device": str(hw.get("device", "cpu")),
            "backend": str(hw.get("backend", "pytorch")),
            "precision": str(hw.get("precision", "fp32")),
            "frames_processed": int(frames_processed),
            "effective_fps": round(eff_fps, 2),
            "mode": mode,
            "possession_pct": possession_pct,
            "cumulative_xg": cumulative_xg,
            "shots_on_target": shots_on_target,
            "shots_off_target": shots_off_target,
            "line_height_m": line_height_m,
            "back_line_width_m": back_line_width_m,
            "ball_speed_kmh": ball_speed_kmh,
            "ball_speed_mps": ball_speed_mps,
            "latest_shot": latest_shot.to_dict() if latest_shot is not None else None,
            "latest_set_piece": latest_set_piece.to_dict() if latest_set_piece is not None else None,
            "most_mistakes": most_mistakes,
            "identity": dict(identity_summary),
        }

    def run(
        self,
        source: str | int = "screen",
        region: tuple[int, int, int, int] | None = (0, 0, 1280, 720),
        display_window: bool = True,
        headless: bool = False,
        max_frames: int | None = None,
        output_video_path: str | None = None,
    ) -> dict[str, Any]:
        """Run the live capture, tactical overlay, optional display/recording, and JSON telemetry loop."""
        show_gui = bool(display_window and not headless)
        frame_source = _FrameSource(source=source, region=region)
        components = self._build_pipeline_components(fps=frame_source.reported_fps)

        detector: FootballDetectorTracker = components["detector"]
        classifier: JerseyTeamClassifier = components["classifier"]
        homography: PitchHomographyEstimator = components["homography"]
        reid_mgr: Any | None = components.get("reid_mgr")
        bio_eng: LiveBiomechanicsAndTacticsEngine = components["bio"]
        shot_eng: ShotAndReplayAnalyzer = components["shot"]
        sp_eng: SetPieceAnalyzer = components["set_piece"]
        stats_eng: PlayerRatingsAndStatsAggregator = components["stats"]
        hud: BroadcastHUDRenderer = components["hud"]

        def _get_identity_summary() -> dict[str, Any] | None:
            if reid_mgr is None:
                return None
            try:
                return dict(reid_mgr.get_summary())
            except Exception as exc:
                logger.warning("Failed to get live Re-ID/OCR summary (%s).", exc)
                return None

        hw_info: dict[str, Any] = {}
        if hasattr(detector, "hardware_info"):
            try:
                hw_info = dict(detector.hardware_info())
            except Exception as exc:
                logger.debug("detector.hardware_info() failed: %s", exc)
        hw_info.setdefault("device", str(getattr(detector, "device", self.device)))
        hw_info.setdefault("backend", str(getattr(detector, "backend", self.backend)))
        hw_info.setdefault("precision", str(getattr(detector, "precision", self.precision)))

        writer: H264VideoWriter | None = None
        if output_video_path is not None:
            writer = H264VideoWriter(output_video_path, fps=frame_source.reported_fps, quality=8)
            writer.__enter__()

        cached_raw_players: list[dict[str, Any]] = []
        cached_ball: dict[str, Any] = {"bbox_xyxy": None, "center_px": None, "is_interpolated": False}
        canonical_by_raw: dict[int, dict[str, Any]] = {}
        prev_foot_px: dict[int, tuple[float, float, int]] = {}
        velocities_px: dict[int, tuple[float, float]] = {}

        held_shot: ShotEvent | None = None
        held_shot_until_t: float = -1.0
        latest_shot: ShotEvent | None = None
        held_set_piece: SetPieceReport | None = None
        latest_set_piece: SetPieceReport | None = None
        last_telemetry: FrameTelemetry | None = None

        frames_processed = 0
        frame_idx = 0
        start_mono = time.monotonic()
        last_export_mono = start_mono
        window_opened = False
        final_payload: dict[str, Any] = {}

        try:
            while True:
                if max_frames is not None and frames_processed >= max_frames:
                    break
                ok, frame_bgr = frame_source.read()
                if not ok or frame_bgr is None:
                    break

                now_mono = time.monotonic()
                timestamp_s = (
                    (now_mono - start_mono)
                    if frame_source.is_live
                    else (frame_idx / frame_source.reported_fps)
                )
                fh, fw = frame_bgr.shape[:2]

                homography.update(frame_bgr, frame_idx=frame_idx)

                run_detect = (frame_idx == 0) or (frame_idx % self.detect_every == 0) or (not cached_raw_players)
                if run_detect:
                    det_out = detector.process_frame(frame_bgr)
                    raw_players = det_out.get("players", [])
                    ball_dict = det_out.get("ball", {})
                    self._update_velocities(prev_foot_px, velocities_px, raw_players, frame_idx)
                    cached_raw_players = raw_players
                    cached_ball = ball_dict
                else:
                    raw_players = _shift_players(cached_raw_players, velocities_px, fw, fh)
                    cached_raw_players = raw_players
                    ball_box, ball_center, is_interp = detector.ball_tracker.update(None)
                    if ball_center is not None:
                        ball_dict = {
                            "bbox_xyxy": ball_box,
                            "center_px": ball_center,
                            "is_interpolated": bool(is_interp),
                        }
                        cached_ball = ball_dict
                    else:
                        ball_dict = {
                            "bbox_xyxy": cached_ball.get("bbox_xyxy"),
                            "center_px": cached_ball.get("center_px"),
                            "is_interpolated": True,
                        } if cached_ball.get("center_px") is not None else {
                            "bbox_xyxy": None,
                            "center_px": None,
                            "is_interpolated": False,
                        }

                pitch_coords_map: dict[int, tuple[float, float]] = {}
                if homography.is_calibrated and raw_players:
                    feet = np.array([rp["foot_px"] for rp in raw_players], dtype=np.float64)
                    proj = homography.px_to_meters(feet)
                    for rp, pm in zip(raw_players, proj):
                        pitch_coords_map[int(rp["track_id"])] = (
                            float(np.clip(pm[0], 0.0, PITCH_LENGTH_M)),
                            float(np.clip(pm[1], 0.0, PITCH_WIDTH_M)),
                        )

                classified = classifier.classify_players(
                    frame_bgr,
                    raw_players,
                    pitch_coords_m=pitch_coords_map if pitch_coords_map else None,
                )
                if run_detect and reid_mgr is not None:
                    try:
                        classified, merges = reid_mgr.update(
                            frame_idx,
                            frame_bgr,
                            [dict(cp) for cp in classified],
                            pitch_coords_m=pitch_coords_map if pitch_coords_map else None,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Live Re-ID/OCR update failed at frame %d (%s); using raw classifications.",
                            frame_idx,
                            exc,
                        )
                        merges = []
                    for src_id, dst_id in merges:
                        src_i, dst_i = int(src_id), int(dst_id)
                        stats_eng.merge_identities(src_i, dst_i)
                        for meta_entry in canonical_by_raw.values():
                            if meta_entry["track_id"] == src_i:
                                meta_entry["track_id"] = dst_i
                    for cp in classified:
                        c_tid = int(cp["track_id"])
                        r_tid = int(cp["raw_track_id"]) if cp.get("raw_track_id") is not None else c_tid
                        canonical_by_raw[r_tid] = {
                            "track_id": c_tid,
                            "jersey_number": cp.get("jersey_number"),
                            "player_name": cp.get("player_name"),
                            "identity_confidence": float(cp.get("identity_confidence", 0.0) or 0.0),
                        }
                elif not run_detect and canonical_by_raw:
                    preserved: list[dict[str, Any]] = []
                    for cp in classified:
                        raw_tid = int(cp.get("raw_track_id", cp["track_id"]))
                        cp_out = dict(cp)
                        cp_out["raw_track_id"] = raw_tid
                        cached_id = canonical_by_raw.get(raw_tid)
                        if cached_id is not None:
                            cp_out["track_id"] = int(cached_id["track_id"])
                            if cached_id.get("jersey_number") is not None:
                                cp_out["jersey_number"] = cached_id["jersey_number"]
                            if cached_id.get("player_name") is not None:
                                cp_out["player_name"] = cached_id["player_name"]
                            cp_out["identity_confidence"] = float(cached_id.get("identity_confidence", 0.0) or 0.0)
                        preserved.append(cp_out)
                    classified = preserved

                players: list[TrackedPlayerFrame] = []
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
                if ball_center_px is not None and homography.is_calibrated:
                    bp = homography.px_to_meters([ball_center_px])[0]
                    ball_pitch_xy_m = (
                        float(np.clip(bp[0], 0.0, PITCH_LENGTH_M)),
                        float(np.clip(bp[1], 0.0, PITCH_WIDTH_M)),
                    )

                bio_out = bio_eng.update(
                    frame_idx=frame_idx,
                    timestamp_s=timestamp_s,
                    players=players,
                    ball_pitch_xy_m=ball_pitch_xy_m,
                    ball_bbox_xyxy=ball_bbox_xyxy,  # type: ignore[arg-type]
                    ball_center_px=ball_center_px,
                    ball_is_interpolated=ball_is_interp,
                )
                players = bio_out["players"]
                ball: BallFrameState = bio_out["ball"]
                ball_vel_mps = bio_out["ball_velocity_mps"]
                team_lines = bio_out["team_lines"]
                inter_links = bio_out["inter_player_links"]
                possession_pct = bio_out["possession_pct"]
                bio_events = bio_out["events"]
                goals_map = bio_out["defending_goal_x"]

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
                    latest_shot = new_shot
                    held_shot = new_shot
                    held_shot_until_t = timestamp_s + _SHOT_HOLD_SECONDS
                    held_set_piece = None

                new_sp = sp_eng.update(
                    frame_idx=frame_idx,
                    timestamp_s=timestamp_s,
                    players=players,
                    ball=ball,
                    defending_goal_x=goals_map,
                )
                if new_sp is not None:
                    latest_set_piece = new_sp
                    held_set_piece = new_sp

                if held_shot is not None and timestamp_s > held_shot_until_t:
                    held_shot = None
                if held_set_piece is not None and ball.speed_kmh >= SET_PIECE_STATIONARY_SPEED_KMH:
                    held_set_piece = None

                team_summary = self._sync_events_and_stats(
                    stats_eng=stats_eng,
                    bio_eng=bio_eng,
                    players=players,
                    bio_events=bio_events,
                    new_shot=new_shot,
                    new_sp=new_sp,
                )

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

                rendered_frame = hud.render_frame(frame_bgr, telemetry, homography)
                if held_shot is not None and held_shot.mistakes and hasattr(hud, "_draw_tactical_breakdown_card"):
                    scale = float(np.clip(min(fw / 1280.0, fh / 720.0), 0.65, 1.5))
                    hud._draw_tactical_breakdown_card(rendered_frame, held_shot.mistakes, scale)

                if writer is not None:
                    writer.write(rendered_frame)

                frames_processed += 1
                frame_idx += 1

                now_export = time.monotonic()
                if (now_export - last_export_mono) >= _TELEMETRY_EXPORT_INTERVAL_S:
                    payload = self._build_telemetry_payload(
                        source_label=frame_source.source_label,
                        frames_processed=frames_processed,
                        elapsed_wall_s=now_export - start_mono,
                        last_telemetry=last_telemetry,
                        latest_shot=latest_shot,
                        latest_set_piece=latest_set_piece,
                        stats_eng=stats_eng,
                        hardware_info=hw_info,
                        identity_summary=_get_identity_summary(),
                    )
                    _atomic_write_json(self.telemetry_json_path, payload)
                    final_payload = payload
                    last_export_mono = now_export

                if show_gui:
                    cv2.imshow(_WINDOW_TITLE, rendered_frame)
                    window_opened = True
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        break
        finally:
            if writer is not None:
                writer.__exit__(None, None, None)
            frame_source.close()
            if window_opened:
                cv2.destroyAllWindows()

            final_payload = self._build_telemetry_payload(
                source_label=frame_source.source_label,
                frames_processed=frames_processed,
                elapsed_wall_s=time.monotonic() - start_mono,
                last_telemetry=last_telemetry,
                latest_shot=latest_shot,
                latest_set_piece=latest_set_piece,
                stats_eng=stats_eng,
                hardware_info=hw_info,
                identity_summary=_get_identity_summary(),
            )
            _atomic_write_json(self.telemetry_json_path, final_payload)

        return final_payload
