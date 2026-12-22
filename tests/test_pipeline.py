"""Automated test suite for Premier League Match Tracker."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.cloud.gcp_warehouse import MatchWarehouseExporter
from src.config import (
    GOAL_CENTER_Y_M,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
)
from src.cv.homography import PitchHomographyEstimator
from src.data_ml.xg_model import PremierLeagueXGPredictor
from src.rendering.live_capture import LiveMatchOverlayEngine
from src.schemas import BallFrameState, TacticalMistake, TeamTacticalLine, TrackedPlayerFrame
from src.tactics.live_metrics import LiveBiomechanicsAndTacticsEngine
from src.tactics.player_ratings import PlayerRatingsAndStatsAggregator
from src.tactics.set_piece_analyzer import SetPieceAnalyzer
from src.tactics.shot_replay_analyzer import ShotAndReplayAnalyzer, compute_goal_angle_deg


def _make_player(
    track_id: int,
    team_id: int,
    x_m: float,
    y_m: float,
    role: str = "PLAYER",
) -> TrackedPlayerFrame:
    return TrackedPlayerFrame(
        track_id=track_id,
        team_id=team_id,
        role=role,
        bbox_xyxy=(100.0, 100.0, 130.0, 180.0),
        foot_px=(115.0, 180.0),
        pitch_xy_m=(x_m, y_m),
        contour_px=[(100, 100), (130, 100), (130, 180), (100, 180)],
    )


def test_goal_angle_exact_penalty_spot_geometry() -> None:
    expected = math.degrees(2.0 * math.atan(3.66 / 11.0))  # 36.8074°
    actual = compute_goal_angle_deg((94.0, GOAL_CENTER_Y_M), PITCH_LENGTH_M)
    assert math.isclose(actual, expected, abs_tol=0.05)

    # Opposite goal symmetry
    actual_left = compute_goal_angle_deg((11.0, GOAL_CENTER_Y_M), 0.0)
    assert math.isclose(actual_left, expected, abs_tol=0.05)

    # Narrow angle from near corner flag must be far smaller than penalty spot
    narrow = compute_goal_angle_deg((103.0, 2.0), PITCH_LENGTH_M)
    assert narrow < 5.0


def test_homography_round_trip_accuracy() -> None:
    hom = PitchHomographyEstimator(pitch_model_path=None)
    src_px = np.array(
        [
            [260.0, 150.0],
            [1020.0, 150.0],
            [1210.0, 640.0],
            [70.0, 640.0],
        ],
        dtype=np.float64,
    )
    dst_m = np.array(
        [
            [0.0, 0.0],
            [PITCH_LENGTH_M, 0.0],
            [PITCH_LENGTH_M, PITCH_WIDTH_M],
            [0.0, PITCH_WIDTH_M],
        ],
        dtype=np.float64,
    )
    hom.set_calibration_points(src_px, dst_m)
    assert hom.is_calibrated

    test_pts_m = np.array(
        [[16.5, 13.84], [52.5, 34.0], [94.0, 34.0], [88.5, 54.16]],
        dtype=np.float64,
    )
    projected_px = hom.meters_to_px(test_pts_m)
    recovered_m = hom.px_to_meters(projected_px)
    max_err_m = float(np.max(np.abs(recovered_m - test_pts_m)))
    assert max_err_m < 0.05, f"Homography round-trip error {max_err_m:.4f}m >= 0.05m"


def test_defensive_line_height_and_back_line_width() -> None:
    eng = LiveBiomechanicsAndTacticsEngine(fps=25.0)
    players = [
        _make_player(1, 0, 10.0, 34.0, role="GK"),
        _make_player(2, 0, 30.0, 16.0),
        _make_player(3, 0, 32.0, 28.0),
        _make_player(4, 0, 30.0, 40.0),
        _make_player(5, 0, 32.0, 52.0),
        _make_player(10, 1, 95.0, 34.0, role="GK"),
        _make_player(11, 1, 70.0, 18.0),
        _make_player(12, 1, 72.0, 29.0),
        _make_player(13, 1, 72.0, 40.0),
        _make_player(14, 1, 70.0, 50.0),
    ]
    out = eng.update(
        frame_idx=0,
        timestamp_s=0.0,
        players=players,
        ball_pitch_xy_m=(52.5, 34.0),
        defending_goal_x={0: 0.0, 1: 105.0},
    )
    line_a = out["team_lines"][0]
    line_b = out["team_lines"][1]
    assert math.isclose(line_a.line_height_m, 31.0, abs_tol=0.1)
    assert math.isclose(line_a.back_line_width_m, 36.0, abs_tol=0.1)
    assert math.isclose(line_b.line_height_m, 34.0, abs_tol=0.1)
    assert math.isclose(line_b.back_line_width_m, 32.0, abs_tol=0.1)


def test_shot_detection_and_replay_tactical_mistakes() -> None:
    analyzer = ShotAndReplayAnalyzer(fps=25.0, cooldown_s=2.0)
    players = [
        _make_player(9, 0, 88.0, 34.0),  # unmarked shooter
        _make_player(1, 1, 103.5, 34.0, role="GK"),
        _make_player(20, 1, 89.0, 22.0),  # wide gap left CB
        _make_player(21, 1, 89.0, 45.0),  # wide gap right CB (23m apart!)
        _make_player(22, 1, 93.0, 52.0),  # broken line depth (+4m deeper)
    ]
    # Build brief history then strike
    for f in range(5):
        ball = BallFrameState(
            pitch_xy_m=(88.0 + f * 0.1, 34.0),
            speed_mps=3.0,
            speed_kmh=10.8,
            possessing_team=0,
            possessing_player_id=9,
        )
        analyzer.update(f, f / 25.0, players, ball, (3.0, 0.0), {}, {0: 0.0, 1: 105.0})

    shot_ball = BallFrameState(
        pitch_xy_m=(88.5, 34.0),
        speed_mps=27.0,
        speed_kmh=97.2,
        possessing_team=0,
        possessing_player_id=9,
    )
    def_line = TeamTacticalLine(
        team_id=1,
        line_height_m=15.0,
        back_line_width_m=30.0,
        defender_ids=[20, 21, 22],
        defender_points_m=[(89.0, 22.0), (89.0, 45.0), (93.0, 52.0)],
        adjacent_gaps_m=[23.0, 8.06],
    )
    shot = analyzer.update(
        frame_idx=5,
        timestamp_s=0.2,
        players=players,
        ball=shot_ball,
        ball_velocity_mps=(27.0, 0.5),
        team_lines={1: def_line},
        defending_goal_x={0: 0.0, 1: 105.0},
    )
    assert shot is not None
    assert shot.shot_speed_kmh > 90.0
    assert shot.on_target is True
    assert shot.closest_defender_m > 5.0
    mistake_types = {m.mistake_type for m in shot.mistakes}
    assert "UNMARKED_ATTACKER" in mistake_types
    assert "DEFENSIVE_GAP" in mistake_types
    assert "BROKEN_LINE_DEPTH" in mistake_types


def test_set_piece_foul_wall_and_corner_gaps() -> None:
    sp_eng = SetPieceAnalyzer(fps=25.0)
    # Free-kick at (82, 34) with 2-man wall illegally at 7.5m (<9.15m) + unmarked & goal-side error
    fk_players = [
        _make_player(10, 0, 81.2, 34.0),  # taker
        _make_player(9, 0, 96.0, 44.0),   # unmarked far-post runner
        _make_player(7, 0, 93.5, 25.0),   # runner beating defender goal-side
        _make_player(1, 1, 103.8, 34.0, role="GK"),
        _make_player(20, 1, 89.5, 33.4),  # wall 7.5m
        _make_player(21, 1, 89.5, 34.6),  # wall 7.5m
        _make_player(22, 1, 91.5, 25.2),  # wrong goal-side of #7 (further from goal!)
    ]
    fk = sp_eng.analyze_snapshot(
        frame_idx=250,
        timestamp_s=10.0,
        set_piece_type="FOUL_FREE_KICK",
        attacking_team=0,
        ball_xy_m=(82.0, 34.0),
        players=fk_players,
        target_goal_x_m=105.0,
    )
    assert fk.taker_id == 10
    assert fk.wall_distance_m is not None and fk.wall_distance_m < 9.0
    assert fk.wall_compliant_915m is False
    assert len(fk.unmarked_attackers) >= 1
    assert len(fk.out_of_position_defenders) >= 1
    assert any(m.mistake_type == "GOAL_SIDE_ERROR" for m in fk.mistakes)

    # Corner at (104.2, 0.8) with big central gap
    corner_players = [
        _make_player(7, 0, 104.2, 0.8),   # taker
        _make_player(9, 0, 95.0, 46.0),   # unmarked far-post attacker
        _make_player(1, 1, 104.0, 34.0, role="GK"),
        _make_player(20, 1, 98.0, 22.0),
        _make_player(21, 1, 97.5, 24.5),
    ]
    corner = sp_eng.analyze_snapshot(
        frame_idx=340,
        timestamp_s=13.6,
        set_piece_type="CORNER",
        attacking_team=0,
        ball_xy_m=(104.2, 0.8),
        players=corner_players,
        target_goal_x_m=105.0,
    )
    assert corner.set_piece_type == "CORNER"
    assert corner.taker_id == 7
    assert len(corner.defensive_gaps) >= 1
    assert corner.defensive_gaps[0]["area_m2"] >= 10.0


def test_player_ratings_and_most_mistakes_leaderboard() -> None:
    agg = PlayerRatingsAndStatsAggregator()
    agg.record_pass(10, 0, completed=True)
    agg.record_pass(10, 0, completed=True)
    agg.record_interception(20, 1)
    for _ in range(3):
        agg.record_mistake(
            TacticalMistake(
                mistake_type="UNMARKED_ATTACKER",
                responsible_player_ids=[22],
                team_id=1,
                metric_value=4.2,
                metric_unit="m",
                title="Unmarked Attacker",
                description="Unit test",
            )
        )
    agg.record_mistake(
        TacticalMistake(
            mistake_type="DEFENSIVE_GAP",
            responsible_player_ids=[20],
            team_id=1,
            metric_value=11.0,
            metric_unit="m",
            title="Defensive Line Gap",
            description="Unit test",
        )
    )
    board = agg.get_most_mistakes_leaderboard()
    assert board[0].track_id == 22
    assert board[0].mistakes_total == 3
    for p in board:
        assert 3.0 <= p.live_rating <= 10.0


def test_calibrated_pl_xg_model_sanity_and_baseline() -> None:
    model_path = Path("data/models/pl_xg_model.joblib")
    metrics_path = Path("outputs/ml_diagnostics/ml_metrics.json")
    assert model_path.exists(), "Trained PL xG model missing"
    assert metrics_path.exists(), "ML metrics JSON missing"

    predictor = PremierLeagueXGPredictor(model_path)
    high_xg = predictor.predict_shot_xg(
        distance_m=11.0,
        goal_angle_deg=36.8,
        closest_defender_m=5.0,
        defenders_in_cone=0,
        gk_distance_m=9.0,
        play_pattern="Open Play",
    )
    low_xg = predictor.predict_shot_xg(
        distance_m=30.0,
        goal_angle_deg=9.0,
        closest_defender_m=1.2,
        defenders_in_cone=2,
        gk_distance_m=28.0,
        play_pattern="Open Play",
    )
    assert high_xg > low_xg * 4.0
    assert 0.0 < low_xg < high_xg < 1.0

    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)
    selected = metrics["selected_model"]
    dummy_brier = metrics["test_metrics"]["dummy_prior"]["brier_score"]
    sel_brier = metrics["test_metrics"][selected]["brier_score"]
    assert sel_brier < dummy_brier


@pytest.mark.parametrize(
    "video_path,summary_path",
    [
        ("outputs/pl_4phase_analyzed.mp4", "outputs/pl_4phase_summary.json"),
        ("outputs/real_match_tracked.mp4", "outputs/real_match_summary.json"),
    ],
)
def test_rendered_h264_videos_and_summaries_valid(video_path: str, summary_path: str) -> None:
    vp = Path(video_path)
    sp = Path(summary_path)
    if not vp.exists() or not sp.exists():
        pytest.skip(f"Output artifact not yet generated: {video_path}")

    assert vp.stat().st_size > 200_000, f"Output video unexpectedly small: {vp.stat().st_size} B"
    cap = cv2.VideoCapture(video_path)
    try:
        assert cap.isOpened(), f"Cannot open output video {video_path}"
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert n_frames > 50, f"Too few frames in {video_path}: {n_frames}"
    finally:
        cap.release()

    with open(sp, encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["metadata"]["output_frames"] > 50
    assert "kpis" in summary and "players" in summary
    if "pl_4phase" in video_path:
        assert summary["kpis"]["shots_total"] >= 1
        assert summary["metadata"]["replay_events_inserted"] >= 1
        sp_types = {e["set_piece_type"] for e in summary["set_pieces"]}
        assert "FOUL_FREE_KICK" in sp_types
        assert "CORNER" in sp_types
        assert summary["kpis"]["total_mistakes"] >= 1


def test_zero_emojis_across_repository() -> None:
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
    allowed_exts = {".py", ".md", ".sql", ".toml", ".yml", ".yaml", ".txt"}
    skip_dirs = {".venv", ".git", "__pycache__", ".pytest_cache", "data", "previews", "warehouse"}

    offenders: list[str] = []
    for path in Path(".").rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if not path.is_file() or path.suffix.lower() not in allowed_exts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits = emoji_re.findall(text)
        if hits:
            offenders.append(f"{path.as_posix()}: {sorted(set(hits))}")

    assert not offenders, f"Emojis found in repository files: {offenders}"


def test_zero_greek_characters_across_repository() -> None:
    greek_re = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
    allowed_exts = {".py", ".md", ".sql", ".toml", ".yml", ".yaml", ".txt"}
    skip_dirs = {".venv", ".git", "__pycache__", ".pytest_cache", "data", "previews", "warehouse"}

    offenders: list[str] = []
    for path in Path(".").rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if not path.is_file() or path.suffix.lower() not in allowed_exts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits = greek_re.findall(text)
        if hits:
            offenders.append(f"{path.as_posix()}: {sorted(set(hits))}")

    assert not offenders, f"Greek characters found in repository files: {offenders}"


def test_live_overlay_headless_execution(tmp_path: Path) -> None:
    showcase = Path("data/videos/pl_4phase_showcase.mp4")
    if not showcase.exists():
        pytest.skip("Showcase video not generated yet")

    telemetry_out = tmp_path / "live_telemetry.json"
    engine = LiveMatchOverlayEngine(
        detect_every=3,
        imgsz=320,
        use_fine_tuned_player=False,
        telemetry_json_path=telemetry_out,
    )
    res = engine.run(
        source=str(showcase.as_posix()),
        display_window=False,
        headless=True,
        max_frames=12,
    )
    assert res["frames_processed"] == 12
    assert telemetry_out.exists()
    saved = json.loads(telemetry_out.read_text(encoding="utf-8"))
    for key in (
        "timestamp_utc",
        "frames_processed",
        "effective_fps",
        "mode",
        "possession_pct",
        "cumulative_xg",
        "line_height_m",
        "back_line_width_m",
        "ball_speed_kmh",
    ):
        assert key in saved


def test_bigquery_warehouse_ndjson_export(tmp_path: Path) -> None:
    summary_path = Path("outputs/pl_4phase_summary.json")
    ddl_path = Path("sql/bigquery_ddl_and_analytics.sql")
    assert ddl_path.exists() and ddl_path.stat().st_size > 200
    if not summary_path.exists():
        pytest.skip("Summary JSON not generated yet")

    exporter = MatchWarehouseExporter()
    exported = exporter.export_local_ndjson(summary_path, out_dir=tmp_path)
    expected_tables = (
        "matches",
        "frame_telemetry",
        "shot_events",
        "set_piece_events",
        "player_match_stats",
    )
    for table_name in expected_tables:
        p = exported[table_name]
        assert p.exists() and p.stat().st_size > 0
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) >= 1
        for ln in lines[:10]:
            obj = json.loads(ln)
            assert "match_id" in obj and "ingested_at" in obj


def test_hardware_probe_and_fp16_guard() -> None:
    from src.cv.accelerator import probe_hardware, validate_fp16_model_safety

    prof = probe_hardware()
    d = prof.to_dict()
    assert d["recommended_device"] in ("cpu", "cuda:0") or str(d["recommended_device"]).startswith("cuda")
    assert d["recommended_precision"] in ("fp32", "fp16")
    assert d["recommended_batch_size"] >= 1
    if prof.is_gtx16_fp16_risk:
        assert prof.recommended_precision == "fp32"

    # Synthetic dummy model returning NaN under half=True must fail safety check
    class _NanHalfModel:
        def predict(self, frame, imgsz=640, conf=0.22, device="cpu", half=False, verbose=False):
            import types

            xyxy = np.array([[np.nan, 0.0, 10.0, 10.0]] if half else [[10.0, 10.0, 30.0, 60.0], [40.0, 10.0, 60.0, 60.0]], dtype=np.float32)
            bconf = np.array([0.9] if half else [0.9, 0.85], dtype=np.float32)

            class _Arr:
                def __init__(self, a):
                    self._a = a

                def cpu(self):
                    return self

                def numpy(self):
                    return self._a

            boxes = types.SimpleNamespace(xyxy=_Arr(xyxy), conf=_Arr(bconf))
            return [types.SimpleNamespace(boxes=boxes)]

    sample = np.zeros((320, 320, 3), dtype=np.uint8)
    assert validate_fp16_model_safety(_NanHalfModel(), sample, device="cpu") is False


def test_detector_batch_inference_and_contours_toggle() -> None:
    from src.cv.detector_tracker import FootballDetectorTracker

    player_pt = Path("data/models/football-player-detection.pt")
    vid = Path("data/videos/121364_0.mp4")
    if not player_pt.exists() or not vid.exists():
        pytest.skip("Local player weights or sample clip not available")

    cap = cv2.VideoCapture(str(vid.as_posix()))
    frames = []
    for _ in range(3):
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    cap.release()
    assert len(frames) == 3

    det = FootballDetectorTracker(
        player_model_path=str(player_pt.as_posix()),
        imgsz=640,
        extract_contours=False,
        device="auto",
    )
    assert det.seg_model is None
    info = det.hardware_info()
    assert "device" in info and "precision" in info and "backend" in info

    outs = det.process_batch(frames)
    assert len(outs) == 3
    for out in outs:
        assert "players" in out and "ball" in out
        for pl in out["players"]:
            assert pl["contour_px"] == []


def test_gpu_benchmark_artifact_valid() -> None:
    bench_path = Path("outputs/ml_diagnostics/gpu_benchmark.json")
    if not bench_path.exists():
        pytest.skip("GPU benchmark artifact not generated yet")
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    assert "hardware" in data and "results" in data
    assert len(data["results"]) >= 2
    for _name, metrics in data["results"].items():
        if "error" not in metrics:
            assert metrics["fps"] > 0.0
            assert metrics["mean_ms"] > 0.0


def test_pl_squad_roster_resolver_maps_club_jerseys() -> None:
    from src.data_ml.roster_resolver import SquadRosterResolver

    clubs = SquadRosterResolver.list_available_clubs()
    assert len(clubs) >= 4
    resolver = SquadRosterResolver(home_club="ARS", away_club="MCI")
    ars7 = resolver.resolve(team_id=0, jersey_number=7)
    assert ars7 is not None and ars7["jersey_number"] == 7
    assert ars7["player_name"] is not None and "Saka" in ars7["player_name"]

    mci9 = resolver.resolve(team_id=1, jersey_number=9)
    assert mci9 is not None and mci9["jersey_number"] == 9
    assert mci9["player_name"] is not None and "Haaland" in mci9["player_name"]

    assert resolver.resolve(team_id=0, jersey_number=None) is None


def test_jersey_ocr_cnn_recognizes_digits_and_rejects_blank() -> None:
    from PIL import Image, ImageDraw, ImageFont
    from src.cv.reid_ocr import JerseyNumberOCR

    model_path = Path("data/models/jersey_ocr_cnn.pt")
    if not model_path.exists():
        pytest.skip("Jersey OCR CNN checkpoint not trained yet")

    ocr = JerseyNumberOCR(model_path=str(model_path.as_posix()), device="auto", min_bbox_height_px=44, conf_threshold=0.75, auto_train=False)

    def _make_player_frame(num_text: str | None) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        img = Image.new("RGB", (200, 260), (42, 118, 52))
        draw = ImageDraw.Draw(img)
        # Red jersey torso
        draw.rectangle([62, 58, 138, 168], fill=(195, 22, 34))
        if num_text:
            try:
                font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 40)
            except OSError:
                font = ImageFont.load_default()
            bbox = draw.textbbox((0, 0), num_text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text((100 - tw // 2, 102 - th // 2 - bbox[1]), num_text, font=font, fill=(248, 248, 248))
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        return bgr, (55.0, 40.0, 145.0, 225.0)

    fr_7, box_7 = _make_player_frame("7")
    fr_10, box_10 = _make_player_frame("10")
    fr_blank, box_b = _make_player_frame(None)

    pred_7, conf_7 = ocr.predict_crops(fr_7, [box_7])[0]
    pred_10, conf_10 = ocr.predict_crops(fr_10, [box_10])[0]
    pred_b, _ = ocr.predict_crops(fr_blank, [box_b])[0]

    assert pred_7 == 7 and conf_7 >= 0.75
    assert pred_10 == 10 and conf_10 >= 0.75
    assert pred_b is None


def test_reid_recovers_canonical_id_after_occlusion() -> None:
    from src.cv.reid_ocr import PlayerReIDAndOCRManager
    from src.data_ml.roster_resolver import SquadRosterResolver

    # Build a synthetic textured player patch (head/torso/legs stripes)
    frame = np.full((360, 480, 3), (42, 122, 52), dtype=np.uint8)
    # Player A: dark hair, red torso, white shorts/boots
    cv2.rectangle(frame, (120, 90), (168, 128), (35, 30, 30), -1)
    cv2.rectangle(frame, (112, 128), (176, 200), (25, 25, 210), -1)
    cv2.rectangle(frame, (118, 200), (170, 265), (240, 240, 245), -1)
    # Player B: blonde hair, red torso, dark shorts/boots (same teammate kit!)
    cv2.rectangle(frame, (320, 90), (368, 128), (70, 195, 225), -1)
    cv2.rectangle(frame, (312, 128), (376, 200), (25, 25, 210), -1)
    cv2.rectangle(frame, (318, 200), (370, 265), (25, 28, 35), -1)

    resolver = SquadRosterResolver(custom_rosters={0: {7: "Bukayo Saka", 9: "Gabriel Jesus"}})
    mgr = PlayerReIDAndOCRManager(
        fps=25.0,
        device="auto",
        reid_stride=1,
        ocr_stride=1,
        max_dormant_s=10.0,
        similarity_threshold=0.62,
        roster_resolver=resolver,
        enable_reid=True,
        enable_ocr=False,
    )

    p1 = {"track_id": 10, "team_id": 0, "role": "PLAYER", "bbox_xyxy": (110.0, 88.0, 178.0, 268.0), "foot_px": (144.0, 268.0)}
    p2 = {"track_id": 20, "team_id": 0, "role": "PLAYER", "bbox_xyxy": (310.0, 88.0, 378.0, 268.0), "foot_px": (344.0, 268.0)}
    out0, _ = mgr.update(0, frame, [p1, p2], pitch_coords_m={10: (40.0, 25.0), 20: (60.0, 40.0)})
    assert {p["track_id"] for p in out0} == {10, 20}

    # Occlude Player 10 for 10 frames (0.4s)
    for fi in range(1, 11):
        mgr.update(fi, frame, [p2], pitch_coords_m={20: (60.0, 40.0)})

    # Player 10 reappears with a brand-new ByteTrack raw ID 99 near last location
    p1_re = {"track_id": 99, "team_id": 0, "role": "PLAYER", "bbox_xyxy": (112.0, 88.0, 180.0, 268.0), "foot_px": (146.0, 268.0)}
    out_re, _ = mgr.update(11, frame, [p1_re, p2], pitch_coords_m={99: (41.2, 25.5), 20: (60.0, 40.0)})
    by_raw = {p["raw_track_id"]: p["track_id"] for p in out_re}
    assert by_raw[99] == 10
    assert mgr.get_summary()["reid_merges"] >= 1



