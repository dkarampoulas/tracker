"""Premier League Match Tracker CLI entrypoint.

Usage:
    .\.venv\Scripts\python.exe main.py fetch-and-train --max-sb-matches 380
    .\.venv\Scripts\python.exe main.py generate-showcase
    .\.venv\Scripts\python.exe main.py analyze --video data/videos/0bfacc_0.mp4 --max-frames 200
    .\.venv\Scripts\python.exe main.py live --source screen --region 0,0,1280,720
    .\.venv\Scripts\python.exe main.py benchmark --video data/videos/121364_0.mp4 --frames 36
    .\.venv\Scripts\python.exe main.py export-warehouse --summary outputs/pl_4phase_summary.json
    .\.venv\Scripts\python.exe main.py run-all --max-frames 200
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.config import (
    MODELS_DIR,
    OUTPUTS_DIR,
    PITCH_POSE_MODEL_URL,
    PLAYER_MODEL_URL,
    SAMPLE_VIDEO_0BFACC_URL,
    VIDEOS_DIR,
)
from src.data_ml.pl_data_fetcher import fetch_all_premier_league_data
from src.data_ml.xg_model import train_and_evaluate_xg_model
from src.rendering.scenario_generator import generate_showcase_video
from src.rendering.video_pipeline import MatchVideoAnalyzer
from src.utils_io import download_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pl_tracker")


def _progress_logger(done: int, total: int, msg: str) -> None:
    if done == 1 or done == total or done % 25 == 0:
        logger.info("Progress [%d/%d]: %s", done, total, msg)


def _add_hardware_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--device", default="auto", help="Inference device (auto, cuda:0, cpu)")
    subparser.add_argument(
        "--backend",
        default="pytorch",
        choices=["pytorch", "onnx"],
        help="Inference backend (pytorch or onnx)",
    )
    subparser.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "fp16", "fp32"],
        help="Inference precision (auto, fp16, fp32)",
    )
    subparser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Mini-batch size for offline YOLO detection (0 = auto)",
    )


def _add_identity_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--home-club", default=None, help="Home club code for roster resolution (e.g. ARS)")
    subparser.add_argument("--away-club", default=None, help="Away club code for roster resolution (e.g. MCI)")
    subparser.add_argument("--disable-reid", action="store_true", help="Disable appearance-based player Re-ID")
    subparser.add_argument("--disable-ocr", action="store_true", help="Disable jersey-number OCR")


def cmd_fetch_and_train(args: argparse.Namespace) -> None:
    logger.info("Fetching Premier League datasets (max_sb_matches=%d)", args.max_sb_matches)
    paths = fetch_all_premier_league_data(
        max_sb_matches=args.max_sb_matches,
        force_refresh=args.force_refresh,
    )
    for k, v in paths.items():
        logger.info("  %s -> %s", k, v)

    logger.info("Training and evaluating calibrated Premier League xG model")
    res = train_and_evaluate_xg_model()
    selected = res.get("selected_model", "unknown")
    test_m = res.get("test_metrics", {}).get(selected, {})
    logger.info(
        "Selected xG model: %s | Test ROC-AUC=%.4f | Brier=%.5f | LogLoss=%.5f",
        selected,
        test_m.get("roc_auc", 0.0),
        test_m.get("brier_score", 0.0),
        test_m.get("log_loss", 0.0),
    )


def cmd_generate_showcase(args: argparse.Namespace) -> None:
    vid_path, calib_path = generate_showcase_video(
        output_video=args.output_video,
        calib_json=args.calib_json,
    )
    logger.info("Generated showcase video: %s (%d bytes)", vid_path, vid_path.stat().st_size)
    logger.info("Generated calibration JSON: %s (%d bytes)", calib_path, calib_path.stat().st_size)


def cmd_analyze(args: argparse.Namespace) -> None:
    video_p = Path(args.video)
    if not video_p.exists():
        raise FileNotFoundError(f"Input video not found: {video_p}")

    out_prefix = Path(args.out_prefix)
    output_video = f"{out_prefix}.mp4"
    summary_json = f"{out_prefix}_summary.json"
    players_csv = f"{out_prefix}_players.csv"

    analyzer = MatchVideoAnalyzer()
    logger.info(
        "Analyzing %s -> %s (max_frames=%s, calib=%s, device=%s, backend=%s, precision=%s, batch_size=%d)",
        video_p,
        output_video,
        args.max_frames,
        args.calib_json,
        args.device,
        args.backend,
        args.precision,
        args.batch_size,
    )
    summary = analyzer.analyze_video(
        video_path=str(video_p.as_posix()),
        output_video_path=output_video,
        summary_json_path=summary_json,
        players_csv_path=players_csv,
        max_frames=args.max_frames,
        calib_json_path=args.calib_json,
        use_fine_tuned_player=not args.no_fine_tuned_player,
        progress_cb=_progress_logger,
        device=args.device,
        backend=args.backend,
        precision=args.precision,
        batch_size=args.batch_size,
        home_club=args.home_club,
        away_club=args.away_club,
        enable_reid=not args.disable_reid,
        enable_ocr=not args.disable_ocr,
    )
    kpis = summary["kpis"]
    meta = summary["metadata"]
    hw = meta.get("hardware", {})
    logger.info(
        "Done %s | mode=%s | frames=%d -> %d (replays=%d) | shots=%d | set_pieces=%d | mistakes=%d | peak_ball=%.1f km/h | hw=%s/%s/%s b=%s %.2f fps",
        output_video,
        meta["mode"],
        meta["total_source_frames"],
        meta["output_frames"],
        meta["replay_events_inserted"],
        kpis["shots_total"],
        kpis["set_pieces_detected"],
        kpis["total_mistakes"],
        kpis["peak_ball_speed_kmh"],
        hw.get("device", args.device),
        hw.get("backend", args.backend),
        hw.get("precision", args.precision),
        hw.get("batch_size", args.batch_size),
        float(hw.get("processing_fps", 0.0)),
    )


def cmd_live(args: argparse.Namespace) -> None:
    from src.rendering.live_capture import LiveMatchOverlayEngine, parse_region

    region = parse_region(args.region) if args.source == "screen" and args.region else None
    engine = LiveMatchOverlayEngine(
        detect_every=args.detect_every,
        imgsz=args.imgsz,
        use_fine_tuned_player=args.use_fine_tuned_player,
        device=args.device,
        backend=args.backend,
        precision=args.precision,
        home_club=args.home_club,
        away_club=args.away_club,
        enable_reid=not args.disable_reid,
        enable_ocr=not args.disable_ocr,
    )
    logger.info(
        "Starting live capture (source=%s, region=%s, detect_every=%d, imgsz=%d, headless=%s, device=%s, backend=%s, precision=%s)",
        args.source,
        region,
        args.detect_every,
        args.imgsz,
        args.headless,
        args.device,
        args.backend,
        args.precision,
    )
    engine.run(
        source=args.source,
        region=region,
        display_window=not args.headless,
        headless=args.headless,
        max_frames=args.max_frames,
        output_video_path=args.out_video,
    )
    logger.info("Live capture session ended")


def cmd_benchmark(args: argparse.Namespace) -> None:
    from src.cv.accelerator import run_hardware_benchmark

    logger.info(
        "Running hardware inference benchmark on %s (frames=%d, warmup=%d, imgsz_fast=%d, imgsz_hq=%d)",
        args.video,
        args.frames,
        args.warmup,
        args.imgsz_fast,
        args.imgsz_hq,
    )
    report = run_hardware_benchmark(
        video_path=args.video,
        num_frames=args.frames,
        warmup_frames=args.warmup,
        imgsz_fast=args.imgsz_fast,
        imgsz_hq=args.imgsz_hq,
        output_json=args.out_json,
    )
    raw_results = report.get("results") or report.get("benchmarks") or report.get("configs") or {}
    if isinstance(raw_results, dict):
        rows = [{"config": k, **v} for k, v in raw_results.items() if isinstance(v, dict)]
    else:
        rows = list(raw_results)
    logger.info(
        "%-24s %-8s %-8s %10s %8s %9s %9s",
        "Config",
        "Device",
        "Backend",
        "Latency ms",
        "FPS",
        "Speedup",
        "VRAM MB",
    )
    for row in rows:
        cfg_name = str(
            row.get("config")
            or row.get("name")
            or row.get("label")
            or f"{row.get('device', '?')}_{row.get('backend', '?')}"
        )
        dev = str(row.get("device", "-"))
        back = str(row.get("backend", "-"))
        lat = row.get("mean_ms")
        if lat is None:
            lat = row.get("latency_ms")
        fps_v = row.get("fps")
        if fps_v is None:
            fps_v = row.get("throughput_fps")
        spd = row.get("speedup_vs_cpu_640")
        if spd is None:
            spd = row.get("speedup_vs_cpu_960")
        if spd is None:
            spd = row.get("speedup_vs_cpu")
        if spd is None:
            spd = row.get("speedup")
        vram = row.get("peak_vram_mb")
        if vram is None:
            vram = row.get("vram_mb")
        lat_s = f"{float(lat):.1f}" if lat is not None else "-"
        fps_s = f"{float(fps_v):.2f}" if fps_v is not None else "-"
        spd_s = f"{float(spd):.2f}x" if spd is not None else "-"
        vram_s = f"{float(vram):.1f}" if vram is not None else "-"
        logger.info(
            "%-24s %-8s %-8s %10s %8s %9s %9s",
            cfg_name[:24],
            dev[:8],
            back[:8],
            lat_s,
            fps_s,
            spd_s,
            vram_s,
        )
    logger.info("Saved benchmark JSON to %s", args.out_json)


def cmd_export_warehouse(args: argparse.Namespace) -> None:
    from src.cloud.gcp_warehouse import MatchWarehouseExporter

    summary_p = Path(args.summary)
    if not summary_p.exists():
        raise FileNotFoundError(f"Summary JSON not found: {summary_p}")

    exporter = MatchWarehouseExporter()
    exported = exporter.export_local_ndjson(
        str(summary_p.as_posix()),
        args.out_dir,
        match_id=args.match_id,
    )
    logger.info(
        "Exported NDJSON warehouse tables to %s: %s",
        args.out_dir,
        {k: str(v) for k, v in exported.items()},
    )

    if args.project_id:
        logger.info(
            "Pushing warehouse tables to GCP (project=%s, dataset=%s, bucket=%s)",
            args.project_id,
            args.dataset,
            args.bucket,
        )
        load_summary = exporter.push_to_gcp(
            ndjson_paths=exported,
            project_id=args.project_id,
            dataset_id=args.dataset,
            bucket_name=args.bucket,
        )
        logger.info("GCP warehouse upload complete: %s", load_summary)


def cmd_run_all(args: argparse.Namespace) -> None:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    real_clip = VIDEOS_DIR / "0bfacc_0.mp4"
    pitch_pt = MODELS_DIR / "football-pitch-detection.pt"
    player_pt = MODELS_DIR / "football-player-detection.pt"
    xg_joblib = MODELS_DIR / "pl_xg_model.joblib"

    download_file(SAMPLE_VIDEO_0BFACC_URL, real_clip, min_bytes=5_000_000)
    download_file(PITCH_POSE_MODEL_URL, pitch_pt, min_bytes=50_000_000)
    download_file(PLAYER_MODEL_URL, player_pt, min_bytes=50_000_000)

    if args.force_refresh or not xg_joblib.exists():
        fetch_all_premier_league_data(
            max_sb_matches=args.max_sb_matches,
            force_refresh=args.force_refresh,
        )
        train_and_evaluate_xg_model()
    else:
        logger.info("Using cached calibrated xG model: %s", xg_joblib)

    showcase_vid = VIDEOS_DIR / "pl_4phase_showcase.mp4"
    showcase_calib = VIDEOS_DIR / "pl_4phase_showcase.calib.json"
    if args.force_refresh or not showcase_vid.exists() or not showcase_calib.exists():
        logger.info("Generating 4-phase tactical showcase video")
        generate_showcase_video(str(showcase_vid.as_posix()), str(showcase_calib.as_posix()))
    else:
        logger.info("Using cached showcase video: %s", showcase_vid)

    logger.info("Running 4-phase tactical analysis (open play, shot/replay, foul, corner)")
    showcase_analyzer = MatchVideoAnalyzer(team_names={0: "ARS", 1: "MCI", 2: "REF"})
    sc_summary = showcase_analyzer.analyze_video(
        video_path=str(showcase_vid.as_posix()),
        output_video_path=str((OUTPUTS_DIR / "pl_4phase_analyzed.mp4").as_posix()),
        summary_json_path=str((OUTPUTS_DIR / "pl_4phase_summary.json").as_posix()),
        players_csv_path=str((OUTPUTS_DIR / "pl_4phase_players.csv").as_posix()),
        max_frames=None,
        calib_json_path=str(showcase_calib.as_posix()),
        progress_cb=_progress_logger,
        device=args.device,
        backend=args.backend,
        precision=args.precision,
        batch_size=args.batch_size,
        home_club="ARS",
        away_club="MCI",
        enable_reid=not args.disable_reid,
        enable_ocr=not args.disable_ocr,
    )
    logger.info(
        "4-phase summary | shots=%d | replays=%d | set_pieces=%d | mistakes=%d | poss=%s | xG=%s",
        sc_summary["kpis"]["shots_total"],
        sc_summary["metadata"]["replay_events_inserted"],
        sc_summary["kpis"]["set_pieces_detected"],
        sc_summary["kpis"]["total_mistakes"],
        sc_summary["kpis"]["possession_pct"],
        sc_summary["kpis"]["cumulative_xg"],
    )

    logger.info("Running broadcast YOLO tracking and homography on 0bfacc_0.mp4 (max_frames=%d)", args.max_frames)
    real_analyzer = MatchVideoAnalyzer(team_names={0: "TEAM A", 1: "TEAM B", 2: "REF"})
    real_summary = real_analyzer.analyze_video(
        video_path=str(real_clip.as_posix()),
        output_video_path=str((OUTPUTS_DIR / "real_match_tracked.mp4").as_posix()),
        summary_json_path=str((OUTPUTS_DIR / "real_match_summary.json").as_posix()),
        players_csv_path=str((OUTPUTS_DIR / "real_match_players.csv").as_posix()),
        max_frames=args.max_frames,
        calib_json_path=None,
        use_fine_tuned_player=not args.no_fine_tuned_player,
        progress_cb=_progress_logger,
        device=args.device,
        backend=args.backend,
        precision=args.precision,
        batch_size=args.batch_size,
        home_club=args.home_club,
        away_club=args.away_club,
        enable_reid=not args.disable_reid,
        enable_ocr=not args.disable_ocr,
    )
    logger.info(
        "Real match summary | frames=%d -> %d | players=%d | poss=%s | avg_line_h=%.1fm | avg_width=%.1fm | peak_ball=%.1f km/h",
        real_summary["metadata"]["total_source_frames"],
        real_summary["metadata"]["output_frames"],
        len(real_summary["players"]),
        real_summary["kpis"]["possession_pct"],
        real_summary["kpis"]["avg_line_height_m"],
        real_summary["kpis"]["avg_back_line_width_m"],
        real_summary["kpis"]["peak_ball_speed_kmh"],
    )
    logger.info("All pipelines completed")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Premier League Match Tracker: computer vision, homography telemetry, xG modeling, and warehouse export CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ft = sub.add_parser(
        "fetch-and-train",
        help="Download Premier League datasets and train calibrated xG model",
    )
    p_ft.add_argument("--max-sb-matches", type=int, default=380)
    p_ft.add_argument("--force-refresh", action="store_true")
    p_ft.set_defaults(func=cmd_fetch_and_train)

    p_sc = sub.add_parser(
        "generate-showcase",
        help="Generate 4-phase calibrated showcase video",
    )
    p_sc.add_argument("--output-video", default="data/videos/pl_4phase_showcase.mp4")
    p_sc.add_argument("--calib-json", default="data/videos/pl_4phase_showcase.calib.json")
    p_sc.set_defaults(func=cmd_generate_showcase)

    p_an = sub.add_parser("analyze", help="Analyze a football match video file")
    p_an.add_argument("--video", required=True)
    p_an.add_argument("--out-prefix", default="outputs/custom_match")
    p_an.add_argument("--max-frames", type=int, default=None)
    p_an.add_argument("--calib-json", default=None)
    p_an.add_argument("--no-fine-tuned-player", action="store_true")
    _add_hardware_args(p_an)
    _add_identity_args(p_an)
    p_an.set_defaults(func=cmd_analyze)

    p_live = sub.add_parser(
        "live",
        help="Run real-time screen capture or stream tracking overlay",
    )
    p_live.add_argument("--source", default="screen")
    p_live.add_argument("--region", default="0,0,1280,720")
    p_live.add_argument("--detect-every", type=int, default=2)
    p_live.add_argument("--imgsz", type=int, default=640)
    p_live.add_argument("--max-frames", type=int, default=None)
    p_live.add_argument("--headless", action="store_true")
    p_live.add_argument("--out-video", default=None)
    p_live.add_argument("--use-fine-tuned-player", action="store_true")
    _add_hardware_args(p_live)
    _add_identity_args(p_live)
    p_live.set_defaults(func=cmd_live)

    p_bench = sub.add_parser(
        "benchmark",
        help="Benchmark CPU vs CUDA / ONNX inference throughput and latency",
    )
    p_bench.add_argument("--video", default="data/videos/121364_0.mp4")
    p_bench.add_argument("--frames", type=int, default=36)
    p_bench.add_argument("--warmup", type=int, default=4)
    p_bench.add_argument("--imgsz-fast", type=int, default=640)
    p_bench.add_argument("--imgsz-hq", type=int, default=960)
    p_bench.add_argument("--out-json", default="outputs/ml_diagnostics/gpu_benchmark.json")
    p_bench.set_defaults(func=cmd_benchmark)

    p_wh = sub.add_parser(
        "export-warehouse",
        help="Export match summary JSON to BigQuery NDJSON tables and optionally upload to GCP",
    )
    p_wh.add_argument("--summary", default="outputs/pl_4phase_summary.json")
    p_wh.add_argument("--out-dir", default="outputs/warehouse")
    p_wh.add_argument("--match-id", default=None)
    p_wh.add_argument("--project-id", default=None)
    p_wh.add_argument("--dataset", default="pl_tactical_warehouse")
    p_wh.add_argument("--bucket", default=None)
    p_wh.set_defaults(func=cmd_export_warehouse)

    p_all = sub.add_parser(
        "run-all",
        help="Download assets, train xG model, and analyze showcase and broadcast videos",
    )
    p_all.add_argument("--max-frames", type=int, default=200)
    p_all.add_argument("--max-sb-matches", type=int, default=380)
    p_all.add_argument("--force-refresh", action="store_true")
    p_all.add_argument("--no-fine-tuned-player", action="store_true")
    _add_hardware_args(p_all)
    _add_identity_args(p_all)
    p_all.set_defaults(func=cmd_run_all)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
