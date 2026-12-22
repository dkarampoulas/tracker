"""CUDA/DLL bootstrapping, hardware profiling, FP16 safety checks, ONNX export, and benchmarking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
import logging
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Keep Windows DLL directory handles alive for the lifetime of the process.
_DLL_DIR_HANDLES: list[Any] = []
_REGISTERED_DLL_DIRS: set[str] = set()

_GTX16_RE = re.compile(r"16(?:30|50|60)")
_MIN_ONNX_BYTES = 100_000


def _to_loader_path(path: str | Path) -> str:
    """Prefer relative paths for Ultralytics/OpenCV C++ loaders on non-ASCII Windows paths."""
    p = Path(path)
    if not p.is_absolute():
        return str(p)
    try:
        rel = os.path.relpath(str(p), os.getcwd())
        if not rel.startswith(".."):
            return rel
    except ValueError:
        pass
    return str(p)


def register_torch_cuda_dlls() -> bool:
    """Register PyTorch's bundled CUDA DLL directory for Windows and ONNX Runtime."""
    try:
        import torch
    except Exception:
        return False

    if os.name == "nt":
        lib_dir = Path(torch.__file__).resolve().parent / "lib"
        if not lib_dir.is_dir():
            return False

        lib_str = str(lib_dir)
        if lib_str not in _REGISTERED_DLL_DIRS:
            if hasattr(os, "add_dll_directory"):
                try:
                    handle = os.add_dll_directory(lib_str)
                    _DLL_DIR_HANDLES.append(handle)
                except OSError as exc:
                    logger.debug("os.add_dll_directory(%s) failed: %s", lib_str, exc)

            current_path = os.environ.get("PATH", "")
            path_entries = current_path.split(os.pathsep) if current_path else []
            if lib_str not in path_entries:
                os.environ["PATH"] = lib_str + (os.pathsep + current_path if current_path else "")

            _REGISTERED_DLL_DIRS.add(lib_str)

        try:
            import onnxruntime as ort

            preload = getattr(ort, "preload_dlls", None)
            if callable(preload):
                preload()
        except Exception as exc:
            logger.debug("onnxruntime.preload_dlls() skipped: %s", exc)

        return lib_str in _REGISTERED_DLL_DIRS

    try:
        import onnxruntime as ort

        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            preload()
    except Exception:
        pass

    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


@dataclass
class HardwareProfile:
    """Detected GPU, PyTorch, and ONNX Runtime capabilities with recommended defaults."""

    torch_version: str
    cuda_available: bool
    cuda_version: str | None
    device_name: str
    compute_capability: str | None
    vram_total_mb: int
    cudnn_available: bool
    is_gtx16_fp16_risk: bool
    ort_version: str | None
    ort_providers: list[str]
    recommended_device: str
    recommended_precision: str
    recommended_batch_size: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize hardware profile to a plain JSON-friendly dictionary."""
        return asdict(self)


def probe_hardware(
    preferred_device: str = "auto",
    preferred_precision: str = "auto",
) -> HardwareProfile:
    """Probe PyTorch CUDA, cuDNN, and ONNX Runtime state and compute safe inference defaults."""
    try:
        register_torch_cuda_dlls()
    except Exception as exc:
        logger.debug("Defensive CUDA DLL registration failed: %s", exc)

    torch_version = "unavailable"
    cuda_available = False
    cuda_version: str | None = None
    device_name = "CPU"
    compute_capability: str | None = None
    vram_total_mb = 0
    cudnn_available = False
    device_count = 0

    try:
        import torch

        torch_version = str(getattr(torch, "__version__", "unknown"))
        cuda_version_raw = getattr(getattr(torch, "version", None), "cuda", None)
        cuda_version = str(cuda_version_raw) if cuda_version_raw is not None else None
        cuda_available = bool(torch.cuda.is_available())

        if cuda_available:
            device_count = int(torch.cuda.device_count())
            try:
                torch.backends.cudnn.benchmark = True
            except Exception:
                pass
            try:
                if hasattr(torch.backends.cuda, "matmul") and hasattr(
                    torch.backends.cuda.matmul, "allow_tf32"
                ):
                    torch.backends.cuda.matmul.allow_tf32 = True
            except Exception:
                pass
            try:
                if hasattr(torch.backends.cudnn, "allow_tf32"):
                    torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass

            try:
                props = torch.cuda.get_device_properties(0)
                device_name = str(getattr(props, "name", "CUDA Device"))
                major = getattr(props, "major", None)
                minor = getattr(props, "minor", None)
                if major is not None and minor is not None:
                    compute_capability = f"{major}.{minor}"
                total_mem = getattr(props, "total_memory", 0)
                vram_total_mb = int(round(float(total_mem) / (1024.0 * 1024.0)))
            except Exception as exc:
                logger.warning("Failed to query CUDA device properties: %s", exc)
                device_name = "CUDA Device"

            try:
                cudnn_available = bool(torch.backends.cudnn.is_available())
            except Exception:
                cudnn_available = False
    except Exception as exc:
        logger.debug("PyTorch probe failed: %s", exc)

    ort_version: str | None = None
    ort_providers: list[str] = []
    try:
        import onnxruntime as ort

        ver = getattr(ort, "__version__", None)
        ort_version = str(ver) if ver is not None else None
        get_providers = getattr(ort, "get_available_providers", None)
        if callable(get_providers):
            ort_providers = [str(p) for p in get_providers()]
    except Exception as exc:
        logger.debug("ONNX Runtime probe skipped: %s", exc)

    is_gtx16_fp16_risk = bool(cuda_available and _GTX16_RE.search(device_name))

    pref_dev = (preferred_device or "auto").strip().lower()
    if pref_dev == "cpu":
        recommended_device = "cpu"
    elif pref_dev.startswith("cuda"):
        if cuda_available:
            if ":" in pref_dev:
                idx_str = pref_dev.split(":", 1)[1].strip()
                try:
                    idx = int(idx_str)
                    if 0 <= idx < max(device_count, 1):
                        recommended_device = f"cuda:{idx}"
                    else:
                        logger.warning(
                            "Requested CUDA device %s is out of range (count=%d); using cuda:0.",
                            preferred_device,
                            device_count,
                        )
                        recommended_device = "cuda:0"
                except ValueError:
                    recommended_device = "cuda:0"
            else:
                recommended_device = "cuda:0"
        else:
            logger.warning("CUDA requested (%s) but unavailable; falling back to cpu.", preferred_device)
            recommended_device = "cpu"
    else:
        recommended_device = "cuda:0" if cuda_available else "cpu"

    pref_prec = (preferred_precision or "auto").strip().lower()
    if recommended_device == "cpu":
        recommended_precision = "fp32"
    elif pref_prec in ("fp16", "half"):
        recommended_precision = "fp16"
    elif pref_prec in ("fp32", "float", "full"):
        recommended_precision = "fp32"
    else:
        recommended_precision = "fp32" if is_gtx16_fp16_risk else "fp16"

    if recommended_device == "cpu":
        recommended_batch_size = 1
    elif vram_total_mb < 6144:
        recommended_batch_size = 4
    else:
        recommended_batch_size = 8

    return HardwareProfile(
        torch_version=torch_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        device_name=device_name,
        compute_capability=compute_capability,
        vram_total_mb=vram_total_mb,
        cudnn_available=cudnn_available,
        is_gtx16_fp16_risk=is_gtx16_fp16_risk,
        ort_version=ort_version,
        ort_providers=ort_providers,
        recommended_device=recommended_device,
        recommended_precision=recommended_precision,
        recommended_batch_size=recommended_batch_size,
    )


def _extract_box_arrays(result: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract (xyxy, conf) float arrays from an Ultralytics prediction result."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    raw_xyxy = boxes.xyxy
    raw_conf = boxes.conf
    if hasattr(raw_xyxy, "detach"):
        xyxy = raw_xyxy.detach().cpu().numpy()
    else:
        xyxy = np.asarray(raw_xyxy)
    if hasattr(raw_conf, "detach"):
        conf = raw_conf.detach().cpu().numpy()
    else:
        conf = np.asarray(raw_conf)
    return xyxy, conf


def validate_fp16_model_safety(
    model: Any,
    sample_frame: np.ndarray,
    device: str,
    imgsz: int = 640,
    conf: float = 0.22,
) -> bool:
    """Verify FP16 inference produces finite boxes without severe detection drop vs FP32."""
    try:
        res_fp32 = model.predict(
            sample_frame,
            imgsz=int(imgsz),
            conf=float(conf),
            device=device,
            half=False,
            verbose=False,
        )[0]
        res_fp16 = model.predict(
            sample_frame,
            imgsz=int(imgsz),
            conf=float(conf),
            device=device,
            half=True,
            verbose=False,
        )[0]

        _, conf_32 = _extract_box_arrays(res_fp32)
        xyxy_16, conf_16 = _extract_box_arrays(res_fp16)

        if xyxy_16.size > 0 and not np.all(np.isfinite(xyxy_16)):
            logger.warning("FP16 safety check detected non-finite box coordinates.")
            return False
        if conf_16.size > 0 and not np.all(np.isfinite(conf_16)):
            logger.warning("FP16 safety check detected non-finite box confidences.")
            return False

        n_fp32 = int(len(conf_32))
        n_fp16 = int(len(conf_16))
        if n_fp32 >= 2 and n_fp16 < 0.75 * n_fp32:
            logger.warning(
                "FP16 safety check detected recall drop: fp32=%d vs fp16=%d.",
                n_fp32,
                n_fp16,
            )
            return False

        return True
    except Exception as exc:
        logger.warning("FP16 safety check failed with exception: %s", exc)
        return False


def export_yolo_to_onnx(
    pt_path: str | Path,
    imgsz: int = 640,
    half: bool = False,
    simplify: bool = False,
    force: bool = False,
) -> Path:
    """Export a YOLO .pt checkpoint to a cached precision- and size-tagged ONNX file."""
    src_path = Path(pt_path)
    prec_tag = "fp16" if half else "fp32"
    target_path = src_path.parent / f"{src_path.stem}_{int(imgsz)}_{prec_tag}.onnx"

    if target_path.exists() and target_path.stat().st_size > _MIN_ONNX_BYTES and not force:
        return target_path

    if not src_path.exists():
        raise FileNotFoundError(f"YOLO checkpoint not found for ONNX export: {src_path}")

    try:
        register_torch_cuda_dlls()
    except Exception:
        pass

    from ultralytics import YOLO

    loader_path = _to_loader_path(src_path)
    exported = YOLO(loader_path).export(
        format="onnx",
        imgsz=int(imgsz),
        half=bool(half),
        simplify=bool(simplify),
        opset=17,
        dynamic=False,
    )

    exported_path = Path(exported) if exported else src_path.with_suffix(".onnx")
    if not exported_path.exists():
        fallback_path = src_path.with_suffix(".onnx")
        if fallback_path.exists():
            exported_path = fallback_path
        else:
            raise RuntimeError(f"ONNX export did not produce an output file for {src_path}")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != target_path.resolve():
        try:
            os.replace(str(exported_path), str(target_path))
        except OSError:
            shutil.move(str(exported_path), str(target_path))

    if not target_path.exists() or target_path.stat().st_size <= _MIN_ONNX_BYTES:
        size = target_path.stat().st_size if target_path.exists() else 0
        raise RuntimeError(
            f"Exported ONNX file {target_path} is missing or too small ({size} bytes)."
        )

    logger.info("Exported ONNX model: %s (%d bytes)", target_path, target_path.stat().st_size)
    return target_path


def _load_benchmark_frames(
    video_path: str | Path,
    total_needed: int,
) -> tuple[list[np.ndarray], Path]:
    """Load real BGR frames from video_path with fallback candidate match clips."""
    candidates = [
        Path(video_path),
        Path("data/videos/0bfacc_0.mp4"),
        Path("data/videos/pl_4phase_showcase.mp4"),
    ]
    seen: set[str] = set()

    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if not cand.exists():
            continue

        cap = cv2.VideoCapture(_to_loader_path(cand))
        if not cap.isOpened():
            cap.release()
            continue

        frames: list[np.ndarray] = []
        while len(frames) < total_needed:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break
            frames.append(frame)
        cap.release()

        if frames:
            return frames, cand

    raise RuntimeError(
        "Unable to load frames from any benchmark video candidate: "
        + ", ".join(str(c) for c in candidates)
    )


def _sync_cuda(device: str) -> None:
    if not device.startswith("cuda"):
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _reset_peak_vram(device: str) -> None:
    if not device.startswith("cuda"):
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _read_peak_vram_mb(device: str) -> float:
    if not device.startswith("cuda"):
        return 0.0
    try:
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_hardware_benchmark(
    video_path: str | Path = "data/videos/121364_0.mp4",
    num_frames: int = 36,
    warmup_frames: int = 4,
    imgsz_fast: int = 640,
    imgsz_hq: int = 960,
    output_json: str | Path = "outputs/ml_diagnostics/gpu_benchmark.json",
) -> dict[str, Any]:
    """Benchmark CPU, CUDA PyTorch (b1/b4), and ONNX Runtime detector throughput on real frames."""
    from src.cv.detector_tracker import FootballDetectorTracker

    profile = probe_hardware()
    n_measure_req = max(1, int(num_frames))
    n_warmup_req = max(0, int(warmup_frames))
    total_needed = n_measure_req + n_warmup_req

    frames, chosen_video = _load_benchmark_frames(video_path, total_needed)
    if len(frames) > n_warmup_req:
        warmup_slice = frames[:n_warmup_req]
        eval_frames = frames[n_warmup_req : n_warmup_req + n_measure_req]
    else:
        warmup_slice = frames[:1]
        eval_frames = frames

    configs: list[dict[str, Any]] = [
        {
            "name": "cpu_pytorch_fp32_640",
            "device": "cpu",
            "imgsz": int(imgsz_fast),
            "backend": "pytorch",
            "precision": "fp32",
            "batch_size": 1,
        },
        {
            "name": "cpu_pytorch_fp32_960",
            "device": "cpu",
            "imgsz": int(imgsz_hq),
            "backend": "pytorch",
            "precision": "fp32",
            "batch_size": 1,
        },
    ]

    if profile.cuda_available:
        configs.extend(
            [
                {
                    "name": "cuda_pytorch_640",
                    "device": "cuda:0",
                    "imgsz": int(imgsz_fast),
                    "backend": "pytorch",
                    "precision": "auto",
                    "batch_size": 1,
                },
                {
                    "name": "cuda_pytorch_960_b1",
                    "device": "cuda:0",
                    "imgsz": int(imgsz_hq),
                    "backend": "pytorch",
                    "precision": "auto",
                    "batch_size": 1,
                },
                {
                    "name": "cuda_pytorch_960_b4",
                    "device": "cuda:0",
                    "imgsz": int(imgsz_hq),
                    "backend": "pytorch",
                    "precision": "auto",
                    "batch_size": 4,
                },
            ]
        )

    configs.append(
        {
            "name": "onnx_runtime_640",
            "device": "cuda:0" if profile.cuda_available else "cpu",
            "imgsz": int(imgsz_fast),
            "backend": "onnx",
            "precision": "fp32",
            "batch_size": 1,
        }
    )

    results: dict[str, dict[str, Any]] = {}

    for cfg in configs:
        name = cfg["name"]
        batch_size = int(cfg["batch_size"])
        logger.info("Running benchmark config: %s", name)
        _clear_cuda_cache()

        tracker: FootballDetectorTracker | None = None
        try:
            tracker = FootballDetectorTracker(
                imgsz=cfg["imgsz"],
                device=cfg["device"],
                backend=cfg["backend"],
                precision=cfg["precision"],
                extract_contours=False,
            )

            actual_device = tracker.device
            actual_backend = tracker.backend
            actual_precision = tracker.precision

            # Warmup pass
            tracker.reset_tracker()
            if warmup_slice:
                if batch_size > 1:
                    for i in range(0, len(warmup_slice), batch_size):
                        tracker.process_batch(warmup_slice[i : i + batch_size])
                else:
                    for wf in warmup_slice:
                        tracker.process_frame(wf)
            _sync_cuda(actual_device)

            # Measured pass
            tracker.reset_tracker()
            _reset_peak_vram(actual_device)
            _sync_cuda(actual_device)

            frame_times_ms: list[float] = []
            player_counts: list[int] = []

            if batch_size <= 1:
                for frame in eval_frames:
                    _sync_cuda(actual_device)
                    t0 = time.perf_counter()
                    out = tracker.process_frame(frame)
                    _sync_cuda(actual_device)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    frame_times_ms.append(dt_ms)
                    player_counts.append(len(out.get("players", [])))
            else:
                for i in range(0, len(eval_frames), batch_size):
                    chunk = eval_frames[i : i + batch_size]
                    _sync_cuda(actual_device)
                    t0 = time.perf_counter()
                    outs = tracker.process_batch(chunk)
                    _sync_cuda(actual_device)
                    batch_ms = (time.perf_counter() - t0) * 1000.0
                    per_frame_ms = batch_ms / max(len(chunk), 1)
                    for out in outs:
                        frame_times_ms.append(per_frame_ms)
                        player_counts.append(len(out.get("players", [])))

            peak_vram_mb = _read_peak_vram_mb(actual_device)
            mean_ms = float(np.mean(frame_times_ms))
            median_ms = float(np.median(frame_times_ms))
            p95_ms = float(np.percentile(frame_times_ms, 95))
            fps = float(1000.0 / mean_ms) if mean_ms > 1e-9 else 0.0
            mean_players = float(np.mean(player_counts)) if player_counts else 0.0

            entry: dict[str, Any] = {
                "mean_ms": round(mean_ms, 3),
                "median_ms": round(median_ms, 3),
                "p95_ms": round(p95_ms, 3),
                "fps": round(fps, 2),
                "mean_players_detected": round(mean_players, 2),
                "peak_vram_mb": peak_vram_mb,
                "device": actual_device,
                "backend": actual_backend,
                "precision": actual_precision,
                "batch_size": batch_size,
                "imgsz": int(cfg["imgsz"]),
                "speedup_vs_cpu_640": None,
                "speedup_vs_cpu_960": None,
            }
            if actual_backend != cfg["backend"]:
                entry["requested_backend"] = cfg["backend"]
                entry["error"] = (
                    f"Requested backend '{cfg['backend']}' fell back to '{actual_backend}'."
                )
            results[name] = entry
        except Exception as exc:
            logger.warning("Benchmark config %s failed: %s", name, exc)
            results[name] = {
                "mean_ms": None,
                "median_ms": None,
                "p95_ms": None,
                "fps": None,
                "mean_players_detected": None,
                "peak_vram_mb": None,
                "device": cfg["device"],
                "backend": cfg["backend"],
                "precision": cfg["precision"],
                "batch_size": batch_size,
                "imgsz": int(cfg["imgsz"]),
                "speedup_vs_cpu_640": None,
                "speedup_vs_cpu_960": None,
                "error": str(exc),
            }
        finally:
            del tracker
            _clear_cuda_cache()

    cpu_640_ms = results.get("cpu_pytorch_fp32_640", {}).get("mean_ms")
    cpu_960_ms = results.get("cpu_pytorch_fp32_960", {}).get("mean_ms")

    for entry in results.values():
        mean_ms = entry.get("mean_ms")
        if mean_ms is not None and mean_ms > 1e-9:
            if cpu_640_ms is not None and cpu_640_ms > 0.0:
                entry["speedup_vs_cpu_640"] = round(float(cpu_640_ms) / float(mean_ms), 2)
            if cpu_960_ms is not None and cpu_960_ms > 0.0:
                entry["speedup_vs_cpu_960"] = round(float(cpu_960_ms) / float(mean_ms), 2)

    report: dict[str, Any] = {
        "hardware": profile.to_dict(),
        "video_path": str(chosen_video),
        "frames_measured": len(eval_frames),
        "frames_warmup": len(warmup_slice),
        "results": results,
    }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(str(tmp_path), str(out_path))
    logger.info("Saved GPU benchmark report to %s", out_path)
    return report
