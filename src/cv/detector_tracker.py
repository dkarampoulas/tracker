"""YOLO11-seg + fine-tuned soccer detection, ByteTrack tracking, contours, and Kalman ball tracker."""

from __future__ import annotations

import inspect
import logging
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from src.cv.accelerator import (
    export_yolo_to_onnx,
    probe_hardware,
    validate_fp16_model_safety,
)

logger = logging.getLogger(__name__)

# COCO class IDs for yolo11n-seg.pt
_COCO_PERSON_CLS = 0
_COCO_SPORTS_BALL_CLS = 32

# Internal role encoding used when passing detections through ByteTrack
_ROLE_TO_CLS_ID: dict[str | None, int] = {
    None: 0,
    "GK": 1,
    "PLAYER": 2,
    "REF": 3,
}
_CLS_ID_TO_ROLE: dict[int, str | None] = {v: k for k, v in _ROLE_TO_CLS_ID.items()}

# HSV bounds for broadcast pitch grass exclusion
_GRASS_HSV_LOWER = np.array([30, 35, 35], dtype=np.uint8)
_GRASS_HSV_UPPER = np.array([90, 255, 255], dtype=np.uint8)
_MORPH_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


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


def _bbox_iou_xyxy(
    box_a: tuple[float, float, float, float] | np.ndarray,
    box_b: tuple[float, float, float, float] | np.ndarray,
) -> float:
    """Compute IoU between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def _nms_xyxy(
    items: list[dict[str, Any]],
    iou_threshold: float = 0.65,
) -> list[dict[str, Any]]:
    """Class-agnostic greedy NMS over detection dicts containing bbox_xyxy and confidence."""
    if len(items) <= 1:
        return items
    ordered = sorted(items, key=lambda d: float(d["confidence"]), reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        if all(_bbox_iou_xyxy(cand["bbox_xyxy"], prev["bbox_xyxy"]) < iou_threshold for prev in kept):
            kept.append(cand)
    return kept


def _capsule_contour_in_bbox(
    bbox_xyxy: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
    num_points: int = 16,
) -> list[tuple[int, int]]:
    """Generate a smooth rounded athletic capsule polygon strictly inside bbox (>= 6 pts)."""
    x1, y1, x2, y2 = bbox_xyxy
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    half_w = max(2.0, 0.42 * (x2 - x1))
    half_h = max(3.0, 0.48 * (y2 - y1))

    # Slight athletic taper: rounded head/shoulders top, slightly narrower ankles bottom
    pts: list[tuple[int, int]] = []
    for i in range(num_points):
        theta = (2.0 * math.pi * i) / num_points
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        # Widen upper-middle slightly, taper bottom feet softly
        width_scale = 1.0 - 0.16 * max(0.0, sin_t) + 0.08 * math.exp(-((sin_t + 0.35) / 0.4) ** 2)
        px = cx + half_w * width_scale * cos_t
        py = cy + half_h * sin_t
        ix = int(np.clip(round(px), 0, max(0, frame_w - 1)))
        iy = int(np.clip(round(py), 0, max(0, frame_h - 1)))
        pts.append((ix, iy))
    return pts


def _resample_polygon(
    pts: np.ndarray,
    target_count: int,
    frame_w: int,
    frame_h: int,
) -> list[tuple[int, int]]:
    """Linearly resample a closed 2D polygon so it always contains at least target_count vertices."""
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(arr) < 2:
        return []
    closed = np.vstack([arr, arr[0]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(np.sum(seg_lens))
    if total_len < 1e-6:
        return []

    cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))
    sample_dists = np.linspace(0.0, total_len, target_count, endpoint=False)
    xs = np.interp(sample_dists, cum_len, closed[:, 0])
    ys = np.interp(sample_dists, cum_len, closed[:, 1])
    out: list[tuple[int, int]] = []
    for x, y in zip(xs, ys):
        out.append(
            (
                int(np.clip(round(float(x)), 0, max(0, frame_w - 1))),
                int(np.clip(round(float(y)), 0, max(0, frame_h - 1))),
            )
        )
    return out


def _simplify_contour(
    contour_xy: np.ndarray,
    frame_w: int,
    frame_h: int,
    epsilon: float = 2.0,
    min_points: int = 6,
) -> list[tuple[int, int]]:
    """Simplify polygon contour with approxPolyDP and guarantee >= min_points vertices."""
    arr = np.asarray(contour_xy, dtype=np.float32).reshape(-1, 1, 2)
    if len(arr) < 3:
        return []

    approx = np.empty((0, 1, 2), dtype=np.float32)
    for eps in (epsilon, 1.0, 0.5):
        cand = cv2.approxPolyDP(arr, eps, True)
        if len(cand) >= min_points:
            approx = cand
            break

    if len(approx) >= min_points:
        pts_2d = approx.reshape(-1, 2)
        return [
            (
                int(np.clip(round(float(x)), 0, max(0, frame_w - 1))),
                int(np.clip(round(float(y)), 0, max(0, frame_h - 1))),
            )
            for x, y in pts_2d
        ]

    if len(arr) >= min_points:
        pts_2d = arr.reshape(-1, 2)
        return [
            (
                int(np.clip(round(float(x)), 0, max(0, frame_w - 1))),
                int(np.clip(round(float(y)), 0, max(0, frame_h - 1))),
            )
            for x, y in pts_2d
        ]

    return _resample_polygon(arr.reshape(-1, 2), max(min_points, 8), frame_w, frame_h)


def _extract_player_contour(
    frame_bgr: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    matched_mask_xy: np.ndarray | None = None,
    eps: float = 2.0,
    min_points: int = 6,
) -> list[tuple[int, int]]:
    """Extract clean silhouette contour (>= 6 points) via YOLO mask, HSV pitch-exclusion, or capsule."""
    h, w = frame_bgr.shape[:2]

    # 1. Primary: matched YOLO instance segmentation polygon
    if matched_mask_xy is not None and len(matched_mask_xy) >= 3:
        poly = _simplify_contour(matched_mask_xy, w, h, epsilon=eps, min_points=min_points)
        if len(poly) >= min_points:
            return poly

    # 2. Fallback: HSV grass-exclusion foreground contour inside player bbox
    x1, y1, x2, y2 = bbox_xyxy
    ix1 = int(np.clip(math.floor(x1), 0, max(0, w - 1)))
    iy1 = int(np.clip(math.floor(y1), 0, max(0, h - 1)))
    ix2 = int(np.clip(math.ceil(x2), ix1 + 1, w))
    iy2 = int(np.clip(math.ceil(y2), iy1 + 1, h))

    if (ix2 - ix1) >= 4 and (iy2 - iy1) >= 6:
        crop = frame_bgr[iy1:iy2, ix1:ix2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        grass_mask = cv2.inRange(hsv, _GRASS_HSV_LOWER, _GRASS_HSV_UPPER)
        fg_mask = cv2.bitwise_not(grass_mask)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, _MORPH_CLOSE_KERNEL)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= 25.0:
                shifted = largest.astype(np.float32)
                shifted[:, 0, 0] += float(ix1)
                shifted[:, 0, 1] += float(iy1)
                poly = _simplify_contour(shifted, w, h, epsilon=eps, min_points=min_points)
                if len(poly) >= min_points:
                    return poly

    # 3. Final fallback: smooth rounded body capsule inside bbox
    return _capsule_contour_in_bbox(bbox_xyxy, w, h, num_points=max(16, min_points))


class _BoxesBatch:
    """Minimal NumPy-backed boxes wrapper matching Ultralytics BYTETracker.update() contract."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        w = self.xyxy[:, 2] - self.xyxy[:, 0]
        h = self.xyxy[:, 3] - self.xyxy[:, 1]
        self.xywh = np.stack([self.xyxy[:, 0] + 0.5 * w, self.xyxy[:, 1] + 0.5 * h, w, h], axis=1)

    def __getitem__(self, mask: Any) -> "_BoxesBatch":
        return _BoxesBatch(self.xyxy[mask], self.conf[mask], self.cls[mask])

    def __len__(self) -> int:
        return int(len(self.conf))


class _UltralyticsByteTrackAdapter:
    """Adapter exposing sv.ByteTrack-compatible API over ultralytics BYTETracker (for supervision >= 0.28)."""

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 35,
        minimum_matching_threshold: float = 0.8,
        track_low_thresh: float = 0.10,
    ) -> None:
        self._args = SimpleNamespace(
            track_high_thresh=float(track_activation_threshold),
            track_low_thresh=float(track_low_thresh),
            new_track_thresh=float(track_activation_threshold),
            track_buffer=int(lost_track_buffer),
            match_thresh=float(minimum_matching_threshold),
            fuse_score=True,
        )
        self._tracker = self._new_tracker()

    def _new_tracker(self) -> Any:
        from ultralytics.trackers.byte_tracker import BYTETracker

        return BYTETracker(self._args)

    def reset(self) -> None:
        self._tracker = self._new_tracker()

    def update_with_detections(self, detections: Any) -> Any:
        import supervision as sv

        if detections is None or len(detections) == 0:
            batch = _BoxesBatch(np.empty((0, 4)), np.empty((0,)), np.empty((0,)))
        else:
            confs = (
                detections.confidence
                if detections.confidence is not None
                else np.full(len(detections), 0.5, dtype=np.float32)
            )
            clss = (
                detections.class_id
                if detections.class_id is not None
                else np.zeros(len(detections), dtype=np.float32)
            )
            batch = _BoxesBatch(detections.xyxy, confs, clss)

        tracks = self._tracker.update(batch)
        if tracks is None or len(tracks) == 0:
            empty = sv.Detections.empty()
            empty.tracker_id = np.empty((0,), dtype=int)
            return empty

        arr = np.asarray(tracks, dtype=np.float32)
        return sv.Detections(
            xyxy=arr[:, :4].astype(np.float32),
            confidence=arr[:, 5].astype(np.float32),
            class_id=arr[:, 6].astype(int),
            tracker_id=arr[:, 4].astype(int),
        )


def _resolve_device(requested_device: str) -> str:
    """Resolve requested Torch device safely with automatic CPU fallback."""
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False

    req = (requested_device or "auto").strip().lower()
    if req == "auto":
        return "cuda:0" if cuda_ok else "cpu"
    if req.startswith("cuda") and not cuda_ok:
        logger.warning("CUDA requested (%s) but unavailable; falling back to CPU.", requested_device)
        return "cpu"
    return requested_device


class KalmanBallTracker:
    """2D constant-velocity Kalman filter for soccer ball tracking with gating and interpolation."""

    def __init__(
        self,
        max_jump_px: float = 220.0,
        reacquire_after_frames: int = 10,
        max_predict_frames: int = 12,
        process_noise_pos: float = 1.5,
        process_noise_vel: float = 5.0,
        measurement_noise_px: float = 4.0,
    ) -> None:
        self.max_jump_px = float(max_jump_px)
        self.reacquire_after_frames = int(reacquire_after_frames)
        self.max_predict_frames = int(max_predict_frames)

        # State x = [x, y, vx, vy]^T
        self._F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self._Q = np.diag(
            [process_noise_pos, process_noise_pos, process_noise_vel, process_noise_vel]
        ).astype(np.float64)
        self._R = np.diag([measurement_noise_px, measurement_noise_px]).astype(np.float64)
        self._I = np.eye(4, dtype=np.float64)

        self._initialized: bool = False
        self._x: np.ndarray = np.zeros(4, dtype=np.float64)
        self._P: np.ndarray = np.diag([25.0, 25.0, 150.0, 150.0]).astype(np.float64)
        self._last_size: tuple[float, float] = (14.0, 14.0)
        self._lost_frames: int = 0

    def reset(self) -> None:
        """Reset Kalman filter state and occlusion counter."""
        self._initialized = False
        self._x = np.zeros(4, dtype=np.float64)
        self._P = np.diag([25.0, 25.0, 150.0, 150.0]).astype(np.float64)
        self._last_size = (14.0, 14.0)
        self._lost_frames = 0

    @staticmethod
    def _box_stats(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        w = max(2.0, x2 - x1)
        h = max(2.0, y2 - y1)
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2), w, h

    def _init_from_box(self, box: tuple[float, float, float, float]) -> tuple[tuple[float, float, float, float], tuple[float, float], bool]:
        cx, cy, w, h = self._box_stats(box)
        self._x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
        self._P = np.diag([25.0, 25.0, 150.0, 150.0]).astype(np.float64)
        self._last_size = (max(6.0, w), max(6.0, h))
        self._lost_frames = 0
        self._initialized = True
        return (float(box[0]), float(box[1]), float(box[2]), float(box[3])), (cx, cy), False

    def _select_initial_candidate(
        self,
        detections_xyxy: list[tuple[float, float, float, float]],
    ) -> tuple[float, float, float, float]:
        # Prefer compact, near-square ball detections when initializing without prior state
        def score(box: tuple[float, float, float, float]) -> float:
            _, _, w, h = self._box_stats(box)
            aspect = max(w / h, h / w)
            area = w * h
            area_penalty = 0.0 if 16.0 <= area <= 2500.0 else abs(area - 400.0) * 0.002
            return abs(aspect - 1.0) + area_penalty

        return min(detections_xyxy, key=score)

    def _predicted_output(self) -> tuple[tuple[float, float, float, float], tuple[float, float], bool]:
        cx, cy = float(self._x[0]), float(self._x[1])
        w, h = self._last_size
        box = (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)
        return box, (cx, cy), True

    def update(
        self,
        detections_xyxy: list[tuple[float, float, float, float]] | None,
    ) -> tuple[tuple[float, float, float, float] | None, tuple[float, float] | None, bool]:
        """Update filter with candidate ball boxes; returns (bbox_xyxy, center_px, is_interpolated)."""
        candidates = list(detections_xyxy) if detections_xyxy else []

        if not self._initialized:
            if not candidates:
                return None, None, False
            return self._init_from_box(self._select_initial_candidate(candidates))

        # Constant-velocity predict step
        x_pred = self._F @ self._x
        P_pred = self._F @ self._P @ self._F.T + self._Q
        pred_cx, pred_cy = float(x_pred[0]), float(x_pred[1])

        accepted_box: tuple[float, float, float, float] | None = None
        if candidates:
            best_box: tuple[float, float, float, float] | None = None
            best_dist = float("inf")
            for box in candidates:
                cx, cy, _, _ = self._box_stats(box)
                dist = math.hypot(cx - pred_cx, cy - pred_cy)
                if dist < best_dist:
                    best_dist = dist
                    best_box = box

            if best_box is not None:
                if best_dist <= self.max_jump_px:
                    accepted_box = best_box
                elif self._lost_frames > self.reacquire_after_frames:
                    # Re-acquire cleanly after extended occlusion
                    return self._init_from_box(best_box)

        if accepted_box is not None:
            cx, cy, w, h = self._box_stats(accepted_box)
            z = np.array([cx, cy], dtype=np.float64)
            y_innov = z - (self._H @ x_pred)
            S = self._H @ P_pred @ self._H.T + self._R
            K = P_pred @ self._H.T @ np.linalg.inv(S)

            self._x = x_pred + (K @ y_innov)
            I_KH = self._I - (K @ self._H)
            # Joseph form keeps covariance symmetric positive-definite
            self._P = I_KH @ P_pred @ I_KH.T + K @ self._R @ K.T
            self._last_size = (
                0.7 * self._last_size[0] + 0.3 * max(6.0, w),
                0.7 * self._last_size[1] + 0.3 * max(6.0, h),
            )
            self._lost_frames = 0

            est_cx, est_cy = float(self._x[0]), float(self._x[1])
            return (
                (float(accepted_box[0]), float(accepted_box[1]), float(accepted_box[2]), float(accepted_box[3])),
                (est_cx, est_cy),
                False,
            )

        # No valid measurement this frame: predict/interpolate up to max_predict_frames
        self._lost_frames += 1
        # Gently damp velocity during occlusion to prevent unbounded drift
        x_pred[2] *= 0.94
        x_pred[3] *= 0.94
        self._x = x_pred
        self._P = P_pred

        if self._lost_frames <= self.max_predict_frames:
            return self._predicted_output()
        return None, None, False


class FootballDetectorTracker:
    """Dual-model soccer detector (fine-tuned player/ball/ref + optional YOLO11n-seg contours) with ByteTrack."""

    def __init__(
        self,
        seg_model_path: str | None = "data/models/yolo11n-seg.pt",
        player_model_path: str | None = "data/models/football-player-detection.pt",
        imgsz: int = 960,
        conf: float = 0.22,
        use_fine_tuned_player: bool = True,
        device: str = "auto",
        backend: str = "pytorch",
        precision: str = "auto",
        extract_contours: bool = False,
    ) -> None:
        self.seg_model_path = seg_model_path
        self.player_model_path = player_model_path
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.use_fine_tuned_player = bool(use_fine_tuned_player)
        self.extract_contours = bool(extract_contours)

        self.hardware_profile = probe_hardware(
            preferred_device=device,
            preferred_precision=precision,
        )
        self.device = self.hardware_profile.recommended_device
        self.precision = self.hardware_profile.recommended_precision
        self._requested_backend = (backend or "pytorch").strip().lower()
        self.backend = "pytorch"
        self._use_half = self.precision == "fp16" and self.device.startswith("cuda")
        self._fp16_checked = False

        self.seg_model: Any = None
        self.player_model: Any = None
        self._ft_class_map: dict[int, str] = {
            0: "ball",
            1: "goalkeeper",
            2: "player",
            3: "referee",
        }

        self._load_models()
        self.tracker = self._build_tracker()
        self.ball_tracker = KalmanBallTracker()

    def _load_models(self) -> None:
        from ultralytics import YOLO

        # Load fine-tuned broadcast soccer detector first if enabled and present
        if self.use_fine_tuned_player and self.player_model_path:
            pm_path = Path(self.player_model_path)
            if pm_path.exists():
                if self._requested_backend == "onnx":
                    try:
                        onnx_path = export_yolo_to_onnx(
                            self.player_model_path,
                            imgsz=self.imgsz,
                            half=False,
                        )
                        onnx_loader = _to_loader_path(onnx_path)
                        self.player_model = YOLO(onnx_loader, task="detect")
                        self.backend = "onnx"
                        self.precision = "fp32"
                        self._use_half = False
                        if (
                            self.device.startswith("cuda")
                            and "CUDAExecutionProvider" not in self.hardware_profile.ort_providers
                        ):
                            logger.warning(
                                "ONNX Runtime CUDAExecutionProvider unavailable (providers=%s); using CPU.",
                                self.hardware_profile.ort_providers,
                            )
                            self.device = "cpu"
                        logger.info("Loaded ONNX player detector: %s (device=%s)", onnx_loader, self.device)
                    except Exception as exc:
                        logger.warning(
                            "ONNX export/load failed for %s (%s); falling back to PyTorch.",
                            self.player_model_path,
                            exc,
                        )
                        self.player_model = None
                        self.backend = "pytorch"

                if self.player_model is None:
                    try:
                        loader_path = _to_loader_path(self.player_model_path)
                        self.player_model = YOLO(loader_path)
                        self.backend = "pytorch"
                        logger.info("Loaded fine-tuned player detector: %s", loader_path)
                    except Exception as exc:
                        logger.warning("Failed to load fine-tuned player model %s: %s", self.player_model_path, exc)
                        self.player_model = None

                if self.player_model is not None:
                    names = getattr(self.player_model, "names", None)
                    if isinstance(names, dict) and names:
                        self._ft_class_map = {int(k): str(v).strip().lower() for k, v in names.items()}
                    logger.info("Player detector classes: %s", self._ft_class_map)
            else:
                logger.warning("Fine-tuned player model not found at %s", self.player_model_path)

        # Skip loading yolo11n-seg when contours are disabled and fine-tuned detector is active
        need_seg = self.extract_contours or self.player_model is None
        if not need_seg:
            logger.info("Skipping segmentation model load (extract_contours=False, fine-tuned detector active).")
        elif self.seg_model_path:
            try:
                seg_p = Path(self.seg_model_path)
                if seg_p.parent and str(seg_p.parent) != ".":
                    seg_p.parent.mkdir(parents=True, exist_ok=True)
                loader_path = _to_loader_path(self.seg_model_path)
                self.seg_model = YOLO(loader_path)
                logger.info("Loaded segmentation model: %s", loader_path)
            except Exception as exc:
                logger.warning(
                    "Failed to load segmentation model %s (%s); continuing with HSV contour fallback.",
                    self.seg_model_path,
                    exc,
                )
                self.seg_model = None

        if self.seg_model is None and self.player_model is None:
            raise RuntimeError("Neither segmentation model nor fine-tuned player model could be loaded.")

    def hardware_info(self) -> dict[str, Any]:
        """Return active inference hardware, backend, and precision settings."""
        return {
            "device": self.device,
            "device_name": self.hardware_profile.device_name,
            "backend": self.backend,
            "precision": self.precision,
            "use_half": bool(self._use_half),
            "imgsz": self.imgsz,
            "extract_contours": self.extract_contours,
            "recommended_batch_size": self.hardware_profile.recommended_batch_size,
            "vram_total_mb": self.hardware_profile.vram_total_mb,
            "ort_providers": list(self.hardware_profile.ort_providers),
        }

    @staticmethod
    def _build_tracker() -> Any:
        import supervision as sv

        if hasattr(sv, "ByteTrack"):
            sig = inspect.signature(sv.ByteTrack.__init__)
            params = sig.parameters
            kwargs: dict[str, Any] = {}

            if "track_activation_threshold" in params:
                kwargs["track_activation_threshold"] = 0.25
            elif "track_thresh" in params:
                kwargs["track_thresh"] = 0.25

            if "lost_track_buffer" in params:
                kwargs["lost_track_buffer"] = 35
            elif "track_buffer" in params:
                kwargs["track_buffer"] = 35

            if "minimum_matching_threshold" in params:
                kwargs["minimum_matching_threshold"] = 0.8
            elif "match_thresh" in params:
                kwargs["match_thresh"] = 0.8

            if "frame_rate" in params:
                kwargs["frame_rate"] = 25

            return sv.ByteTrack(**kwargs)

        logger.info("supervision.ByteTrack unavailable (v%s); using Ultralytics BYTETracker adapter.", getattr(sv, "__version__", "?"))
        return _UltralyticsByteTrackAdapter(
            track_activation_threshold=0.25,
            lost_track_buffer=35,
            minimum_matching_threshold=0.8,
        )

    def reset_tracker(self) -> None:
        """Reset ByteTrack player IDs and Kalman ball tracker state."""
        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        else:
            self.tracker = self._build_tracker()
        self.ball_tracker.reset()

    def _maybe_validate_fp16(self, model: Any, sample_frame: np.ndarray, conf: float) -> None:
        """Validate FP16 inference safety once on CUDA PyTorch before committing to half precision."""
        if (
            self.backend == "pytorch"
            and self._use_half
            and self.device.startswith("cuda")
            and not self._fp16_checked
        ):
            self._fp16_checked = True
            safe = validate_fp16_model_safety(
                model,
                sample_frame,
                self.device,
                imgsz=self.imgsz,
                conf=conf,
            )
            if not safe:
                logger.warning(
                    "FP16 safety validation failed on %s; locking detector to FP32.",
                    self.device,
                )
                self._use_half = False
                self.precision = "fp32"

    def _clear_cuda_cache_safe(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _predict_safe(
        self,
        model: Any,
        frame_bgr: np.ndarray,
        conf: float,
        classes: list[int] | None = None,
    ) -> Any:
        """Run YOLO inference with one-time FP16 safety validation and CUDA->CPU fallback."""
        self._maybe_validate_fp16(model, frame_bgr, conf)

        kwargs: dict[str, Any] = {
            "imgsz": self.imgsz,
            "conf": conf,
            "verbose": False,
            "device": self.device,
        }
        if self.backend == "pytorch":
            kwargs["half"] = self._use_half
        if classes is not None:
            kwargs["classes"] = classes

        try:
            return model.predict(frame_bgr, **kwargs)[0]
        except RuntimeError as exc:
            if self.device != "cpu":
                logger.warning("YOLO inference failed on %s (%s); falling back to CPU.", self.device, exc)
                self.device = "cpu"
                self._use_half = False
                self.precision = "fp32"
                self._clear_cuda_cache_safe()
                kwargs["device"] = "cpu"
                if "half" in kwargs:
                    kwargs["half"] = False
                return model.predict(frame_bgr, **kwargs)[0]
            raise

    def _parse_seg_result(
        self,
        result: Any,
        frame_shape: tuple[int, ...],
    ) -> tuple[list[dict[str, Any]], list[tuple[float, float, float, float]]]:
        """Parse one yolo11n-seg result into (person_dicts_with_masks, ball_boxes)."""
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return [], []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        masks_xy = result.masks.xy if (result.masks is not None and hasattr(result.masks, "xy")) else None

        persons: list[dict[str, Any]] = []
        balls: list[tuple[float, float, float, float]] = []

        frame_w = int(frame_shape[1])
        max_ball_dim = max(65.0, 0.06 * frame_w)

        for i in range(len(xyxy)):
            x1, y1, x2, y2 = (float(xyxy[i, 0]), float(xyxy[i, 1]), float(xyxy[i, 2]), float(xyxy[i, 3]))
            c = float(confs[i])
            cls_id = int(clss[i])

            if cls_id == _COCO_SPORTS_BALL_CLS:
                if (x2 - x1) <= max_ball_dim and (y2 - y1) <= max_ball_dim:
                    balls.append((x1, y1, x2, y2))
            elif cls_id == _COCO_PERSON_CLS and c >= self.conf:
                poly_xy = None
                if masks_xy is not None and i < len(masks_xy):
                    raw_poly = masks_xy[i]
                    if raw_poly is not None and len(raw_poly) >= 3:
                        poly_xy = np.asarray(raw_poly, dtype=np.float32)
                persons.append(
                    {
                        "bbox_xyxy": (x1, y1, x2, y2),
                        "confidence": c,
                        "role_hint": None,
                        "mask_xy": poly_xy,
                    }
                )

        return persons, balls

    def _extract_seg_outputs(
        self,
        frame_bgr: np.ndarray,
    ) -> tuple[list[dict[str, Any]], list[tuple[float, float, float, float]]]:
        """Run yolo11n-seg and return (person_dicts_with_masks, ball_boxes)."""
        if self.seg_model is None or (not self.extract_contours and self.player_model is not None):
            return [], []

        result = self._predict_safe(
            self.seg_model,
            frame_bgr,
            conf=min(self.conf, 0.20),
            classes=[_COCO_PERSON_CLS, _COCO_SPORTS_BALL_CLS],
        )
        return self._parse_seg_result(result, frame_bgr.shape)

    def _parse_ft_result(
        self,
        result: Any,
        frame_shape: tuple[int, ...],
    ) -> tuple[list[dict[str, Any]], list[tuple[float, float, float, float]]]:
        """Parse one fine-tuned player detector result into (human_dicts, ball_boxes)."""
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return [], []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        humans: list[dict[str, Any]] = []
        balls: list[tuple[float, float, float, float]] = []
        frame_w = int(frame_shape[1])
        max_ball_dim = max(65.0, 0.06 * frame_w)

        for i in range(len(xyxy)):
            x1, y1, x2, y2 = (float(xyxy[i, 0]), float(xyxy[i, 1]), float(xyxy[i, 2]), float(xyxy[i, 3]))
            c = float(confs[i])
            cls_name = self._ft_class_map.get(int(clss[i]), "")

            if "ball" in cls_name:
                if (x2 - x1) <= max_ball_dim and (y2 - y1) <= max_ball_dim:
                    balls.append((x1, y1, x2, y2))
                continue

            if c < self.conf:
                continue

            if "goalkeeper" in cls_name or cls_name == "gk":
                role_hint: str | None = "GK"
            elif "referee" in cls_name or cls_name == "ref":
                role_hint = "REF"
            else:
                role_hint = "PLAYER"

            humans.append(
                {
                    "bbox_xyxy": (x1, y1, x2, y2),
                    "confidence": c,
                    "role_hint": role_hint,
                    "mask_xy": None,
                }
            )

        # Group NMS among humans only so overlapping GK/player boxes dedup without suppressing balls
        humans = _nms_xyxy(humans, iou_threshold=0.65)
        return humans, balls

    def _extract_ft_outputs(
        self,
        frame_bgr: np.ndarray,
    ) -> tuple[list[dict[str, Any]], list[tuple[float, float, float, float]]]:
        """Run fine-tuned football-player-detection model and return (human_dicts, ball_boxes)."""
        if self.player_model is None:
            return [], []

        result = self._predict_safe(
            self.player_model,
            frame_bgr,
            conf=min(self.conf, 0.18),
            classes=None,
        )
        return self._parse_ft_result(result, frame_bgr.shape)

    @staticmethod
    def _match_mask_polygon(
        bbox_xyxy: tuple[float, float, float, float],
        seg_persons: list[dict[str, Any]],
        iou_threshold: float = 0.35,
    ) -> np.ndarray | None:
        """Find best-matching YOLO segmentation polygon for a bbox with IoU >= iou_threshold."""
        best_iou = iou_threshold
        best_poly: np.ndarray | None = None
        for seg_p in seg_persons:
            poly = seg_p.get("mask_xy")
            if poly is None:
                continue
            iou = _bbox_iou_xyxy(bbox_xyxy, seg_p["bbox_xyxy"])
            if iou >= best_iou:
                best_iou = iou
                best_poly = poly
        return best_poly

    def _postprocess_frame(
        self,
        frame_bgr: np.ndarray,
        seg_persons: list[dict[str, Any]],
        seg_balls: list[tuple[float, float, float, float]],
        ft_persons: list[dict[str, Any]],
        ft_balls: list[tuple[float, float, float, float]],
    ) -> dict[str, Any]:
        """Fuse detections, update ByteTrack and Kalman ball tracker, and optionally build contours."""
        import supervision as sv

        # Primary human detections: fine-tuned soccer detector (better recall + GK/REF hints)
        if ft_persons:
            fused_humans = ft_persons
        else:
            fused_humans = seg_persons

        # Merge ball candidates (prefer fine-tuned detector, append non-overlapping COCO balls)
        ball_candidates: list[tuple[float, float, float, float]] = list(ft_balls)
        for sb in seg_balls:
            if all(_bbox_iou_xyxy(sb, fb) < 0.35 for fb in ball_candidates):
                ball_candidates.append(sb)

        # Run ByteTrack on human detections
        if fused_humans:
            xyxy_arr = np.array([d["bbox_xyxy"] for d in fused_humans], dtype=np.float32)
            conf_arr = np.array([d["confidence"] for d in fused_humans], dtype=np.float32)
            cls_arr = np.array(
                [_ROLE_TO_CLS_ID.get(d["role_hint"], 0) for d in fused_humans],
                dtype=int,
            )
            detections = sv.Detections(xyxy=xyxy_arr, confidence=conf_arr, class_id=cls_arr)
        else:
            detections = sv.Detections.empty()

        tracked = self.tracker.update_with_detections(detections)

        players_out: list[dict[str, Any]] = []
        if (
            tracked is not None
            and len(tracked) > 0
            and tracked.tracker_id is not None
        ):
            for i in range(len(tracked)):
                tid = int(tracked.tracker_id[i])
                box = tracked.xyxy[i]
                bbox_xyxy = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                foot_px = (0.5 * (bbox_xyxy[0] + bbox_xyxy[2]), bbox_xyxy[3])

                t_conf = (
                    float(tracked.confidence[i])
                    if (tracked.confidence is not None and i < len(tracked.confidence))
                    else 0.5
                )
                t_cls = (
                    int(tracked.class_id[i])
                    if (tracked.class_id is not None and i < len(tracked.class_id))
                    else 0
                )
                role_hint = _CLS_ID_TO_ROLE.get(t_cls, None)

                if self.extract_contours:
                    matched_poly = self._match_mask_polygon(bbox_xyxy, seg_persons, iou_threshold=0.35)
                    contour_px = _extract_player_contour(
                        frame_bgr,
                        bbox_xyxy,
                        matched_mask_xy=matched_poly,
                        eps=2.0,
                        min_points=6,
                    )
                else:
                    contour_px = []

                players_out.append(
                    {
                        "track_id": tid,
                        "bbox_xyxy": bbox_xyxy,
                        "foot_px": foot_px,
                        "contour_px": contour_px,
                        "role_hint": role_hint,
                        "confidence": t_conf,
                    }
                )

        # Update Kalman ball tracker (handles gating + short-gap interpolation)
        ball_box, ball_center, is_interp = self.ball_tracker.update(ball_candidates)

        return {
            "players": players_out,
            "ball": {
                "bbox_xyxy": ball_box,
                "center_px": ball_center,
                "is_interpolated": bool(is_interp),
            },
            "ball_candidates": ball_candidates,
        }

    def process_frame(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        """Detect, track, optionally extract contours, and Kalman-track the ball for one BGR frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            ball_box, ball_center, is_interp = self.ball_tracker.update(None)
            return {
                "players": [],
                "ball": {
                    "bbox_xyxy": ball_box,
                    "center_px": ball_center,
                    "is_interpolated": is_interp,
                },
                "ball_candidates": [],
            }

        seg_persons, seg_balls = self._extract_seg_outputs(frame_bgr)
        ft_persons, ft_balls = self._extract_ft_outputs(frame_bgr)
        return self._postprocess_frame(frame_bgr, seg_persons, seg_balls, ft_persons, ft_balls)

    def process_batch(self, frames_bgr: list[np.ndarray]) -> list[dict[str, Any]]:
        """Run batched detector inference while updating trackers sequentially in exact frame order."""
        if not frames_bgr:
            return []
        if len(frames_bgr) == 1:
            return [self.process_frame(frames_bgr[0])]

        if any(f is None or f.size == 0 for f in frames_bgr):
            return [self.process_frame(f) for f in frames_bgr]

        # Static-batch ONNX exports (dynamic=False) must execute sequentially.
        if self.backend == "onnx":
            return [self.process_frame(f) for f in frames_bgr]

        probe_model = self.player_model if self.player_model is not None else self.seg_model
        if probe_model is not None:
            self._maybe_validate_fp16(probe_model, frames_bgr[0], min(self.conf, 0.18))

        try:
            ft_results: list[Any] | None = None
            if self.player_model is not None:
                ft_kwargs: dict[str, Any] = {
                    "imgsz": self.imgsz,
                    "conf": min(self.conf, 0.18),
                    "device": self.device,
                    "verbose": False,
                }
                if self.backend == "pytorch":
                    ft_kwargs["half"] = self._use_half
                ft_results = self.player_model.predict(frames_bgr, **ft_kwargs)

            seg_results: list[Any] | None = None
            if self.seg_model is not None and (self.extract_contours or self.player_model is None):
                seg_kwargs: dict[str, Any] = {
                    "imgsz": self.imgsz,
                    "conf": min(self.conf, 0.20),
                    "classes": [_COCO_PERSON_CLS, _COCO_SPORTS_BALL_CLS],
                    "device": self.device,
                    "verbose": False,
                }
                if self.backend == "pytorch":
                    seg_kwargs["half"] = self._use_half
                seg_results = self.seg_model.predict(frames_bgr, **seg_kwargs)
        except RuntimeError as exc:
            logger.warning(
                "Batched YOLO inference failed (batch=%d, device=%s): %s; falling back to single-frame.",
                len(frames_bgr),
                self.device,
                exc,
            )
            self._clear_cuda_cache_safe()
            return [self.process_frame(f) for f in frames_bgr]

        outputs: list[dict[str, Any]] = []
        for idx, frame in enumerate(frames_bgr):
            if ft_results is not None and idx < len(ft_results):
                ft_persons, ft_balls = self._parse_ft_result(ft_results[idx], frame.shape)
            else:
                ft_persons, ft_balls = [], []

            if seg_results is not None and idx < len(seg_results):
                seg_persons, seg_balls = self._parse_seg_result(seg_results[idx], frame.shape)
            else:
                seg_persons, seg_balls = [], []

            outputs.append(
                self._postprocess_frame(frame, seg_persons, seg_balls, ft_persons, ft_balls)
            )
        return outputs
