"""Automatic 32-keypoint YOLO-pose pitch homography with LK optical flow propagation and EMA smoothing."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import PITCH_32_VERTICES_M, PITCH_LENGTH_M, PITCH_WIDTH_M
from src.cv.accelerator import export_yolo_to_onnx, probe_hardware

logger = logging.getLogger(__name__)

# Pitch grass mask in HSV
_GRASS_HSV_LOWER = np.array([30, 35, 35], dtype=np.uint8)
_GRASS_HSV_UPPER = np.array([90, 255, 255], dtype=np.uint8)
_MORPH_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_MORPH_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

_PITCH_X_MIN_CLAMP = -3.0
_PITCH_X_MAX_CLAMP = 108.0
_PITCH_Y_MIN_CLAMP = -3.0
_PITCH_Y_MAX_CLAMP = 71.0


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


def _normalize_h(H: np.ndarray) -> np.ndarray | None:
    """Normalize a 3x3 homography so H[2, 2] == 1.0."""
    arr = np.asarray(H, dtype=np.float64)
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        return None
    denom = float(arr[2, 2])
    if abs(denom) < 1e-9:
        return None
    out = arr / denom
    return out if np.all(np.isfinite(out)) else None


def _is_non_collinear(pts: np.ndarray, ratio_threshold: float = 0.03) -> bool:
    """Verify 2D points span a valid 2D region rather than collapsing onto a line."""
    if len(pts) < 4:
        return False
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    if len(svals) < 2 or svals[0] < 1e-3:
        return False
    return float(svals[1] / svals[0]) >= ratio_threshold


def _grass_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Compute cleaned HSV pitch grass mask."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _GRASS_HSV_LOWER, _GRASS_HSV_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _MORPH_OPEN_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _MORPH_CLOSE_KERNEL)
    return mask


def _is_valid_homography(H: np.ndarray | None, frame_shape: tuple[int, int] | None = None) -> bool:
    """Check invertibility and geometric sanity of a px -> meters homography."""
    if H is None:
        return False
    Hn = _normalize_h(H)
    if Hn is None:
        return False

    det = float(np.linalg.det(Hn))
    if not math.isfinite(det) or abs(det) < 1e-12:
        return False

    try:
        H_inv = np.linalg.inv(Hn)
    except np.linalg.LinAlgError:
        return False
    if not np.all(np.isfinite(H_inv)):
        return False

    if frame_shape is None:
        return True

    h, w = frame_shape
    if h < 16 or w < 16:
        return True

    # Verify a central-lower pitch quadrilateral does not flip across the horizon or explode
    quad_px = np.array(
        [
            [0.25 * w, 0.45 * h],
            [0.75 * w, 0.45 * h],
            [0.80 * w, 0.85 * h],
            [0.20 * w, 0.85 * h],
        ],
        dtype=np.float64,
    )
    hom = np.hstack([quad_px, np.ones((4, 1), dtype=np.float64)])
    proj = (Hn @ hom.T).T
    w_coords = proj[:, 2]
    if np.any(np.abs(w_coords) < 1e-6):
        return False
    if not (np.all(w_coords > 0.0) or np.all(w_coords < 0.0)):
        return False

    pts_m = proj[:, :2] / w_coords[:, None]
    if not np.all(np.isfinite(pts_m)):
        return False
    if np.any(pts_m[:, 0] < -80.0) or np.any(pts_m[:, 0] > PITCH_LENGTH_M + 80.0):
        return False
    if np.any(pts_m[:, 1] < -60.0) or np.any(pts_m[:, 1] > PITCH_WIDTH_M + 60.0):
        return False

    area = abs(cv2.contourArea(pts_m.astype(np.float32)))
    return 20.0 <= area <= 25000.0


class PitchHomographyEstimator:
    """Estimates px <-> meters homography via 32-keypoint YOLO-pose, LK flow, or trapezoid fallback."""

    def __init__(
        self,
        pitch_model_path: str | None = "data/models/football-pitch-detection.pt",
        keyframe_stride: int = 15,
        keypoint_conf: float = 0.50,
        ema_alpha: float = 0.35,
        fixed_homography: np.ndarray | None = None,
        device: str = "auto",
        backend: str = "pytorch",
        precision: str = "auto",
        imgsz: int = 640,
    ) -> None:
        self.pitch_model_path = pitch_model_path
        self.keyframe_stride = max(1, int(keyframe_stride))
        self.keypoint_conf = float(keypoint_conf)
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.imgsz = int(imgsz)

        self.hardware_profile = probe_hardware(
            preferred_device=device,
            preferred_precision=precision,
        )
        self.device = self.hardware_profile.recommended_device
        self.precision = self.hardware_profile.recommended_precision
        self._requested_backend = (backend or "pytorch").strip().lower()
        self.backend = "pytorch"
        self._use_half = self.precision == "fp16" and self.device.startswith("cuda")

        self._pitch_model: Any = None
        self._H: np.ndarray | None = None
        self._H_inv: np.ndarray | None = None
        self._last_kp_count: int = 0
        self._mode: str = "uninitialized"

        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None

        if fixed_homography is not None:
            self._set_homography_matrix(fixed_homography, mode="fixed", kp_count=0)
        elif self.pitch_model_path:
            pm_path = Path(self.pitch_model_path)
            if pm_path.exists():
                from ultralytics import YOLO

                if self._requested_backend == "onnx":
                    try:
                        onnx_path = export_yolo_to_onnx(
                            self.pitch_model_path,
                            imgsz=self.imgsz,
                            half=False,
                        )
                        onnx_loader = _to_loader_path(onnx_path)
                        self._pitch_model = YOLO(onnx_loader, task="pose")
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
                        logger.info("Loaded ONNX pitch pose model: %s (device=%s)", onnx_loader, self.device)
                    except Exception as exc:
                        logger.warning(
                            "ONNX export/load failed for pitch model %s (%s); falling back to PyTorch.",
                            self.pitch_model_path,
                            exc,
                        )
                        self._pitch_model = None
                        self.backend = "pytorch"

                if self._pitch_model is None:
                    try:
                        loader_path = _to_loader_path(self.pitch_model_path)
                        self._pitch_model = YOLO(loader_path)
                        self.backend = "pytorch"
                        logger.info("Loaded pitch pose model: %s", loader_path)
                    except Exception as exc:
                        logger.warning("Failed to load pitch pose model %s: %s", self.pitch_model_path, exc)
                        self._pitch_model = None
            else:
                logger.warning("Pitch pose model not found at %s; will use fallback trapezoid.", self.pitch_model_path)

    @property
    def is_calibrated(self) -> bool:
        return self._H is not None and self._H_inv is not None

    @property
    def H(self) -> np.ndarray | None:
        return None if self._H is None else self._H.copy()

    @property
    def H_inv(self) -> np.ndarray | None:
        return None if self._H_inv is None else self._H_inv.copy()

    @property
    def last_keypoints_count(self) -> int:
        return int(self._last_kp_count)

    @property
    def mode(self) -> str:
        return self._mode

    def _set_homography_matrix(
        self,
        H_mat: np.ndarray,
        mode: str,
        kp_count: int | None = None,
    ) -> bool:
        Hn = _normalize_h(H_mat)
        if Hn is None:
            return False
        try:
            H_inv = np.linalg.inv(Hn)
        except np.linalg.LinAlgError:
            return False
        if not np.all(np.isfinite(H_inv)):
            return False
        self._H = Hn
        self._H_inv = H_inv
        self._mode = mode
        if kp_count is not None:
            self._last_kp_count = int(kp_count)
        return True

    def _blend_ema(self, H_new: np.ndarray, frame_shape: tuple[int, int]) -> np.ndarray:
        """Apply normalized EMA smoothing against the previous homography."""
        Hn = _normalize_h(H_new)
        if Hn is None:
            assert self._H is not None
            return self._H
        if self._H is None or self._mode in ("uninitialized", "fallback_trapezoid"):
            return Hn

        blended = (1.0 - self.ema_alpha) * self._H + self.ema_alpha * Hn
        blended_n = _normalize_h(blended)
        if blended_n is not None and _is_valid_homography(blended_n, frame_shape):
            return blended_n
        return Hn

    def set_calibration_points(
        self,
        src_px: np.ndarray | list[tuple[float, float]],
        dst_m: np.ndarray | list[tuple[float, float]],
    ) -> np.ndarray:
        """Compute exact px -> m homography from >= 4 corresponding pixel/meter points."""
        src = np.asarray(src_px, dtype=np.float64).reshape(-1, 2)
        dst = np.asarray(dst_m, dtype=np.float64).reshape(-1, 2)
        if len(src) < 4 or len(src) != len(dst):
            raise ValueError("set_calibration_points requires >= 4 matching (src_px, dst_m) pairs.")
        if not _is_non_collinear(src, ratio_threshold=0.01):
            raise ValueError("Source calibration points are collinear or degenerate.")

        if len(src) == 4:
            H_mat, _ = cv2.findHomography(src, dst, method=0)
        else:
            H_mat, _ = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)

        if H_mat is None or not self._set_homography_matrix(H_mat, mode="fixed", kp_count=len(src)):
            raise RuntimeError("Failed to compute a valid homography from calibration points.")
        assert self._H is not None
        return self._H.copy()

    def _estimate_from_pose(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, int]:
        """Run 32-keypoint YOLO-pose pitch model and fit RANSAC homography."""
        if self._pitch_model is None:
            return None, 0

        kwargs: dict[str, Any] = {
            "imgsz": self.imgsz,
            "conf": 0.25,
            "verbose": False,
            "device": self.device,
        }
        if self.backend == "pytorch":
            kwargs["half"] = self._use_half

        try:
            result = self._pitch_model.predict(frame_bgr, **kwargs)[0]
        except RuntimeError as exc:
            if self.device != "cpu":
                logger.warning("Pitch model failed on %s (%s); falling back to CPU.", self.device, exc)
                self.device = "cpu"
                self._use_half = False
                self.precision = "fp32"
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                kwargs["device"] = "cpu"
                if "half" in kwargs:
                    kwargs["half"] = False
                result = self._pitch_model.predict(frame_bgr, **kwargs)[0]
            else:
                raise

        kps = getattr(result, "keypoints", None)
        if kps is None or kps.xy is None or len(kps.xy) == 0:
            return None, 0

        xy_all = kps.xy.cpu().numpy()
        if getattr(kps, "conf", None) is not None:
            conf_all = kps.conf.cpu().numpy()
        else:
            conf_all = np.ones(xy_all.shape[:2], dtype=np.float32)

        # Pick instance with highest total keypoint confidence
        best_inst = int(np.argmax(np.sum(conf_all, axis=1)))
        kp_xy = xy_all[best_inst]
        kp_conf = conf_all[best_inst]

        n_vertices = min(len(kp_xy), len(PITCH_32_VERTICES_M))
        src_pts: list[tuple[float, float]] = []
        dst_pts: list[tuple[float, float]] = []

        for idx in range(n_vertices):
            c = float(kp_conf[idx])
            px, py = float(kp_xy[idx, 0]), float(kp_xy[idx, 1])
            if c >= self.keypoint_conf and px > 1.0 and py > 1.0:
                src_pts.append((px, py))
                dst_pts.append(PITCH_32_VERTICES_M[idx])

        count = len(src_pts)
        if count < 4:
            return None, count

        src_arr = np.asarray(src_pts, dtype=np.float64)
        dst_arr = np.asarray(dst_pts, dtype=np.float64)
        if not _is_non_collinear(src_arr, ratio_threshold=0.03):
            return None, count

        H_cand, inliers = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, 5.0)
        if H_cand is None or not _is_valid_homography(H_cand, frame_bgr.shape[:2]):
            return None, count

        if inliers is not None:
            inlier_mask = inliers.ravel().astype(bool)
            if int(np.sum(inlier_mask)) < 4:
                return None, count
            in_src = src_arr[inlier_mask]
            in_dst = dst_arr[inlier_mask]
        else:
            in_src, in_dst = src_arr, dst_arr

        # Check median reprojection error in meters to reject false pose spikes
        proj = cv2.perspectiveTransform(in_src.reshape(-1, 1, 2), _normalize_h(H_cand)).reshape(-1, 2)
        errs = np.linalg.norm(proj - in_dst, axis=1)
        if float(np.median(errs)) > 4.5:
            return None, count

        return _normalize_h(H_cand), count

    def _detect_grass_corners(self, gray: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=120,
            qualityLevel=0.01,
            minDistance=20,
            mask=mask,
        )
        return pts

    def _propagate_optical_flow(
        self,
        curr_gray: np.ndarray,
        curr_mask: np.ndarray,
    ) -> np.ndarray | None:
        """Propagate previous homography H_{t-1} via LK optical flow + RANSAC affine partial 2D."""
        if self._H is None or self._prev_gray is None or self._prev_gray.shape != curr_gray.shape:
            return None

        prev_pts = self._prev_pts
        if prev_pts is None or len(prev_pts) < 40:
            prev_pts = self._detect_grass_corners(self._prev_gray, curr_mask)
        if prev_pts is None or len(prev_pts) < 8:
            return None

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            curr_gray,
            prev_pts,
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if next_pts is None or status is None:
            return None

        good_mask = status.ravel() == 1
        p0 = prev_pts[good_mask].reshape(-1, 2)
        p1 = next_pts[good_mask].reshape(-1, 2)
        if len(p0) < 8:
            return None

        A_2x3, inliers = cv2.estimateAffinePartial2D(
            p0,
            p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
        )
        if A_2x3 is None or inliers is None or int(np.sum(inliers)) < 6:
            return None

        # Guard against spurious flow jumps (scale / rotation / extreme translation)
        scale = math.hypot(float(A_2x3[0, 0]), float(A_2x3[1, 0]))
        rot_deg = abs(math.degrees(math.atan2(float(A_2x3[1, 0]), float(A_2x3[0, 0]))))
        tx, ty = float(A_2x3[0, 2]), float(A_2x3[1, 2])
        if not (0.85 <= scale <= 1.15) or rot_deg > 8.0 or math.hypot(tx, ty) > 120.0:
            return None

        A_3x3 = np.eye(3, dtype=np.float64)
        A_3x3[:2, :] = A_2x3
        try:
            A_inv = np.linalg.inv(A_3x3)
        except np.linalg.LinAlgError:
            return None

        H_prop = self._H @ A_inv
        H_prop_n = _normalize_h(H_prop)
        if not _is_valid_homography(H_prop_n, curr_gray.shape[:2]):
            return None

        # Keep inlier points for next iteration
        in_pts = p1[inliers.ravel().astype(bool)].reshape(-1, 1, 2).astype(np.float32)
        self._prev_pts = in_pts if len(in_pts) >= 40 else None
        return H_prop_n

    @staticmethod
    def _estimate_fallback_trapezoid(frame_bgr: np.ndarray) -> np.ndarray:
        """Estimate a reasonable broadcast grass-trapezoid homography when pose keypoints are unavailable."""
        h, w = frame_bgr.shape[:2]
        mask = _grass_mask(frame_bgr)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Default broadcast trapezoid if grass region is missing/tiny
        tl = (0.18 * w, 0.25 * h)
        tr = (0.82 * w, 0.25 * h)
        br = (0.98 * w, 0.96 * h)
        bl = (0.02 * w, 0.96 * h)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) >= 0.08 * w * h:
                pts = largest.reshape(-1, 2)
                y_top = float(np.percentile(pts[:, 1], 3))
                y_bot = float(np.percentile(pts[:, 1], 97))
                if (y_bot - y_top) >= 0.20 * h:
                    top_band = pts[pts[:, 1] <= y_top + 0.12 * (y_bot - y_top)]
                    bot_band = pts[pts[:, 1] >= y_bot - 0.15 * (y_bot - y_top)]
                    if len(top_band) >= 4 and len(bot_band) >= 4:
                        x_tl = float(np.percentile(top_band[:, 0], 5))
                        x_tr = float(np.percentile(top_band[:, 0], 95))
                        x_bl = float(np.percentile(bot_band[:, 0], 2))
                        x_br = float(np.percentile(bot_band[:, 0], 98))
                        if (x_tr - x_tl) >= 0.25 * w and (x_br - x_bl) >= 0.35 * w:
                            # Ensure trapezoid perspective sanity (bottom >= top width)
                            if (x_br - x_bl) < (x_tr - x_tl):
                                pad = 0.06 * w
                                x_bl = max(0.0, x_tl - pad)
                                x_br = min(float(w - 1), x_tr + pad)
                            tl, tr, br, bl = (x_tl, y_top), (x_tr, y_top), (x_br, y_bot), (x_bl, y_bot)

        src_px = np.array([tl, tr, br, bl], dtype=np.float64)
        # Wide broadcast view mapping onto FIFA 105x68m pitch coordinates
        dst_m = np.array(
            [
                [12.0, 0.0],
                [PITCH_LENGTH_M - 12.0, 0.0],
                [PITCH_LENGTH_M, PITCH_WIDTH_M],
                [0.0, PITCH_WIDTH_M],
            ],
            dtype=np.float64,
        )
        H_fb, _ = cv2.findHomography(src_px, dst_m, method=0)
        Hn = _normalize_h(H_fb)
        if Hn is None:
            # Ultimate safe linear fallback
            Hn = np.array(
                [
                    [PITCH_LENGTH_M / max(w, 1), 0.0, 0.0],
                    [0.0, PITCH_WIDTH_M / max(h, 1), 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        return Hn

    def update(self, frame_bgr: np.ndarray, frame_idx: int = 0) -> bool:
        """Update homography estimate for frame_idx; returns True if calibrated."""
        if self._mode == "fixed" and self.is_calibrated:
            return True
        if frame_bgr is None or frame_bgr.size == 0:
            return self.is_calibrated

        frame_shape = frame_bgr.shape[:2]
        curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        curr_mask = _grass_mask(frame_bgr)

        need_keyframe = (
            (not self.is_calibrated)
            or (self._mode == "fallback_trapezoid")
            or (int(frame_idx) % self.keyframe_stride == 0)
        )

        updated = False
        if need_keyframe and self._pitch_model is not None:
            H_pose, kp_count = self._estimate_from_pose(frame_bgr)
            self._last_kp_count = kp_count
            if H_pose is not None:
                H_smooth = self._blend_ema(H_pose, frame_shape)
                updated = self._set_homography_matrix(H_smooth, mode="pose_keyframe", kp_count=kp_count)
                self._prev_pts = self._detect_grass_corners(curr_gray, curr_mask)

        if not updated and self.is_calibrated and self._mode != "fallback_trapezoid":
            H_flow = self._propagate_optical_flow(curr_gray, curr_mask)
            if H_flow is not None:
                H_smooth = self._blend_ema(H_flow, frame_shape)
                updated = self._set_homography_matrix(H_smooth, mode="optical_flow")
            else:
                # Keep prior calibrated H and refresh corners for the next frame
                self._prev_pts = self._detect_grass_corners(curr_gray, curr_mask)
                updated = True

        if not updated and not self.is_calibrated:
            H_fb = self._estimate_fallback_trapezoid(frame_bgr)
            self._set_homography_matrix(H_fb, mode="fallback_trapezoid", kp_count=0)
            self._prev_pts = self._detect_grass_corners(curr_gray, curr_mask)

        self._prev_gray = curr_gray
        return self.is_calibrated

    def px_to_meters(self, pts_px: np.ndarray | list[tuple[float, float]]) -> np.ndarray:
        """Project pixel coordinates (N, 2) to pitch meters clamped to [-3, 108] x [-3, 71]."""
        arr = np.asarray(pts_px, dtype=np.float64)
        if arr.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        if self._H is None:
            raise RuntimeError("PitchHomographyEstimator is not calibrated yet.")

        pts = arr.reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(pts, self._H).reshape(-1, 2).astype(np.float64)
        # Replace any singular/NaN projections safely with pitch center before clamping
        bad = ~np.all(np.isfinite(proj), axis=1)
        if np.any(bad):
            proj[bad] = np.array([PITCH_LENGTH_M / 2.0, PITCH_WIDTH_M / 2.0], dtype=np.float64)
        proj[:, 0] = np.clip(proj[:, 0], _PITCH_X_MIN_CLAMP, _PITCH_X_MAX_CLAMP)
        proj[:, 1] = np.clip(proj[:, 1], _PITCH_Y_MIN_CLAMP, _PITCH_Y_MAX_CLAMP)
        return proj

    def meters_to_px(self, pts_m: np.ndarray | list[tuple[float, float]]) -> np.ndarray:
        """Project pitch coordinates (N, 2) in meters back to pixel space using H_inv."""
        arr = np.asarray(pts_m, dtype=np.float64)
        if arr.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        if self._H_inv is None:
            raise RuntimeError("PitchHomographyEstimator is not calibrated yet.")

        pts = arr.reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(pts, self._H_inv).reshape(-1, 2).astype(np.float64)
        return proj
