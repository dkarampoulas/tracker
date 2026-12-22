"""Multi-stripe appearance Re-ID, CUDA jersey number OCR CNN, and roster identity manager."""

from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.cv.accelerator import probe_hardware

logger = logging.getLogger(__name__)

_FONT_CANDIDATES = (
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/impact.ttf",
)

# (kit_bgr, digit_bgr, optional_accent_bgr)
_KIT_PALETTES: tuple[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((32, 32, 198), (246, 246, 246), (255, 255, 255)),   # Red / White
    ((228, 184, 108), (248, 248, 248), (150, 72, 22)),   # Sky-blue / White
    ((240, 242, 244), (24, 24, 28), (40, 40, 180)),      # White / Black
    ((238, 240, 242), (96, 36, 18), (140, 62, 22)),      # White / Navy
    ((102, 42, 18), (44, 206, 244), (242, 242, 242)),    # Dark-blue / Gold
    ((124, 52, 20), (245, 245, 245), (56, 188, 232)),    # Navy / White
    ((58, 148, 36), (248, 248, 248), (22, 74, 18)),      # Green / White
    ((36, 212, 244), (26, 26, 28), (18, 92, 180)),       # Yellow / Black
    ((62, 28, 118), (224, 184, 116), (240, 240, 240)),   # Claret / Sky-blue
    ((28, 28, 32), (244, 244, 244), (220, 220, 220)),    # Black / White
    ((24, 26, 30), (54, 208, 244), (240, 240, 240)),     # Black / Gold
    ((22, 128, 242), (26, 26, 28), (248, 248, 248)),     # Orange / Black
    ((188, 76, 18), (248, 248, 248), (240, 212, 54)),    # Royal-blue / White
    ((142, 42, 108), (246, 246, 246), (235, 198, 72)),   # Purple / White
)

_DEFAULT_OCR_MODEL_PATH = "data/models/jersey_ocr_cnn.pt"
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_rel_path(path: str | Path) -> Path:
    """Prefer relative paths for PyTorch/OpenCV file I/O on non-ASCII Windows workspace paths."""
    p = Path(path)
    if not p.is_absolute():
        return p
    try:
        rel = os.path.relpath(str(p), os.getcwd())
        if not rel.startswith(".."):
            return Path(rel)
    except ValueError:
        pass
    return p


def _clip_bbox(
    bbox_xyxy: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int] | None:
    """Clamp float bbox to valid integer pixel bounds."""
    x1 = int(np.clip(round(float(bbox_xyxy[0])), 0, max(0, frame_w - 1)))
    y1 = int(np.clip(round(float(bbox_xyxy[1])), 0, max(0, frame_h - 1)))
    x2 = int(np.clip(round(float(bbox_xyxy[2])), x1 + 1, frame_w))
    y2 = int(np.clip(round(float(bbox_xyxy[3])), y1 + 1, frame_h))
    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None
    return x1, y1, x2, y2


def _l2_normalize_np(vec: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=axis, keepdims=True)
    return vec / np.maximum(norm, eps)


def _compute_hsv_compact_hist(crop_bgr: np.ndarray) -> np.ndarray:
    """Compute a compact 12-dim normalized HSV histogram (6 H, 3 S, 3 V)."""
    if crop_bgr.size == 0:
        return np.zeros((12,), dtype=np.float32)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [6], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [3], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [3], [0, 256]).flatten()
    total = float(max(crop_bgr.shape[0] * crop_bgr.shape[1], 1))
    vec = np.concatenate([h_hist / total, s_hist / total, v_hist / total]).astype(np.float32)
    return _l2_normalize_np(vec)


class MultiStripeAppearanceEmbedder:
    """Three-stripe player appearance embedder (MobileNetV3-Small on CUDA with OpenCV fallback)."""

    def __init__(self, device: str = "auto") -> None:
        profile = probe_hardware(preferred_device=device)
        self.device = profile.recommended_device
        self._model: nn.Module | None = None
        self._mean_t: torch.Tensor | None = None
        self._std_t: torch.Tensor | None = None
        self.backend = "opencv_lab_hsv_sobel_3stripe"
        self.embed_dim = 144

        try:
            import torchvision.models as tv_models

            weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT
            net = tv_models.mobilenet_v3_small(weights=weights).features
            net.to(self.device)
            net.eval()
            for param in net.parameters():
                param.requires_grad_(False)
            self._model = net
            self._mean_t = torch.tensor(_IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            self._std_t = torch.tensor(_IMAGENET_STD, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
            self.backend = "mobilenet_v3_small_3stripe"
            self.embed_dim = 576 * 3 + 24
            logger.info("Loaded MobileNetV3-Small 3-stripe Re-ID embedder on %s.", self.device)
        except Exception as exc:
            logger.warning(
                "MobileNetV3-Small weights unavailable (%s); using OpenCV 3-stripe descriptor.",
                exc,
            )

    @staticmethod
    def _opencv_stripe_descriptor(crop_bgr: np.ndarray) -> np.ndarray:
        """Pure-OpenCV 3-stripe CIE-Lab + HSV + Sobel descriptor (144-dim L2-normalized)."""
        resized = cv2.resize(crop_bgr, (64, 128), interpolation=cv2.INTER_LINEAR)
        stripes = (
            resized[0:32, :],
            resized[32:83, :],
            resized[83:128, :],
        )
        parts: list[np.ndarray] = []
        for stripe in stripes:
            lab = cv2.cvtColor(stripe, cv2.COLOR_BGR2LAB)
            hsv = cv2.cvtColor(stripe, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(stripe, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.clip(np.hypot(gx, gy) * 0.5, 0.0, 255.0).astype(np.uint8)
            area = float(max(stripe.shape[0] * stripe.shape[1], 1))

            l_h = cv2.calcHist([lab], [0], None, [8], [0, 256]).flatten() / area
            a_h = cv2.calcHist([lab], [1], None, [8], [0, 256]).flatten() / area
            b_h = cv2.calcHist([lab], [2], None, [8], [0, 256]).flatten() / area
            h_h = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten() / area
            s_h = cv2.calcHist([hsv], [1], None, [4], [0, 256]).flatten() / area
            v_h = cv2.calcHist([hsv], [2], None, [4], [0, 256]).flatten() / area
            g_h = cv2.calcHist([mag], [0], None, [8], [0, 256]).flatten() / area
            parts.append(np.concatenate([l_h, a_h, b_h, h_h, s_h, v_h, g_h]).astype(np.float32))
        feat = np.concatenate(parts).astype(np.float32)
        return _l2_normalize_np(feat)

    def embed_crops(
        self,
        frame_bgr: np.ndarray,
        bboxes_xyxy: list[tuple[float, float, float, float]],
    ) -> np.ndarray:
        """Compute (N, D) float32 L2-normalized appearance embeddings for player bounding boxes."""
        n = len(bboxes_xyxy)
        if n == 0:
            return np.empty((0, self.embed_dim), dtype=np.float32)

        fh, fw = frame_bgr.shape[:2]
        out = np.zeros((n, self.embed_dim), dtype=np.float32)
        valid_indices: list[int] = []
        valid_crops: list[np.ndarray] = []

        for idx, bbox in enumerate(bboxes_xyxy):
            bounds = _clip_bbox(bbox, fw, fh)
            if bounds is None:
                continue
            x1, y1, x2, y2 = bounds
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            valid_indices.append(idx)
            valid_crops.append(crop)

        if not valid_crops:
            return out

        if self._model is None or self._mean_t is None or self._std_t is None:
            for out_idx, crop in zip(valid_indices, valid_crops):
                out[out_idx] = self._opencv_stripe_descriptor(crop)
            return out

        rgb_resized: list[np.ndarray] = []
        hsv_feats: list[np.ndarray] = []
        for crop in valid_crops:
            resized = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            rgb_resized.append(rgb)
            head_hsv = _compute_hsv_compact_hist(resized[0:32, :])
            boot_hsv = _compute_hsv_compact_hist(resized[83:128, :])
            hsv_feats.append(np.concatenate([head_hsv, boot_hsv]).astype(np.float32))

        batch_np = np.stack(rgb_resized, axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        hsv_np = np.stack(hsv_feats, axis=0)
        hsv_np = _l2_normalize_np(hsv_np, axis=1)

        with torch.no_grad():
            x = torch.from_numpy(batch_np).to(self.device, non_blocking=False)
            x = (x - self._mean_t) / self._std_t
            feat_map = self._model(x)  # (B, 576, H_f, W_f)
            hf = int(feat_map.shape[2])
            h1 = max(1, int(round(0.25 * hf)))
            h2 = max(h1 + 1, int(round(0.65 * hf)))
            if hf >= 3:
                h2 = min(h2, hf - 1)
                s_top = feat_map[:, :, 0:h1, :]
                s_mid = feat_map[:, :, h1:h2, :]
                s_bot = feat_map[:, :, h2:hf, :]
            else:
                s_top = feat_map[:, :, 0:1, :]
                s_mid = feat_map[:, :, :, :]
                s_bot = feat_map[:, :, -1:, :]

            p_top = F.adaptive_avg_pool2d(s_top, (1, 1)).flatten(1)
            p_mid = F.adaptive_avg_pool2d(s_mid, (1, 1)).flatten(1)
            p_bot = F.adaptive_avg_pool2d(s_bot, (1, 1)).flatten(1)
            cnn_vec = torch.cat([p_top, p_mid, p_bot], dim=1)
            cnn_vec = F.normalize(cnn_vec, p=2, dim=1)
            cnn_np = cnn_vec.cpu().numpy().astype(np.float32)

        # Balance CNN stripes and compact HSV head/boot descriptors before final L2 norm.
        combined = np.concatenate(
            [cnn_np * math.sqrt(0.85), hsv_np * math.sqrt(0.15)],
            axis=1,
        ).astype(np.float32)
        combined = _l2_normalize_np(combined, axis=1)

        for row_idx, out_idx in enumerate(valid_indices):
            out[out_idx] = combined[row_idx]
        return out


def _compute_jersey_3ch_features(crop_bgr: np.ndarray, out_size: int = 48) -> np.ndarray:
    """Convert a jersey BGR crop into a normalized (3, out_size, out_size) float32 tensor."""
    ch, cw = crop_bgr.shape[:2]
    interp = cv2.INTER_CUBIC if min(ch, cw) < out_size else cv2.INTER_AREA
    resized = cv2.resize(crop_bgr, (out_size, out_size), interpolation=interp)

    # Ch 0: CLAHE-enhanced grayscale luminance
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    ch0 = clahe.apply(gray).astype(np.float32) / 255.0

    # Ch 1: Normalized CIE-Lab distance from dominant border jersey color
    lab_u8 = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    lab = np.empty_like(lab_u8, dtype=np.float32)
    lab[..., 0] = lab_u8[..., 0] * (100.0 / 255.0)
    lab[..., 1] = lab_u8[..., 1].astype(np.float32) - 128.0
    lab[..., 2] = lab_u8[..., 2].astype(np.float32) - 128.0

    border = max(3, int(round(0.15 * out_size)))
    mask = np.zeros((out_size, out_size), dtype=bool)
    mask[:border, :] = True
    mask[-border:, :] = True
    mask[:, :border] = True
    mask[:, -border:] = True
    dom_lab = np.median(lab[mask], axis=0)
    dist = np.linalg.norm(lab - dom_lab.reshape(1, 1, 3), axis=2)
    scale_dist = max(float(np.percentile(dist, 99)), 18.0)
    ch1 = np.clip(dist / scale_dist, 0.0, 1.0).astype(np.float32)

    # Ch 2: Normalized Sobel gradient magnitude
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    scale_mag = max(float(np.percentile(mag, 99)), 40.0)
    ch2 = np.clip(mag / scale_mag, 0.0, 1.0).astype(np.float32)

    return np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)


def preprocess_jersey_crop(
    frame_bgr: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    out_size: int = 48,
) -> np.ndarray | None:
    """Extract upper-back torso crop (x: 20%-80%, y: 16%-56%) as (3, out_size, out_size) float32."""
    fh, fw = frame_bgr.shape[:2]
    bx1, by1, bx2, by2 = (float(bbox_xyxy[0]), float(bbox_xyxy[1]), float(bbox_xyxy[2]), float(bbox_xyxy[3]))
    bw = bx2 - bx1
    bh = by2 - by1
    if bw < 6.0 or bh < 10.0:
        return None

    x1 = int(np.clip(round(bx1 + 0.20 * bw), 0, max(0, fw - 1)))
    x2 = int(np.clip(round(bx1 + 0.80 * bw), x1 + 1, fw))
    y1 = int(np.clip(round(by1 + 0.16 * bh), 0, max(0, fh - 1)))
    y2 = int(np.clip(round(by1 + 0.56 * bh), y1 + 1, fh))

    if (x2 - x1) < 4 or (y2 - y1) < 4:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return _compute_jersey_3ch_features(crop, out_size=out_size)


class JerseyDigitNet(nn.Module):
    """Compact multi-head CNN predicting jersey number presence/length and two digit logits."""

    def __init__(self, dropout: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
        )
        # Preserve left-to-right digit order (e.g. 12 vs 21).
        self.pool = nn.AdaptiveAvgPool2d((2, 3))
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 2 * 3, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
        )
        self.len_head = nn.Linear(128, 3)
        self.d1_head = nn.Linear(128, 10)
        self.d2_head = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.pool(self.features(x))
        hidden = self.shared(feat)
        return self.len_head(hidden), self.d1_head(hidden), self.d2_head(hidden)


def _load_synth_fonts() -> list[list[Any]]:
    """Load multiple bold Windows fonts across sizes with PIL fallback."""
    font_groups: list[list[Any]] = []
    sizes = (24, 28, 32, 36, 40, 44)
    for fp in _FONT_CANDIDATES:
        if not os.path.exists(fp):
            continue
        group = []
        for sz in sizes:
            try:
                group.append(ImageFont.truetype(fp, sz))
            except Exception:
                continue
        if group:
            font_groups.append(group)
    if not font_groups:
        font_groups.append([ImageFont.load_default()])
    return font_groups


def _jitter_color(bgr: tuple[int, int, int], rng: np.random.Generator, spread: int = 24) -> tuple[int, int, int]:
    delta = rng.integers(-spread, spread + 1, size=3)
    return (
        int(np.clip(bgr[0] + delta[0], 0, 255)),
        int(np.clip(bgr[1] + delta[1], 0, 255)),
        int(np.clip(bgr[2] + delta[2], 0, 255)),
    )


def _apply_crop_degradations(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply perspective tilt, lighting gradient, blur, noise, and JPEG-like softening."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float32)

    # Smooth illumination gradient
    gx = np.linspace(rng.uniform(0.76, 1.05), rng.uniform(0.76, 1.18), w, dtype=np.float32)[None, :, None]
    gy = np.linspace(rng.uniform(0.84, 1.08), rng.uniform(0.74, 1.06), h, dtype=np.float32)[:, None, None]
    out = out * (0.5 * gx + 0.5 * gy)
    out = np.clip(out, 0.0, 255.0).astype(np.uint8)

    # Mild perspective warp (simulating camera angle / torso curvature)
    if rng.random() < 0.85:
        margin = float(rng.uniform(1.0, 4.5))
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        jitter = rng.uniform(-margin, margin, size=(4, 2)).astype(np.float32)
        dst = src + jitter
        mat = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(
            out,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # Optional Gaussian or directional motion blur
    blur_roll = rng.random()
    if blur_roll < 0.30:
        k = int(rng.choice([3, 5]))
        sigma = float(rng.uniform(0.4, 1.15))
        out = cv2.GaussianBlur(out, (k, k), sigmaX=sigma)
    elif blur_roll < 0.52:
        k = int(rng.choice([3, 5]))
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        out = cv2.filter2D(out, -1, kernel)

    # Optional JPEG-like softening via downscale-upscale
    if rng.random() < 0.45:
        scale = float(rng.uniform(0.48, 0.82))
        sw = max(14, int(round(w * scale)))
        sh = max(14, int(round(h * scale)))
        small = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Sensor noise
    if rng.random() < 0.80:
        sigma_n = float(rng.uniform(1.5, 9.5))
        noise = rng.normal(0.0, sigma_n, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    return out


def _generate_synthetic_jersey_dataset(
    num_samples: int,
    seed: int,
    out_size: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize realistic 48x48 3-channel jersey crops and labels (len, d1, d2)."""
    rng = np.random.default_rng(seed)
    font_groups = _load_synth_fonts()
    canvas_h = 64
    canvas_w = 64

    xs = np.empty((num_samples, 3, out_size, out_size), dtype=np.float32)
    y_len = np.zeros((num_samples,), dtype=np.int64)
    y_d1 = np.full((num_samples,), -100, dtype=np.int64)
    y_d2 = np.full((num_samples,), -100, dtype=np.int64)

    for i in range(num_samples):
        pal_kit, pal_dig, pal_acc = _KIT_PALETTES[int(rng.integers(0, len(_KIT_PALETTES)))]
        kit_bgr = _jitter_color(pal_kit, rng, spread=22)
        dig_bgr = _jitter_color(pal_dig, rng, spread=16)
        acc_bgr = _jitter_color(pal_acc, rng, spread=22)

        # Match realistic broadcast torso crop aspect ratios (tall 3:4 up to wide 5:4).
        cw = int(rng.integers(42, 72))
        ch = int(rng.integers(52, 76))
        canvas = np.full((ch, cw, 3), kit_bgr, dtype=np.uint8)

        # Subtle vertical fabric fold shading
        if rng.random() < 0.70:
            x_idx = np.linspace(0.0, float(rng.uniform(2.0, 5.0)) * math.pi, cw, dtype=np.float32)
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            amp = float(rng.uniform(0.03, 0.11))
            wave = (1.0 + amp * np.sin(x_idx + phase))[None, :, None]
            canvas = np.clip(canvas.astype(np.float32) * wave, 0.0, 255.0).astype(np.uint8)

        # 25% hard negatives
        if rng.random() < 0.25:
            neg_kind = int(rng.integers(0, 4))
            if neg_kind == 1:
                # Vertical stripes (no number)
                stripe_w = int(rng.integers(6, 15))
                start = int(rng.integers(0, stripe_w))
                for sx in range(start, cw, stripe_w * 2):
                    canvas[:, sx : min(cw, sx + stripe_w)] = acc_bgr
            elif neg_kind == 2:
                # Sponsor bar rectangle / chest patch
                rx1 = int(rng.integers(4, max(5, cw // 3)))
                rx2 = int(rng.integers(max(rx1 + 6, (2 * cw) // 3), max(rx1 + 7, cw - 4)))
                ry1 = int(rng.integers(max(6, ch // 4), max(7, ch // 2)))
                ry2 = int(np.clip(ry1 + int(rng.integers(7, 16)), ry1 + 5, ch - 6))
                canvas[ry1:ry2, rx1:rx2] = acc_bgr
                if rng.random() < 0.65:
                    inner_y1 = ry1 + 2
                    inner_y2 = max(inner_y1 + 1, ry2 - 2)
                    inner_x1 = rx1 + 3
                    inner_x2 = max(inner_x1 + 2, rx2 - 3)
                    canvas[inner_y1:inner_y2, inner_x1:inner_x2] = dig_bgr
            elif neg_kind == 3:
                # Grass / pitch patch
                g_bgr = (
                    int(rng.integers(28, 72)),
                    int(rng.integers(95, 168)),
                    int(rng.integers(32, 82)),
                )
                canvas[:, :] = g_bgr
                mow = np.linspace(0.88, 1.12, ch, dtype=np.float32)[:, None, None]
                canvas = np.clip(canvas.astype(np.float32) * mow, 0.0, 255.0).astype(np.uint8)
            # neg_kind == 0 leaves a blank textured jersey
            y_len[i] = 0
        else:
            # Optional light stripes behind real numbers (hard positives)
            if rng.random() < 0.14:
                stripe_w = int(rng.integers(8, 16))
                s_col = tuple(
                    int(np.clip(0.70 * kit_bgr[c] + 0.30 * acc_bgr[c], 0, 255))
                    for c in range(3)
                )
                for sx in range(0, cw, stripe_w * 2):
                    canvas[:, sx : min(cw, sx + stripe_w)] = s_col

            if rng.random() < 0.34:
                num = int(rng.integers(1, 10))
                text = str(num)
                y_len[i] = 1
                y_d1[i] = num
            else:
                d1 = int(rng.integers(1, 10))
                d2 = int(rng.integers(0, 10))
                text = f"{d1}{d2}"
                y_len[i] = 2
                y_d1[i] = d1
                y_d2[i] = d2

            pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            group = font_groups[int(rng.integers(0, len(font_groups)))]
            font = group[int(rng.integers(0, len(group)))]
            dig_rgb = (dig_bgr[2], dig_bgr[1], dig_bgr[0])
            outline_rgb = (kit_bgr[2], kit_bgr[1], kit_bgr[0])

            bbox = draw.textbbox((0, 0), text, font=font)
            tw = max(1, bbox[2] - bbox[0])
            th = max(1, bbox[3] - bbox[1])
            dx = int(rng.integers(-6, 7))
            dy = int(rng.integers(-5, 6))
            px = (cw - tw) // 2 - bbox[0] + dx
            py = (ch - th) // 2 - bbox[1] + dy

            stroke_w = int(rng.choice([0, 0, 1]))
            draw.text(
                (px, py),
                text,
                font=font,
                fill=dig_rgb,
                stroke_width=stroke_w,
                stroke_fill=outline_rgb if stroke_w else None,
            )

            # Mild in-plane rotation
            if rng.random() < 0.70:
                angle = float(rng.uniform(-11.0, 11.0))
                pil_img = pil_img.rotate(
                    angle,
                    resample=Image.BILINEAR,
                    fillcolor=(kit_bgr[2], kit_bgr[1], kit_bgr[0]),
                )
            canvas = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

        if canvas.shape[0] != canvas_h or canvas.shape[1] != canvas_w:
            canvas = cv2.resize(canvas, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)
        degraded = _apply_crop_degradations(canvas, rng)
        xs[i] = _compute_jersey_3ch_features(degraded, out_size=out_size)

    return xs, y_len, y_d1, y_d2


def _evaluate_jersey_model(
    model: JerseyDigitNet,
    loader: DataLoader,
    device: str,
) -> dict[str, float]:
    """Compute exact-number accuracy, overall exact accuracy, presence F1, and negative FPR."""
    model.eval()
    pos_total = 0
    pos_exact = 0
    all_total = 0
    all_exact = 0
    tp = 0
    fp = 0
    fn = 0
    neg_total = 0

    with torch.no_grad():
        for bx, b_len, b_d1, b_d2 in loader:
            bx = bx.to(device)
            b_len = b_len.to(device)
            b_d1 = b_d1.to(device)
            b_d2 = b_d2.to(device)

            len_logits, d1_logits, d2_logits = model(bx)
            p_len = len_logits.argmax(dim=1)
            p_d1 = d1_logits.argmax(dim=1)
            p_d2 = d2_logits.argmax(dim=1)

            true_pos = b_len > 0
            pred_pos = p_len > 0
            tp += int((true_pos & pred_pos).sum().item())
            fp += int(((~true_pos) & pred_pos).sum().item())
            fn += int((true_pos & (~pred_pos)).sum().item())
            neg_total += int((~true_pos).sum().item())

            exact_neg = (b_len == 0) & (p_len == 0)
            exact_1 = (b_len == 1) & (p_len == 1) & (p_d1 == b_d1)
            exact_2 = (b_len == 2) & (p_len == 2) & (p_d1 == b_d1) & (p_d2 == b_d2)
            exact_pos = exact_1 | exact_2

            pos_total += int(true_pos.sum().item())
            pos_exact += int(exact_pos.sum().item())
            all_total += int(b_len.numel())
            all_exact += int((exact_neg | exact_pos).sum().item())

    exact_num_acc = float(pos_exact / max(pos_total, 1))
    overall_acc = float(all_exact / max(all_total, 1))
    prec = float(tp / max(tp + fp, 1))
    rec = float(tp / max(tp + fn, 1))
    presence_f1 = float(2.0 * prec * rec / max(prec + rec, 1e-8))
    neg_fpr = float(fp / max(neg_total, 1))
    return {
        "val_exact_number_acc": round(exact_num_acc, 4),
        "val_overall_exact_acc": round(overall_acc, 4),
        "val_presence_f1": round(presence_f1, 4),
        "val_neg_fpr": round(neg_fpr, 4),
    }


def train_or_load_jersey_ocr_model(
    model_path: str | Path = _DEFAULT_OCR_MODEL_PATH,
    device: str = "auto",
    force_retrain: bool = False,
    num_train: int = 18000,
    num_val: int = 2400,
    epochs: int = 9,
) -> tuple[JerseyDigitNet, str, dict[str, float]]:
    """Train JerseyDigitNet on synthetic crops (or load cached checkpoint) using CUDA when available."""
    profile = probe_hardware(preferred_device=device)
    resolved_device = profile.recommended_device
    path = _to_rel_path(model_path)

    if path.exists() and not force_retrain:
        ckpt = torch.load(str(path), map_location=resolved_device, weights_only=False)
        model = JerseyDigitNet().to(resolved_device)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"])
            meta = {
                k: float(v)
                for k, v in (ckpt.get("metadata") or {}).items()
                if isinstance(v, (int, float))
            }
        else:
            model.load_state_dict(ckpt)
            meta = {}
        model.eval()
        logger.info("Loaded cached JerseyDigitNet from %s on %s.", path, resolved_device)
        return model, resolved_device, meta

    t_start = time.perf_counter()
    logger.info(
        "Generating synthetic jersey dataset (train=%d, val=%d) for %s...",
        num_train,
        num_val,
        resolved_device,
    )
    x_train, len_train, d1_train, d2_train = _generate_synthetic_jersey_dataset(
        int(num_train), seed=202601
    )
    x_val, len_val, d1_val, d2_val = _generate_synthetic_jersey_dataset(
        int(num_val), seed=202602
    )
    t_gen = time.perf_counter() - t_start

    batch_size = 128 if resolved_device.startswith("cuda") else 64
    train_ds = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(len_train),
        torch.from_numpy(d1_train),
        torch.from_numpy(d2_train),
    )
    val_ds = TensorDataset(
        torch.from_numpy(x_val),
        torch.from_numpy(len_val),
        torch.from_numpy(d1_val),
        torch.from_numpy(d2_val),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, drop_last=False)

    torch.manual_seed(202601)
    model = JerseyDigitNet().to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=3.0e-3,
        epochs=int(epochs),
        steps_per_epoch=max(1, len(train_loader)),
    )
    len_weights = torch.tensor([1.0, 1.35, 1.0], device=resolved_device, dtype=torch.float32)
    ce_len = nn.CrossEntropyLoss(weight=len_weights, label_smoothing=0.01)
    ce_dig = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.01)

    best_score = -1.0
    best_state: dict[str, Any] | None = None
    best_metrics: dict[str, float] = {}

    t_train_start = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        model.train()
        running_loss = 0.0
        steps = 0
        for bx, b_len, b_d1, b_d2 in train_loader:
            bx = bx.to(resolved_device)
            b_len = b_len.to(resolved_device)
            b_d1 = b_d1.to(resolved_device)
            b_d2 = b_d2.to(resolved_device)

            # Mild online sensor perturbation
            if torch.rand(1).item() < 0.5:
                noise = torch.randn_like(bx) * 0.02
                bx = torch.clamp(bx + noise, 0.0, 1.0)

            optimizer.zero_grad(set_to_none=True)
            len_logits, d1_logits, d2_logits = model(bx)
            loss_len = ce_len(len_logits, b_len)
            has_d1 = (b_d1 >= 0).any()
            has_d2 = (b_d2 >= 0).any()
            loss_d1 = ce_dig(d1_logits, b_d1) if has_d1 else len_logits.new_tensor(0.0)
            loss_d2 = ce_dig(d2_logits, b_d2) if has_d2 else len_logits.new_tensor(0.0)
            loss = loss_len + 1.2 * loss_d1 + 1.2 * loss_d2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            steps += 1

        metrics = _evaluate_jersey_model(model, val_loader, resolved_device)
        score = (
            0.5 * metrics["val_exact_number_acc"]
            + 0.3 * metrics["val_presence_f1"]
            + 0.2 * metrics["val_overall_exact_acc"]
        )
        logger.info(
            "Epoch %d/%d | loss=%.4f | exact_num=%.4f | overall=%.4f | f1=%.4f | neg_fpr=%.4f",
            epoch,
            int(epochs),
            running_loss / max(steps, 1),
            metrics["val_exact_number_acc"],
            metrics["val_overall_exact_acc"],
            metrics["val_presence_f1"],
            metrics["val_neg_fpr"],
        )
        if score > best_score:
            best_score = score
            best_metrics = dict(metrics)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if resolved_device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    t_train = time.perf_counter() - t_train_start
    total_s = time.perf_counter() - t_start

    if best_state is None:
        raise RuntimeError("JerseyDigitNet training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.to(resolved_device)
    model.eval()

    metadata: dict[str, float] = {
        **best_metrics,
        "num_train": float(num_train),
        "num_val": float(num_val),
        "epochs": float(epochs),
        "data_gen_s": round(t_gen, 2),
        "train_s": round(t_train, 2),
        "total_s": round(total_s, 2),
    }
    if best_metrics["val_exact_number_acc"] < 0.70 or best_metrics["val_presence_f1"] < 0.80:
        raise RuntimeError(f"JerseyDigitNet failed convergence check: {metadata}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "state_dict": best_state,
            "metadata": metadata,
            "device_trained": resolved_device,
        },
        str(tmp_path),
    )
    os.replace(str(tmp_path), str(path))
    logger.info("Saved JerseyDigitNet checkpoint to %s (%s).", path, metadata)
    return model, resolved_device, metadata


class JerseyNumberOCR:
    """Batched jersey number OCR inference wrapper around JerseyDigitNet."""

    def __init__(
        self,
        model_path: str | Path = _DEFAULT_OCR_MODEL_PATH,
        device: str = "auto",
        min_bbox_height_px: int = 44,
        conf_threshold: float = 0.80,
        auto_train: bool = True,
    ) -> None:
        self.model_path = _to_rel_path(model_path)
        self.min_bbox_height_px = int(min_bbox_height_px)
        self.conf_threshold = float(conf_threshold)
        self.model: JerseyDigitNet | None = None
        self.device = probe_hardware(preferred_device=device).recommended_device
        self.metadata: dict[str, float] = {}

        if self.model_path.exists() or auto_train:
            try:
                model, resolved_device, meta = train_or_load_jersey_ocr_model(
                    model_path=self.model_path,
                    device=device,
                    force_retrain=False,
                )
                self.model = model
                self.device = resolved_device
                self.metadata = meta
            except Exception as exc:
                logger.warning("JerseyNumberOCR failed to initialize (%s); OCR disabled.", exc)
                self.model = None

    def predict_crops(
        self,
        frame_bgr: np.ndarray,
        bboxes_xyxy: list[tuple[float, float, float, float]],
    ) -> list[tuple[int | None, float]]:
        """Predict (jersey_number_or_None, confidence) for each bounding box."""
        n = len(bboxes_xyxy)
        results: list[tuple[int | None, float]] = [(None, 0.0)] * n
        if n == 0 or self.model is None:
            return results

        valid_indices: list[int] = []
        tensors: list[np.ndarray] = []
        for idx, bbox in enumerate(bboxes_xyxy):
            bh = float(bbox[3]) - float(bbox[1])
            if bh < self.min_bbox_height_px:
                continue
            arr = preprocess_jersey_crop(frame_bgr, bbox, out_size=48)
            if arr is None:
                continue
            valid_indices.append(idx)
            tensors.append(arr)

        if not tensors:
            return results

        batch = torch.from_numpy(np.stack(tensors, axis=0)).to(self.device)
        with torch.no_grad():
            len_logits, d1_logits, d2_logits = self.model(batch)
            p_len = F.softmax(len_logits, dim=1).cpu().numpy()
            p_d1 = F.softmax(d1_logits, dim=1).cpu().numpy()
            p_d2 = F.softmax(d2_logits, dim=1).cpu().numpy()

        for row_idx, out_idx in enumerate(valid_indices):
            pred_len = int(np.argmax(p_len[row_idx]))
            if pred_len == 0:
                results[out_idx] = (None, 0.0)
                continue

            if pred_len == 1:
                d1 = int(np.argmax(p_d1[row_idx]))
                conf = float(p_len[row_idx, 1] * p_d1[row_idx, d1])
                if 1 <= d1 <= 9 and conf >= self.conf_threshold:
                    results[out_idx] = (d1, round(conf, 4))
                else:
                    results[out_idx] = (None, round(conf, 4))
                continue

            d1 = int(np.argmax(p_d1[row_idx]))
            d2 = int(np.argmax(p_d2[row_idx]))
            num = 10 * d1 + d2
            conf = float(p_len[row_idx, 2] * p_d1[row_idx, d1] * p_d2[row_idx, d2])
            if d1 >= 1 and 10 <= num <= 99 and conf >= self.conf_threshold:
                results[out_idx] = (num, round(conf, 4))
            else:
                results[out_idx] = (None, round(conf, 4))

        return results


class JerseyVoteAccumulator:
    """Weighted temporal vote accumulator enforcing per-team active jersey uniqueness."""

    def __init__(
        self,
        min_votes: int = 3,
        min_cum_conf: float = 2.2,
        min_share: float = 0.60,
    ) -> None:
        self.min_votes = int(min_votes)
        self.min_cum_conf = float(min_cum_conf)
        self.min_share = float(min_share)
        self._state: dict[int, dict[str, Any]] = {}

    def reset(self) -> None:
        """Clear all vote histories and locked jersey assignments."""
        self._state.clear()

    def _ensure_entry(self, canonical_id: int, team_id: int) -> dict[str, Any]:
        entry = self._state.get(canonical_id)
        if entry is None:
            entry = {
                "team_id": int(team_id),
                "votes": {},
                "conf_sum": {},
                "locked_number": None,
                "locked_conf": 0.0,
                "locked_share": 0.0,
            }
            self._state[canonical_id] = entry
        else:
            entry["team_id"] = int(team_id)
        return entry

    def add_vote(
        self,
        canonical_id: int,
        team_id: int,
        jersey_number: int,
        confidence: float,
        active_team_ids: dict[int, int] | None = None,
    ) -> tuple[int | None, float]:
        """Record one OCR observation and return (locked_jersey_or_None, share_confidence)."""
        num = int(jersey_number)
        if not (1 <= num <= 99) or confidence <= 0.0:
            return self.get_locked(canonical_id)

        entry = self._ensure_entry(int(canonical_id), int(team_id))
        entry["votes"][num] = int(entry["votes"].get(num, 0)) + 1
        entry["conf_sum"][num] = float(entry["conf_sum"].get(num, 0.0)) + float(confidence)

        top_num, top_conf = max(entry["conf_sum"].items(), key=lambda kv: kv[1])
        total_conf = float(sum(entry["conf_sum"].values()))
        top_votes = int(entry["votes"].get(top_num, 0))
        share = float(top_conf / max(total_conf, 1e-8))

        if (
            top_votes >= self.min_votes
            and top_conf >= self.min_cum_conf
            and share >= self.min_share
        ):
            conflict_id: int | None = None
            conflict_conf = -1.0
            for other_id, other in self._state.items():
                if other_id == int(canonical_id):
                    continue
                if other["team_id"] != int(team_id):
                    continue
                if other["locked_number"] != top_num:
                    continue
                if active_team_ids is not None and other_id not in active_team_ids:
                    continue
                if float(other["locked_conf"]) > conflict_conf:
                    conflict_conf = float(other["locked_conf"])
                    conflict_id = other_id

            if conflict_id is not None:
                if conflict_conf >= top_conf:
                    # Existing active teammate holds stronger evidence for this number.
                    return self.get_locked(canonical_id)
                # Stronger evidence wins active team uniqueness; release weaker lock.
                self._state[conflict_id]["locked_number"] = None
                self._state[conflict_id]["locked_conf"] = 0.0
                self._state[conflict_id]["locked_share"] = 0.0

            entry["locked_number"] = int(top_num)
            entry["locked_conf"] = float(top_conf)
            entry["locked_share"] = float(share)

        return self.get_locked(canonical_id)

    def get_locked(self, canonical_id: int) -> tuple[int | None, float]:
        """Return (locked_number_or_None, share_confidence) for a canonical player ID."""
        entry = self._state.get(int(canonical_id))
        if entry is None or entry["locked_number"] is None:
            return None, 0.0
        return int(entry["locked_number"]), float(entry["locked_share"])

    def merge_identities(self, src_id: int, dst_id: int) -> None:
        """Fold vote evidence from src_id into dst_id and drop src_id."""
        src_id = int(src_id)
        dst_id = int(dst_id)
        if src_id == dst_id or src_id not in self._state:
            return
        src = self._state.pop(src_id)
        dst = self._ensure_entry(dst_id, int(src["team_id"]))
        for num, cnt in src["votes"].items():
            dst["votes"][num] = int(dst["votes"].get(num, 0)) + int(cnt)
        for num, val in src["conf_sum"].items():
            dst["conf_sum"][num] = float(dst["conf_sum"].get(num, 0.0)) + float(val)

        if dst["conf_sum"]:
            top_num, top_conf = max(dst["conf_sum"].items(), key=lambda kv: kv[1])
            total_conf = float(sum(dst["conf_sum"].values()))
            top_votes = int(dst["votes"].get(top_num, 0))
            share = float(top_conf / max(total_conf, 1e-8))
            if (
                top_votes >= self.min_votes
                and top_conf >= self.min_cum_conf
                and share >= self.min_share
            ):
                dst["locked_number"] = int(top_num)
                dst["locked_conf"] = float(top_conf)
                dst["locked_share"] = float(share)


class PlayerReIDAndOCRManager:
    """Coordinate dormant appearance Re-ID, batched jersey OCR, retroactive merges, and roster names."""

    _MAX_RECOVERY_SPEED_MPS = 11.5
    _SPATIAL_SLACK_M = 6.0

    def __init__(
        self,
        fps: float = 25.0,
        device: str = "auto",
        reid_stride: int = 3,
        ocr_stride: int = 4,
        max_dormant_s: float = 12.0,
        similarity_threshold: float = 0.62,
        roster_resolver: Any | None = None,
        enable_reid: bool = True,
        enable_ocr: bool = True,
        ocr_model_path: str | Path = _DEFAULT_OCR_MODEL_PATH,
    ) -> None:
        self.fps = max(1.0, float(fps))
        self.device = device
        self.reid_stride = max(1, int(reid_stride))
        self.ocr_stride = max(1, int(ocr_stride))
        self.max_dormant_s = float(max_dormant_s)
        self.max_dormant_frames = max(1, int(round(self.max_dormant_s * self.fps)))
        self.similarity_threshold = float(similarity_threshold)
        self.roster_resolver = roster_resolver
        self.enable_reid = bool(enable_reid)
        self.enable_ocr = bool(enable_ocr)
        self.ocr_model_path = _to_rel_path(ocr_model_path)

        self.embedder: MultiStripeAppearanceEmbedder | None = (
            MultiStripeAppearanceEmbedder(device=device) if self.enable_reid else None
        )
        self.ocr: JerseyNumberOCR | None = (
            JerseyNumberOCR(model_path=self.ocr_model_path, device=device, auto_train=True)
            if self.enable_ocr
            else None
        )
        self.vote_accumulator = JerseyVoteAccumulator()

        self.raw_to_canonical: dict[int, int] = {}
        self._gallery: dict[int, dict[str, Any]] = {}
        self._raw_tracks_seen: set[int] = set()
        self._canonical_seen: set[int] = set()
        self._reid_merges = 0
        self._resolved_players: set[int] = set()
        self._reid_confidence: dict[int, float] = {}

    def reset(self) -> None:
        """Reset all track mappings, dormant gallery entries, votes, and counters."""
        self.raw_to_canonical.clear()
        self._gallery.clear()
        self.vote_accumulator.reset()
        self._raw_tracks_seen.clear()
        self._canonical_seen.clear()
        self._reid_merges = 0
        self._resolved_players.clear()
        self._reid_confidence.clear()

    def _allocate_canonical_id(self, preferred_id: int) -> int:
        if preferred_id not in self._canonical_seen and preferred_id not in self._gallery:
            return preferred_id
        return max(
            max(self._canonical_seen, default=0),
            max(self._gallery.keys(), default=0),
        ) + 1

    def _prune_gallery(self, frame_idx: int) -> None:
        stale = [
            cid
            for cid, entry in self._gallery.items()
            if (frame_idx - int(entry["last_frame"])) > self.max_dormant_frames
        ]
        for cid in stale:
            self._gallery.pop(cid, None)

    @staticmethod
    def _extract_xy_m(
        raw_id: int,
        player: dict[str, Any],
        pitch_coords_m: dict[int, tuple[float, float]] | None,
    ) -> tuple[float, float] | None:
        if pitch_coords_m and raw_id in pitch_coords_m:
            pt = pitch_coords_m[raw_id]
            return (float(pt[0]), float(pt[1]))
        pt = player.get("pitch_xy_m")
        if pt is not None and len(pt) == 2:
            return (float(pt[0]), float(pt[1]))
        return None

    def _find_dormant_reid_match(
        self,
        frame_idx: int,
        team_id: int,
        role: str,
        embedding: np.ndarray,
        xy_m: tuple[float, float] | None,
        excluded_cids: set[int],
    ) -> tuple[int | None, float]:
        """Return best dormant same-team, same-role identity passing cosine and motion gates."""
        if float(np.linalg.norm(embedding)) < 1e-6:
            return None, 0.0

        best_cid: int | None = None
        best_sim = self.similarity_threshold

        for cid, entry in self._gallery.items():
            if cid in excluded_cids:
                continue
            if int(entry["team_id"]) != int(team_id):
                continue
            if str(entry["role"]) != str(role):
                continue
            dt_frames = frame_idx - int(entry["last_frame"])
            if dt_frames <= 0 or dt_frames > self.max_dormant_frames:
                continue
            gal_emb = entry.get("embedding")
            if gal_emb is None or float(np.linalg.norm(gal_emb)) < 1e-6:
                continue

            if xy_m is not None and entry.get("last_xy_m") is not None:
                dt_s = float(dt_frames) / self.fps
                max_dist = self._MAX_RECOVERY_SPEED_MPS * dt_s + self._SPATIAL_SLACK_M
                lx, ly = entry["last_xy_m"]
                dist = math.hypot(xy_m[0] - float(lx), xy_m[1] - float(ly))
                if dist > max_dist:
                    continue

            sim = float(np.dot(embedding, gal_emb))
            if sim >= best_sim:
                best_sim = sim
                best_cid = cid

        return best_cid, (best_sim if best_cid is not None else 0.0)

    def _find_dormant_jersey_match(
        self,
        canonical_id: int,
        team_id: int,
        jersey_number: int,
        active_cids: set[int],
    ) -> int | None:
        """Find most recent dormant same-team identity holding the same confirmed jersey number."""
        best_cid: int | None = None
        best_frame = -1
        for cid, entry in self._gallery.items():
            if cid == canonical_id or cid in active_cids:
                continue
            if int(entry["team_id"]) != int(team_id):
                continue
            if entry.get("jersey_number") != int(jersey_number):
                continue
            if int(entry["last_frame"]) > best_frame:
                best_frame = int(entry["last_frame"])
                best_cid = cid
        return best_cid

    def update(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray,
        classified_players: list[dict[str, Any]],
        pitch_coords_m: dict[int, tuple[float, float]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
        """Update canonical IDs, jersey numbers, and resolved player names for one frame."""
        frame_idx = int(frame_idx)
        self._prune_gallery(frame_idx)
        merged_id_pairs: list[tuple[int, int]] = []

        # Track raw IDs already seen and canonical IDs currently active in this frame.
        active_cids: set[int] = set()
        raw_ids: list[int] = []
        for idx, p in enumerate(classified_players):
            raw_id = int(p.get("track_id", idx))
            raw_ids.append(raw_id)
            self._raw_tracks_seen.add(raw_id)
            if raw_id in self.raw_to_canonical:
                active_cids.add(self.raw_to_canonical[raw_id])

        # Determine which players need appearance embeddings on this frame.
        embed_indices: list[int] = []
        embed_bboxes: list[tuple[float, float, float, float]] = []
        if self.embedder is not None:
            for idx, p in enumerate(classified_players):
                raw_id = raw_ids[idx]
                is_new = raw_id not in self.raw_to_canonical
                need_refresh = (frame_idx % self.reid_stride == 0)
                if is_new or need_refresh:
                    bbox = p.get("bbox_xyxy")
                    if bbox is not None and len(bbox) == 4:
                        embed_indices.append(idx)
                        embed_bboxes.append(tuple(float(v) for v in bbox))

        embeddings_by_idx: dict[int, np.ndarray] = {}
        if embed_indices and self.embedder is not None:
            emb_matrix = self.embedder.embed_crops(frame_bgr, embed_bboxes)
            for row_i, p_idx in enumerate(embed_indices):
                embeddings_by_idx[p_idx] = emb_matrix[row_i]

        # Step 1: Map every detection to a canonical ID (matching new raw IDs to dormant gallery).
        player_cids: list[int] = []
        player_xy: list[tuple[float, float] | None] = []
        for idx, p in enumerate(classified_players):
            raw_id = raw_ids[idx]
            team_id = int(p.get("team_id", 0))
            role = str(p.get("role", "PLAYER"))
            xy_m = self._extract_xy_m(raw_id, p, pitch_coords_m)
            player_xy.append(xy_m)

            if raw_id in self.raw_to_canonical:
                cid = self.raw_to_canonical[raw_id]
            else:
                emb = embeddings_by_idx.get(idx)
                matched_cid: int | None = None
                matched_sim = 0.0
                if emb is not None and self.enable_reid:
                    matched_cid, matched_sim = self._find_dormant_reid_match(
                        frame_idx=frame_idx,
                        team_id=team_id,
                        role=role,
                        embedding=emb,
                        xy_m=xy_m,
                        excluded_cids=active_cids,
                    )
                if matched_cid is not None:
                    cid = matched_cid
                    self._reid_merges += 1
                    self._reid_confidence[cid] = max(
                        self._reid_confidence.get(cid, 0.0),
                        matched_sim,
                    )
                else:
                    cid = self._allocate_canonical_id(raw_id)
                self.raw_to_canonical[raw_id] = cid
                active_cids.add(cid)

            self._canonical_seen.add(cid)
            player_cids.append(cid)

        active_team_ids: dict[int, int] = {
            player_cids[i]: int(classified_players[i].get("team_id", 0))
            for i in range(len(classified_players))
        }

        # Step 2: Batched jersey OCR on eligible outfield/GK detections.
        if self.ocr is not None and self.ocr.model is not None:
            ocr_indices: list[int] = []
            ocr_bboxes: list[tuple[float, float, float, float]] = []
            for idx, p in enumerate(classified_players):
                team_id = int(p.get("team_id", 0))
                if team_id not in (0, 1):
                    continue
                bbox = p.get("bbox_xyxy")
                if bbox is None or len(bbox) != 4:
                    continue
                bh = float(bbox[3]) - float(bbox[1])
                if bh < self.ocr.min_bbox_height_px:
                    continue
                cid = player_cids[idx]
                locked_num, _ = self.vote_accumulator.get_locked(cid)
                stride = self.ocr_stride if locked_num is None else (3 * self.ocr_stride)
                if frame_idx % stride == 0:
                    ocr_indices.append(idx)
                    ocr_bboxes.append(tuple(float(v) for v in bbox))

            if ocr_indices:
                preds = self.ocr.predict_crops(frame_bgr, ocr_bboxes)
                for p_idx, (pred_num, pred_conf) in zip(ocr_indices, preds):
                    if pred_num is None:
                        continue
                    cid = player_cids[p_idx]
                    team_id = int(classified_players[p_idx].get("team_id", 0))
                    prev_locked, _ = self.vote_accumulator.get_locked(cid)
                    new_locked, _ = self.vote_accumulator.add_vote(
                        canonical_id=cid,
                        team_id=team_id,
                        jersey_number=pred_num,
                        confidence=pred_conf,
                        active_team_ids=active_team_ids,
                    )

                    # Retroactive merge if newly locked jersey matches a dormant same-team identity.
                    if new_locked is not None and new_locked != prev_locked:
                        earlier_id = self._find_dormant_jersey_match(
                            canonical_id=cid,
                            team_id=team_id,
                            jersey_number=new_locked,
                            active_cids=active_cids,
                        )
                        if earlier_id is not None:
                            self.vote_accumulator.merge_identities(cid, earlier_id)
                            for r_id, mapped in list(self.raw_to_canonical.items()):
                                if mapped == cid:
                                    self.raw_to_canonical[r_id] = earlier_id
                            for j in range(len(player_cids)):
                                if player_cids[j] == cid:
                                    player_cids[j] = earlier_id
                            active_cids.discard(cid)
                            active_cids.add(earlier_id)
                            active_team_ids.pop(cid, None)
                            active_team_ids[earlier_id] = team_id

                            old_entry = self._gallery.pop(cid, None)
                            target_entry = self._gallery.get(earlier_id)
                            if old_entry is not None and target_entry is not None:
                                if old_entry.get("embedding") is not None:
                                    target_entry["embedding"] = old_entry["embedding"]
                                target_entry["last_frame"] = max(
                                    int(target_entry["last_frame"]),
                                    int(old_entry["last_frame"]),
                                )
                                if old_entry.get("last_xy_m") is not None:
                                    target_entry["last_xy_m"] = old_entry["last_xy_m"]
                                target_entry["jersey_number"] = int(new_locked)

                            self._reid_merges += 1
                            merged_id_pairs.append((cid, earlier_id))

        # Step 3: Refresh gallery state and emit enriched player dictionaries.
        enriched: list[dict[str, Any]] = []
        for idx, p in enumerate(classified_players):
            raw_id = raw_ids[idx]
            cid = player_cids[idx]
            team_id = int(p.get("team_id", 0))
            role = str(p.get("role", "PLAYER"))
            xy_m = player_xy[idx]
            locked_num, vote_conf = self.vote_accumulator.get_locked(cid)

            emb_new = embeddings_by_idx.get(idx)
            entry = self._gallery.get(cid)
            if entry is None:
                entry = {
                    "embedding": emb_new.copy() if (emb_new is not None and float(np.linalg.norm(emb_new)) > 1e-6) else None,
                    "team_id": team_id,
                    "role": role,
                    "last_frame": frame_idx,
                    "last_xy_m": xy_m,
                    "jersey_number": locked_num,
                }
                self._gallery[cid] = entry
            else:
                if emb_new is not None and float(np.linalg.norm(emb_new)) > 1e-6:
                    prev_emb = entry.get("embedding")
                    if prev_emb is None or float(np.linalg.norm(prev_emb)) < 1e-6:
                        entry["embedding"] = emb_new.copy()
                    else:
                        blended = 0.75 * prev_emb + 0.25 * emb_new
                        entry["embedding"] = _l2_normalize_np(blended.astype(np.float32))
                entry["team_id"] = team_id
                entry["role"] = role
                entry["last_frame"] = frame_idx
                if xy_m is not None:
                    entry["last_xy_m"] = xy_m
                if locked_num is not None:
                    entry["jersey_number"] = int(locked_num)

            player_name: str | None = None
            display_label: str | None = None
            if locked_num is not None:
                if self.roster_resolver is not None:
                    resolved = self.roster_resolver.resolve(team_id, locked_num)
                    if resolved is not None:
                        player_name = resolved.get("player_name")
                        display_label = resolved.get("display_label")
                        if player_name:
                            self._resolved_players.add(cid)
                else:
                    display_label = f"#{locked_num}"

            id_conf = max(float(vote_conf), float(self._reid_confidence.get(cid, 0.0)))
            item = dict(p)
            item["track_id"] = int(cid)
            item["raw_track_id"] = int(raw_id)
            item["jersey_number"] = int(locked_num) if locked_num is not None else None
            item["player_name"] = player_name
            item["display_label"] = display_label
            item["identity_confidence"] = round(min(1.0, id_conf), 4)
            enriched.append(item)

        return enriched, merged_id_pairs

    def get_summary(self) -> dict[str, Any]:
        """Return diagnostic summary counters and active backend metadata."""
        confirmed = sum(
            1
            for cid in self._canonical_seen
            if self.vote_accumulator.get_locked(cid)[0] is not None
        )
        return {
            "raw_tracks_seen": len(self._raw_tracks_seen),
            "canonical_identities": len(self._canonical_seen),
            "reid_merges": int(self._reid_merges),
            "confirmed_jerseys": int(confirmed),
            "resolved_players": len(self._resolved_players),
            "embedder_backend": self.embedder.backend if self.embedder is not None else "disabled",
            "ocr_device": self.ocr.device if (self.ocr is not None and self.ocr.model is not None) else "disabled",
        }
