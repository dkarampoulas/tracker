"""I/O utilities: Unicode-safe OpenCV image I/O, chunked downloader, H.264 video writer, and Greek TrueType text renderer."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

_FONT_CANDIDATES_BOLD = [
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/DejaVuSans-Bold.ttf",
]
_FONT_CANDIDATES_REGULAR = [
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "C:/Windows/Fonts/DejaVuSans.ttf",
]


def download_file(url: str, dest: Path | str, min_bytes: int = 1000, timeout: int = 60) -> Path:
    """Download a file atomically with streaming chunks and cache skip."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size >= min_bytes:
        logger.info("Using cached file: %s (%d bytes)", dest_path, dest_path.stat().st_size)
        return dest_path

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PLMatchTracker/1.0"}
    logger.info("Downloading %s -> %s", url, dest_path)

    with requests.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/html" in content_type and dest_path.suffix.lower() in {".mp4", ".pt"}:
            raise RuntimeError(f"Expected binary file for {dest_path.name}, got HTML ({content_type}).")

        total_written = 0
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    total_written += len(chunk)

    if total_written < min_bytes:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {dest_path.name} is too small ({total_written} < {min_bytes} bytes).")

    os.replace(tmp_path, dest_path)
    logger.info("Saved %s (%d bytes)", dest_path, total_written)
    return dest_path


def imread_unicode(path: Path | str) -> np.ndarray:
    """Read an image safely from a path containing Greek/non-ASCII characters on Windows."""
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to decode image: {path}")
    return img


def imwrite_unicode(path: Path | str, img: np.ndarray, params: list[int] | None = None) -> None:
    """Write an image safely to a path containing Greek/non-ASCII characters on Windows."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix if p.suffix else ".png"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        raise RuntimeError(f"Failed to encode image for {p}")
    buf.tofile(str(p))


class H264VideoWriter:
    """Browser-playable H.264 MP4 writer using imageio-ffmpeg (BGR input -> RGB yuv420p output)."""

    def __init__(self, output_path: Path | str, fps: float = 25.0, quality: int = 8) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.quality = int(quality)
        self._writer: Any = None
        self.frame_count: int = 0

    def __enter__(self) -> "H264VideoWriter":
        self._writer = imageio.get_writer(
            str(self.output_path),
            fps=self.fps,
            codec="libx264",
            quality=self.quality,
            pixelformat="yuv420p",
            macro_block_size=1,
            ffmpeg_log_level="error",
        )
        return self

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._writer is None:
            raise RuntimeError("H264VideoWriter must be used inside a 'with' context manager.")
        h, w = frame_bgr.shape[:2]
        # libx264 yuv420p requires even width and height
        if (w % 2 != 0) or (h % 2 != 0):
            frame_bgr = frame_bgr[: h - (h % 2), : w - (w % 2)]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._writer.append_data(frame_rgb)
        self.frame_count += 1

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


@lru_cache(maxsize=64)
def _load_pil_font(font_size: int, bold: bool) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, font_size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_unicode_text(
    frame_bgr: np.ndarray,
    text: str,
    pos_xy: tuple[int, int],
    font_size: int = 18,
    color_bgr: tuple[int, int, int] = (255, 255, 255),
    bg_color_bgr: tuple[int, int, int] | None = None,
    bg_alpha: float = 0.78,
    bold: bool = True,
    pad_x: int = 8,
    pad_y: int = 4,
    radius: int = 6,
    anchor_center: bool = False,
) -> np.ndarray:
    """Render Greek/Unicode text with symbols (°, m²) onto a BGR frame using PIL TrueType."""
    lines = text.split("\n")
    font = _load_pil_font(font_size, bold)
    color_rgba = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]), 255)

    # Measure multi-line text bounds using a tiny dummy canvas
    dummy = ImageDraw.Draw(Image.new("RGBA", (16, 16)))
    bbox = dummy.multiline_textbbox((0, 0), text, font=font, spacing=4)
    tw = max(1, int(bbox[2] - bbox[0]))
    th = max(1, int(bbox[3] - bbox[1]))

    x, y = int(pos_xy[0]), int(pos_xy[1])
    if anchor_center:
        x = x - tw // 2
        y = y - th // 2

    h, w = frame_bgr.shape[:2]
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(w, x + tw + pad_x)
    y1 = min(h, y + th + pad_y)
    if x1 <= x0 or y1 <= y0:
        return frame_bgr

    roi = frame_bgr[y0:y1, x0:x1]
    base_rgba = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", base_rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if bg_color_bgr is not None:
        alpha_u8 = int(np.clip(bg_alpha, 0.0, 1.0) * 255)
        bg_rgba = (int(bg_color_bgr[2]), int(bg_color_bgr[1]), int(bg_color_bgr[0]), alpha_u8)
        draw.rounded_rectangle(
            [0, 0, base_rgba.size[0] - 1, base_rgba.size[1] - 1],
            radius=radius,
            fill=bg_rgba,
        )

    tx = (x - x0) - int(bbox[0])
    ty = (y - y0) - int(bbox[1])
    if len(lines) > 1:
        draw.multiline_text((tx, ty), text, font=font, fill=color_rgba, spacing=4)
    else:
        draw.text((tx, ty), text, font=font, fill=color_rgba)

    composited = Image.alpha_composite(base_rgba, overlay).convert("RGB")
    frame_bgr[y0:y1, x0:x1] = cv2.cvtColor(np.asarray(composited), cv2.COLOR_RGB2BGR)
    return frame_bgr
