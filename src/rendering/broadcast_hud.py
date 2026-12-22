"""Premier League broadcast TV HUD renderer with restrained pitch overlays, radar minimap, and tactical cards."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.config import (
    COLOR_ALERT_RED_BGR,
    COLOR_BALL_BGR,
    COLOR_OK_GREEN_BGR,
    COLOR_PL_NAVY_BGR,
    COLOR_PL_PURPLE_BGR,
    COLOR_TEAM_A_BGR,
    COLOR_TEAM_B_BGR,
    COLOR_WHITE_BGR,
    DEFENSIVE_GAP_THRESHOLD_M,
    FREE_KICK_WALL_MIN_M,
    GOAL_CENTER_Y_M,
    GOAL_Y_MAX_M,
    GOAL_Y_MIN_M,
    PENALTY_BOX_LENGTH_M,
    PENALTY_BOX_Y_MAX_M,
    PENALTY_BOX_Y_MIN_M,
    PENALTY_SPOT_M,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    SIX_YARD_LENGTH_M,
    SIX_YARD_Y_MAX_M,
    SIX_YARD_Y_MIN_M,
    TEAM_NAMES_DEFAULT,
)
from src.schemas import FrameTelemetry, SetPieceReport, ShotEvent, TacticalMistake, TrackedPlayerFrame
from src.utils_io import _load_pil_font, draw_unicode_text

_GOLD_ACCENT_BGR = (92, 206, 255)
_AMBER_BGR = (40, 185, 255)
_MUTED_AMBER_BGR = (78, 178, 214)
_DARK_GLASS_BGR = (28, 12, 22)
_BORDER_PURPLE_BGR = (118, 42, 108)
_GREEN_LIVE_BGR = (110, 235, 80)

_ON_PITCH_X_MIN = -1.0
_ON_PITCH_X_MAX = 106.0
_ON_PITCH_Y_MIN = -1.0
_ON_PITCH_Y_MAX = 69.0

_BACK_LINE_X_MIN = 1.0
_BACK_LINE_X_MAX = 104.0
_BACK_LINE_Y_MIN = 2.0
_BACK_LINE_Y_MAX = 66.0


class BroadcastHUDRenderer:
    """Renders restrained, Sky Sports-style Premier League tactical HUD overlays on video frames."""

    def __init__(self, team_names: dict[int, str] | None = None) -> None:
        self.team_names: dict[int, str] = dict(TEAM_NAMES_DEFAULT if team_names is None else team_names)
        self.ball_trail: deque[tuple[int, int]] = deque(maxlen=10)
        self._pulse_step: int = 0
        self._occupied_rects: list[tuple[int, int, int, int]] = []
        self._measure_draw = ImageDraw.Draw(Image.new("RGBA", (16, 16)))

    def reset_trails(self) -> None:
        """Clear rolling ball trail (useful on camera cuts or replay splice boundaries)."""
        self.ball_trail.clear()

    def _team_color(self, team_id: int) -> tuple[int, int, int]:
        if team_id == 0:
            return COLOR_TEAM_A_BGR
        if team_id == 1:
            return COLOR_TEAM_B_BGR
        return _MUTED_AMBER_BGR

    @staticmethod
    def _is_on_pitch(player: TrackedPlayerFrame) -> bool:
        px, py = float(player.pitch_xy_m[0]), float(player.pitch_xy_m[1])
        return (_ON_PITCH_X_MIN <= px <= _ON_PITCH_X_MAX) and (_ON_PITCH_Y_MIN <= py <= _ON_PITCH_Y_MAX)

    @staticmethod
    def _is_strict_on_pitch(player: TrackedPlayerFrame) -> bool:
        px, py = float(player.pitch_xy_m[0]), float(player.pitch_xy_m[1])
        return (_BACK_LINE_X_MIN <= px <= _BACK_LINE_X_MAX) and (_BACK_LINE_Y_MIN <= py <= _BACK_LINE_Y_MAX)

    @staticmethod
    def _is_ref(player: TrackedPlayerFrame) -> bool:
        return player.role == "REF" or player.team_id == 2

    @staticmethod
    def _player_short_tag(player: TrackedPlayerFrame) -> str:
        clean_name = player.player_name.strip() if isinstance(player.player_name, str) else ""
        if clean_name and player.jersey_number:
            surname = clean_name.split()[-1][:10]
            return f"{surname} #{int(player.jersey_number)}"
        if player.jersey_number:
            return f"#{int(player.jersey_number)}"
        return f"#{player.track_id}"

    def _m2px(
        self,
        homography: Any | None,
        xy_m: tuple[float, float] | list[float],
        w: int,
        h: int,
    ) -> tuple[int, int] | None:
        if homography is None or not hasattr(homography, "meters_to_px"):
            return None
        try:
            res = homography.meters_to_px((float(xy_m[0]), float(xy_m[1])))
        except Exception:
            try:
                res = homography.meters_to_px(np.array([[float(xy_m[0]), float(xy_m[1])]], dtype=np.float32))
            except Exception:
                return None
        if res is None:
            return None
        arr = np.asarray(res, dtype=np.float64).reshape(-1)
        if arr.size < 2 or not np.all(np.isfinite(arr[:2])):
            return None
        px, py = float(arr[0]), float(arr[1])
        if abs(px) > w * 3.5 or abs(py) > h * 3.5:
            return None
        return int(round(px)), int(round(py))

    @staticmethod
    def _in_bounds(pt: tuple[int, int] | None, w: int, h: int, margin: int = 80) -> bool:
        if pt is None:
            return False
        return (-margin <= pt[0] <= w + margin) and (-margin <= pt[1] <= h + margin)

    @staticmethod
    def _blend_rounded_rect(
        canvas: np.ndarray,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        fill_bgr: tuple[int, int, int],
        alpha: float = 0.80,
        border_bgr: tuple[int, int, int] | None = None,
        border_thickness: int = 1,
        radius: int = 8,
    ) -> None:
        h, w = canvas.shape[:2]
        x0 = max(0, min(w - 1, int(x0)))
        y0 = max(0, min(h - 1, int(y0)))
        x1 = max(x0 + 2, min(w, int(x1)))
        y1 = max(y0 + 2, min(h, int(y1)))

        roi = canvas[y0:y1, x0:x1]
        rw, rh = x1 - x0, y1 - y0
        r = max(0, min(radius, rw // 2, rh // 2))

        mask = np.zeros((rh, rw), dtype=np.uint8)
        if r > 0:
            cv2.rectangle(mask, (r, 0), (rw - r, rh), 255, -1)
            cv2.rectangle(mask, (0, r), (rw, rh - r), 255, -1)
            cv2.circle(mask, (r, r), r, 255, -1, cv2.LINE_AA)
            cv2.circle(mask, (rw - r, r), r, 255, -1, cv2.LINE_AA)
            cv2.circle(mask, (r, rh - r), r, 255, -1, cv2.LINE_AA)
            cv2.circle(mask, (rw - r, rh - r), r, 255, -1, cv2.LINE_AA)
        else:
            mask[:, :] = 255

        m_bool = mask > 0
        bg_arr = np.array(fill_bgr, dtype=np.float32)
        blended = roi.astype(np.float32)
        blended[m_bool] = blended[m_bool] * (1.0 - alpha) + bg_arr * alpha
        canvas[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)

        if border_bgr is not None and border_thickness > 0:
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(roi, cnts, -1, border_bgr, border_thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_dashed_line(
        canvas: np.ndarray,
        p1: tuple[int, int],
        p2: tuple[int, int],
        color_bgr: tuple[int, int, int],
        thickness: int = 2,
        dash_len: int = 10,
        gap_len: int = 7,
    ) -> None:
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            return
        step = max(2, dash_len + gap_len)
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end_pos = min(dist, pos + dash_len)
            a = (int(round(p1[0] + ux * pos)), int(round(p1[1] + uy * pos)))
            b = (int(round(p1[0] + ux * end_pos)), int(round(p1[1] + uy * end_pos)))
            cv2.line(canvas, a, b, color_bgr, thickness, cv2.LINE_AA)
            pos += step

    def _draw_dashed_polyline(
        self,
        canvas: np.ndarray,
        pts: list[tuple[int, int]],
        color_bgr: tuple[int, int, int],
        thickness: int = 2,
        dash_len: int = 10,
        gap_len: int = 7,
    ) -> None:
        for i in range(len(pts) - 1):
            self._draw_dashed_line(canvas, pts[i], pts[i + 1], color_bgr, thickness, dash_len, gap_len)

    @staticmethod
    def _wrap_text(text: str, max_chars: int = 44) -> str:
        words = text.split()
        if not words:
            return ""
        lines: list[str] = []
        cur = words[0]
        for word in words[1:]:
            if len(cur) + 1 + len(word) <= max_chars:
                cur += " " + word
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
        return "\n".join(lines)

    # 2D label collision avoidance
    def _place_text_if_free(
        self,
        canvas: np.ndarray,
        text: str,
        pos_xy: tuple[int, int],
        font_size: int = 10,
        color_bgr: tuple[int, int, int] = COLOR_WHITE_BGR,
        bg_color_bgr: tuple[int, int, int] | None = COLOR_PL_NAVY_BGR,
        bg_alpha: float = 0.78,
        bold: bool = True,
        pad_x: int = 4,
        pad_y: int = 2,
        radius: int = 4,
        anchor_center: bool = True,
        margin: int = 4,
    ) -> bool:
        """Render a text pill only when its exact bounding box fits on screen and avoids occupied rects."""
        if not text:
            return False
        h, w = canvas.shape[:2]
        font = _load_pil_font(font_size, bold)
        bbox = self._measure_draw.multiline_textbbox((0, 0), text, font=font, spacing=4)
        tw = max(1, int(bbox[2] - bbox[0]))
        th = max(1, int(bbox[3] - bbox[1]))

        x, y = int(pos_xy[0]), int(pos_xy[1])
        if anchor_center:
            x -= tw // 2
            y -= th // 2

        x0 = x - pad_x
        y0 = y - pad_y
        x1 = x + tw + pad_x
        y1 = y + th + pad_y

        if x0 < 2 or y0 < 2 or x1 > w - 2 or y1 > h - 2:
            return False

        for ox0, oy0, ox1, oy1 in self._occupied_rects:
            if not (x1 + margin <= ox0 or ox1 <= x0 - margin or y1 + margin <= oy0 or oy1 <= y0 - margin):
                return False

        draw_unicode_text(
            canvas,
            text,
            pos_xy,
            font_size=font_size,
            color_bgr=color_bgr,
            bg_color_bgr=bg_color_bgr,
            bg_alpha=bg_alpha,
            bold=bold,
            pad_x=pad_x,
            pad_y=pad_y,
            radius=radius,
            anchor_center=anchor_center,
        )
        self._occupied_rects.append((x0, y0, x1, y1))
        return True

    # Shared HUD panel geometry for collision pre-seeding and rendering
    @staticmethod
    def _scoreboard_rect(w: int, scale: float) -> tuple[int, int, int, int]:
        pad_x = int(round(18 * scale))
        bar_y0 = int(round(8 * scale))
        bar_h = int(round(46 * scale))
        return (pad_x, bar_y0, w - pad_x, bar_y0 + bar_h)

    def _replay_banner_rect(self, w: int, scale: float) -> tuple[int, int, int, int]:
        sb = self._scoreboard_rect(w, scale)
        by0 = sb[3] + int(round(6 * scale))
        by1 = by0 + int(round(30 * scale))
        bw = min(int(round(560 * scale)), max(120, w - 80))
        bx0 = (w - bw) // 2
        return (bx0, by0, bx0 + bw, by1)

    @staticmethod
    def _minimap_rect(w: int, h: int, scale: float) -> tuple[int, int, int, int]:
        mm_w = int(round(204 * scale))
        mm_h = int(round(132 * scale))
        x0 = (w - mm_w) // 2
        y1 = h - int(round(10 * scale))
        y0 = y1 - mm_h
        x1 = x0 + mm_w
        return (x0 - 4, y0 - 4, x1 + 4, y1 + 4)

    @staticmethod
    def _shot_card_rect(w: int, h: int, scale: float) -> tuple[int, int, int, int]:
        cw = int(round(308 * scale))
        ch = int(round(156 * scale))
        x1 = w - int(round(16 * scale))
        y1 = h - int(round(10 * scale))
        return (x1 - cw, y1 - ch, x1, y1)

    @staticmethod
    def _set_piece_card_rect(w: int, h: int, scale: float) -> tuple[int, int, int, int]:
        cw = int(round(332 * scale))
        ch = int(round(152 * scale))
        x1 = w - int(round(16 * scale))
        y1 = h - int(round(10 * scale))
        return (x1 - cw, y1 - ch, x1, y1)

    @staticmethod
    def _breakdown_card_rect(h: int, scale: float, mistakes: list[TacticalMistake]) -> tuple[int, int, int, int]:
        cw = int(round(350 * scale))
        shown = mistakes[:3]
        est_h = int(round((48 + max(1, len(shown)) * 48) * scale))
        ch = min(est_h, int(round(208 * scale)))
        x0 = int(round(16 * scale))
        y1 = h - int(round(10 * scale))
        return (x0, y1 - ch, x0 + cw, y1)

    # Pitch-space tactical layers
    def _select_defending_team(
        self,
        telemetry: FrameTelemetry,
        pmap: dict[int, TrackedPlayerFrame],
        w: int,
    ) -> int | None:
        if not telemetry.team_lines:
            return None
        poss_team = telemetry.ball.possessing_team
        if poss_team in (0, 1):
            def_tid = 1 - poss_team
            return def_tid if def_tid in telemetry.team_lines else None

        best_tid: int | None = None
        best_dist = float("inf")
        frame_cx = w / 2.0
        for tid, line in telemetry.team_lines.items():
            if tid not in (0, 1):
                continue
            defs = [
                pmap[did]
                for did in line.defender_ids
                if did in pmap and not self._is_ref(pmap[did]) and self._is_strict_on_pitch(pmap[did])
            ]
            if len(defs) < 3:
                continue
            center_x = float(np.mean([p.foot_px[0] for p in defs]))
            dist = abs(center_x - frame_cx)
            if dist < best_dist:
                best_dist = dist
                best_tid = tid
        return best_tid

    def _draw_defensive_lines(
        self,
        canvas: np.ndarray,
        telemetry: FrameTelemetry,
        homography: Any | None,
        scale: float,
        pending_pills: list[tuple[str, tuple[int, int], dict[str, Any]]] | None = None,
    ) -> None:
        del homography  # Connectors strictly use actual foot_px to eliminate homography drift
        if (
            telemetry.mode != "LIVE_OPEN_PLAY"
            or telemetry.active_shot is not None
            or telemetry.active_set_piece is not None
            or not telemetry.team_lines
        ):
            return

        h, w = canvas.shape[:2]
        pmap = {p.track_id: p for p in telemetry.players}
        def_tid = self._select_defending_team(telemetry, pmap, w)
        if def_tid is None:
            return

        line = telemetry.team_lines.get(def_tid)
        if line is None:
            return

        col = self._team_color(def_tid)
        defenders = [
            pmap[did]
            for did in line.defender_ids
            if did in pmap
            and not self._is_ref(pmap[did])
            and self._is_strict_on_pitch(pmap[did])
            and self._in_bounds(
                (int(round(pmap[did].foot_px[0])), int(round(pmap[did].foot_px[1]))),
                w,
                h,
                margin=40,
            )
        ]
        if len(defenders) < 2:
            return

        defenders.sort(key=lambda p: (p.foot_px[1], p.pitch_xy_m[1]))
        halo = canvas.copy()
        segments: list[tuple[tuple[int, int], tuple[int, int], float, bool]] = []
        for i in range(len(defenders) - 1):
            d1, d2 = defenders[i], defenders[i + 1]
            p1 = (int(round(d1.foot_px[0])), int(round(d1.foot_px[1])))
            p2 = (int(round(d2.foot_px[0])), int(round(d2.foot_px[1])))
            gap = math.hypot(d2.pitch_xy_m[0] - d1.pitch_xy_m[0], d2.pitch_xy_m[1] - d1.pitch_xy_m[1])
            is_wide = gap > DEFENSIVE_GAP_THRESHOLD_M
            seg_col = COLOR_ALERT_RED_BGR if is_wide else col
            cv2.line(halo, p1, p2, seg_col, max(3, int(round(4 * scale))), cv2.LINE_AA)
            segments.append((p1, p2, gap, is_wide))

        cv2.addWeighted(halo, 0.18, canvas, 0.82, 0, canvas)

        for p1, p2, gap, is_wide in segments:
            seg_col = COLOR_ALERT_RED_BGR if is_wide else col
            cv2.line(canvas, p1, p2, seg_col, 2, cv2.LINE_AA)
            mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            kwargs: dict[str, Any] = {
                "font_size": max(9, int(round(10 * scale))),
                "color_bgr": COLOR_WHITE_BGR,
                "bg_color_bgr": COLOR_ALERT_RED_BGR if is_wide else COLOR_PL_NAVY_BGR,
                "bg_alpha": 0.84 if is_wide else 0.72,
                "pad_x": 4,
                "pad_y": 1,
                "radius": 4,
                "anchor_center": True,
                "margin": 4,
            }
            if pending_pills is not None:
                pending_pills.append((f"{gap:.1f}m", (mx, my), kwargs))
            else:
                self._place_text_if_free(canvas, f"{gap:.1f}m", (mx, my), **kwargs)

    def _find_closest_presser(
        self,
        telemetry: FrameTelemetry,
        on_pitch: list[TrackedPlayerFrame],
        max_dist_m: float = 14.0,
    ) -> tuple[TrackedPlayerFrame | None, tuple[int, int] | None, TrackedPlayerFrame | None, float]:
        """Return (carrier, ref_px, closest_opponent, distance_m) for pressing visuals and focal tags."""
        carrier = next((p for p in on_pitch if p.has_ball and not self._is_ref(p)), None)
        if carrier is not None:
            ref_m = carrier.pitch_xy_m
            ref_px = (int(round(carrier.foot_px[0])), int(round(carrier.foot_px[1])))
            ref_team: int | None = carrier.team_id
        elif telemetry.ball.pitch_xy_m is not None and telemetry.ball.center_px is not None:
            ref_m = telemetry.ball.pitch_xy_m
            ref_px = (int(round(telemetry.ball.center_px[0])), int(round(telemetry.ball.center_px[1])))
            ref_team = telemetry.ball.possessing_team
        else:
            return None, None, None, float("inf")

        best_opp: TrackedPlayerFrame | None = None
        best_dist = float("inf")
        for pl in on_pitch:
            if self._is_ref(pl):
                continue
            if carrier is not None and pl.track_id == carrier.track_id:
                continue
            if ref_team in (0, 1) and pl.team_id == ref_team:
                continue
            d = math.hypot(pl.pitch_xy_m[0] - ref_m[0], pl.pitch_xy_m[1] - ref_m[1])
            if d < best_dist:
                best_dist = d
                best_opp = pl

        if best_opp is None or best_dist > max_dist_m:
            return carrier, ref_px, None, float("inf")
        return carrier, ref_px, best_opp, best_dist

    def _draw_pressing_links(
        self,
        canvas: np.ndarray,
        telemetry: FrameTelemetry,
        homography: Any | None,
        scale: float,
        pending_pills: list[tuple[str, tuple[int, int], dict[str, Any]]] | None = None,
    ) -> None:
        del homography
        if (
            telemetry.mode != "LIVE_OPEN_PLAY"
            or telemetry.active_shot is not None
            or telemetry.active_set_piece is not None
        ):
            return

        h, w = canvas.shape[:2]
        on_pitch = [p for p in telemetry.players if self._is_on_pitch(p)]
        _carrier, p1, presser, dist_m = self._find_closest_presser(telemetry, on_pitch, max_dist_m=14.0)
        if p1 is None or presser is None:
            return
        p2 = (int(round(presser.foot_px[0])), int(round(presser.foot_px[1])))
        if not (self._in_bounds(p1, w, h, margin=40) and self._in_bounds(p2, w, h, margin=40)):
            return

        self._draw_dashed_line(canvas, p1, p2, _GOLD_ACCENT_BGR, max(1, int(round(1.5 * scale))), 7, 6)
        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
        kwargs: dict[str, Any] = {
            "font_size": max(9, int(round(9 * scale))),
            "color_bgr": COLOR_BALL_BGR,
            "bg_color_bgr": COLOR_PL_NAVY_BGR,
            "bg_alpha": 0.78,
            "pad_x": 4,
            "pad_y": 1,
            "radius": 4,
            "anchor_center": True,
            "margin": 4,
        }
        if pending_pills is not None:
            pending_pills.append((f"{dist_m:.1f}m", (mx, my), kwargs))
        else:
            self._place_text_if_free(canvas, f"{dist_m:.1f}m", (mx, my), **kwargs)

    def _draw_shot_overlay(
        self,
        canvas: np.ndarray,
        shot: ShotEvent,
        homography: Any | None,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        if homography is None:
            return
        o_px = self._m2px(homography, shot.origin_m, w, h)
        g1_px = self._m2px(homography, (shot.target_goal_x_m, GOAL_Y_MIN_M), w, h)
        g2_px = self._m2px(homography, (shot.target_goal_x_m, GOAL_Y_MAX_M), w, h)
        if not (o_px and g1_px and g2_px):
            return

        cone_col = COLOR_OK_GREEN_BGR if shot.on_target else COLOR_ALERT_RED_BGR
        tri = np.array([o_px, g1_px, g2_px], np.int32)
        ov = canvas.copy()
        cv2.fillPoly(ov, [tri], _GOLD_ACCENT_BGR if shot.on_target else COLOR_ALERT_RED_BGR, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.20, canvas, 0.80, 0, canvas)

        cv2.line(canvas, o_px, g1_px, cone_col, max(1, int(round(2.0 * scale))), cv2.LINE_AA)
        cv2.line(canvas, o_px, g2_px, cone_col, max(1, int(round(2.0 * scale))), cv2.LINE_AA)
        cv2.line(canvas, g1_px, g2_px, COLOR_BALL_BGR, max(2, int(round(3.0 * scale))), cv2.LINE_AA)

        if shot.closest_defender_xy_m is not None:
            d_px = self._m2px(homography, shot.closest_defender_xy_m, w, h)
            if d_px and self._in_bounds(d_px, w, h):
                self._draw_dashed_line(canvas, o_px, d_px, COLOR_ALERT_RED_BGR, 2, 8, 5)
                mx, my = (o_px[0] + d_px[0]) // 2, (o_px[1] + d_px[1]) // 2
                self._place_text_if_free(
                    canvas,
                    f"{shot.closest_defender_m:.1f}m",
                    (mx, my - 10),
                    font_size=max(9, int(round(10 * scale))),
                    color_bgr=COLOR_WHITE_BGR,
                    bg_color_bgr=COLOR_ALERT_RED_BGR,
                    bg_alpha=0.86,
                    pad_x=5,
                    pad_y=2,
                    radius=4,
                    anchor_center=True,
                )

    def _draw_set_piece_overlay(
        self,
        canvas: np.ndarray,
        sp: SetPieceReport,
        players: list[TrackedPlayerFrame],
        homography: Any | None,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        pmap = {p.track_id: p for p in players}
        pulse = 0.5 + 0.5 * math.sin(self._pulse_step * 0.25)
        goal_x = PITCH_LENGTH_M if sp.ball_xy_m[0] >= PITCH_LENGTH_M / 2.0 else 0.0

        # 1. Primary open defensive zone (capped at 1)
        for gap in sp.defensive_gaps[:1]:
            area = float(gap.get("area_m2", gap.get("area", 0.0)))
            poly_m = gap.get("polygon_m") or gap.get("corners_m")
            center_m = gap.get("centroid_m") or gap.get("center_m") or gap.get("xy_m")
            label_px: tuple[int, int] | None = None

            if poly_m and len(poly_m) >= 3:
                pts = [self._m2px(homography, pt, w, h) for pt in poly_m]
                valid = [p for p in pts if p is not None]
                if len(valid) >= 3:
                    arr = np.array(valid, np.int32).reshape((-1, 1, 2))
                    ov = canvas.copy()
                    cv2.fillPoly(ov, [arr], COLOR_ALERT_RED_BGR, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.20 + 0.08 * pulse, canvas, 0.80 - 0.08 * pulse, 0, canvas)
                    cv2.polylines(canvas, [arr], True, COLOR_ALERT_RED_BGR, 2, cv2.LINE_AA)
                    label_px = (
                        int(np.mean([p[0] for p in valid])),
                        int(np.mean([p[1] for p in valid])),
                    )
            elif center_m is not None:
                rad_m = float(gap.get("radius_m", max(1.8, math.sqrt(max(area, 4.0) / math.pi))))
                ring_pts = [
                    self._m2px(
                        homography,
                        (center_m[0] + rad_m * math.cos(a), center_m[1] + rad_m * math.sin(a)),
                        w,
                        h,
                    )
                    for a in np.linspace(0.0, 2.0 * math.pi, 32)
                ]
                valid = [p for p in ring_pts if p is not None]
                if len(valid) >= 8:
                    arr = np.array(valid, np.int32).reshape((-1, 1, 2))
                    ov = canvas.copy()
                    cv2.fillPoly(ov, [arr], COLOR_ALERT_RED_BGR, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.20 + 0.08 * pulse, canvas, 0.80 - 0.08 * pulse, 0, canvas)
                    cv2.polylines(canvas, [arr], True, COLOR_ALERT_RED_BGR, 2, cv2.LINE_AA)
                label_px = self._m2px(homography, center_m, w, h)

            if label_px and self._in_bounds(label_px, w, h):
                self._place_text_if_free(
                    canvas,
                    f"OPEN ZONE: {area:.0f} m2",
                    label_px,
                    font_size=max(9, int(round(10 * scale))),
                    color_bgr=COLOR_WHITE_BGR,
                    bg_color_bgr=COLOR_ALERT_RED_BGR,
                    bg_alpha=0.86,
                    pad_x=5,
                    pad_y=2,
                    radius=4,
                    anchor_center=True,
                )

        # 2. Ball-to-goal line and distance pill
        b_px = self._m2px(homography, sp.ball_xy_m, w, h)
        gc_px = self._m2px(homography, (goal_x, GOAL_CENTER_Y_M), w, h)
        if b_px and gc_px:
            self._draw_dashed_line(canvas, b_px, gc_px, COLOR_BALL_BGR, 2, 10, 7)
            mx, my = (b_px[0] + gc_px[0]) // 2, (b_px[1] + gc_px[1]) // 2
            self._place_text_if_free(
                canvas,
                f"DISTANCE: {sp.ball_to_goal_m:.1f} m",
                (mx, my - 12),
                font_size=max(9, int(round(10 * scale))),
                color_bgr=COLOR_BALL_BGR,
                bg_color_bgr=COLOR_PL_NAVY_BGR,
                bg_alpha=0.86,
                pad_x=5,
                pad_y=2,
                radius=4,
                anchor_center=True,
            )

        # 3. Free-kick 9.15m arc and wall compliance highlight
        if sp.set_piece_type == "FOUL_FREE_KICK" or sp.wall_distance_m is not None:
            ok = bool(sp.wall_compliant_915m) if sp.wall_compliant_915m is not None else False
            arc_col = COLOR_OK_GREEN_BGR if ok else COLOR_ALERT_RED_BGR
            arc_pts = [
                self._m2px(
                    homography,
                    (
                        sp.ball_xy_m[0] + FREE_KICK_WALL_MIN_M * math.cos(a),
                        sp.ball_xy_m[1] + FREE_KICK_WALL_MIN_M * math.sin(a),
                    ),
                    w,
                    h,
                )
                for a in np.linspace(0.0, 2.0 * math.pi, 64)
            ]
            valid_arc = [p for p in arc_pts if self._in_bounds(p, w, h, margin=120)]
            if len(valid_arc) >= 6:
                self._draw_dashed_polyline(canvas, valid_arc, arc_col, 2, 8, 6)  # type: ignore[arg-type]

            wall_pts: list[tuple[int, int]] = []
            for wid in sp.wall_player_ids:
                wp = pmap.get(wid)
                if wp is None:
                    continue
                fx, fy = int(round(wp.foot_px[0])), int(round(wp.foot_px[1]))
                wall_pts.append((fx, fy))
                cv2.ellipse(canvas, (fx, fy), (int(14 * scale), int(6 * scale)), 0, 0, 360, arc_col, 2, cv2.LINE_AA)
            if len(wall_pts) >= 2:
                wall_pts.sort(key=lambda pt: pt[1])
                cv2.polylines(canvas, [np.array(wall_pts, np.int32).reshape((-1, 1, 2))], False, arc_col, 2, cv2.LINE_AA)
            if sp.wall_distance_m is not None and wall_pts:
                anchor = wall_pts[0]
                status = "OK" if ok else "VIOLATION <9.15m"
                self._place_text_if_free(
                    canvas,
                    f"WALL: {sp.wall_distance_m:.1f}m ({status})",
                    (anchor[0], anchor[1] - int(round(40 * scale))),
                    font_size=max(9, int(round(10 * scale))),
                    color_bgr=COLOR_WHITE_BGR,
                    bg_color_bgr=COLOR_OK_GREEN_BGR if ok else COLOR_ALERT_RED_BGR,
                    bg_alpha=0.88,
                    pad_x=6,
                    pad_y=2,
                    radius=4,
                    anchor_center=True,
                )

        # 4. Unmarked attackers (capped at 2)
        for u in sp.unmarked_attackers[:2]:
            uid = u.get("track_id", u.get("player_id"))
            dist_m = float(u.get("distance_m", u.get("nearest_defender_m", 0.0)))
            att_p = pmap.get(uid)
            pos_fallback = u.get("pos_m") or u.get("xy_m") or (0.0, 0.0)
            att_px = (
                (int(round(att_p.foot_px[0])), int(round(att_p.foot_px[1])))
                if att_p
                else self._m2px(homography, pos_fallback, w, h)
            )
            if not att_px or not self._in_bounds(att_px, w, h):
                continue
            rad_x = int(round((19 + 4 * pulse) * scale))
            rad_y = int(round((8 + 2 * pulse) * scale))
            cv2.ellipse(canvas, att_px, (rad_x, rad_y), 0, 0, 360, _AMBER_BGR, 2, cv2.LINE_AA)

            def_id = u.get("nearest_defender_id")
            if def_id in pmap:
                d_px = (int(round(pmap[def_id].foot_px[0])), int(round(pmap[def_id].foot_px[1])))
                self._draw_dashed_line(canvas, att_px, d_px, _AMBER_BGR, 1, 7, 5)

            self._place_text_if_free(
                canvas,
                f"UNMARKED {dist_m:.1f}m",
                (att_px[0], att_px[1] + int(round(20 * scale))),
                font_size=max(9, int(round(10 * scale))),
                color_bgr=COLOR_WHITE_BGR,
                bg_color_bgr=(20, 90, 210),
                bg_alpha=0.88,
                pad_x=5,
                pad_y=2,
                radius=4,
                anchor_center=True,
            )

        # 5. Out-of-position defenders (capped at 2)
        for oop in sp.out_of_position_defenders[:2]:
            did = oop.get("track_id", oop.get("player_id"))
            dp = pmap.get(did)
            if dp is None:
                continue
            d_px = (int(round(dp.foot_px[0])), int(round(dp.foot_px[1])))
            target_m = oop.get("recommended_xy_m") or oop.get("target_xy_m") or (goal_x, GOAL_CENTER_Y_M)
            t_px = self._m2px(homography, target_m, w, h)
            if t_px and self._in_bounds(t_px, w, h):
                dx, dy = float(t_px[0] - d_px[0]), float(t_px[1] - d_px[1])
                norm = math.hypot(dx, dy)
                if norm > 12.0:
                    alen = min(50.0 * scale, norm * 0.65)
                    tip = (int(round(d_px[0] + dx / norm * alen)), int(round(d_px[1] + dy / norm * alen)))
                    cv2.arrowedLine(canvas, d_px, tip, COLOR_ALERT_RED_BGR, 2, cv2.LINE_AA, tipLength=0.28)
            cv2.ellipse(canvas, d_px, (int(17 * scale), int(8 * scale)), 0, 0, 360, COLOR_ALERT_RED_BGR, 2, cv2.LINE_AA)
            self._place_text_if_free(
                canvas,
                "OUT OF POS",
                (d_px[0], d_px[1] + int(round(20 * scale))),
                font_size=max(9, int(round(9 * scale))),
                color_bgr=COLOR_WHITE_BGR,
                bg_color_bgr=COLOR_ALERT_RED_BGR,
                bg_alpha=0.88,
                pad_x=5,
                pad_y=1,
                radius=4,
                anchor_center=True,
            )

        # 6. Taker highlight ring
        if sp.taker_id is not None and sp.taker_id in pmap:
            tp = pmap[sp.taker_id]
            tpx = (int(round(tp.foot_px[0])), int(round(tp.foot_px[1])))
            cv2.ellipse(canvas, tpx, (int(20 * scale), int(9 * scale)), 0, 0, 360, COLOR_BALL_BGR, 2, cv2.LINE_AA)
            self._place_text_if_free(
                canvas,
                f"TAKER #{sp.taker_id}",
                (tpx[0], int(round(tp.bbox_xyxy[1])) - int(round(14 * scale))),
                font_size=max(9, int(round(10 * scale))),
                color_bgr=(20, 14, 24),
                bg_color_bgr=COLOR_BALL_BGR,
                bg_alpha=0.90,
                pad_x=5,
                pad_y=2,
                radius=4,
                anchor_center=True,
            )

    def _draw_replay_telestration(
        self,
        canvas: np.ndarray,
        mistakes: list[TacticalMistake],
        players: list[TrackedPlayerFrame],
        homography: Any | None,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        pmap = {p.track_id: p for p in players}
        pulse = 0.5 + 0.5 * math.sin(self._pulse_step * 0.28)

        spotlight_ids: set[int] = set()
        for m in mistakes:
            spotlight_ids.update(m.responsible_player_ids)

            if homography is not None and len(m.highlight_points_m) >= 2:
                pts = [self._m2px(homography, pt, w, h) for pt in m.highlight_points_m]
                valid = [p for p in pts if self._in_bounds(p, w, h, margin=80)]
                if len(valid) >= 3:
                    ov = canvas.copy()
                    arr = np.array(valid, np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(ov, [arr], COLOR_ALERT_RED_BGR, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.18 + 0.08 * pulse, canvas, 0.82 - 0.08 * pulse, 0, canvas)
                    self._draw_dashed_polyline(canvas, valid + [valid[0]], COLOR_ALERT_RED_BGR, 2, 10, 6)  # type: ignore[arg-type]
                elif len(valid) == 2:
                    p1, p2 = valid[0], valid[1]  # type: ignore[assignment]
                    ov = canvas.copy()
                    cv2.line(ov, p1, p2, COLOR_ALERT_RED_BGR, max(4, int((6 + 4 * pulse) * scale)), cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.26, canvas, 0.74, 0, canvas)
                    self._draw_dashed_line(canvas, p1, p2, COLOR_WHITE_BGR, 2, 8, 6)
                    mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                    if m.metric_value > 0:
                        unit_txt = str(m.metric_unit).replace("\u00b2", "2").replace("\u00b0", " deg")
                        self._place_text_if_free(
                            canvas,
                            f"{m.metric_value:.1f}{unit_txt}",
                            (mx, my - 10),
                            font_size=max(9, int(round(10 * scale))),
                            color_bgr=COLOR_WHITE_BGR,
                            bg_color_bgr=COLOR_ALERT_RED_BGR,
                            bg_alpha=0.90,
                            pad_x=5,
                            pad_y=2,
                            radius=4,
                            anchor_center=True,
                        )

        # Clean double-ring spotlight on responsible players
        for pid in spotlight_ids:
            pl = pmap.get(pid)
            if pl is None or not self._is_on_pitch(pl):
                continue
            fx, fy = int(round(pl.foot_px[0])), int(round(pl.foot_px[1]))
            rx = int(round((18 + 3 * pulse) * scale))
            ry = int(round((8 + 1.5 * pulse) * scale))
            cv2.ellipse(canvas, (fx, fy), (rx, ry), 0, 0, 360, COLOR_BALL_BGR, 2, cv2.LINE_AA)
            cv2.ellipse(canvas, (fx, fy), (rx + 4, ry + 2), 0, 0, 360, COLOR_ALERT_RED_BGR, 2, cv2.LINE_AA)

    # Players and ball
    def _select_focal_players(
        self,
        telemetry: FrameTelemetry,
        on_pitch: list[TrackedPlayerFrame],
    ) -> list[TrackedPlayerFrame]:
        """Select up to 3 focal players: ball carrier, closest presser (<6.5m), fastest sprinter (>=21 km/h)."""
        focal: list[TrackedPlayerFrame] = []
        used_ids: set[int] = set()

        carrier, _ref_px, presser, presser_dist = self._find_closest_presser(telemetry, on_pitch, max_dist_m=6.5)
        if carrier is not None:
            focal.append(carrier)
            used_ids.add(carrier.track_id)

        if presser is not None and presser_dist < 6.5 and presser.track_id not in used_ids:
            focal.append(presser)
            used_ids.add(presser.track_id)

        sprinters = [
            p
            for p in on_pitch
            if not self._is_ref(p) and p.track_id not in used_ids and p.speed_kmh >= 21.0
        ]
        if sprinters:
            fastest = max(sprinters, key=lambda p: p.speed_kmh)
            focal.append(fastest)
            used_ids.add(fastest.track_id)

        return focal[:3]

    def _draw_players(
        self,
        canvas: np.ndarray,
        telemetry: FrameTelemetry,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        on_pitch = [p for p in telemetry.players if self._is_on_pitch(p)]

        # Pass 1: clean under-foot arcs only (no silhouette polygons or bbox brackets)
        ring_radii: dict[int, tuple[int, int]] = {}
        for player in on_pitch:
            fx, fy = int(round(player.foot_px[0])), int(round(player.foot_px[1]))
            if not self._in_bounds((fx, fy), w, h, margin=60):
                continue

            if self._is_ref(player):
                rx = max(7, int(round(10 * scale)))
                ry = max(3, int(round(4 * scale)))
                cv2.ellipse(canvas, (fx, fy), (rx, ry), 0, -35, 215, _MUTED_AMBER_BGR, 1, cv2.LINE_AA)
                continue

            col = self._team_color(player.team_id)
            bh = max(12.0, float(player.bbox_xyxy[3]) - float(player.bbox_xyxy[1]))
            rx = int(np.clip(bh * 0.23, 10 * scale, 18 * scale))
            ry = max(4, int(round(rx * 0.42)))
            ring_radii[player.track_id] = (rx, ry)

            # Subtle dark contrast shadow arc + crisp team-colored open arc
            cv2.ellipse(canvas, (fx, fy), (rx, ry), 0, -35, 215, (14, 14, 20), 3, cv2.LINE_AA)
            cv2.ellipse(canvas, (fx, fy), (rx, ry), 0, -35, 215, col, 2, cv2.LINE_AA)

            if player.has_ball:
                cv2.ellipse(canvas, (fx, fy), (rx + 4, ry + 2), 0, 0, 360, COLOR_BALL_BGR, 2, cv2.LINE_AA)
                cx = int(round((player.bbox_xyxy[0] + player.bbox_xyxy[2]) * 0.5))
                y1 = int(round(player.bbox_xyxy[1]))
                tri_sz = max(5, int(round(7 * scale)))
                tip = (cx, y1 - int(round(8 * scale)))
                tri = np.array(
                    [tip, (cx - tri_sz, tip[1] - tri_sz), (cx + tri_sz, tip[1] - tri_sz)],
                    dtype=np.int32,
                )
                cv2.fillPoly(canvas, [tri], COLOR_BALL_BGR, cv2.LINE_AA)
                cv2.polylines(canvas, [tri], True, (14, 14, 20), 1, cv2.LINE_AA)

        # Pass 2: expanded speed tag ONLY for up to 3 focal players
        focal_players = self._select_focal_players(telemetry, on_pitch)
        focal_labeled_ids: set[int] = set()
        for player in focal_players:
            cx = int(round((player.bbox_xyxy[0] + player.bbox_xyxy[2]) * 0.5))
            y1 = int(round(player.bbox_xyxy[1]))
            offset = int(round(26 * scale)) if player.has_ball else int(round(12 * scale))
            ty = max(int(round(64 * scale)), y1 - offset)
            tag = f"{self._player_short_tag(player)}  {player.speed_kmh:.1f} km/h"
            placed = self._place_text_if_free(
                canvas,
                tag,
                (cx, ty),
                font_size=max(9, int(round(10 * scale))),
                color_bgr=COLOR_WHITE_BGR,
                bg_color_bgr=COLOR_PL_NAVY_BGR,
                bg_alpha=0.80,
                bold=True,
                pad_x=4,
                pad_y=2,
                radius=4,
                anchor_center=True,
                margin=4,
            )
            if placed:
                focal_labeled_ids.add(player.track_id)

        # Pass 3: compact under-foot #ID badges with 2D collision avoidance
        id_font = max(9, int(round(9 * scale)))
        for player in on_pitch:
            if self._is_ref(player) or player.track_id in focal_labeled_ids:
                continue
            rad = ring_radii.get(player.track_id)
            if rad is None:
                continue
            fx, fy = int(round(player.foot_px[0])), int(round(player.foot_px[1]))
            self._place_text_if_free(
                canvas,
                self._player_short_tag(player),
                (fx, fy + rad[1] + 9),
                font_size=id_font,
                color_bgr=COLOR_WHITE_BGR,
                bg_color_bgr=COLOR_PL_NAVY_BGR,
                bg_alpha=0.68,
                bold=True,
                pad_x=3,
                pad_y=1,
                radius=3,
                anchor_center=True,
                margin=4,
            )

    def _draw_ball_and_trail(
        self,
        canvas: np.ndarray,
        telemetry: FrameTelemetry,
        freeze_frame: bool,
        scale: float,
    ) -> None:
        ball = telemetry.ball
        if ball.center_px is not None:
            cur_pt = (int(round(ball.center_px[0])), int(round(ball.center_px[1])))
            if not freeze_frame:
                if self.ball_trail:
                    prev = self.ball_trail[-1]
                    if math.hypot(cur_pt[0] - prev[0], cur_pt[1] - prev[1]) > 260:
                        self.ball_trail.clear()
                self.ball_trail.append(cur_pt)

        # Subtle tapered gold trail
        n = len(self.ball_trail)
        if n >= 2:
            ov = canvas.copy()
            for i in range(n - 1):
                t = (i + 1) / float(n)
                thick = max(1, int(round((1.0 + 2.4 * t) * scale)))
                cv2.line(ov, self.ball_trail[i], self.ball_trail[i + 1], COLOR_BALL_BGR, thick, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.38, canvas, 0.62, 0, canvas)

        if ball.center_px is not None:
            cx, cy = int(round(ball.center_px[0])), int(round(ball.center_px[1]))
            cv2.circle(canvas, (cx, cy), max(6, int(round(7 * scale))), COLOR_BALL_BGR, 2, cv2.LINE_AA)

            if ball.speed_kmh >= 22.0:
                self._place_text_if_free(
                    canvas,
                    f"{ball.speed_kmh:.1f} km/h",
                    (cx, cy - int(round(18 * scale))),
                    font_size=max(9, int(round(10 * scale))),
                    color_bgr=(20, 12, 22),
                    bg_color_bgr=COLOR_BALL_BGR,
                    bg_alpha=0.88,
                    bold=True,
                    pad_x=5,
                    pad_y=1,
                    radius=4,
                    anchor_center=True,
                    margin=4,
                )

    # Broadcast HUD panels
    def _draw_top_scoreboard(
        self,
        canvas: np.ndarray,
        telemetry: FrameTelemetry,
        replay_banner: str | None,
        freeze_frame: bool,
        scale: float,
    ) -> None:
        _h, w = canvas.shape[:2]
        bar_x0, bar_y0, bar_x1, bar_y1 = self._scoreboard_rect(w, scale)

        self._blend_rounded_rect(
            canvas,
            bar_x0,
            bar_y0,
            bar_x1,
            bar_y1,
            fill_bgr=_DARK_GLASS_BGR,
            alpha=0.84,
            border_bgr=_BORDER_PURPLE_BGR,
            border_thickness=1,
            radius=8,
        )
        cv2.line(canvas, (bar_x0 + 10, bar_y0 + 1), (bar_x1 - 10, bar_y0 + 1), COLOR_PL_PURPLE_BGR, 2, cv2.LINE_AA)

        team_a = self.team_names.get(0, "ARS")
        team_b = self.team_names.get(1, "MCI")
        xg_a, xg_b = telemetry.cumulative_xg
        sot_a, sot_b = telemetry.shots_on_target
        off_a, off_b = telemetry.shots_off_target
        poss_a, poss_b = telemetry.possession_pct

        mid_y = (bar_y0 + bar_y1) // 2
        bx_cur = bar_x0 + int(round(10 * scale))
        badge_w = int(round(54 * scale))

        self._blend_rounded_rect(
            canvas, bx_cur, bar_y0 + 6, bx_cur + badge_w, bar_y1 - 6, COLOR_PL_PURPLE_BGR, 0.90, COLOR_TEAM_A_BGR, 1, 5
        )
        draw_unicode_text(
            canvas, team_a, (bx_cur + badge_w // 2, mid_y), font_size=max(11, int(round(13 * scale))), color_bgr=COLOR_TEAM_A_BGR, anchor_center=True
        )
        bx_cur += badge_w + int(round(8 * scale))

        xg_w = int(round(118 * scale))
        draw_unicode_text(
            canvas,
            f"xG  {xg_a:.2f} - {xg_b:.2f}",
            (bx_cur + xg_w // 2, bar_y0 + int(round(15 * scale))),
            font_size=max(10, int(round(12 * scale))),
            color_bgr=COLOR_BALL_BGR,
            anchor_center=True,
        )
        draw_unicode_text(
            canvas,
            f"SOT {sot_a}-{sot_b} | OFF {off_a}-{off_b}",
            (bx_cur + xg_w // 2, bar_y0 + int(round(32 * scale))),
            font_size=max(8, int(round(9 * scale))),
            color_bgr=(215, 210, 225),
            bold=False,
            anchor_center=True,
        )
        bx_cur += xg_w + int(round(8 * scale))

        self._blend_rounded_rect(
            canvas, bx_cur, bar_y0 + 6, bx_cur + badge_w, bar_y1 - 6, COLOR_PL_PURPLE_BGR, 0.90, COLOR_TEAM_B_BGR, 1, 5
        )
        draw_unicode_text(
            canvas, team_b, (bx_cur + badge_w // 2, mid_y), font_size=max(11, int(round(13 * scale))), color_bgr=COLOR_TEAM_B_BGR, anchor_center=True
        )
        bx_cur += badge_w + int(round(20 * scale))

        # Dual Possession % bar
        poss_w = int(round(188 * scale))
        py_mid = bar_y0 + int(round(31 * scale))
        bar_thick = max(6, int(round(8 * scale)))
        draw_unicode_text(
            canvas,
            f"POSSESSION  {poss_a:.0f}% - {poss_b:.0f}%",
            (bx_cur + poss_w // 2, bar_y0 + int(round(14 * scale))),
            font_size=max(9, int(round(10 * scale))),
            color_bgr=COLOR_WHITE_BGR,
            anchor_center=True,
        )
        split_x = bx_cur + int(round(poss_w * np.clip(poss_a / 100.0, 0.05, 0.95)))
        cv2.rectangle(canvas, (bx_cur, py_mid - bar_thick // 2), (split_x, py_mid + bar_thick // 2), COLOR_TEAM_A_BGR, -1)
        cv2.rectangle(canvas, (split_x, py_mid - bar_thick // 2), (bx_cur + poss_w, py_mid + bar_thick // 2), COLOR_TEAM_B_BGR, -1)
        cv2.rectangle(canvas, (bx_cur, py_mid - bar_thick // 2), (bx_cur + poss_w, py_mid + bar_thick // 2), (230, 230, 238), 1)
        bx_cur += poss_w + int(round(22 * scale))

        # Line height, back-line width, and ball speed summary
        pmap = {p.track_id: p for p in telemetry.players}
        def_tid = self._select_defending_team(telemetry, pmap, w)
        primary_line = (
            telemetry.team_lines.get(def_tid)
            if def_tid is not None
            else (telemetry.team_lines.get(1) or telemetry.team_lines.get(0))
        )
        lh_txt = f"{primary_line.line_height_m:.1f}m" if primary_line else "--"
        bw_txt = f"{primary_line.back_line_width_m:.1f}m" if primary_line else "--"
        ball_txt = f"{telemetry.ball.speed_mps:.1f} m/s | {telemetry.ball.speed_kmh:.1f} km/h"

        metrics_block = [
            ("LINE H", lh_txt, int(round(82 * scale))),
            ("BACK LINE W", bw_txt, int(round(98 * scale))),
            ("BALL SPEED", ball_txt, int(round(176 * scale))),
        ]
        for label, val, seg_w in metrics_block:
            if bx_cur + seg_w > bar_x1 - int(round(138 * scale)):
                break
            draw_unicode_text(
                canvas,
                label,
                (bx_cur + seg_w // 2, bar_y0 + int(round(14 * scale))),
                font_size=max(8, int(round(9 * scale))),
                color_bgr=(190, 185, 210),
                bold=False,
                anchor_center=True,
            )
            draw_unicode_text(
                canvas,
                val,
                (bx_cur + seg_w // 2, bar_y0 + int(round(32 * scale))),
                font_size=max(10, int(round(11 * scale))),
                color_bgr=COLOR_WHITE_BGR,
                anchor_center=True,
            )
            bx_cur += seg_w + int(round(10 * scale))

        # Mode pill at far right
        mode_map = {
            "LIVE_OPEN_PLAY": ("LIVE", _GREEN_LIVE_BGR, (12, 32, 18)),
            "SHOT_MODE": ("SHOT MODE", COLOR_BALL_BGR, (20, 14, 24)),
            "REPLAY_ANALYSIS": ("REPLAY", COLOR_ALERT_RED_BGR, COLOR_WHITE_BGR),
            "SET_PIECE_CORNER": ("CORNER", _AMBER_BGR, (20, 14, 24)),
            "SET_PIECE_FOUL": ("FREE KICK", (40, 110, 255), COLOR_WHITE_BGR),
        }
        m_label, m_bg, m_fg = mode_map.get(telemetry.mode, ("LIVE", _GREEN_LIVE_BGR, (12, 32, 18)))
        if freeze_frame and telemetry.mode != "REPLAY_ANALYSIS":
            m_label, m_bg, m_fg = ("REPLAY", COLOR_ALERT_RED_BGR, COLOR_WHITE_BGR)

        pill_w = int(round(114 * scale))
        px1 = bar_x1 - int(round(10 * scale))
        px0 = px1 - pill_w
        self._blend_rounded_rect(canvas, px0, bar_y0 + 8, px1, bar_y1 - 8, m_bg, 0.92, COLOR_WHITE_BGR, 1, 6)
        draw_unicode_text(
            canvas, m_label, ((px0 + px1) // 2, mid_y), font_size=max(10, int(round(12 * scale))), color_bgr=m_fg, anchor_center=True
        )

        # Replay banner directly below scoreboard
        if telemetry.mode == "REPLAY_ANALYSIS" or freeze_frame or replay_banner:
            banner_txt = replay_banner or "TACTICAL REPLAY - PHASE BREAKDOWN"
            bx0, by0, bx1, by1 = self._replay_banner_rect(w, scale)
            self._blend_rounded_rect(canvas, bx0, by0, bx1, by1, (38, 16, 155), 0.88, COLOR_BALL_BGR, 1, 6)
            draw_unicode_text(
                canvas,
                banner_txt,
                ((bx0 + bx1) // 2, (by0 + by1) // 2),
                font_size=max(11, int(round(13 * scale))),
                color_bgr=COLOR_BALL_BGR,
                anchor_center=True,
            )

    def _draw_minimap(
        self,
        canvas: np.ndarray,
        telemetry: FrameTelemetry,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        ox0, oy0, ox1, oy1 = self._minimap_rect(w, h, scale)
        x0, y0, x1, y1 = ox0 + 4, oy0 + 4, ox1 - 4, oy1 - 4
        mm_w = x1 - x0
        mm_h = y1 - y0

        self._blend_rounded_rect(
            canvas,
            ox0,
            oy0,
            ox1,
            oy1,
            fill_bgr=_DARK_GLASS_BGR,
            alpha=0.80,
            border_bgr=_BORDER_PURPLE_BGR,
            border_thickness=1,
            radius=8,
        )
        self._blend_rounded_rect(canvas, x0, y0, x1, y1, fill_bgr=(34, 86, 42), alpha=0.80, border_bgr=None, radius=5)

        def m2mm(xm: float, ym: float) -> tuple[int, int]:
            px = x0 + int(round(np.clip(xm / PITCH_LENGTH_M, 0.0, 1.0) * mm_w))
            py = y0 + int(round(np.clip(ym / PITCH_WIDTH_M, 0.0, 1.0) * mm_h))
            return px, py

        lcol = (218, 230, 220)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), lcol, 1, cv2.LINE_AA)
        cv2.line(canvas, m2mm(PITCH_LENGTH_M / 2.0, 0.0), m2mm(PITCH_LENGTH_M / 2.0, PITCH_WIDTH_M), lcol, 1, cv2.LINE_AA)
        cc_r = int(round(9.15 / PITCH_LENGTH_M * mm_w))
        cv2.circle(canvas, m2mm(PITCH_LENGTH_M / 2.0, GOAL_CENTER_Y_M), cc_r, lcol, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, m2mm(0.0, PENALTY_BOX_Y_MIN_M), m2mm(PENALTY_BOX_LENGTH_M, PENALTY_BOX_Y_MAX_M), lcol, 1)
        cv2.rectangle(
            canvas,
            m2mm(PITCH_LENGTH_M - PENALTY_BOX_LENGTH_M, PENALTY_BOX_Y_MIN_M),
            m2mm(PITCH_LENGTH_M, PENALTY_BOX_Y_MAX_M),
            lcol,
            1,
        )
        cv2.rectangle(canvas, m2mm(0.0, SIX_YARD_Y_MIN_M), m2mm(SIX_YARD_LENGTH_M, SIX_YARD_Y_MAX_M), lcol, 1)
        cv2.rectangle(
            canvas,
            m2mm(PITCH_LENGTH_M - SIX_YARD_LENGTH_M, SIX_YARD_Y_MIN_M),
            m2mm(PITCH_LENGTH_M, SIX_YARD_Y_MAX_M),
            lcol,
            1,
        )
        cv2.circle(canvas, m2mm(PENALTY_SPOT_M, GOAL_CENTER_Y_M), 1, lcol, -1)
        cv2.circle(canvas, m2mm(PITCH_LENGTH_M - PENALTY_SPOT_M, GOAL_CENTER_Y_M), 1, lcol, -1)
        cv2.line(canvas, m2mm(0.0, GOAL_Y_MIN_M), m2mm(0.0, GOAL_Y_MAX_M), COLOR_WHITE_BGR, 2)
        cv2.line(canvas, m2mm(PITCH_LENGTH_M, GOAL_Y_MIN_M), m2mm(PITCH_LENGTH_M, GOAL_Y_MAX_M), COLOR_WHITE_BGR, 2)

        if telemetry.active_shot is not None:
            s = telemetry.active_shot
            tri = np.array(
                [m2mm(*s.origin_m), m2mm(s.target_goal_x_m, GOAL_Y_MIN_M), m2mm(s.target_goal_x_m, GOAL_Y_MAX_M)],
                np.int32,
            )
            ov = canvas.copy()
            cv2.fillPoly(ov, [tri], COLOR_BALL_BGR if s.on_target else COLOR_ALERT_RED_BGR, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.34, canvas, 0.66, 0, canvas)

        if telemetry.active_set_piece is not None:
            sp = telemetry.active_set_piece
            for gap in sp.defensive_gaps[:1]:
                cm = gap.get("centroid_m") or gap.get("center_m") or gap.get("xy_m")
                if cm is not None:
                    area = float(gap.get("area_m2", 10.0))
                    rad_px = max(5, int(round(math.sqrt(max(area, 4.0) / math.pi) / PITCH_LENGTH_M * mm_w * 1.1)))
                    ov = canvas.copy()
                    cv2.circle(ov, m2mm(cm[0], cm[1]), rad_px, COLOR_ALERT_RED_BGR, -1, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.40, canvas, 0.60, 0, canvas)
            if sp.set_piece_type == "FOUL_FREE_KICK" or sp.wall_distance_m is not None:
                c_ok = bool(sp.wall_compliant_915m)
                r915 = int(round(FREE_KICK_WALL_MIN_M / PITCH_LENGTH_M * mm_w))
                cv2.circle(canvas, m2mm(*sp.ball_xy_m), r915, COLOR_OK_GREEN_BGR if c_ok else COLOR_ALERT_RED_BGR, 1, cv2.LINE_AA)

        # Defending team back-line on minimap
        pmap = {p.track_id: p for p in telemetry.players}
        def_tid = self._select_defending_team(telemetry, pmap, w)
        if def_tid is not None and def_tid in telemetry.team_lines:
            line = telemetry.team_lines[def_tid]
            pts = sorted(line.defender_points_m, key=lambda pt: pt[1])
            col = self._team_color(def_tid)
            for i in range(len(pts) - 1):
                g = math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                scol = COLOR_ALERT_RED_BGR if g > DEFENSIVE_GAP_THRESHOLD_M else col
                cv2.line(canvas, m2mm(*pts[i]), m2mm(*pts[i + 1]), scol, 1, cv2.LINE_AA)

        # On-pitch player dots
        for p in telemetry.players:
            if not self._is_on_pitch(p):
                continue
            px, py = m2mm(*p.pitch_xy_m)
            col = self._team_color(p.team_id)
            r = max(2, int(round(3.2 * scale))) if self._is_ref(p) else max(3, int(round(3.8 * scale)))
            if p.has_ball:
                cv2.circle(canvas, (px, py), r + 2, COLOR_BALL_BGR, 1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), r, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), r, (18, 12, 22), 1, cv2.LINE_AA)

        if telemetry.ball.pitch_xy_m is not None:
            bpx, bpy = m2mm(*telemetry.ball.pitch_xy_m)
            cv2.circle(canvas, (bpx, bpy), max(2, int(round(3.0 * scale))), COLOR_BALL_BGR, -1, cv2.LINE_AA)
            cv2.circle(canvas, (bpx, bpy), max(3, int(round(3.8 * scale))), (15, 15, 15), 1, cv2.LINE_AA)

    def _draw_shot_card(
        self,
        canvas: np.ndarray,
        shot: ShotEvent,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        x0, y0, x1, y1 = self._shot_card_rect(w, h, scale)

        self._blend_rounded_rect(canvas, x0, y0, x1, y1, _DARK_GLASS_BGR, 0.88, _GOLD_ACCENT_BGR, 1, 8)
        cv2.line(canvas, (x0 + 8, y0 + 1), (x1 - 8, y0 + 1), COLOR_BALL_BGR, 2, cv2.LINE_AA)

        draw_unicode_text(
            canvas,
            f"SHOT #{shot.shot_id} TELEMETRY",
            (x0 + int(round(12 * scale)), y0 + int(round(10 * scale))),
            font_size=max(10, int(round(12 * scale))),
            color_bgr=COLOR_BALL_BGR,
            bold=True,
        )
        badge_txt = "ON TARGET" if shot.on_target else "OFF TARGET"
        badge_bg = COLOR_OK_GREEN_BGR if shot.on_target else COLOR_ALERT_RED_BGR
        draw_unicode_text(
            canvas,
            badge_txt,
            (x1 - int(round(56 * scale)), y0 + int(round(18 * scale))),
            font_size=max(8, int(round(9 * scale))),
            color_bgr=(15, 22, 18) if shot.on_target else COLOR_WHITE_BGR,
            bg_color_bgr=badge_bg,
            bg_alpha=0.92,
            pad_x=5,
            pad_y=2,
            radius=4,
            anchor_center=True,
        )

        body = (
            f"SHOT SPEED: {shot.shot_speed_kmh:.1f} km/h\n"
            f"DISTANCE: {shot.distance_m:.1f} m\n"
            f"GOAL ANGLE: {shot.goal_angle_deg:.1f} deg\n"
            f"CLOSEST DEFENDER: {shot.closest_defender_m:.1f} m\n"
            f"xG: {shot.xg:.2f}  |  IN CONE: {shot.defenders_in_cone}"
        )
        draw_unicode_text(
            canvas,
            body,
            (x0 + int(round(12 * scale)), y0 + int(round(38 * scale))),
            font_size=max(10, int(round(11 * scale))),
            color_bgr=COLOR_WHITE_BGR,
            bold=True,
        )

    def _draw_set_piece_card(
        self,
        canvas: np.ndarray,
        sp: SetPieceReport,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        x0, y0, x1, y1 = self._set_piece_card_rect(w, h, scale)

        is_foul = sp.set_piece_type == "FOUL_FREE_KICK"
        accent = (40, 110, 255) if is_foul else _AMBER_BGR
        header = "FREE KICK - TACTICAL ANALYSIS" if is_foul else "CORNER - TACTICAL ANALYSIS"

        self._blend_rounded_rect(canvas, x0, y0, x1, y1, _DARK_GLASS_BGR, 0.88, accent, 1, 8)
        cv2.line(canvas, (x0 + 8, y0 + 1), (x1 - 8, y0 + 1), accent, 2, cv2.LINE_AA)

        draw_unicode_text(
            canvas,
            header,
            (x0 + int(round(12 * scale)), y0 + int(round(10 * scale))),
            font_size=max(10, int(round(11 * scale))),
            color_bgr=accent,
            bold=True,
        )

        lines = [
            f"TAKER #{sp.taker_id if sp.taker_id is not None else '-'}  |  DISTANCE: {sp.ball_to_goal_m:.1f} m",
        ]
        if is_foul and sp.wall_distance_m is not None:
            ok_txt = "OK" if sp.wall_compliant_915m else "VIOLATION <9.15m"
            lines.append(f"WALL: {sp.wall_distance_m:.1f}m ({ok_txt})")
        if sp.defensive_gaps:
            max_area = max(float(g.get("area_m2", 0.0)) for g in sp.defensive_gaps)
            lines.append(f"OPEN ZONES: {len(sp.defensive_gaps)} (max {max_area:.0f} m2)")
        else:
            lines.append("OPEN ZONES: 0")
        lines.append(
            f"UNMARKED: {len(sp.unmarked_attackers)}  |  OUT OF POS: {len(sp.out_of_position_defenders)}"
        )

        draw_unicode_text(
            canvas,
            "\n".join(lines),
            (x0 + int(round(12 * scale)), y0 + int(round(38 * scale))),
            font_size=max(9, int(round(11 * scale))),
            color_bgr=COLOR_WHITE_BGR,
            bold=True,
        )

    def _draw_tactical_breakdown_card(
        self,
        canvas: np.ndarray,
        mistakes: list[TacticalMistake],
        scale: float,
    ) -> None:
        h, _w = canvas.shape[:2]
        x0, y0, x1, y1 = self._breakdown_card_rect(h, scale, mistakes)
        shown = mistakes[:3]

        self._blend_rounded_rect(canvas, x0, y0, x1, y1, (28, 12, 44), 0.90, COLOR_ALERT_RED_BGR, 1, 8)
        cv2.line(canvas, (x0 + 8, y0 + 1), (x1 - 8, y0 + 1), COLOR_BALL_BGR, 2, cv2.LINE_AA)

        draw_unicode_text(
            canvas,
            "TACTICAL BREAKDOWN",
            (x0 + int(round(12 * scale)), y0 + int(round(10 * scale))),
            font_size=max(10, int(round(12 * scale))),
            color_bgr=COLOR_BALL_BGR,
            bold=True,
        )

        cur_y = y0 + int(round(34 * scale))
        if not shown:
            draw_unicode_text(
                canvas,
                "No critical defensive errors detected.",
                (x0 + int(round(12 * scale)), cur_y),
                font_size=max(9, int(round(11 * scale))),
                color_bgr=COLOR_WHITE_BGR,
                bold=False,
            )
            return

        for m in shown:
            title = getattr(m, "title", None) or getattr(m, "title_gr", "")
            desc = getattr(m, "description", None) or getattr(m, "description_gr", "")
            draw_unicode_text(
                canvas,
                f"- {title}",
                (x0 + int(round(12 * scale)), cur_y),
                font_size=max(9, int(round(10 * scale))),
                color_bgr=COLOR_ALERT_RED_BGR,
                bold=True,
            )
            cur_y += int(round(17 * scale))
            wrapped = self._wrap_text(str(desc), max_chars=48)
            if wrapped:
                draw_unicode_text(
                    canvas,
                    wrapped,
                    (x0 + int(round(18 * scale)), cur_y),
                    font_size=max(8, int(round(9 * scale))),
                    color_bgr=(238, 236, 245),
                    bold=False,
                )
                cur_y += int(round((13 * max(1, len(wrapped.splitlines())) + 9) * scale))
            if cur_y > y1 - 14:
                break

    def _draw_greek_coach_card(
        self,
        canvas: np.ndarray,
        mistakes: list[TacticalMistake],
        scale: float,
    ) -> None:
        self._draw_tactical_breakdown_card(canvas, mistakes, scale)

    # Public API
    def render_frame(
        self,
        frame_bgr: np.ndarray,
        telemetry: FrameTelemetry,
        homography: Any | None,
        replay_banner: str | None = None,
        freeze_frame: bool = False,
    ) -> np.ndarray:
        """Render the complete Premier League broadcast HUD onto a copy of frame_bgr."""
        self._pulse_step += 1
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        scale = float(np.clip(min(w / 1280.0, h / 720.0), 0.65, 1.5))

        is_replay = (telemetry.mode == "REPLAY_ANALYSIS") or freeze_frame
        if is_replay:
            canvas = cv2.convertScaleAbs(canvas, alpha=0.84, beta=0)

        replay_mistakes: list[TacticalMistake] = []
        if telemetry.active_shot and telemetry.active_shot.mistakes:
            replay_mistakes.extend(telemetry.active_shot.mistakes)
        if telemetry.active_set_piece and telemetry.active_set_piece.mistakes:
            replay_mistakes.extend(telemetry.active_set_piece.mistakes)

        # Pre-seed collision avoidance registry with fixed HUD panels
        self._occupied_rects = [
            self._scoreboard_rect(w, scale),
            self._minimap_rect(w, h, scale),
        ]
        if is_replay or replay_banner:
            self._occupied_rects.append(self._replay_banner_rect(w, scale))
        if telemetry.active_shot is not None:
            self._occupied_rects.append(self._shot_card_rect(w, h, scale))
        elif telemetry.active_set_piece is not None:
            self._occupied_rects.append(self._set_piece_card_rect(w, h, scale))
        if is_replay:
            self._occupied_rects.append(self._breakdown_card_rect(h, scale, replay_mistakes))

        # 1. Turf-space lines drawn underneath players (distance pills deferred for label priority)
        pending_pills: list[tuple[str, tuple[int, int], dict[str, Any]]] = []
        self._draw_defensive_lines(canvas, telemetry, homography, scale, pending_pills=pending_pills)
        self._draw_pressing_links(canvas, telemetry, homography, scale, pending_pills=pending_pills)

        # 2. Mode-specific pitch overlays
        if telemetry.active_shot is not None:
            self._draw_shot_overlay(canvas, telemetry.active_shot, homography, scale)
        if telemetry.active_set_piece is not None:
            self._draw_set_piece_overlay(canvas, telemetry.active_set_piece, telemetry.players, homography, scale)

        # 3. Replay telestration vectors and spotlights
        if is_replay and replay_mistakes:
            self._draw_replay_telestration(canvas, replay_mistakes, telemetry.players, homography, scale)

        # 4. Restrained under-foot player rings and collision-free labels
        self._draw_players(canvas, telemetry, scale)

        # 5. Ball trail, ring, and conditional speed pill
        self._draw_ball_and_trail(canvas, telemetry, freeze_frame=freeze_frame, scale=scale)

        # 6. Place deferred line/pressing distance pills if free
        for text, pos_xy, kwargs in pending_pills:
            self._place_text_if_free(canvas, text, pos_xy, **kwargs)

        # 7. Compact top scoreboard and replay banner
        self._draw_top_scoreboard(canvas, telemetry, replay_banner=replay_banner, freeze_frame=freeze_frame, scale=scale)

        # 8. Compact bottom-center 2D tactical radar minimap
        self._draw_minimap(canvas, telemetry, scale)

        # 9. Mode-specific side cards
        if telemetry.active_shot is not None:
            self._draw_shot_card(canvas, telemetry.active_shot, scale)
        elif telemetry.active_set_piece is not None:
            self._draw_set_piece_card(canvas, telemetry.active_set_piece, scale)

        if is_replay:
            self._draw_tactical_breakdown_card(canvas, replay_mistakes, scale)

        return canvas
