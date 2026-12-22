"""Premier League broadcast TV HUD renderer with AR pitch overlays, radar minimap, and Greek telestration."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import cv2
import numpy as np

from src.config import (
    COLOR_ALERT_RED_BGR,
    COLOR_BALL_BGR,
    COLOR_OK_GREEN_BGR,
    COLOR_PL_NAVY_BGR,
    COLOR_PL_PURPLE_BGR,
    COLOR_REF_BGR,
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
from src.utils_io import draw_unicode_text

_GOLD_ACCENT_BGR = (92, 206, 255)
_AMBER_BGR = (40, 185, 255)
_DARK_GLASS_BGR = (30, 10, 22)
_BORDER_PURPLE_BGR = (128, 36, 118)
_GREEN_LIVE_BGR = (110, 235, 80)


class BroadcastHUDRenderer:
    """Renders broadcast-grade Premier League tactical HUD overlays on video frames."""

    def __init__(self, team_names: dict[int, str] | None = None) -> None:
        self.team_names: dict[int, str] = dict(TEAM_NAMES_DEFAULT if team_names is None else team_names)
        self.ball_trail: deque[tuple[int, int]] = deque(maxlen=18)
        self._pulse_step: int = 0

    def reset_trails(self) -> None:
        """Clear rolling ball trail (useful on camera cuts or replay splice boundaries)."""
        self.ball_trail.clear()

    def _team_color(self, team_id: int) -> tuple[int, int, int]:
        if team_id == 0:
            return COLOR_TEAM_A_BGR
        if team_id == 1:
            return COLOR_TEAM_B_BGR
        return COLOR_REF_BGR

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
        alpha: float = 0.78,
        border_bgr: tuple[int, int, int] | None = None,
        border_thickness: int = 1,
        radius: int = 10,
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
        dash_len: int = 12,
        gap_len: int = 8,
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

    # Pitch-space tactical layers
    def _draw_defensive_lines(
        self,
        canvas: np.ndarray,
        telemetry: FrameTelemetry,
        homography: Any | None,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        if homography is None or not telemetry.team_lines:
            return

        for tid, line in telemetry.team_lines.items():
            col = self._team_color(tid)
            # Determine projected X-coordinate along the 105m pitch for the defensive line
            if line.defender_points_m:
                mean_x = float(np.mean([pt[0] for pt in line.defender_points_m]))
            else:
                # Fallback assuming Team 0 defends X=0 and Team 1 defends X=105
                mean_x = line.line_height_m if tid == 0 else (PITCH_LENGTH_M - line.line_height_m)

            # Projected full-width tactical line
            proj_pts: list[tuple[int, int]] = []
            for y_m in np.linspace(1.0, PITCH_WIDTH_M - 1.0, 28):
                pt = self._m2px(homography, (mean_x, float(y_m)), w, h)
                if self._in_bounds(pt, w, h, margin=120):
                    proj_pts.append(pt)  # type: ignore[arg-type]

            if len(proj_pts) >= 2:
                glow = canvas.copy()
                arr = np.array(proj_pts, np.int32).reshape((-1, 1, 2))
                cv2.polylines(glow, [arr], False, col, max(2, int(round(5 * scale))), cv2.LINE_AA)
                cv2.addWeighted(glow, 0.25, canvas, 0.75, 0, canvas)
                self._draw_dashed_polyline(canvas, proj_pts, col, max(1, int(round(1.5 * scale))), 10, 9)

                # Line height tag near top visible end
                anchor = proj_pts[min(2, len(proj_pts) - 1)]
                lx = int(np.clip(anchor[0], 70, w - 110))
                ly = int(np.clip(anchor[1] + 6, 95, h - 185))
                tname = self.team_names.get(tid, f"T{tid}")
                draw_unicode_text(
                    canvas,
                    f"{tname} LINE: {line.line_height_m:.1f}m",
                    (lx, ly),
                    font_size=max(10, int(round(11 * scale))),
                    color_bgr=col,
                    bg_color_bgr=COLOR_PL_NAVY_BGR,
                    bg_alpha=0.80,
                    pad_x=6,
                    pad_y=3,
                    radius=5,
                    anchor_center=True,
                )

            # Connected back-line defender chain + gap pills
            if len(line.defender_points_m) >= 2:
                ordered = sorted(line.defender_points_m, key=lambda pt: pt[1])
                px_chain = [self._m2px(homography, pt, w, h) for pt in ordered]
                for i in range(len(ordered) - 1):
                    p1, p2 = px_chain[i], px_chain[i + 1]
                    if not (self._in_bounds(p1, w, h) and self._in_bounds(p2, w, h)):
                        continue
                    gap = (
                        line.adjacent_gaps_m[i]
                        if i < len(line.adjacent_gaps_m)
                        else math.hypot(ordered[i + 1][0] - ordered[i][0], ordered[i + 1][1] - ordered[i][1])
                    )
                    is_wide = gap > DEFENSIVE_GAP_THRESHOLD_M
                    seg_col = COLOR_ALERT_RED_BGR if is_wide else col

                    ov = canvas.copy()
                    cv2.line(ov, p1, p2, seg_col, max(3, int(round(7 * scale))), cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.34 if is_wide else 0.22, canvas, 0.66 if is_wide else 0.78, 0, canvas)
                    self._draw_dashed_line(canvas, p1, p2, seg_col, 2, 10, 6)

                    mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                    if 85 < my < h - 175:
                        draw_unicode_text(
                            canvas,
                            f"{gap:.1f}m",
                            (mx, my),
                            font_size=max(10, int(round(11 * scale))),
                            color_bgr=COLOR_WHITE_BGR,
                            bg_color_bgr=COLOR_ALERT_RED_BGR if is_wide else COLOR_PL_NAVY_BGR,
                            bg_alpha=0.90 if is_wide else 0.78,
                            pad_x=5,
                            pad_y=2,
                            radius=4,
                            anchor_center=True,
                        )

                # Back-line width pill near bottom visible end of chain
                valid_chain = [pt for pt in px_chain if self._in_bounds(pt, w, h)]
                if len(valid_chain) >= 2:
                    bottom_pt = max(valid_chain, key=lambda pt: pt[1])
                    bx = int(np.clip(bottom_pt[0], 90, w - 130))
                    by = int(np.clip(bottom_pt[1] + 22, 105, h - 185))
                    draw_unicode_text(
                        canvas,
                        f"BACK LINE WIDTH: {line.back_line_width_m:.1f}m",
                        (bx, by),
                        font_size=max(10, int(round(10 * scale))),
                        color_bgr=COLOR_WHITE_BGR,
                        bg_color_bgr=COLOR_PL_PURPLE_BGR,
                        bg_alpha=0.80,
                        pad_x=6,
                        pad_y=2,
                        radius=4,
                        anchor_center=True,
                    )

    def _draw_pressing_links(
        self,
        canvas: np.ndarray,
        telemetry: FrameTelemetry,
        homography: Any | None,
        scale: float,
    ) -> None:
        if not telemetry.inter_player_links:
            return
        h, w = canvas.shape[:2]
        pmap = {p.track_id: p for p in telemetry.players}

        for link in telemetry.inter_player_links:
            if link.get("type") == "BACK_LINE":
                continue
            p1: tuple[int, int] | None = None
            p2: tuple[int, int] | None = None

            # Flexible endpoint resolution across possible tactical dict schemas
            if "from_m" in link and "to_m" in link:
                p1 = self._m2px(homography, link["from_m"], w, h)
                p2 = self._m2px(homography, link["to_m"], w, h)
            elif "p1_m" in link and "p2_m" in link:
                p1 = self._m2px(homography, link["p1_m"], w, h)
                p2 = self._m2px(homography, link["p2_m"], w, h)
            else:
                id1 = link.get("p1_id", link.get("from_id", link.get("carrier_id", link.get("attacker_id"))))
                id2 = link.get("p2_id", link.get("to_id", link.get("defender_id", link.get("presser_id"))))
                if id1 in pmap:
                    p1 = (int(round(pmap[id1].foot_px[0])), int(round(pmap[id1].foot_px[1])))
                if id2 in pmap:
                    p2 = (int(round(pmap[id2].foot_px[0])), int(round(pmap[id2].foot_px[1])))

            if not (self._in_bounds(p1, w, h) and self._in_bounds(p2, w, h)):
                continue

            dist_m = float(link.get("distance_m", 0.0))
            link_col = _GOLD_ACCENT_BGR if link.get("type", "PRESSING") == "PRESSING" else COLOR_WHITE_BGR
            self._draw_dashed_line(canvas, p1, p2, link_col, max(1, int(round(1.6 * scale))), 7, 6)  # type: ignore[arg-type]

            if dist_m > 0.05:
                mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2  # type: ignore[index]
                if 80 < my < h - 165:
                    draw_unicode_text(
                        canvas,
                        f"{dist_m:.1f}m",
                        (mx, my),
                        font_size=max(9, int(round(10 * scale))),
                        color_bgr=COLOR_BALL_BGR,
                        bg_color_bgr=COLOR_PL_NAVY_BGR,
                        bg_alpha=0.80,
                        pad_x=4,
                        pad_y=2,
                        radius=4,
                        anchor_center=True,
                    )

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
        cv2.addWeighted(ov, 0.23, canvas, 0.77, 0, canvas)

        cv2.line(canvas, o_px, g1_px, cone_col, max(2, int(round(2.5 * scale))), cv2.LINE_AA)
        cv2.line(canvas, o_px, g2_px, cone_col, max(2, int(round(2.5 * scale))), cv2.LINE_AA)
        cv2.line(canvas, g1_px, g2_px, COLOR_BALL_BGR, max(3, int(round(4.0 * scale))), cv2.LINE_AA)

        # Closest defender dashed link
        if shot.closest_defender_xy_m is not None:
            d_px = self._m2px(homography, shot.closest_defender_xy_m, w, h)
            if d_px and self._in_bounds(d_px, w, h):
                self._draw_dashed_line(canvas, o_px, d_px, COLOR_ALERT_RED_BGR, 2, 8, 5)
                mx, my = (o_px[0] + d_px[0]) // 2, (o_px[1] + d_px[1]) // 2
                draw_unicode_text(
                    canvas,
                    f"{shot.closest_defender_m:.1f}m",
                    (mx, my - 10),
                    font_size=max(10, int(round(12 * scale))),
                    color_bgr=COLOR_WHITE_BGR,
                    bg_color_bgr=COLOR_ALERT_RED_BGR,
                    bg_alpha=0.88,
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
        pulse = 0.5 + 0.5 * math.sin(self._pulse_step * 0.28)
        goal_x = PITCH_LENGTH_M if sp.ball_xy_m[0] >= PITCH_LENGTH_M / 2.0 else 0.0

        # 1. Red semi-transparent defensive gaps
        for gap in sp.defensive_gaps:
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
                    cv2.addWeighted(ov, 0.24 + 0.14 * pulse, canvas, 0.76 - 0.14 * pulse, 0, canvas)
                    cv2.polylines(canvas, [arr], True, COLOR_ALERT_RED_BGR, 2, cv2.LINE_AA)
                    cx = int(np.mean([p[0] for p in valid]))
                    cy = int(np.mean([p[1] for p in valid]))
                    label_px = (cx, cy)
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
                    cv2.addWeighted(ov, 0.24 + 0.12 * pulse, canvas, 0.76 - 0.12 * pulse, 0, canvas)
                    cv2.polylines(canvas, [arr], True, COLOR_ALERT_RED_BGR, 2, cv2.LINE_AA)
                label_px = self._m2px(homography, center_m, w, h)

            if label_px and self._in_bounds(label_px, w, h):
                draw_unicode_text(
                    canvas,
                    f"ΚΕΝΟ: {area:.1f} m²",
                    label_px,
                    font_size=max(10, int(round(12 * scale))),
                    color_bgr=COLOR_WHITE_BGR,
                    bg_color_bgr=COLOR_ALERT_RED_BGR,
                    bg_alpha=0.88,
                    pad_x=6,
                    pad_y=3,
                    radius=5,
                    anchor_center=True,
                )

        # 2. Ball-to-goal center line + distance pill
        b_px = self._m2px(homography, sp.ball_xy_m, w, h)
        gc_px = self._m2px(homography, (goal_x, GOAL_CENTER_Y_M), w, h)
        if b_px and gc_px:
            self._draw_dashed_line(canvas, b_px, gc_px, COLOR_BALL_BGR, 2, 12, 7)
            mx, my = (b_px[0] + gc_px[0]) // 2, (b_px[1] + gc_px[1]) // 2
            draw_unicode_text(
                canvas,
                f"{sp.ball_to_goal_m:.1f} m",
                (mx, my - 12),
                font_size=max(10, int(round(12 * scale))),
                color_bgr=COLOR_BALL_BGR,
                bg_color_bgr=COLOR_PL_NAVY_BGR,
                bg_alpha=0.88,
                pad_x=6,
                pad_y=3,
                radius=5,
                anchor_center=True,
            )

        # 3. Free-kick 9.15m arc & wall compliance highlight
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
                cv2.ellipse(canvas, (fx, fy), (int(15 * scale), int(7 * scale)), 0, 0, 360, arc_col, 2, cv2.LINE_AA)
            if len(wall_pts) >= 2:
                wall_pts.sort(key=lambda pt: pt[1])
                cv2.polylines(canvas, [np.array(wall_pts, np.int32).reshape((-1, 1, 2))], False, arc_col, 3, cv2.LINE_AA)
            if sp.wall_distance_m is not None and wall_pts:
                anchor = wall_pts[0]
                status = "OK" if ok else "ΠΑΡΑΒΑΣΗ <9.15m"
                draw_unicode_text(
                    canvas,
                    f"ΤΕΙΧΟΣ: {sp.wall_distance_m:.1f}m {status}",
                    (int(np.clip(anchor[0], 115, w - 165)), int(np.clip(anchor[1] - 48, 95, h - 180))),
                    font_size=max(10, int(round(12 * scale))),
                    color_bgr=COLOR_WHITE_BGR,
                    bg_color_bgr=COLOR_OK_GREEN_BGR if ok else COLOR_ALERT_RED_BGR,
                    bg_alpha=0.90,
                    pad_x=7,
                    pad_y=3,
                    radius=6,
                    anchor_center=True,
                )

        # 4. Unmarked attackers (pulsing halo + link)
        for u in sp.unmarked_attackers:
            uid = u.get("track_id", u.get("player_id"))
            dist_m = float(u.get("distance_m", u.get("nearest_defender_m", 0.0)))
            att_p = pmap.get(uid)
            pos_fallback = u.get("pos_m") or u.get("xy_m") or (0.0, 0.0)
            att_px = (int(round(att_p.foot_px[0])), int(round(att_p.foot_px[1]))) if att_p else self._m2px(homography, pos_fallback, w, h)
            if not att_px or not self._in_bounds(att_px, w, h):
                continue
            rad_x = int(round((22 + 7 * pulse) * scale))
            rad_y = int(round((10 + 3 * pulse) * scale))
            cv2.ellipse(canvas, att_px, (rad_x, rad_y), 0, 0, 360, _AMBER_BGR, 2, cv2.LINE_AA)
            cv2.ellipse(canvas, att_px, (rad_x + 5, rad_y + 3), 0, 0, 360, COLOR_ALERT_RED_BGR, 2, cv2.LINE_AA)

            def_id = u.get("nearest_defender_id")
            if def_id in pmap:
                d_px = (int(round(pmap[def_id].foot_px[0])), int(round(pmap[def_id].foot_px[1])))
                self._draw_dashed_line(canvas, att_px, d_px, _AMBER_BGR, 2, 7, 5)

            draw_unicode_text(
                canvas,
                f"ΑΜΑΡΚΑΡΙΣΤΟΣ: {dist_m:.1f}m",
                (int(np.clip(att_px[0], 115, w - 135)), int(np.clip(att_px[1] + 24, 105, h - 180))),
                font_size=max(10, int(round(11 * scale))),
                color_bgr=COLOR_WHITE_BGR,
                bg_color_bgr=(20, 90, 210),
                bg_alpha=0.90,
                pad_x=6,
                pad_y=2,
                radius=5,
                anchor_center=True,
            )

        # 5. Out-of-position defenders ("ΕΚΤΟΣ ΘΕΣΗΣ")
        for oop in sp.out_of_position_defenders:
            did = oop.get("track_id", oop.get("player_id"))
            dp = pmap.get(did)
            if dp is None:
                continue
            d_px = (int(round(dp.foot_px[0])), int(round(dp.foot_px[1])))
            target_m = oop.get("recommended_xy_m") or oop.get("target_xy_m") or (goal_x, GOAL_CENTER_Y_M)
            t_px = self._m2px(homography, target_m, w, h)
            if t_px and self._in_bounds(t_px, w, h):
                # Short warning arrow pointing toward goal-side recovery line
                dx, dy = float(t_px[0] - d_px[0]), float(t_px[1] - d_px[1])
                norm = math.hypot(dx, dy)
                if norm > 12.0:
                    alen = min(56.0 * scale, norm * 0.65)
                    tip = (int(round(d_px[0] + dx / norm * alen)), int(round(d_px[1] + dy / norm * alen)))
                    cv2.arrowedLine(canvas, d_px, tip, COLOR_ALERT_RED_BGR, 3, cv2.LINE_AA, tipLength=0.28)
            cv2.ellipse(canvas, d_px, (int(19 * scale), int(9 * scale)), 0, 0, 360, COLOR_ALERT_RED_BGR, 2, cv2.LINE_AA)
            draw_unicode_text(
                canvas,
                "ΕΚΤΟΣ ΘΕΣΗΣ",
                (int(np.clip(d_px[0], 75, w - 95)), int(np.clip(d_px[1] + 22, 100, h - 180))),
                font_size=max(9, int(round(10 * scale))),
                color_bgr=COLOR_WHITE_BGR,
                bg_color_bgr=COLOR_ALERT_RED_BGR,
                bg_alpha=0.90,
                pad_x=5,
                pad_y=2,
                radius=4,
                anchor_center=True,
            )

        # 6. Spotlight ring on Taker
        if sp.taker_id is not None and sp.taker_id in pmap:
            tp = pmap[sp.taker_id]
            tpx = (int(round(tp.foot_px[0])), int(round(tp.foot_px[1])))
            cv2.ellipse(canvas, tpx, (int(24 * scale), int(11 * scale)), 0, 0, 360, COLOR_BALL_BGR, 3, cv2.LINE_AA)
            draw_unicode_text(
                canvas,
                f"ΕΚΤΕΛΕΣΤΗΣ #{sp.taker_id}",
                (int(np.clip(tpx[0], 95, w - 110)), int(np.clip(tpx[1] - 58, 95, h - 180))),
                font_size=max(10, int(round(11 * scale))),
                color_bgr=(20, 14, 24),
                bg_color_bgr=COLOR_BALL_BGR,
                bg_alpha=0.92,
                pad_x=6,
                pad_y=2,
                radius=5,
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
        pulse = 0.5 + 0.5 * math.sin(self._pulse_step * 0.32)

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
                    cv2.addWeighted(ov, 0.22 + 0.14 * pulse, canvas, 0.78 - 0.14 * pulse, 0, canvas)
                    self._draw_dashed_polyline(canvas, valid + [valid[0]], COLOR_ALERT_RED_BGR, 2, 10, 6)  # type: ignore[arg-type]
                elif len(valid) == 2:
                    p1, p2 = valid[0], valid[1]  # type: ignore[assignment]
                    ov = canvas.copy()
                    cv2.line(ov, p1, p2, COLOR_ALERT_RED_BGR, max(6, int((10 + 8 * pulse) * scale)), cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.35, canvas, 0.65, 0, canvas)
                    self._draw_dashed_line(canvas, p1, p2, COLOR_WHITE_BGR, 2, 8, 6)
                    mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                    if m.metric_value > 0:
                        draw_unicode_text(
                            canvas,
                            f"{m.metric_value:.1f}{m.metric_unit}",
                            (mx, my - 10),
                            font_size=max(10, int(round(12 * scale))),
                            color_bgr=COLOR_WHITE_BGR,
                            bg_color_bgr=COLOR_ALERT_RED_BGR,
                            bg_alpha=0.92,
                            pad_x=6,
                            pad_y=2,
                            radius=4,
                            anchor_center=True,
                        )

        # Spotlight rings on responsible players
        for pid in spotlight_ids:
            pl = pmap.get(pid)
            if pl is None:
                continue
            fx, fy = int(round(pl.foot_px[0])), int(round(pl.foot_px[1]))
            rx = int(round((22 + 6 * pulse) * scale))
            ry = int(round((10 + 3 * pulse) * scale))
            ov = canvas.copy()
            cv2.ellipse(ov, (fx, fy), (rx + 6, ry + 3), 0, 0, 360, COLOR_ALERT_RED_BGR, -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.25, canvas, 0.75, 0, canvas)
            cv2.ellipse(canvas, (fx, fy), (rx, ry), 0, 0, 360, COLOR_BALL_BGR, 2, cv2.LINE_AA)
            cv2.ellipse(canvas, (fx, fy), (rx + 5, ry + 2), 0, 0, 360, COLOR_ALERT_RED_BGR, 2, cv2.LINE_AA)

    # Players & ball
    def _draw_players(
        self,
        canvas: np.ndarray,
        telemetry: FrameTelemetry,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        glow_layer = canvas.copy()
        fill_layer = canvas.copy()
        has_contours = False

        for player in telemetry.players:
            col = self._team_color(player.team_id)
            if len(player.contour_px) >= 3:
                has_contours = True
                pts = np.array(player.contour_px, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(fill_layer, [pts], col, cv2.LINE_AA)
                cv2.polylines(glow_layer, [pts], True, col, max(4, int(round(5 * scale))), cv2.LINE_AA)

        if has_contours:
            cv2.addWeighted(fill_layer, 0.11, canvas, 0.89, 0, canvas)
            cv2.addWeighted(glow_layer, 0.42, canvas, 0.58, 0, canvas)

        for player in telemetry.players:
            col = self._team_color(player.team_id)
            fx, fy = int(round(player.foot_px[0])), int(round(player.foot_px[1]))
            x1, y1, x2, y2 = (int(round(v)) for v in player.bbox_xyxy)

            # Under-foot perspective ring ellipse (gold halo if has_ball)
            if player.has_ball:
                ov = canvas.copy()
                cv2.ellipse(ov, (fx, fy), (int(22 * scale), int(10 * scale)), 0, 0, 360, COLOR_BALL_BGR, -1, cv2.LINE_AA)
                cv2.addWeighted(ov, 0.28, canvas, 0.72, 0, canvas)
                cv2.ellipse(canvas, (fx, fy), (int(20 * scale), int(9 * scale)), 0, 0, 360, COLOR_BALL_BGR, 3, cv2.LINE_AA)
            cv2.ellipse(canvas, (fx, fy), (int(14 * scale), int(6 * scale)), 0, 0, 360, col, 2, cv2.LINE_AA)

            # Crisp core contour outline (or clean corner brackets fallback)
            if len(player.contour_px) >= 3:
                pts = np.array(player.contour_px, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [pts], True, col, max(2, int(round(2 * scale))), cv2.LINE_AA)
            else:
                blen = max(6, int(round(9 * scale)))
                cv2.line(canvas, (x1, y1), (x1 + blen, y1), col, 2, cv2.LINE_AA)
                cv2.line(canvas, (x1, y1), (x1, y1 + blen), col, 2, cv2.LINE_AA)
                cv2.line(canvas, (x2, y1), (x2 - blen, y1), col, 2, cv2.LINE_AA)
                cv2.line(canvas, (x2, y1), (x2, y1 + blen), col, 2, cv2.LINE_AA)
                cv2.line(canvas, (x1, y2), (x1 + blen, y2), col, 2, cv2.LINE_AA)
                cv2.line(canvas, (x1, y2), (x1, y2 - blen), col, 2, cv2.LINE_AA)
                cv2.line(canvas, (x2, y2), (x2 - blen, y2), col, 2, cv2.LINE_AA)
                cv2.line(canvas, (x2, y2), (x2, y2 - blen), col, 2, cv2.LINE_AA)

            # Compact floating tag above head
            if player.role == "REF":
                tag = f"REF  {player.speed_kmh:.1f}"
            else:
                tag = f"#{player.track_id}  {player.speed_kmh:.1f} km/h  {player.live_rating:.1f}"
            tx = int(np.clip((x1 + x2) // 2, 48, w - 58))
            ty = int(np.clip(y1 - int(10 * scale), 86, h - 180))
            draw_unicode_text(
                canvas,
                tag,
                (tx, ty),
                font_size=max(9, int(round(10 * scale))),
                color_bgr=COLOR_WHITE_BGR,
                bg_color_bgr=COLOR_PL_NAVY_BGR,
                bg_alpha=0.76,
                bold=True,
                pad_x=4,
                pad_y=2,
                radius=4,
                anchor_center=True,
            )

    def _draw_ball_and_trail(
        self,
        canvas: np.ndarray,
        telemetry: FrameTelemetry,
        freeze_frame: bool,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        ball = telemetry.ball
        if ball.center_px is not None:
            cur_pt = (int(round(ball.center_px[0])), int(round(ball.center_px[1])))
            if not freeze_frame:
                if self.ball_trail:
                    prev = self.ball_trail[-1]
                    if math.hypot(cur_pt[0] - prev[0], cur_pt[1] - prev[1]) > 260:
                        self.ball_trail.clear()
                self.ball_trail.append(cur_pt)

        # Tapered glowing gold trail
        n = len(self.ball_trail)
        if n >= 2:
            ov = canvas.copy()
            for i in range(n - 1):
                t = (i + 1) / float(n)
                thick = max(1, int(round((1.2 + 4.5 * t) * scale)))
                cv2.line(ov, self.ball_trail[i], self.ball_trail[i + 1], COLOR_BALL_BGR, thick, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.58, canvas, 0.42, 0, canvas)

        if ball.center_px is not None:
            cx, cy = int(round(ball.center_px[0])), int(round(ball.center_px[1]))
            cv2.circle(canvas, (cx, cy), max(9, int(round(12 * scale))), COLOR_BALL_BGR, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), max(13, int(round(17 * scale))), _GOLD_ACCENT_BGR, 1, cv2.LINE_AA)

            pill_text = f"BALL {ball.speed_kmh:.1f} km/h | {ball.speed_mps:.1f} m/s | {ball.segment_distance_m:.1f}m"
            px = int(np.clip(cx, 128, w - 135))
            py = int(np.clip(cy - int(28 * scale), 92, h - 180))
            draw_unicode_text(
                canvas,
                pill_text,
                (px, py),
                font_size=max(10, int(round(11 * scale))),
                color_bgr=(20, 12, 22),
                bg_color_bgr=COLOR_BALL_BGR,
                bg_alpha=0.90,
                pad_x=7,
                pad_y=3,
                radius=5,
                anchor_center=True,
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
        h, w = canvas.shape[:2]
        pad_x = int(round(18 * scale))
        bar_y0 = int(round(10 * scale))
        bar_h = int(round(56 * scale))
        bar_y1 = bar_y0 + bar_h
        bar_x0, bar_x1 = pad_x, w - pad_x

        self._blend_rounded_rect(
            canvas,
            bar_x0,
            bar_y0,
            bar_x1,
            bar_y1,
            fill_bgr=COLOR_PL_NAVY_BGR,
            alpha=0.88,
            border_bgr=_BORDER_PURPLE_BGR,
            border_thickness=2,
            radius=10,
        )
        # Signature Premier League top accent strip
        cv2.line(canvas, (bar_x0 + 12, bar_y0 + 1), (bar_x1 - 12, bar_y0 + 1), COLOR_PL_PURPLE_BGR, 3, cv2.LINE_AA)

        team_a = self.team_names.get(0, "ARS")
        team_b = self.team_names.get(1, "MCI")
        xg_a, xg_b = telemetry.cumulative_xg
        sot_a, sot_b = telemetry.shots_on_target
        off_a, off_b = telemetry.shots_off_target
        poss_a, poss_b = telemetry.possession_pct

        # Team A badge + xG + Team B badge
        bx_cur = bar_x0 + int(12 * scale)
        badge_w = int(58 * scale)
        self._blend_rounded_rect(canvas, bx_cur, bar_y0 + 8, bx_cur + badge_w, bar_y1 - 8, COLOR_PL_PURPLE_BGR, 0.92, COLOR_TEAM_A_BGR, 2, 6)
        draw_unicode_text(canvas, team_a, (bx_cur + badge_w // 2, (bar_y0 + bar_y1) // 2), font_size=max(12, int(15 * scale)), color_bgr=COLOR_TEAM_A_BGR, anchor_center=True)
        bx_cur += badge_w + int(8 * scale)

        xg_w = int(122 * scale)
        draw_unicode_text(
            canvas,
            f"xG  {xg_a:.2f} - {xg_b:.2f}",
            (bx_cur + xg_w // 2, bar_y0 + int(19 * scale)),
            font_size=max(11, int(13 * scale)),
            color_bgr=COLOR_BALL_BGR,
            anchor_center=True,
        )
        draw_unicode_text(
            canvas,
            f"SOT {sot_a}-{sot_b}  |  OFF {off_a}-{off_b}",
            (bx_cur + xg_w // 2, bar_y0 + int(39 * scale)),
            font_size=max(9, int(10 * scale)),
            color_bgr=(215, 210, 225),
            bold=False,
            anchor_center=True,
        )
        bx_cur += xg_w + int(8 * scale)

        self._blend_rounded_rect(canvas, bx_cur, bar_y0 + 8, bx_cur + badge_w, bar_y1 - 8, COLOR_PL_PURPLE_BGR, 0.92, COLOR_TEAM_B_BGR, 2, 6)
        draw_unicode_text(canvas, team_b, (bx_cur + badge_w // 2, (bar_y0 + bar_y1) // 2), font_size=max(12, int(15 * scale)), color_bgr=COLOR_TEAM_B_BGR, anchor_center=True)
        bx_cur += badge_w + int(22 * scale)

        # Dual Possession % bar
        poss_w = int(200 * scale)
        py_mid = bar_y0 + int(37 * scale)
        bar_thick = max(8, int(10 * scale))
        draw_unicode_text(
            canvas,
            f"POSSESSION   {poss_a:.0f}% - {poss_b:.0f}%",
            (bx_cur + poss_w // 2, bar_y0 + int(18 * scale)),
            font_size=max(9, int(11 * scale)),
            color_bgr=COLOR_WHITE_BGR,
            anchor_center=True,
        )
        split_x = bx_cur + int(round(poss_w * np.clip(poss_a / 100.0, 0.05, 0.95)))
        cv2.rectangle(canvas, (bx_cur, py_mid - bar_thick // 2), (split_x, py_mid + bar_thick // 2), COLOR_TEAM_A_BGR, -1)
        cv2.rectangle(canvas, (split_x, py_mid - bar_thick // 2), (bx_cur + poss_w, py_mid + bar_thick // 2), COLOR_TEAM_B_BGR, -1)
        cv2.rectangle(canvas, (bx_cur, py_mid - bar_thick // 2), (bx_cur + poss_w, py_mid + bar_thick // 2), (240, 240, 245), 1)
        bx_cur += poss_w + int(24 * scale)

        # Live tactical line height, back-line width, and ball speed summary
        line_0 = telemetry.team_lines.get(0)
        line_1 = telemetry.team_lines.get(1)
        # Prefer defending Team 1 line height when present
        primary_line = line_1 or line_0
        lh_txt = f"{primary_line.line_height_m:.1f}m" if primary_line else "--"
        bw_txt = f"{primary_line.back_line_width_m:.1f}m" if primary_line else "--"
        ball_txt = f"{telemetry.ball.speed_mps:.1f} m/s | {telemetry.ball.speed_kmh:.1f} km/h"

        metrics_block = [
            ("LINE H", lh_txt, int(86 * scale)),
            ("BACK LINE W", bw_txt, int(102 * scale)),
            ("BALL SPEED", ball_txt, int(182 * scale)),
        ]
        for label, val, seg_w in metrics_block:
            if bx_cur + seg_w > bar_x1 - int(152 * scale):
                break
            draw_unicode_text(canvas, label, (bx_cur + seg_w // 2, bar_y0 + int(17 * scale)), font_size=max(9, int(10 * scale)), color_bgr=(190, 185, 210), bold=False, anchor_center=True)
            draw_unicode_text(canvas, val, (bx_cur + seg_w // 2, bar_y0 + int(37 * scale)), font_size=max(10, int(12 * scale)), color_bgr=COLOR_WHITE_BGR, anchor_center=True)
            bx_cur += seg_w + int(12 * scale)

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

        pill_w = int(128 * scale)
        px1 = bar_x1 - int(10 * scale)
        px0 = px1 - pill_w
        self._blend_rounded_rect(canvas, px0, bar_y0 + 11, px1, bar_y1 - 11, m_bg, 0.94, COLOR_WHITE_BGR, 1, 8)
        draw_unicode_text(canvas, m_label, ((px0 + px1) // 2, (bar_y0 + bar_y1) // 2), font_size=max(11, int(13 * scale)), color_bgr=m_fg, anchor_center=True)

        # Replay crimson/gold banner directly below scoreboard
        if telemetry.mode == "REPLAY_ANALYSIS" or freeze_frame or replay_banner:
            banner_txt = replay_banner or "TACTICAL REPLAY - ΑΝΑΛΥΣΗ ΦΑΣΗΣ"
            by0 = bar_y1 + int(8 * scale)
            by1 = by0 + int(34 * scale)
            bw = min(int(640 * scale), w - 80)
            bx0 = (w - bw) // 2
            bx1 = bx0 + bw
            self._blend_rounded_rect(canvas, bx0, by0, bx1, by1, (38, 16, 165), 0.90, COLOR_BALL_BGR, 2, 8)
            draw_unicode_text(
                canvas,
                banner_txt,
                ((bx0 + bx1) // 2, (by0 + by1) // 2),
                font_size=max(12, int(15 * scale)),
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
        mm_w = int(round(250 * scale))
        mm_h = int(round(162 * scale))
        x0 = (w - mm_w) // 2
        y1 = h - int(round(12 * scale))
        y0 = y1 - mm_h
        x1 = x0 + mm_w

        self._blend_rounded_rect(
            canvas,
            x0 - 5,
            y0 - 5,
            x1 + 5,
            y1 + 5,
            fill_bgr=COLOR_PL_NAVY_BGR,
            alpha=0.88,
            border_bgr=_BORDER_PURPLE_BGR,
            border_thickness=2,
            radius=10,
        )
        # Pitch turf background
        self._blend_rounded_rect(canvas, x0, y0, x1, y1, fill_bgr=(34, 86, 42), alpha=0.86, border_bgr=None, radius=6)

        def m2mm(xm: float, ym: float) -> tuple[int, int]:
            px = x0 + int(round(np.clip(xm / PITCH_LENGTH_M, 0.0, 1.0) * mm_w))
            py = y0 + int(round(np.clip(ym / PITCH_WIDTH_M, 0.0, 1.0) * mm_h))
            return px, py

        lcol = (220, 232, 222)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), lcol, 1, cv2.LINE_AA)
        cv2.line(canvas, m2mm(PITCH_LENGTH_M / 2.0, 0.0), m2mm(PITCH_LENGTH_M / 2.0, PITCH_WIDTH_M), lcol, 1, cv2.LINE_AA)
        cc_r = int(round(9.15 / PITCH_LENGTH_M * mm_w))
        cv2.circle(canvas, m2mm(PITCH_LENGTH_M / 2.0, GOAL_CENTER_Y_M), cc_r, lcol, 1, cv2.LINE_AA)
        # Penalty boxes & 6-yard boxes
        cv2.rectangle(canvas, m2mm(0.0, PENALTY_BOX_Y_MIN_M), m2mm(PENALTY_BOX_LENGTH_M, PENALTY_BOX_Y_MAX_M), lcol, 1)
        cv2.rectangle(canvas, m2mm(PITCH_LENGTH_M - PENALTY_BOX_LENGTH_M, PENALTY_BOX_Y_MIN_M), m2mm(PITCH_LENGTH_M, PENALTY_BOX_Y_MAX_M), lcol, 1)
        cv2.rectangle(canvas, m2mm(0.0, SIX_YARD_Y_MIN_M), m2mm(SIX_YARD_LENGTH_M, SIX_YARD_Y_MAX_M), lcol, 1)
        cv2.rectangle(canvas, m2mm(PITCH_LENGTH_M - SIX_YARD_LENGTH_M, SIX_YARD_Y_MIN_M), m2mm(PITCH_LENGTH_M, SIX_YARD_Y_MAX_M), lcol, 1)
        # Penalty spots
        cv2.circle(canvas, m2mm(PENALTY_SPOT_M, GOAL_CENTER_Y_M), 2, lcol, -1)
        cv2.circle(canvas, m2mm(PITCH_LENGTH_M - PENALTY_SPOT_M, GOAL_CENTER_Y_M), 2, lcol, -1)
        # Goal bars
        cv2.line(canvas, m2mm(0.0, GOAL_Y_MIN_M), m2mm(0.0, GOAL_Y_MAX_M), COLOR_WHITE_BGR, 2)
        cv2.line(canvas, m2mm(PITCH_LENGTH_M, GOAL_Y_MIN_M), m2mm(PITCH_LENGTH_M, GOAL_Y_MAX_M), COLOR_WHITE_BGR, 2)

        # Shot cone on minimap
        if telemetry.active_shot is not None:
            s = telemetry.active_shot
            tri = np.array(
                [m2mm(*s.origin_m), m2mm(s.target_goal_x_m, GOAL_Y_MIN_M), m2mm(s.target_goal_x_m, GOAL_Y_MAX_M)],
                np.int32,
            )
            ov = canvas.copy()
            cv2.fillPoly(ov, [tri], COLOR_BALL_BGR if s.on_target else COLOR_ALERT_RED_BGR, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.38, canvas, 0.62, 0, canvas)

        # Set-piece gaps & 9.15m ring on minimap
        if telemetry.active_set_piece is not None:
            sp = telemetry.active_set_piece
            for gap in sp.defensive_gaps:
                cm = gap.get("centroid_m") or gap.get("center_m") or gap.get("xy_m")
                if cm is not None:
                    area = float(gap.get("area_m2", 10.0))
                    rad_px = max(6, int(round(math.sqrt(max(area, 4.0) / math.pi) / PITCH_LENGTH_M * mm_w * 1.1)))
                    ov = canvas.copy()
                    cv2.circle(ov, m2mm(cm[0], cm[1]), rad_px, COLOR_ALERT_RED_BGR, -1, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.45, canvas, 0.55, 0, canvas)
            if sp.set_piece_type == "FOUL_FREE_KICK" or sp.wall_distance_m is not None:
                c_ok = bool(sp.wall_compliant_915m)
                r915 = int(round(FREE_KICK_WALL_MIN_M / PITCH_LENGTH_M * mm_w))
                cv2.circle(canvas, m2mm(*sp.ball_xy_m), r915, COLOR_OK_GREEN_BGR if c_ok else COLOR_ALERT_RED_BGR, 1, cv2.LINE_AA)

        # Defensive back-line segments
        for tid, line in telemetry.team_lines.items():
            if len(line.defender_points_m) < 2:
                continue
            pts = sorted(line.defender_points_m, key=lambda pt: pt[1])
            col = self._team_color(tid)
            for i in range(len(pts) - 1):
                g = line.adjacent_gaps_m[i] if i < len(line.adjacent_gaps_m) else math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                scol = COLOR_ALERT_RED_BGR if g > DEFENSIVE_GAP_THRESHOLD_M else col
                cv2.line(canvas, m2mm(*pts[i]), m2mm(*pts[i + 1]), scol, 2, cv2.LINE_AA)

        # Player dots
        for p in telemetry.players:
            px, py = m2mm(*p.pitch_xy_m)
            col = self._team_color(p.team_id)
            r = max(3, int(round(4 * scale)))
            if p.has_ball:
                cv2.circle(canvas, (px, py), r + 3, COLOR_BALL_BGR, 2, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), r, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), r, (18, 12, 22), 1, cv2.LINE_AA)

        # Ball gold dot
        if telemetry.ball.pitch_xy_m is not None:
            bpx, bpy = m2mm(*telemetry.ball.pitch_xy_m)
            cv2.circle(canvas, (bpx, bpy), max(3, int(round(3.5 * scale))), COLOR_BALL_BGR, -1, cv2.LINE_AA)
            cv2.circle(canvas, (bpx, bpy), max(4, int(round(4.5 * scale))), (15, 15, 15), 1, cv2.LINE_AA)

    def _draw_shot_card(
        self,
        canvas: np.ndarray,
        shot: ShotEvent,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        cw = int(round(332 * scale))
        ch = int(round(176 * scale))
        x1 = w - int(round(18 * scale))
        x0 = x1 - cw
        y1 = h - int(round(16 * scale))
        y0 = y1 - ch

        self._blend_rounded_rect(canvas, x0, y0, x1, y1, COLOR_PL_NAVY_BGR, 0.90, _GOLD_ACCENT_BGR, 2, 10)
        cv2.line(canvas, (x0 + 10, y0 + 2), (x1 - 10, y0 + 2), COLOR_BALL_BGR, 3, cv2.LINE_AA)

        draw_unicode_text(
            canvas,
            f"SHOT #{shot.shot_id} TELEMETRY",
            (x0 + int(14 * scale), y0 + int(12 * scale)),
            font_size=max(11, int(13 * scale)),
            color_bgr=COLOR_BALL_BGR,
            bold=True,
        )
        badge_txt = "ΕΝΤΟΣ ΕΣΤΙΑΣ" if shot.on_target else "ΕΚΤΟΣ ΕΣΤΙΑΣ"
        badge_bg = COLOR_OK_GREEN_BGR if shot.on_target else COLOR_ALERT_RED_BGR
        draw_unicode_text(
            canvas,
            badge_txt,
            (x1 - int(66 * scale), y0 + int(20 * scale)),
            font_size=max(9, int(10 * scale)),
            color_bgr=(15, 22, 18) if shot.on_target else COLOR_WHITE_BGR,
            bg_color_bgr=badge_bg,
            bg_alpha=0.92,
            pad_x=6,
            pad_y=2,
            radius=4,
            anchor_center=True,
        )

        body = (
            f"SHOT SPEED: {shot.shot_speed_kmh:.1f} km/h\n"
            f"DISTANCE: {shot.distance_m:.1f} m\n"
            f"GOAL ANGLE: {shot.goal_angle_deg:.1f}°\n"
            f"CLOSEST DEFENDER: {shot.closest_defender_m:.1f} m\n"
            f"xG: {shot.xg:.2f}   |   IN CONE: {shot.defenders_in_cone}"
        )
        draw_unicode_text(
            canvas,
            body,
            (x0 + int(14 * scale), y0 + int(42 * scale)),
            font_size=max(11, int(13 * scale)),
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
        cw = int(round(344 * scale))
        ch = int(round(176 * scale))
        x1 = w - int(round(18 * scale))
        x0 = x1 - cw
        y1 = h - int(round(16 * scale))
        y0 = y1 - ch

        is_foul = sp.set_piece_type == "FOUL_FREE_KICK"
        accent = (40, 110, 255) if is_foul else _AMBER_BGR
        header = "ΦΑΟΥΛ - ΤΑΚΤΙΚΗ ΑΝΑΛΥΣΗ" if is_foul else "ΚΟΡΝΕΡ - ΤΑΚΤΙΚΗ ΑΝΑΛΥΣΗ"

        self._blend_rounded_rect(canvas, x0, y0, x1, y1, COLOR_PL_NAVY_BGR, 0.90, accent, 2, 10)
        cv2.line(canvas, (x0 + 10, y0 + 2), (x1 - 10, y0 + 2), accent, 3, cv2.LINE_AA)

        draw_unicode_text(
            canvas,
            header,
            (x0 + int(14 * scale), y0 + int(12 * scale)),
            font_size=max(11, int(13 * scale)),
            color_bgr=accent,
            bold=True,
        )

        lines = [
            f"ΕΚΤΕΛΕΣΤΗΣ: #{sp.taker_id if sp.taker_id is not None else '-'}   |   ΑΠΟΣΤΑΣΗ: {sp.ball_to_goal_m:.1f} m",
        ]
        if is_foul and sp.wall_distance_m is not None:
            ok_txt = "OK" if sp.wall_compliant_915m else "ΠΑΡΑΒΑΣΗ <9.15m"
            lines.append(f"ΤΕΙΧΟΣ: {sp.wall_distance_m:.1f}m ({ok_txt})")
        if sp.defensive_gaps:
            max_area = max(float(g.get("area_m2", 0.0)) for g in sp.defensive_gaps)
            lines.append(f"ΑΜΥΝΤΙΚΑ ΚΕΝΑ: {len(sp.defensive_gaps)} (max {max_area:.1f} m²)")
        else:
            lines.append("ΑΜΥΝΤΙΚΑ ΚΕΝΑ: 0")
        lines.append(f"ΑΜΑΡΚΑΡΙΣΤΟΙ: {len(sp.unmarked_attackers)}   |   ΕΚΤΟΣ ΘΕΣΗΣ: {len(sp.out_of_position_defenders)}")

        draw_unicode_text(
            canvas,
            "\n".join(lines),
            (x0 + int(14 * scale), y0 + int(42 * scale)),
            font_size=max(10, int(12 * scale)),
            color_bgr=COLOR_WHITE_BGR,
            bold=True,
        )

    def _draw_greek_coach_card(
        self,
        canvas: np.ndarray,
        mistakes: list[TacticalMistake],
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        cw = int(round(360 * scale))
        shown = mistakes[:3]
        est_h = int(round((54 + max(1, len(shown)) * 52) * scale))
        ch = min(est_h, int(round(220 * scale)))
        x0 = int(round(18 * scale))
        y1 = h - int(round(16 * scale))
        y0 = y1 - ch

        self._blend_rounded_rect(canvas, x0, y0, x0 + cw, y1, (28, 12, 48), 0.92, COLOR_ALERT_RED_BGR, 2, 10)
        cv2.line(canvas, (x0 + 10, y0 + 2), (x0 + cw - 10, y0 + 2), COLOR_BALL_BGR, 3, cv2.LINE_AA)

        draw_unicode_text(
            canvas,
            "ΤΑΚΤΙΚΗ ΔΙΑΓΝΩΣΗ ΦΑΣΗΣ",
            (x0 + int(12 * scale), y0 + int(10 * scale)),
            font_size=max(11, int(13 * scale)),
            color_bgr=COLOR_BALL_BGR,
            bold=True,
        )

        cur_y = y0 + int(36 * scale)
        if not shown:
            draw_unicode_text(
                canvas,
                "Δεν εντοπίστηκαν σοβαρά αμυντικά λάθη.",
                (x0 + int(12 * scale), cur_y),
                font_size=max(10, int(12 * scale)),
                color_bgr=COLOR_WHITE_BGR,
                bold=False,
            )
            return

        for m in shown:
            draw_unicode_text(
                canvas,
                f"• {m.title_gr}",
                (x0 + int(12 * scale), cur_y),
                font_size=max(10, int(11 * scale)),
                color_bgr=COLOR_ALERT_RED_BGR,
                bold=True,
            )
            cur_y += int(18 * scale)
            wrapped = self._wrap_text(m.description_gr, max_chars=48)
            draw_unicode_text(
                canvas,
                wrapped,
                (x0 + int(18 * scale), cur_y),
                font_size=max(9, int(10 * scale)),
                color_bgr=(238, 236, 245),
                bold=False,
            )
            cur_y += int((14 * max(1, len(wrapped.splitlines())) + 10) * scale)
            if cur_y > y1 - 16:
                break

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
            # Slightly dim pitch so telestration vectors and rings pop vividly
            canvas = cv2.convertScaleAbs(canvas, alpha=0.78, beta=0)

        # 1. Projected defensive line heights & back-line widths
        self._draw_defensive_lines(canvas, telemetry, homography, scale)

        # 2. Mode-specific pitch overlays
        if telemetry.active_shot is not None:
            self._draw_shot_overlay(canvas, telemetry.active_shot, homography, scale)
        if telemetry.active_set_piece is not None:
            self._draw_set_piece_overlay(canvas, telemetry.active_set_piece, telemetry.players, homography, scale)

        # 3. Replay telestration error vectors & spotlights
        replay_mistakes: list[TacticalMistake] = []
        if telemetry.active_shot and telemetry.active_shot.mistakes:
            replay_mistakes.extend(telemetry.active_shot.mistakes)
        if telemetry.active_set_piece and telemetry.active_set_piece.mistakes:
            replay_mistakes.extend(telemetry.active_set_piece.mistakes)
        if is_replay and replay_mistakes:
            self._draw_replay_telestration(canvas, replay_mistakes, telemetry.players, homography, scale)

        # 4. Inter-player pressing links
        self._draw_pressing_links(canvas, telemetry, homography, scale)

        # 5. Glowing player silhouette contours, rings, and compact tags
        self._draw_players(canvas, telemetry, scale)

        # 6. Ball vector trail and floating speed/distance pill
        self._draw_ball_and_trail(canvas, telemetry, freeze_frame=freeze_frame, scale=scale)

        # 7. Broadcast scoreboard & telemetry bar
        self._draw_top_scoreboard(canvas, telemetry, replay_banner=replay_banner, freeze_frame=freeze_frame, scale=scale)

        # 8. Bottom-center 2D tactical radar minimap
        self._draw_minimap(canvas, telemetry, scale)

        # 9. Mode-specific side cards
        if telemetry.active_shot is not None:
            self._draw_shot_card(canvas, telemetry.active_shot, scale)
        elif telemetry.active_set_piece is not None:
            self._draw_set_piece_card(canvas, telemetry.active_set_piece, scale)

        if is_replay:
            self._draw_greek_coach_card(canvas, replay_mistakes, scale)

        return canvas
