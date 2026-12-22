"""Synthetic broadcast-perspective Premier League 4-phase showcase generator.

Produces a 1280x720 (25 FPS, 400 frames = 16s) H.264 showcase clip plus an exact
camera calibration & ground-truth sidecar JSON for deterministic verification of
Open Play Build-Up, Through-Ball & Shot, Direct Free-Kick (<9.15m wall), and
Corner Kick (central gap + unmarked far-post attacker).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import (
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
from src.utils_io import H264VideoWriter

FRAME_W = 1280
FRAME_H = 720
FPS = 25.0
TOTAL_FRAMES = 400

# Visible pitch region correspondences (meters -> broadcast pixel coordinates)
# Slight elevated TV pan-right angle capturing X in [20, 105], Y in [0, 68].
CALIB_DST_M: list[tuple[float, float]] = [
    (20.0, 0.0),
    (105.0, 0.0),
    (105.0, PITCH_WIDTH_M),
    (20.0, PITCH_WIDTH_M),
    (PITCH_LENGTH_M - PENALTY_BOX_LENGTH_M, PENALTY_BOX_Y_MIN_M),
    (PITCH_LENGTH_M, PENALTY_BOX_Y_MIN_M),
    (PITCH_LENGTH_M, PENALTY_BOX_Y_MAX_M),
    (PITCH_LENGTH_M - PENALTY_BOX_LENGTH_M, PENALTY_BOX_Y_MAX_M),
]

# Base 4 corner correspondences defining the perspective projection
_CORNER_DST = np.array(
    [
        [20.0, 0.0],
        [105.0, 0.0],
        [105.0, PITCH_WIDTH_M],
        [20.0, PITCH_WIDTH_M],
    ],
    dtype=np.float64,
)
_CORNER_SRC = np.array(
    [
        [130.0, 162.0],
        [1060.0, 150.0],
        [1238.0, 622.0],
        [42.0, 646.0],
    ],
    dtype=np.float64,
)

# Visual team kit palette (BGR) - chosen for strong hue separation from green grass
KIT_PALETTE: dict[tuple[int, str], dict[str, tuple[int, int, int]]] = {
    (0, "PLAYER"): {
        "jersey": (34, 28, 210),     # Arsenal crimson red
        "sleeve": (240, 240, 245),   # White sleeves
        "shorts": (236, 236, 240),   # White shorts
        "socks": (38, 32, 195),      # Red socks
    },
    (0, "GK"): {
        "jersey": (20, 128, 255),    # Bright orange GK (avoids green grass mask)
        "sleeve": (15, 108, 230),
        "shorts": (35, 35, 42),
        "socks": (25, 120, 240),
    },
    (1, "PLAYER"): {
        "jersey": (240, 185, 92),    # Man City sky blue
        "sleeve": (245, 198, 112),
        "shorts": (245, 245, 248),   # White shorts
        "socks": (92, 52, 28),       # Navy socks
    },
    (1, "GK"): {
        "jersey": (195, 50, 215),    # Bright magenta/violet GK
        "sleeve": (175, 40, 195),
        "shorts": (30, 28, 38),
        "socks": (175, 40, 195),
    },
    (2, "REF"): {
        "jersey": (40, 222, 250),    # Vivid yellow referee
        "sleeve": (35, 200, 230),
        "shorts": (25, 25, 30),
        "socks": (25, 25, 30),
    },
}

# Player roster metadata (globally unique track_ids)
ROSTER: list[dict[str, Any]] = [
    # Arsenal (team 0, attacking right goal X=105)
    {"track_id": 1, "team_id": 0, "role": "GK", "jersey": 1},
    {"track_id": 2, "team_id": 0, "role": "PLAYER", "jersey": 2},
    {"track_id": 4, "team_id": 0, "role": "PLAYER", "jersey": 4},
    {"track_id": 5, "team_id": 0, "role": "PLAYER", "jersey": 6},
    {"track_id": 3, "team_id": 0, "role": "PLAYER", "jersey": 3},
    {"track_id": 6, "team_id": 0, "role": "PLAYER", "jersey": 41},
    {"track_id": 8, "team_id": 0, "role": "PLAYER", "jersey": 8},
    {"track_id": 7, "team_id": 0, "role": "PLAYER", "jersey": 7},
    {"track_id": 10, "team_id": 0, "role": "PLAYER", "jersey": 10},
    {"track_id": 11, "team_id": 0, "role": "PLAYER", "jersey": 11},
    {"track_id": 9, "team_id": 0, "role": "PLAYER", "jersey": 9},
    # Man City (team 1, defending right goal X=105)
    {"track_id": 21, "team_id": 1, "role": "GK", "jersey": 31},
    {"track_id": 22, "team_id": 1, "role": "PLAYER", "jersey": 2},
    {"track_id": 24, "team_id": 1, "role": "PLAYER", "jersey": 5},
    {"track_id": 25, "team_id": 1, "role": "PLAYER", "jersey": 3},
    {"track_id": 23, "team_id": 1, "role": "PLAYER", "jersey": 24},
    {"track_id": 26, "team_id": 1, "role": "PLAYER", "jersey": 16},
    {"track_id": 28, "team_id": 1, "role": "PLAYER", "jersey": 8},
    {"track_id": 27, "team_id": 1, "role": "PLAYER", "jersey": 20},
    {"track_id": 30, "team_id": 1, "role": "PLAYER", "jersey": 17},
    {"track_id": 31, "team_id": 1, "role": "PLAYER", "jersey": 47},
    {"track_id": 29, "team_id": 1, "role": "PLAYER", "jersey": 9},
    # Referee (team 2)
    {"track_id": 99, "team_id": 2, "role": "REF", "jersey": 0},
]

_ROSTER_MAP = {p["track_id"]: p for p in ROSTER}

# Phase definitions (inclusive ranges)
PHASES = [
    {"name": "OPEN_PLAY", "start_frame": 0, "end_frame": 115, "label": "Open Play Build-Up"},
    {"name": "SHOT_THROUGH_BALL", "start_frame": 116, "end_frame": 200, "label": "Through-Ball & Shot"},
    {"name": "FOUL_FREE_KICK", "start_frame": 201, "end_frame": 295, "label": "Direct Free-Kick (<9.15m Wall)"},
    {"name": "CORNER", "start_frame": 296, "end_frame": 399, "label": "Corner Kick (Gap + Unmarked)"},
]


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _eval_track(
    keyframes: list[tuple[int, float, float]],
    frame_idx: int,
    ease: bool = True,
) -> tuple[float, float]:
    """Evaluate a piecewise trajectory defined by sorted (frame, x_m, y_m) tuples."""
    if frame_idx <= keyframes[0][0]:
        return keyframes[0][1], keyframes[0][2]
    if frame_idx >= keyframes[-1][0]:
        return keyframes[-1][1], keyframes[-1][2]
    for i in range(len(keyframes) - 1):
        f0, x0, y0 = keyframes[i]
        f1, x1, y1 = keyframes[i + 1]
        if f0 <= frame_idx <= f1:
            span = max(1, f1 - f0)
            u = (frame_idx - f0) / span
            if ease:
                u = _smoothstep(u)
            return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
    return keyframes[-1][1], keyframes[-1][2]


def _project_pt(H_m2px: np.ndarray, xy_m: tuple[float, float]) -> tuple[float, float]:
    v = np.array([xy_m[0], xy_m[1], 1.0], dtype=np.float64)
    p = H_m2px @ v
    return float(p[0] / p[2]), float(p[1] / p[2])


def _project_poly(H_m2px: np.ndarray, pts_m: list[tuple[float, float]]) -> np.ndarray:
    arr = np.array([_project_pt(H_m2px, pt) for pt in pts_m], dtype=np.int32)
    return arr.reshape((-1, 1, 2))


def _player_scale_from_y(foot_y_px: float) -> float:
    """Natural broadcast perspective scaling factor (0.68 far touchline -> 1.18 near)."""
    u = np.clip((foot_y_px - 150.0) / 480.0, 0.0, 1.0)
    return float(0.68 + 0.50 * u)


def _draw_mowed_pitch_bg(H_m2px: np.ndarray) -> np.ndarray:
    """Pre-render realistic stadium backdrop, mowed grass stripes, and crisp FIFA lines."""
    canvas = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)

    # 1. Stadium dark night sky / tiered stands backdrop
    for row in range(FRAME_H):
        t = row / float(FRAME_H - 1)
        if row < 155:
            # Deep PL twilight stadium gradient
            b = int(38 + 20 * t)
            g = int(16 + 18 * t)
            r = int(28 + 14 * t)
        else:
            # Outer pitch surround turf
            b = int(30 + 10 * t)
            g = int(78 - 10 * t)
            r = int(22 + 8 * t)
        canvas[row, :] = (b, g, r)

    # Subtle crowd / stadium seating bokeh bands above the pitch
    rng = np.random.default_rng(42)
    for tier_y, h_band, alpha in [(82, 22, 0.35), (108, 20, 0.45), (132, 18, 0.6)]:
        cv2.rectangle(canvas, (0, tier_y), (FRAME_W, tier_y + h_band), (48, 28, 36), -1)
        for _ in range(210):
            cx = int(rng.integers(0, FRAME_W))
            cy = int(rng.integers(tier_y + 2, tier_y + h_band - 2))
            shade = int(rng.integers(65, 165))
            if rng.random() < 0.25:
                col = (shade // 2, shade // 2, min(255, shade + 40))  # crimson crowd flecks
            elif rng.random() < 0.45:
                col = (min(255, shade + 35), shade, shade // 2)  # sky-blue flecks
            else:
                col = (shade, int(shade * 0.9), int(shade * 0.85))
            cv2.circle(canvas, (cx, cy), 2, col, -1)
        # Subtle floodlight wash
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, tier_y), (FRAME_W, tier_y + h_band), (26, 12, 22), -1)
        cv2.addWeighted(overlay, 1.0 - alpha, canvas, alpha, 0, canvas)

    # Stadium LED ad-boards along top touchline
    ad_pts = _project_poly(H_m2px, [(14.0, -2.5), (108.0, -2.5), (108.0, -0.6), (14.0, -0.6)])
    cv2.fillPoly(canvas, [ad_pts], (56, 14, 52))
    # Colorful broadcast LED panels
    ad_colors = [(165, 25, 120), (225, 185, 20), (60, 42, 195), (48, 205, 120), (140, 20, 88)]
    for i, x0 in enumerate(range(16, 106, 6)):
        x1 = min(107, x0 + 5.6)
        panel = _project_poly(H_m2px, [(x0, -2.35), (x1, -2.35), (x1, -0.8), (x0, -0.8)])
        cv2.fillPoly(canvas, [panel], ad_colors[i % len(ad_colors)])
        cv2.polylines(canvas, [panel], True, (22, 10, 22), 1, cv2.LINE_AA)

    # 2. Outer green pitch apron
    apron = _project_poly(H_m2px, [(14.0, -0.6), (111.0, -0.6), (111.0, 72.0), (14.0, 72.0)])
    cv2.fillPoly(canvas, [apron], (36, 92, 34))

    # 3. Mowed alternating grass stripes inside field of play
    stripe_w = 5.25  # 20 stripes across 105m
    x = 15.75
    idx = 0
    while x < PITCH_LENGTH_M - 1e-3:
        x_next = min(PITCH_LENGTH_M, x + stripe_w)
        col = (44, 122, 46) if (idx % 2 == 0) else (54, 138, 56)
        quad = _project_poly(H_m2px, [(x, 0.0), (x_next, 0.0), (x_next, PITCH_WIDTH_M), (x, PITCH_WIDTH_M)])
        cv2.fillPoly(canvas, [quad], col)
        x = x_next
        idx += 1

    # Subtle stadium floodlight radial sheen centered on penalty area/midfield
    yy, xx = np.mgrid[0:FRAME_H, 0:FRAME_W].astype(np.float32)
    dx = (xx - 720.0) / 560.0
    dy = (yy - 360.0) / 310.0
    sheen = np.clip(1.0 - 0.22 * (dx * dx + dy * dy), 0.78, 1.04)
    # Apply only below stadium wall
    canvas[150:, :, :] = np.clip(
        canvas[150:, :, :].astype(np.float32) * sheen[150:, :, None], 0, 255
    ).astype(np.uint8)

    # 4. Crisp white FIFA pitch lines
    line_col = (242, 246, 242)

    def draw_seg(p1: tuple[float, float], p2: tuple[float, float], thick: int = 2) -> None:
        a = _project_pt(H_m2px, p1)
        b = _project_pt(H_m2px, p2)
        cv2.line(canvas, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))), line_col, thick, cv2.LINE_AA)

    def draw_rect_m(x0: float, y0: float, x1: float, y1: float, thick: int = 2) -> None:
        draw_seg((x0, y0), (x1, y0), thick)
        draw_seg((x1, y0), (x1, y1), thick)
        draw_seg((x1, y1), (x0, y1), thick)
        draw_seg((x0, y1), (x0, y0), thick)

    # Touchlines & right goal line
    draw_seg((15.0, 0.0), (PITCH_LENGTH_M, 0.0), 3)
    draw_seg((15.0, PITCH_WIDTH_M), (PITCH_LENGTH_M, PITCH_WIDTH_M), 3)
    draw_seg((PITCH_LENGTH_M, 0.0), (PITCH_LENGTH_M, PITCH_WIDTH_M), 3)

    # Halfway line + center circle + spot
    mid_x = PITCH_LENGTH_M / 2.0  # 52.5
    draw_seg((mid_x, 0.0), (mid_x, PITCH_WIDTH_M), 2)
    cc_pts = [
        (mid_x + 9.15 * math.cos(a), GOAL_CENTER_Y_M + 9.15 * math.sin(a))
        for a in np.linspace(0.0, 2.0 * math.pi, 72)
    ]
    cv2.polylines(canvas, [_project_poly(H_m2px, cc_pts)], True, line_col, 2, cv2.LINE_AA)
    cs = _project_pt(H_m2px, (mid_x, GOAL_CENTER_Y_M))
    cv2.circle(canvas, (int(cs[0]), int(cs[1])), 4, line_col, -1, cv2.LINE_AA)

    # Right penalty box, 6-yard box, penalty spot, penalty arc
    pb_x = PITCH_LENGTH_M - PENALTY_BOX_LENGTH_M  # 88.5
    sy_x = PITCH_LENGTH_M - SIX_YARD_LENGTH_M     # 99.5
    ps_x = PITCH_LENGTH_M - PENALTY_SPOT_M        # 94.0
    draw_rect_m(pb_x, PENALTY_BOX_Y_MIN_M, PITCH_LENGTH_M, PENALTY_BOX_Y_MAX_M, 2)
    draw_rect_m(sy_x, SIX_YARD_Y_MIN_M, PITCH_LENGTH_M, SIX_YARD_Y_MAX_M, 2)

    ps_px = _project_pt(H_m2px, (ps_x, GOAL_CENTER_Y_M))
    cv2.circle(canvas, (int(ps_px[0]), int(ps_px[1])), 4, line_col, -1, cv2.LINE_AA)

    # Penalty arc (outside box x <= 88.5)
    cos_a = (ps_x - pb_x) / 9.15  # 5.5 / 9.15
    half_ang = math.acos(cos_a)
    arc_pts = [
        (ps_x + 9.15 * math.cos(math.pi + a), GOAL_CENTER_Y_M + 9.15 * math.sin(math.pi + a))
        for a in np.linspace(-half_ang, half_ang, 36)
    ]
    cv2.polylines(canvas, [_project_poly(H_m2px, arc_pts)], False, line_col, 2, cv2.LINE_AA)

    # Corner arcs (radius 1.0m) on right corners
    c_top = [(PITCH_LENGTH_M + math.cos(a), math.sin(a)) for a in np.linspace(math.pi / 2.0, math.pi, 16)]
    c_bot = [
        (PITCH_LENGTH_M + math.cos(a), PITCH_WIDTH_M + math.sin(a))
        for a in np.linspace(math.pi, 1.5 * math.pi, 16)
    ]
    cv2.polylines(canvas, [_project_poly(H_m2px, c_top)], False, line_col, 2, cv2.LINE_AA)
    cv2.polylines(canvas, [_project_poly(H_m2px, c_bot)], False, line_col, 2, cv2.LINE_AA)

    # Corner flag pole at (105, 0)
    cf = _project_pt(H_m2px, (PITCH_LENGTH_M, 0.0))
    cfx, cfy = int(round(cf[0])), int(round(cf[1]))
    cv2.line(canvas, (cfx, cfy), (cfx, cfy - 18), (245, 245, 245), 2, cv2.LINE_AA)
    cv2.fillPoly(canvas, [np.array([[cfx, cfy - 18], [cfx + 11, cfy - 14], [cfx, cfy - 10]], np.int32)], (25, 210, 255))

    # Goal back floor shadow + back net frame
    goal_depth_m = 2.2
    gx_back = PITCH_LENGTH_M + goal_depth_m
    g_shadow = _project_poly(
        H_m2px,
        [(PITCH_LENGTH_M, GOAL_Y_MIN_M), (gx_back, GOAL_Y_MIN_M), (gx_back, GOAL_Y_MAX_M), (PITCH_LENGTH_M, GOAL_Y_MAX_M)],
    )
    ov = canvas.copy()
    cv2.fillPoly(ov, [g_shadow], (22, 48, 22))
    cv2.addWeighted(ov, 0.55, canvas, 0.45, 0, canvas)

    return canvas


def _draw_goal_3d(canvas: np.ndarray, H_m2px: np.ndarray) -> None:
    """Draw realistic 3D goalposts, crossbar, and translucent mesh netting."""
    goal_h_px = 40
    gx_front = PITCH_LENGTH_M
    gx_back = PITCH_LENGTH_M + 2.25

    fl_b = _project_pt(H_m2px, (gx_front, GOAL_Y_MIN_M))
    fr_b = _project_pt(H_m2px, (gx_front, GOAL_Y_MAX_M))
    bl_b = _project_pt(H_m2px, (gx_back, GOAL_Y_MIN_M))
    br_b = _project_pt(H_m2px, (gx_back, GOAL_Y_MAX_M))

    fl_t = (fl_b[0], fl_b[1] - goal_h_px)
    fr_t = (fr_b[0], fr_b[1] - int(goal_h_px * 1.06))
    bl_t = (bl_b[0], bl_b[1] - int(goal_h_px * 0.94))
    br_t = (br_b[0], br_b[1] - int(goal_h_px * 0.99))

    def i_pt(pt: tuple[float, float]) -> tuple[int, int]:
        return int(round(pt[0])), int(round(pt[1]))

    # Translucent net mesh
    net = canvas.copy()
    back_face = np.array([i_pt(bl_b), i_pt(br_b), i_pt(br_t), i_pt(bl_t)], np.int32)
    top_face = np.array([i_pt(fl_t), i_pt(fr_t), i_pt(br_t), i_pt(bl_t)], np.int32)
    cv2.fillPoly(net, [back_face], (210, 218, 215))
    cv2.fillPoly(net, [top_face], (200, 210, 208))

    # Mesh grid lines on back face and top roof
    for k in range(1, 9):
        u = k / 9.0
        # Back vertical lines
        p_bot = (bl_b[0] + (br_b[0] - bl_b[0]) * u, bl_b[1] + (br_b[1] - bl_b[1]) * u)
        p_top = (bl_t[0] + (br_t[0] - bl_t[0]) * u, bl_t[1] + (br_t[1] - bl_t[1]) * u)
        cv2.line(net, i_pt(p_bot), i_pt(p_top), (235, 240, 240), 1, cv2.LINE_AA)
        # Roof lines front-to-back
        pf = (fl_t[0] + (fr_t[0] - fl_t[0]) * u, fl_t[1] + (fr_t[1] - fl_t[1]) * u)
        cv2.line(net, i_pt(pf), i_pt(p_top), (230, 236, 236), 1, cv2.LINE_AA)
    for k in range(1, 6):
        v = k / 6.0
        p1 = (bl_b[0] + (bl_t[0] - bl_b[0]) * v, bl_b[1] + (bl_t[1] - bl_b[1]) * v)
        p2 = (br_b[0] + (br_t[0] - br_b[0]) * v, br_b[1] + (br_t[1] - br_b[1]) * v)
        cv2.line(net, i_pt(p1), i_pt(p2), (235, 240, 240), 1, cv2.LINE_AA)

    cv2.addWeighted(net, 0.34, canvas, 0.66, 0, canvas)

    # White solid back stanchions
    cv2.line(canvas, i_pt(bl_b), i_pt(bl_t), (200, 206, 206), 2, cv2.LINE_AA)
    cv2.line(canvas, i_pt(br_b), i_pt(br_t), (200, 206, 206), 2, cv2.LINE_AA)
    cv2.line(canvas, i_pt(bl_t), i_pt(br_t), (210, 214, 214), 2, cv2.LINE_AA)
    cv2.line(canvas, i_pt(fl_t), i_pt(bl_t), (218, 222, 222), 2, cv2.LINE_AA)
    cv2.line(canvas, i_pt(fr_t), i_pt(br_t), (218, 222, 222), 2, cv2.LINE_AA)

    # Crisp white foreground goalposts + crossbar
    post_col = (252, 252, 252)
    cv2.line(canvas, i_pt(fl_b), i_pt(fl_t), post_col, 4, cv2.LINE_AA)
    cv2.line(canvas, i_pt(fr_b), i_pt(fr_t), post_col, 4, cv2.LINE_AA)
    cv2.line(canvas, i_pt(fl_t), i_pt(fr_t), post_col, 4, cv2.LINE_AA)


def _draw_player_sprite(
    canvas: np.ndarray,
    foot_px: tuple[float, float],
    team_id: int,
    role: str,
    speed_mps: float,
    stride_phase: float,
    jersey_number: int | None = None,
) -> tuple[float, float, float, float]:
    """Draw a human-proportioned shaded football player sprite; return tight bbox_xyxy."""
    fx, fy = foot_px
    sc = _player_scale_from_y(fy)
    kit = KIT_PALETTE[(team_id, role)]

    h_tot = 44.0 * sc
    shoulder_w = 13.0 * sc
    hip_w = 9.0 * sc
    head_r = max(3, int(round(4.6 * sc)))

    # 1. Soft elliptical ground drop shadow
    ov = canvas.copy()
    cv2.ellipse(
        ov,
        (int(round(fx + 2 * sc)), int(round(fy + 1 * sc))),
        (int(round(10 * sc)), int(round(4.0 * sc))),
        0,
        0,
        360,
        (18, 42, 18),
        -1,
        cv2.LINE_AA,
    )
    cv2.addWeighted(ov, 0.42, canvas, 0.58, 0, canvas)

    # Animated running stride amplitude based on speed
    amp = float(np.clip(speed_mps / 6.5, 0.0, 1.0)) * 7.0 * sc
    leg_swing = math.sin(stride_phase) * amp
    arm_swing = -math.sin(stride_phase) * amp * 0.65

    y_hip = fy - 16.5 * sc
    y_sh = fy - 31.5 * sc
    y_head = fy - 38.2 * sc

    # 2. Legs + socks + boots (dark skin/sock contrast)
    skin_col = (140, 178, 224) if ((int(fx) + team_id) % 3 != 0) else (78, 108, 150)
    leg_l_foot = (int(round(fx - 3.6 * sc + leg_swing)), int(round(fy - max(0.0, -math.sin(stride_phase) * 2.5 * sc * amp / 7.0))))
    leg_r_foot = (int(round(fx + 3.6 * sc - leg_swing)), int(round(fy - max(0.0, math.sin(stride_phase) * 2.5 * sc * amp / 7.0))))
    hip_l = (int(round(fx - 3.0 * sc)), int(round(y_hip)))
    hip_r = (int(round(fx + 3.0 * sc)), int(round(y_hip)))

    # Thighs
    cv2.line(canvas, hip_l, leg_l_foot, skin_col, max(2, int(round(3.6 * sc))), cv2.LINE_AA)
    cv2.line(canvas, hip_r, leg_r_foot, skin_col, max(2, int(round(3.6 * sc))), cv2.LINE_AA)
    # Socks (lower half of leg)
    sock_l_top = (int(round((hip_l[0] + leg_l_foot[0]) * 0.45)), int(round((hip_l[1] + leg_l_foot[1]) * 0.45)))
    sock_r_top = (int(round((hip_r[0] + leg_r_foot[0]) * 0.45)), int(round((hip_r[1] + leg_r_foot[1]) * 0.45)))
    cv2.line(canvas, sock_l_top, leg_l_foot, kit["socks"], max(2, int(round(3.6 * sc))), cv2.LINE_AA)
    cv2.line(canvas, sock_r_top, leg_r_foot, kit["socks"], max(2, int(round(3.6 * sc))), cv2.LINE_AA)
    # Dark boots
    cv2.circle(canvas, leg_l_foot, max(2, int(round(2.4 * sc))), (24, 24, 28), -1, cv2.LINE_AA)
    cv2.circle(canvas, leg_r_foot, max(2, int(round(2.4 * sc))), (24, 24, 28), -1, cv2.LINE_AA)

    # 3. Shorts
    shorts_poly = np.array(
        [
            [int(round(fx - hip_w * 0.56)), int(round(y_hip - 3.5 * sc))],
            [int(round(fx + hip_w * 0.56)), int(round(y_hip - 3.5 * sc))],
            [int(round(fx + hip_w * 0.62)), int(round(y_hip + 4.5 * sc))],
            [int(round(fx - hip_w * 0.62)), int(round(y_hip + 4.5 * sc))],
        ],
        np.int32,
    )
    cv2.fillPoly(canvas, [shorts_poly], kit["shorts"], cv2.LINE_AA)

    # 4. Arms + sleeves
    sh_l = (int(round(fx - shoulder_w * 0.55)), int(round(y_sh + 1.5 * sc)))
    sh_r = (int(round(fx + shoulder_w * 0.55)), int(round(y_sh + 1.5 * sc)))
    hand_l = (int(round(fx - shoulder_w * 0.72 + arm_swing)), int(round(y_hip - 1.5 * sc)))
    hand_r = (int(round(fx + shoulder_w * 0.72 - arm_swing)), int(round(y_hip - 1.5 * sc)))
    cv2.line(canvas, sh_l, hand_l, skin_col, max(2, int(round(2.8 * sc))), cv2.LINE_AA)
    cv2.line(canvas, sh_r, hand_r, skin_col, max(2, int(round(2.8 * sc))), cv2.LINE_AA)
    cv2.line(canvas, sh_l, ((sh_l[0] + hand_l[0]) // 2, (sh_l[1] + hand_l[1]) // 2), kit["sleeve"], max(2, int(round(3.4 * sc))), cv2.LINE_AA)
    cv2.line(canvas, sh_r, ((sh_r[0] + hand_r[0]) // 2, (sh_r[1] + hand_r[1]) // 2), kit["sleeve"], max(2, int(round(3.4 * sc))), cv2.LINE_AA)

    # 5. Shaded torso jersey
    torso_poly = np.array(
        [
            [int(round(fx - shoulder_w * 0.58)), int(round(y_sh))],
            [int(round(fx + shoulder_w * 0.58)), int(round(y_sh))],
            [int(round(fx + hip_w * 0.55)), int(round(y_hip - 2.5 * sc))],
            [int(round(fx - hip_w * 0.55)), int(round(y_hip - 2.5 * sc))],
        ],
        np.int32,
    )
    cv2.fillPoly(canvas, [torso_poly], kit["jersey"], cv2.LINE_AA)
    # Broadcast jersey highlight stripe on left side for subtle 3D shading
    hl_col = tuple(min(255, c + 30) for c in kit["jersey"])
    hl_poly = np.array(
        [
            [int(round(fx - shoulder_w * 0.55)), int(round(y_sh + 1.0 * sc))],
            [int(round(fx - shoulder_w * 0.12)), int(round(y_sh + 1.0 * sc))],
            [int(round(fx - hip_w * 0.10)), int(round(y_hip - 3.0 * sc))],
            [int(round(fx - hip_w * 0.52)), int(round(y_hip - 3.0 * sc))],
        ],
        np.int32,
    )
    cv2.fillPoly(canvas, [hl_poly], hl_col, cv2.LINE_AA)

    # 5b. Contrasting jersey back number centered on upper back torso
    if role != "REF" and jersey_number is not None and jersey_number > 0:
        num_txt = str(int(jersey_number))
        jb, jg, jr = kit["jersey"]
        lum = 0.114 * jb + 0.587 * jg + 0.299 * jr
        if lum > 160.0:
            fg_col = (20, 22, 34)
            outline_col = None
        else:
            fg_col = (252, 252, 252)
            outline_col = (18, 18, 24)
        f_scale = (0.28 if len(num_txt) >= 2 else 0.33) * sc
        f_scale = max(0.24, f_scale)
        f_thick = 1
        (tw, th), _base = cv2.getTextSize(num_txt, cv2.FONT_HERSHEY_SIMPLEX, f_scale, f_thick)
        num_x = int(round(fx - tw * 0.5))
        torso_cy = y_sh * 0.55 + (y_hip - 2.5 * sc) * 0.45
        num_y = int(round(torso_cy + th * 0.5))
        if outline_col is not None:
            cv2.putText(
                canvas,
                num_txt,
                (num_x, num_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                f_scale,
                outline_col,
                f_thick + 1,
                cv2.LINE_AA,
            )
        cv2.putText(
            canvas,
            num_txt,
            (num_x, num_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            f_scale,
            fg_col,
            f_thick,
            cv2.LINE_AA,
        )

    # 6. Head & hair cap
    hc = (int(round(fx)), int(round(y_head)))
    cv2.circle(canvas, hc, head_r, skin_col, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (hc[0], hc[1] - 1), (head_r, max(2, int(head_r * 0.72))), 0, 180, 360, (38, 28, 22), -1, cv2.LINE_AA)

    pad_x = max(10.0 * sc, abs(leg_swing) + 5.5 * sc)
    x1 = float(np.clip(fx - pad_x, 0, FRAME_W - 1))
    y1 = float(np.clip(y_head - head_r - 2.0, 0, FRAME_H - 1))
    x2 = float(np.clip(fx + pad_x, 0, FRAME_W - 1))
    y2 = float(np.clip(fy + 3.0, 0, FRAME_H - 1))
    return (x1, y1, x2, y2)


def _draw_ball(
    canvas: np.ndarray,
    center_px: tuple[float, float],
    z_m: float = 0.0,
) -> tuple[float, float, float, float]:
    """Draw a crisp patterned football with ground shadow when airborne."""
    bx, by = center_px
    sc = _player_scale_from_y(by)
    r = max(4, int(round(5.4 * sc)))

    # Ground shadow stays on turf
    ov = canvas.copy()
    sr = max(3, int(round(r * (1.0 - min(0.45, z_m * 0.14)))))
    cv2.ellipse(ov, (int(round(bx + 1)), int(round(by + 2))), (sr + 2, max(2, int(sr * 0.55))), 0, 0, 360, (16, 40, 16), -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.48, canvas, 0.52, 0, canvas)

    # Elevate visually when ball is airborne
    vy = by - z_m * 11.0 * sc
    bc = (int(round(bx)), int(round(vy)))
    cv2.circle(canvas, bc, r, (248, 248, 248), -1, cv2.LINE_AA)
    cv2.circle(canvas, bc, r, (40, 40, 40), 1, cv2.LINE_AA)
    # Classic pentagon panel accents
    cv2.circle(canvas, bc, max(1, r // 3), (32, 32, 36), -1, cv2.LINE_AA)
    for ang in (0.3, 2.4, 4.5):
        px = int(round(bc[0] + r * 0.68 * math.cos(ang)))
        py = int(round(bc[1] + r * 0.68 * math.sin(ang)))
        cv2.circle(canvas, (px, py), max(1, r // 4), (32, 32, 36), -1, cv2.LINE_AA)

    pad = r + 3.0
    return (
        float(np.clip(bc[0] - pad, 0, FRAME_W - 1)),
        float(np.clip(bc[1] - pad, 0, FRAME_H - 1)),
        float(np.clip(bc[0] + pad, 0, FRAME_W - 1)),
        float(np.clip(bc[1] + pad, 0, FRAME_H - 1)),
    )


def _build_trajectories() -> tuple[dict[int, list[tuple[int, float, float]]], list[tuple[int, float, float, float]]]:
    """Build exact deterministic 4-phase trajectories for 22 players, ref, and ball."""
    p: dict[int, list[tuple[int, float, float]]] = {r["track_id"]: [] for r in ROSTER}

    # Helper to append keyframes for a player
    def kf(tid: int, *pts: tuple[int, float, float]) -> None:
        p[tid].extend(pts)

    # PHASE 1: Open Play Build-Up (Frames 0 - 115)
    # Man City back line height shifts from ~31m (X=74) -> ~37m (X=68)
    # Arsenal (Team 0)
    kf(1, (0, 24.0, 34.0), (115, 29.0, 34.0))
    kf(2, (0, 44.0, 14.0), (60, 50.0, 13.0), (115, 56.0, 12.5))
    kf(4, (0, 38.0, 27.5), (60, 44.0, 28.0), (115, 50.0, 27.0))
    kf(5, (0, 38.0, 41.5), (60, 44.0, 42.0), (115, 50.0, 41.0))
    kf(3, (0, 44.0, 54.0), (60, 51.0, 55.0), (115, 58.0, 53.5))
    kf(6, (0, 46.0, 36.0), (22, 51.0, 34.0), (60, 55.0, 32.0), (115, 60.0, 35.0))
    kf(8, (0, 57.0, 23.0), (40, 62.0, 24.0), (56, 67.0, 27.0), (84, 66.5, 29.5), (96, 70.0, 31.0), (115, 68.0, 28.0))
    kf(7, (0, 65.0, 11.0), (60, 70.0, 12.0), (115, 76.0, 13.0))
    kf(10, (0, 64.0, 39.0), (56, 69.5, 39.0), (70, 71.0, 38.0), (96, 71.5, 34.5), (115, 74.0, 34.0))
    kf(11, (0, 64.0, 52.0), (60, 69.0, 53.0), (115, 74.0, 50.5))
    kf(9, (0, 72.0, 32.5), (60, 71.5, 31.0), (115, 77.5, 29.0))

    # Man City (Team 1) - defending right goal X=105
    # Back 4 line height moves from X=74 (31m from goal) up to X=68 (37m), modulating width 26..36m
    kf(21, (0, 102.0, 34.0), (115, 101.8, 33.8))
    kf(22, (0, 74.2, 20.5), (55, 70.8, 17.5), (95, 68.2, 16.0), (115, 75.0, 14.5))
    kf(24, (0, 74.0, 29.5), (55, 70.5, 29.0), (95, 68.0, 28.0), (115, 75.5, 26.5))
    kf(25, (0, 74.0, 38.5), (55, 70.5, 39.0), (95, 68.0, 39.5), (115, 76.5, 37.0))
    kf(23, (0, 74.2, 47.0), (55, 70.8, 50.5), (95, 68.2, 52.0), (115, 76.0, 49.0))
    kf(26, (0, 68.0, 34.0), (55, 67.5, 33.0), (84, 72.0, 35.0), (94, 69.5, 31.5), (115, 70.5, 33.5))
    kf(28, (0, 64.0, 43.0), (60, 62.5, 42.0), (115, 65.5, 44.5))
    kf(27, (0, 63.0, 18.0), (60, 61.5, 19.5), (115, 64.0, 20.0))
    kf(30, (0, 56.0, 30.0), (60, 54.0, 31.0), (115, 58.0, 29.0))
    kf(31, (0, 57.0, 48.0), (60, 55.0, 47.0), (115, 59.0, 46.5))
    kf(29, (0, 48.0, 35.0), (60, 47.0, 34.0), (115, 51.0, 33.0))

    kf(99, (0, 58.0, 42.0), (60, 63.0, 40.0), (115, 69.0, 38.0))

    # PHASE 2: Through-Ball & Shot (Frames 116 - 200)
    # At shot frame 158:
    #   Shooter #9 at (87.8, 28.5) -> dist to (105,34) = 18.06m (or (87.9,28.9)=17.84m!)
    #   Wait: let's use #9 at (87.9, 28.9) -> d=17.84m, Goal Angle = 22.3 deg!
    #   Man City CBs #24 at (85.6, 21.6), #25 at (87.4, 33.6):
    #     CB gap = hypot(1.8, 12.0) = 12.1m (or #24 at (85.6, 22.1) -> gap=11.64m!)
    #     Closest def to #9 (87.9, 28.9) = #25 at (87.4, 33.6) -> 4.73m unmarked!
    #     Distance #24 to #9 = hypot(2.3, 6.8) = 7.18m!
    #     Shot at frame 158 -> (105.0, 36.7) in 17 frames (~96 km/h)!
    kf(1, (116, 29.0, 34.0), (200, 32.0, 34.0))
    kf(2, (116, 56.0, 12.5), (158, 64.0, 13.5), (200, 66.0, 14.0))
    kf(4, (116, 50.0, 27.0), (158, 56.0, 27.5), (200, 58.0, 28.0))
    kf(5, (116, 50.0, 41.0), (158, 56.0, 41.5), (200, 58.0, 42.0))
    kf(3, (116, 58.0, 53.5), (158, 65.0, 52.0), (200, 67.0, 51.0))
    kf(6, (116, 60.0, 35.0), (158, 68.5, 34.5), (200, 70.0, 35.0))
    kf(8, (116, 68.0, 28.0), (158, 76.0, 25.0), (200, 79.0, 26.0))
    kf(7, (116, 76.0, 13.0), (158, 86.0, 13.5), (200, 88.5, 16.0))
    kf(10, (116, 74.0, 34.0), (133, 83.8, 19.8), (158, 84.5, 20.8), (200, 86.0, 23.0))
    kf(11, (116, 74.0, 50.5), (158, 86.0, 48.0), (200, 90.0, 43.0))
    kf(9, (116, 77.5, 29.0), (133, 83.5, 28.8), (157, 87.8, 28.9), (158, 87.9, 28.9), (200, 91.5, 29.5))

    kf(21, (116, 101.8, 33.8), (158, 103.4, 32.5), (175, 104.0, 36.1), (200, 103.8, 36.0))
    kf(22, (116, 75.0, 14.5), (158, 84.5, 11.2), (200, 87.0, 13.0))
    kf(24, (116, 75.5, 26.5), (133, 82.0, 23.2), (158, 85.6, 22.1), (200, 88.0, 24.0))
    kf(25, (116, 76.5, 37.0), (133, 83.5, 34.6), (158, 87.4, 33.6), (200, 91.0, 34.5))
    kf(23, (116, 76.0, 49.0), (158, 88.2, 47.8), (200, 91.5, 45.0))
    kf(26, (116, 70.5, 33.5), (158, 80.0, 32.8), (200, 83.0, 33.5))
    kf(28, (116, 65.5, 44.5), (158, 76.0, 42.5), (200, 79.0, 41.0))
    kf(27, (116, 64.0, 20.0), (158, 74.0, 18.0), (200, 77.0, 19.5))
    kf(30, (116, 58.0, 29.0), (158, 67.0, 28.5), (200, 69.0, 29.0))
    kf(31, (116, 59.0, 46.5), (158, 66.0, 45.0), (200, 68.0, 44.0))
    kf(29, (116, 51.0, 33.0), (158, 56.0, 33.5), (200, 57.5, 34.0))

    kf(99, (116, 69.0, 38.0), (158, 77.0, 38.5), (200, 80.0, 38.0))

    # PHASE 3: Direct Free-Kick (Frames 201 - 295)
    # Ball stationary at (82.5, 29.0) -> 23.05m to goal center (105, 34)
    # 4-man wall at ~8.4m from ball (< 9.15m violation!)
    # Back-post defender #23 wrong goal-side of runner #9!
    bx_fk, by_fk = 82.5, 29.0
    fk_dx, fk_dy = 105.0 - bx_fk, 34.0 - by_fk
    fk_len = math.hypot(fk_dx, fk_dy)
    ux, uy = fk_dx / fk_len, fk_dy / fk_len
    px_perp, py_perp = -uy, ux
    wall_cx = bx_fk + 8.4 * ux
    wall_cy = by_fk + 8.4 * uy

    # Arsenal attacking positions (subtle breathing motion)
    kf(1, (201, 30.0, 34.0), (295, 30.4, 34.0))
    kf(2, (201, 66.0, 15.0), (295, 66.4, 15.4))
    kf(4, (201, 95.8, 21.0), (295, 96.4, 21.5))
    kf(5, (201, 94.5, 16.0), (295, 95.0, 16.3))
    kf(3, (201, 68.0, 51.0), (295, 68.3, 50.6))
    kf(6, (201, 74.0, 36.0), (295, 74.3, 35.8))
    kf(8, (201, 79.5, 33.5), (295, 79.6, 33.2))
    kf(7, (201, 91.0, 13.5), (295, 91.8, 13.8))
    kf(10, (201, 81.2, 28.4), (255, 81.5, 28.6), (295, 81.0, 28.3))  # Taker
    kf(11, (201, 86.0, 49.0), (295, 86.5, 48.6))
    kf(9, (201, 97.6, 42.2), (295, 98.0, 42.4))  # Back-post runner

    # Man City defending positions + 4-man wall (#26, #28, #27, #30) at 8.4m
    kf(21, (201, 103.5, 35.8), (295, 103.5, 36.0))
    for offset, tid in zip((-1.2, -0.4, 0.4, 1.2), (27, 26, 28, 30)):
        wx = wall_cx + offset * px_perp
        wy = wall_cy + offset * py_perp
        kf(tid, (201, wx, wy), (295, wx + 0.08, wy + 0.05))
    kf(22, (201, 96.4, 24.8), (295, 96.6, 25.0))
    kf(24, (201, 97.2, 30.8), (295, 97.4, 31.0))
    kf(25, (201, 97.8, 36.0), (295, 98.0, 36.1))
    # Back-post defender #23 clearly WRONG goal-side of runner #9 (95.4 < 97.6, dist ~2.4m!)
    kf(23, (201, 95.4, 41.2), (295, 95.6, 41.4))
    kf(31, (201, 78.0, 42.0), (295, 78.4, 41.8))
    kf(29, (201, 72.0, 26.0), (295, 72.2, 26.2))

    kf(99, (201, 86.5, 41.5), (295, 86.8, 41.2))

    # PHASE 4: Corner Kick (Frames 296 - 399)
    # Ball stationary at (104.2, 0.8), Taker #7 at (104.6, 0.4)
    # Man City clumped near front post -> ~16+ m^2 central penalty-spot gap!
    # Unmarked far-post attacker #9 at (95.5, 41.2) -> ~4.1m free from #23!
    kf(1, (296, 36.0, 34.0), (399, 36.3, 34.0))
    kf(2, (296, 62.0, 22.0), (399, 62.4, 22.2))
    kf(3, (296, 62.0, 44.0), (399, 62.4, 43.8))
    kf(6, (296, 85.0, 33.5), (399, 85.5, 33.8))
    kf(8, (296, 83.5, 25.0), (399, 84.0, 25.4))
    kf(10, (296, 97.5, 23.0), (399, 98.0, 23.4))
    kf(4, (296, 93.8, 35.6), (399, 94.2, 35.8))   # Central pocket attacker
    kf(5, (296, 96.5, 29.5), (399, 97.0, 29.8))
    kf(11, (296, 87.5, 46.5), (399, 88.0, 46.2))
    kf(9, (296, 95.5, 41.2), (399, 95.5, 41.2))   # Unmarked far-post attacker (~4.1m!)
    kf(7, (296, 104.6, 0.4), (350, 104.8, 0.25), (399, 104.5, 0.5))  # Corner taker

    # Man City front-post clump (Y in [22.8, 37.8]) leaving central spot & far post open
    kf(21, (296, 103.5, 31.4), (399, 103.5, 31.6))
    kf(27, (296, 100.2, 22.8), (399, 100.4, 23.0))
    kf(28, (296, 97.6, 25.0), (399, 97.8, 25.2))
    kf(22, (296, 101.2, 26.2), (399, 101.3, 26.3))
    kf(30, (296, 96.2, 28.0), (399, 96.4, 28.2))
    kf(24, (296, 99.6, 29.2), (399, 99.8, 29.4))
    kf(26, (296, 100.8, 30.8), (399, 100.9, 31.0))
    kf(25, (296, 98.8, 32.0), (399, 99.0, 32.2))
    # Closest defender to far-post attacker #9 (95.5, 41.2) -> hypot(2.3, 3.4) = 4.10m!
    kf(23, (296, 97.8, 37.8), (399, 97.8, 37.8))
    kf(31, (296, 84.0, 39.5), (399, 84.2, 39.3))
    kf(29, (296, 81.5, 29.5), (399, 81.8, 29.7))

    kf(99, (296, 92.5, 19.5), (399, 92.8, 19.8))

    # BALL TRAJECTORY: (frame_idx, x_m, y_m, z_m)
    ball_kfs: list[tuple[int, float, float, float]] = [
        # Phase 1 Open Play Build-Up
        (0, 46.8, 35.8, 0.0),
        (22, 51.6, 33.8, 0.0),
        (23, 52.0, 33.4, 0.1),
        (40, 62.0, 24.4, 0.0),
        (56, 67.2, 27.2, 0.0),
        (70, 71.1, 37.6, 0.1),
        (84, 71.8, 34.8, 0.0),  # Interception by #26
        (96, 70.3, 31.3, 0.0),  # Won back by #8
        (115, 74.2, 33.8, 0.0),
        # Phase 2 Through-Ball (angled square pass >26 deg off goal axis so shot detector fires on strike!)
        (116, 74.3, 33.7, 0.0),
        (133, 84.0, 20.1, 0.0),
        (157, 87.9, 28.9, 0.0),
        (158, 87.9, 28.9, 0.05),
        # 17.8m shot traveling 18.8m to (105.0, 36.7) (~96 km/h at strike!)
        (167, 96.65, 32.9, 1.35),
        (175, 105.0, 36.7, 0.85),
        (182, 106.4, 36.9, 0.18),
        (200, 105.0, 36.6, 0.0),
        # Phase 3 Free-Kick stationary at (82.5, 29.0)
        (201, bx_fk, by_fk, 0.0),
        (295, bx_fk, by_fk, 0.0),
        # Phase 4 Corner stationary at (104.2, 0.8)
        (296, 104.2, 0.8, 0.0),
        (399, 104.2, 0.8, 0.0),
    ]

    return p, ball_kfs


def _eval_ball(ball_kfs: list[tuple[int, float, float, float]], frame_idx: int) -> tuple[float, float, float]:
    """Piecewise linear ball interpolation inside each phase (no cross-phase blending)."""
    # Restrict segment search to active phase range to guarantee sharp TV cuts
    for ph in PHASES:
        if ph["start_frame"] <= frame_idx <= ph["end_frame"]:
            lo, hi = ph["start_frame"], ph["end_frame"]
            break
    else:
        lo, hi = 0, TOTAL_FRAMES - 1

    phase_kfs = [k for k in ball_kfs if lo <= k[0] <= hi]
    if not phase_kfs:
        return 52.5, 34.0, 0.0
    if frame_idx <= phase_kfs[0][0]:
        return phase_kfs[0][1], phase_kfs[0][2], phase_kfs[0][3]
    if frame_idx >= phase_kfs[-1][0]:
        return phase_kfs[-1][1], phase_kfs[-1][2], phase_kfs[-1][3]
    for i in range(len(phase_kfs) - 1):
        f0, x0, y0, z0 = phase_kfs[i]
        f1, x1, y1, z1 = phase_kfs[i + 1]
        if f0 <= frame_idx <= f1:
            u = (frame_idx - f0) / max(1, f1 - f0)
            return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, z0 + (z1 - z0) * u
    return phase_kfs[-1][1], phase_kfs[-1][2], phase_kfs[-1][3]


def _phase_for_frame(frame_idx: int) -> dict[str, Any]:
    for ph in PHASES:
        if ph["start_frame"] <= frame_idx <= ph["end_frame"]:
            return ph
    return PHASES[-1]


def generate_showcase_video(
    output_video: str = "data/videos/pl_4phase_showcase.mp4",
    calib_json: str = "data/videos/pl_4phase_showcase.calib.json",
) -> tuple[Path, Path]:
    """Generate the 400-frame Premier League 4-phase broadcast showcase MP4 and calib JSON."""
    out_mp4 = Path(output_video)
    out_json = Path(calib_json)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    H_m2px, _ = cv2.findHomography(_CORNER_DST, _CORNER_SRC)
    if H_m2px is None:
        raise RuntimeError("Failed to compute showcase perspective homography.")

    calib_src_px = [list(_project_pt(H_m2px, pt)) for pt in CALIB_DST_M]
    calib_dst_m = [[float(x), float(y)] for (x, y) in CALIB_DST_M]

    base_bg = _draw_mowed_pitch_bg(H_m2px)
    trajectories, ball_kfs = _build_trajectories()

    # Keep stride phase accumulation & speed per player for natural animation
    prev_pos: dict[int, tuple[float, float]] = {}
    prev_phase: str | None = None
    stride_phase: dict[int, float] = {r["track_id"]: float(r["track_id"] * 0.7) for r in ROSTER}

    ground_truth_frames: list[dict[str, Any]] = []

    with H264VideoWriter(out_mp4, fps=FPS, quality=8) as writer:
        for frame_idx in range(TOTAL_FRAMES):
            phase_info = _phase_for_frame(frame_idx)
            phase_name = phase_info["name"]
            if prev_phase is not None and phase_name != prev_phase:
                prev_pos.clear()
            prev_phase = phase_name

            canvas = base_bg.copy()

            # Compute all players' ground positions for this frame
            frame_players: list[dict[str, Any]] = []
            for r in ROSTER:
                tid = r["track_id"]
                phase_kfs = [k for k in trajectories[tid] if phase_info["start_frame"] <= k[0] <= phase_info["end_frame"]]
                if not phase_kfs:
                    phase_kfs = trajectories[tid]
                xm, ym = _eval_track(phase_kfs, frame_idx, ease=True)
                if tid in prev_pos:
                    step = math.hypot(xm - prev_pos[tid][0], ym - prev_pos[tid][1])
                    speed_mps = step * FPS
                else:
                    speed_mps = 0.0
                prev_pos[tid] = (xm, ym)
                stride_phase[tid] += 0.25 * max(0.25, speed_mps) * 0.65

                fpx, fpy = _project_pt(H_m2px, (xm, ym))
                frame_players.append(
                    {
                        "track_id": tid,
                        "team_id": r["team_id"],
                        "role": r["role"],
                        "jersey_number": r["jersey"],
                        "pitch_xy_m": [round(xm, 3), round(ym, 3)],
                        "foot_px": [round(fpx, 2), round(fpy, 2)],
                        "_speed_mps": speed_mps,
                        "_stride": stride_phase[tid],
                    }
                )

            # Depth-sort players by vertical screen position so foreground occludes background
            frame_players.sort(key=lambda item: item["foot_px"][1])
            gt_players: list[dict[str, Any]] = []
            for fp in frame_players:
                bbox = _draw_player_sprite(
                    canvas,
                    (fp["foot_px"][0], fp["foot_px"][1]),
                    fp["team_id"],
                    fp["role"],
                    fp["_speed_mps"],
                    fp["_stride"],
                    jersey_number=fp["jersey_number"],
                )
                gt_players.append(
                    {
                        "track_id": fp["track_id"],
                        "team_id": fp["team_id"],
                        "role": fp["role"],
                        "jersey_number": fp["jersey_number"],
                        "pitch_xy_m": fp["pitch_xy_m"],
                        "foot_px": fp["foot_px"],
                        "bbox_xyxy": [round(v, 2) for v in bbox],
                    }
                )

            # Ball
            bx_m, by_m, bz_m = _eval_ball(ball_kfs, frame_idx)
            # Clamp visually inside goal net on shot, keep GT x <= 105.0 for clean pitch bounds
            gt_bx_m = min(PITCH_LENGTH_M, max(0.0, bx_m))
            gt_by_m = min(PITCH_WIDTH_M, max(0.0, by_m))
            bpx, bpy = _project_pt(H_m2px, (bx_m, by_m))
            ball_bbox = _draw_ball(canvas, (bpx, bpy), z_m=bz_m)

            # Draw 3D goal frame & netting ON TOP of GK/ball inside goal
            _draw_goal_3d(canvas, H_m2px)

            writer.write(canvas)

            ground_truth_frames.append(
                {
                    "frame_idx": frame_idx,
                    "phase": phase_name,
                    "ball": {
                        "pitch_xy_m": [round(gt_bx_m, 3), round(gt_by_m, 3)],
                        "center_px": [round(bpx, 2), round(bpy - bz_m * 11.0 * _player_scale_from_y(bpy), 2)],
                        "z_m": round(bz_m, 3),
                        "bbox_xyxy": [round(v, 2) for v in ball_bbox],
                    },
                    "players": gt_players,
                }
            )

    calib_payload: dict[str, Any] = {
        "video_path": str(out_mp4.as_posix()),
        "width": FRAME_W,
        "height": FRAME_H,
        "fps": FPS,
        "total_frames": TOTAL_FRAMES,
        "team_names": {str(k): v for k, v in TEAM_NAMES_DEFAULT.items()},
        "attacking_team": 0,
        "defending_goal_x": PITCH_LENGTH_M,
        "homography_src_px": [[round(x, 3), round(y, 3)] for x, y in calib_src_px],
        "homography_dst_m": calib_dst_m,
        "phases": PHASES,
        "ground_truth_frames": ground_truth_frames,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(calib_payload, f, ensure_ascii=False, indent=2)

    return out_mp4, out_json


if __name__ == "__main__":
    mp4, js = generate_showcase_video()
    print(f"Generated showcase video: {mp4} ({mp4.stat().st_size} bytes)")
    print(f"Generated calib sidecar:  {js} ({js.stat().st_size} bytes)")
