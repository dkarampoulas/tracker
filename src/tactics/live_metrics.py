"""Live player biomechanics, ball kinematics, possession, and defensive line metrics."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull, QhullError

from src.config import (
    GOAL_CENTER_Y_M,
    HIGH_INTENSITY_KMH,
    MAX_BALL_SPEED_KMH,
    MAX_PLAYER_SPEED_KMH,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    POSSESSION_CONTROL_RADIUS_M,
    SPRINT_THRESHOLD_KMH,
)
from src.schemas import BallFrameState, TeamTacticalLine, TrackedPlayerFrame

_TELEPORT_FILTER_KMH: float = 42.0
_SPRINT_MIN_DURATION_S: float = 0.4
_PASS_MIN_DIST_M: float = 3.0
_TURNOVER_MIN_DIST_M: float = 2.5
_MAX_PLAYER_DT_S: float = 1.5
_MAX_BALL_DT_S: float = 1.0
_SAVGOL_WINDOW: int = 7
_SAVGOL_POLYORDER: int = 2
_EMA_ALPHA: float = 0.4


class LiveBiomechanicsAndTacticsEngine:
    """Computes smoothed kinematics, possession events, back lines, and pressing links."""

    def __init__(self, fps: float = 25.0) -> None:
        self.fps: float = float(max(fps, 1.0))
        self.dt_default: float = 1.0 / self.fps

        # Per-player trajectory & kinematics buffers
        self._raw_buf: dict[int, deque[tuple[float, float]]] = {}
        self._smooth_hist: dict[int, deque[tuple[float, float]]] = {}
        self._prev_raw_xy: dict[int, tuple[float, float]] = {}
        self._prev_smooth_xy: dict[int, tuple[float, float]] = {}
        self._prev_ema_xy: dict[int, tuple[float, float]] = {}
        self._last_t: dict[int, float] = {}
        self._outlier_streak: dict[int, int] = {}

        self._total_dist_m: dict[int, float] = {}
        self._high_intensity_m: dict[int, float] = {}
        self._sprint_count: dict[int, int] = {}
        self._sprint_dur_s: dict[int, float] = {}
        self._sprint_counted: dict[int, bool] = {}
        self._top_speed_kmh: dict[int, float] = {}

        self._visited_1m_cells: dict[int, set[tuple[int, int]]] = {}
        self._hull_sample_cells: dict[int, set[tuple[int, int]]] = {}
        self._hull_sample_pts: dict[int, list[tuple[float, float]]] = {}
        self._area_covered_m2: dict[int, float] = {}
        self._hull_points_m: dict[int, list[tuple[float, float]]] = {}

        # Ball state
        self._ball_prev_xy: tuple[float, float] | None = None
        self._ball_prev_t: float | None = None
        self._ball_cum_dist_m: float = 0.0
        self._ball_seg_dist_m: float = 0.0
        self._ball_speed_mps: float = 0.0
        self._ball_speed_kmh: float = 0.0
        self._ball_vel_mps: tuple[float, float] = (0.0, 0.0)

        # Possession & pass/turnover state
        self._possession_frames: dict[int, int] = {0: 0, 1: 0}
        self._last_poss_player_id: int | None = None
        self._last_poss_team: int | None = None
        self._frames_since_control: int = 0
        self._last_defending_goal_x: dict[int, float] = {0: 0.0, 1: PITCH_LENGTH_M}

    def _smooth_position(
        self, track_id: int, raw_xy: tuple[float, float]
    ) -> tuple[tuple[float, float], tuple[float, float] | None]:
        """Return (smoothed_xy, savgol_prev_override) to avoid EMA->SavGol jump spikes."""
        buf = self._raw_buf.setdefault(track_id, deque(maxlen=_SAVGOL_WINDOW))
        was_short = len(buf) < _SAVGOL_WINDOW
        buf.append(raw_xy)

        if len(buf) >= _SAVGOL_WINDOW:
            arr = np.asarray(buf, dtype=np.float64)
            fx = savgol_filter(arr[:, 0], _SAVGOL_WINDOW, _SAVGOL_POLYORDER)
            fy = savgol_filter(arr[:, 1], _SAVGOL_WINDOW, _SAVGOL_POLYORDER)
            sx, sy = float(fx[-1]), float(fy[-1])
            self._prev_ema_xy[track_id] = (sx, sy)
            prev_override = (float(fx[-2]), float(fy[-2])) if was_short else None
            return (sx, sy), prev_override

        prev_ema = self._prev_ema_xy.get(track_id)
        if prev_ema is None:
            smoothed = raw_xy
        else:
            smoothed = (
                _EMA_ALPHA * raw_xy[0] + (1.0 - _EMA_ALPHA) * prev_ema[0],
                _EMA_ALPHA * raw_xy[1] + (1.0 - _EMA_ALPHA) * prev_ema[1],
            )
        self._prev_ema_xy[track_id] = smoothed
        return smoothed, None

    def _update_area_coverage(
        self, track_id: int, pt_xy: tuple[float, float], frame_idx: int
    ) -> tuple[float, list[tuple[float, float]]]:
        x = min(max(pt_xy[0], 0.0), PITCH_LENGTH_M)
        y = min(max(pt_xy[1], 0.0), PITCH_WIDTH_M)

        cells_1m = self._visited_1m_cells.setdefault(track_id, set())
        cells_1m.add((int(math.floor(x)), int(math.floor(y))))

        sample_cells = self._hull_sample_cells.setdefault(track_id, set())
        sample_pts = self._hull_sample_pts.setdefault(track_id, [])
        cell_half = (int(math.floor(x * 2.0)), int(math.floor(y * 2.0)))
        cell_added = cell_half not in sample_cells
        if cell_added:
            sample_cells.add(cell_half)
            sample_pts.append((x, y))

        if not cell_added and frame_idx % 5 != 0 and track_id in self._area_covered_m2:
            return self._area_covered_m2[track_id], self._hull_points_m.get(track_id, [])

        hull_area = 0.0
        hull_pts: list[tuple[float, float]] = []
        if len(sample_pts) >= 3:
            pts_arr = np.asarray(sample_pts, dtype=np.float64)
            try:
                hull = ConvexHull(pts_arr)
                # In 2D scipy ConvexHull, .volume is the polygon area.
                hull_area = float(hull.volume)
                hull_pts = [
                    (float(pts_arr[i, 0]), float(pts_arr[i, 1])) for i in hull.vertices
                ]
            except QhullError:
                hull_area = 0.0

        grid_area = float(len(cells_1m))
        if hull_area >= max(0.5, grid_area * 0.25):
            area = hull_area
        else:
            area = max(hull_area, grid_area)
            if not hull_pts and sample_pts:
                hull_pts = [sample_pts[0], sample_pts[-1]] if len(sample_pts) > 1 else [sample_pts[0]]

        self._area_covered_m2[track_id] = area
        self._hull_points_m[track_id] = hull_pts
        return area, hull_pts

    def _update_ball(
        self,
        timestamp_s: float,
        ball_pitch_xy_m: tuple[float, float] | None,
        ball_bbox_xyxy: tuple[float, float, float, float] | None,
        ball_center_px: tuple[float, float] | None,
        ball_is_interpolated: bool,
    ) -> BallFrameState:
        if ball_pitch_xy_m is None:
            self._ball_speed_mps = 0.0
            self._ball_speed_kmh = 0.0
            self._ball_vel_mps = (0.0, 0.0)
            return BallFrameState(
                bbox_xyxy=ball_bbox_xyxy,
                center_px=ball_center_px,
                pitch_xy_m=None,
                speed_mps=0.0,
                speed_kmh=0.0,
                cumulative_distance_m=self._ball_cum_dist_m,
                segment_distance_m=self._ball_seg_dist_m,
                is_interpolated=ball_is_interpolated,
            )

        bx, by = float(ball_pitch_xy_m[0]), float(ball_pitch_xy_m[1])
        if self._ball_prev_xy is not None and self._ball_prev_t is not None:
            dt = timestamp_s - self._ball_prev_t
            if 0.0 < dt <= _MAX_BALL_DT_S:
                dx = bx - self._ball_prev_xy[0]
                dy = by - self._ball_prev_xy[1]
                dist = math.hypot(dx, dy)
                raw_mps = dist / dt
                raw_kmh = raw_mps * 3.6
                if raw_kmh <= MAX_BALL_SPEED_KMH * 1.25:
                    if dist >= 0.01:
                        self._ball_cum_dist_m += dist
                        self._ball_seg_dist_m += dist
                    clamped_kmh = min(raw_kmh, MAX_BALL_SPEED_KMH)
                    clamped_mps = clamped_kmh / 3.6
                    scale = (clamped_mps / raw_mps) if raw_mps > 1e-6 else 0.0
                    self._ball_speed_kmh = clamped_kmh
                    self._ball_speed_mps = clamped_mps
                    self._ball_vel_mps = ((dx / dt) * scale, (dy / dt) * scale)
                else:
                    # Reject impossible single-frame teleport for distance/speed.
                    self._ball_speed_kmh = 0.0
                    self._ball_speed_mps = 0.0
                    self._ball_vel_mps = (0.0, 0.0)
            else:
                self._ball_speed_kmh = 0.0
                self._ball_speed_mps = 0.0
                self._ball_vel_mps = (0.0, 0.0)

        self._ball_prev_xy = (bx, by)
        self._ball_prev_t = timestamp_s

        return BallFrameState(
            bbox_xyxy=ball_bbox_xyxy,
            center_px=ball_center_px,
            pitch_xy_m=(bx, by),
            speed_mps=self._ball_speed_mps,
            speed_kmh=self._ball_speed_kmh,
            cumulative_distance_m=self._ball_cum_dist_m,
            segment_distance_m=self._ball_seg_dist_m,
            is_interpolated=ball_is_interpolated,
        )

    def _resolve_defending_goals(
        self,
        players: list[TrackedPlayerFrame],
        override: dict[int, float] | None,
    ) -> dict[int, float]:
        if override is not None and 0 in override and 1 in override:
            res = {0: float(override[0]), 1: float(override[1])}
            self._last_defending_goal_x = res
            return res

        team_xs: dict[int, list[float]] = {0: [], 1: []}
        for p in players:
            if p.team_id in (0, 1) and p.role != "REF":
                team_xs[p.team_id].append(p.pitch_xy_m[0])

        if team_xs[0] and team_xs[1]:
            m0 = float(np.mean(team_xs[0]))
            m1 = float(np.mean(team_xs[1]))
            res = (
                {0: 0.0, 1: PITCH_LENGTH_M}
                if m0 <= m1
                else {0: PITCH_LENGTH_M, 1: 0.0}
            )
        elif team_xs[0]:
            m0 = float(np.mean(team_xs[0]))
            res = {0: 0.0, 1: PITCH_LENGTH_M} if m0 < PITCH_LENGTH_M / 2.0 else {0: PITCH_LENGTH_M, 1: 0.0}
        elif team_xs[1]:
            m1 = float(np.mean(team_xs[1]))
            res = {1: 0.0, 0: PITCH_LENGTH_M} if m1 < PITCH_LENGTH_M / 2.0 else {1: PITCH_LENGTH_M, 0: 0.0}
        else:
            res = dict(self._last_defending_goal_x)

        if override:
            for tid, gx in override.items():
                if tid in (0, 1):
                    res[tid] = float(gx)

        self._last_defending_goal_x = res
        return res

    def _compute_team_line(
        self,
        team_id: int,
        players: list[TrackedPlayerFrame],
        own_goal_x: float,
    ) -> TeamTacticalLine:
        outfield = [
            p for p in players if p.team_id == team_id and p.role != "GK" and p.role != "REF"
        ]
        if not outfield:
            return TeamTacticalLine(team_id=team_id, line_height_m=0.0, back_line_width_m=0.0)

        outfield_sorted = sorted(outfield, key=lambda p: abs(p.pitch_xy_m[0] - own_goal_x))
        if len(outfield_sorted) >= 4:
            d3 = abs(outfield_sorted[2].pitch_xy_m[0] - own_goal_x)
            d4 = abs(outfield_sorted[3].pitch_xy_m[0] - own_goal_x)
            # Treat as back-3 when the 4th outfield player sits far ahead of the back 3.
            k = 3 if (d4 - d3) > 7.0 else 4
            back_line = outfield_sorted[:k]
        else:
            back_line = outfield_sorted

        back_line_y = sorted(back_line, key=lambda p: p.pitch_xy_m[1])
        depths = [abs(p.pitch_xy_m[0] - own_goal_x) for p in back_line_y]
        ys = [p.pitch_xy_m[1] for p in back_line_y]
        line_height = float(np.mean(depths))
        line_width = float(max(ys) - min(ys)) if len(ys) > 1 else 0.0

        gaps: list[float] = []
        for p1, p2 in zip(back_line_y, back_line_y[1:]):
            gaps.append(
                math.hypot(
                    p2.pitch_xy_m[0] - p1.pitch_xy_m[0],
                    p2.pitch_xy_m[1] - p1.pitch_xy_m[1],
                )
            )

        return TeamTacticalLine(
            team_id=team_id,
            line_height_m=line_height,
            back_line_width_m=line_width,
            defender_ids=[p.track_id for p in back_line_y],
            defender_points_m=[(float(p.pitch_xy_m[0]), float(p.pitch_xy_m[1])) for p in back_line_y],
            adjacent_gaps_m=gaps,
        )

    def update(
        self,
        frame_idx: int,
        timestamp_s: float,
        players: list[TrackedPlayerFrame],
        ball_pitch_xy_m: tuple[float, float] | None,
        ball_bbox_xyxy: tuple[float, float, float, float] | None = None,
        ball_center_px: tuple[float, float] | None = None,
        ball_is_interpolated: bool = False,
        defending_goal_x: dict[int, float] | None = None,
    ) -> dict[str, Any]:
        """Update live biomechanics, ball state, possession, events, and team lines."""
        events: list[dict[str, Any]] = []

        # 1) Player smoothing & kinematics
        for p in players:
            tid = p.track_id
            raw_xy = (float(p.pitch_xy_m[0]), float(p.pitch_xy_m[1]))
            prev_t = self._last_t.get(tid)
            prev_raw = self._prev_raw_xy.get(tid)
            prev_smooth = self._prev_smooth_xy.get(tid)

            if prev_t is not None and (timestamp_s - prev_t) > _MAX_PLAYER_DT_S:
                # Re-acquired after long gap: reset smoothing window without fake distance jump.
                self._raw_buf[tid] = deque(maxlen=_SAVGOL_WINDOW)
                self._prev_ema_xy.pop(tid, None)
                prev_raw = None
                prev_smooth = None
                self._outlier_streak[tid] = 0

            dt = (
                (timestamp_s - prev_t)
                if (prev_t is not None and 0.0 < (timestamp_s - prev_t) <= _MAX_PLAYER_DT_S)
                else self.dt_default
            )

            # Single-frame teleport check on raw coordinate
            is_teleport = False
            had_skipped_outlier = False
            if prev_raw is not None:
                raw_step_m = math.hypot(raw_xy[0] - prev_raw[0], raw_xy[1] - prev_raw[1])
                raw_step_kmh = (raw_step_m / dt) * 3.6
                if raw_step_kmh > _TELEPORT_FILTER_KMH:
                    streak = self._outlier_streak.get(tid, 0) + 1
                    self._outlier_streak[tid] = streak
                    if streak < 3:
                        is_teleport = True
                    else:
                        # 3 consecutive jumps -> accept new position as genuine relocation
                        self._raw_buf[tid] = deque(maxlen=_SAVGOL_WINDOW)
                        self._prev_ema_xy.pop(tid, None)
                        prev_raw = None
                        prev_smooth = None
                        self._outlier_streak[tid] = 0
                else:
                    had_skipped_outlier = self._outlier_streak.get(tid, 0) > 0
                    self._outlier_streak[tid] = 0

            if is_teleport and prev_smooth is not None:
                smooth_xy = prev_smooth
                speed_kmh = 0.0
                speed_mps = 0.0
            else:
                if had_skipped_outlier and prev_raw is not None and tid in self._raw_buf:
                    # Keep uniform sample spacing inside SavGol after a rejected spike.
                    self._raw_buf[tid].append(
                        (0.5 * (prev_raw[0] + raw_xy[0]), 0.5 * (prev_raw[1] + raw_xy[1]))
                    )
                smooth_xy, savgol_prev = self._smooth_position(tid, raw_xy)
                ref_prev = savgol_prev if savgol_prev is not None else prev_smooth
                if ref_prev is not None:
                    step_m = math.hypot(
                        smooth_xy[0] - ref_prev[0],
                        smooth_xy[1] - ref_prev[1],
                    )
                    inst_kmh = (step_m / dt) * 3.6
                    if inst_kmh > _TELEPORT_FILTER_KMH:
                        step_m = 0.0
                        speed_kmh = 0.0
                    else:
                        speed_kmh = min(max(inst_kmh, 0.0), MAX_PLAYER_SPEED_KMH)
                        if step_m >= 0.01:
                            self._total_dist_m[tid] = self._total_dist_m.get(tid, 0.0) + step_m
                            if speed_kmh > HIGH_INTENSITY_KMH:
                                self._high_intensity_m[tid] = (
                                    self._high_intensity_m.get(tid, 0.0) + step_m
                                )
                else:
                    speed_kmh = 0.0

                speed_mps = speed_kmh / 3.6
                self._prev_raw_xy[tid] = raw_xy
                self._prev_smooth_xy[tid] = smooth_xy
                self._last_t[tid] = timestamp_s

            # Sprint burst tracking (> SPRINT_THRESHOLD_KMH lasting >= 0.4s)
            if speed_kmh > SPRINT_THRESHOLD_KMH:
                dur = self._sprint_dur_s.get(tid, 0.0) + dt
                self._sprint_dur_s[tid] = dur
                if dur >= _SPRINT_MIN_DURATION_S and not self._sprint_counted.get(tid, False):
                    self._sprint_count[tid] = self._sprint_count.get(tid, 0) + 1
                    self._sprint_counted[tid] = True
            else:
                self._sprint_dur_s[tid] = 0.0
                self._sprint_counted[tid] = False

            if speed_kmh > self._top_speed_kmh.get(tid, 0.0):
                self._top_speed_kmh[tid] = speed_kmh

            hist = self._smooth_hist.setdefault(tid, deque(maxlen=600))
            hist.append(smooth_xy)

            area_m2, _ = self._update_area_coverage(tid, smooth_xy, frame_idx)

            p.speed_mps = speed_mps
            p.speed_kmh = speed_kmh
            p.distance_run_m = self._total_dist_m.get(tid, 0.0)
            p.area_covered_m2 = area_m2
            p.has_ball = False

        # 2) Ball kinematics
        ball = self._update_ball(
            timestamp_s=timestamp_s,
            ball_pitch_xy_m=ball_pitch_xy_m,
            ball_bbox_xyxy=ball_bbox_xyxy,
            ball_center_px=ball_center_px,
            ball_is_interpolated=ball_is_interpolated,
        )

        # 3) Possession & pass / turnover detection
        carrier: TrackedPlayerFrame | None = None
        if ball.pitch_xy_m is not None:
            bx, by = ball.pitch_xy_m
            best_dist = float("inf")
            for p in players:
                if p.team_id not in (0, 1) or p.role == "REF":
                    continue
                d = math.hypot(p.pitch_xy_m[0] - bx, p.pitch_xy_m[1] - by)
                if d < best_dist:
                    best_dist = d
                    carrier = p

            if carrier is not None and best_dist <= POSSESSION_CONTROL_RADIUS_M:
                carrier.has_ball = True
                pid = carrier.track_id
                pteam = carrier.team_id
                ball.possessing_player_id = pid
                ball.possessing_team = pteam
                self._possession_frames[pteam] = self._possession_frames.get(pteam, 0) + 1

                prev_pid = self._last_poss_player_id
                prev_team = self._last_poss_team
                seg_dist = self._ball_seg_dist_m

                if prev_pid is None or prev_team is None:
                    events.append(
                        {
                            "type": "TOUCH",
                            "player_id": pid,
                            "team_id": pteam,
                            "frame_idx": frame_idx,
                            "timestamp_s": timestamp_s,
                        }
                    )
                    self._ball_seg_dist_m = 0.0
                elif pid != prev_pid:
                    if pteam == prev_team and seg_dist > _PASS_MIN_DIST_M:
                        events.append(
                            {
                                "type": "PASS_COMPLETED",
                                "passer_id": prev_pid,
                                "passer_team": prev_team,
                                "receiver_id": pid,
                                "receiver_team": pteam,
                                "distance_m": seg_dist,
                                "frame_idx": frame_idx,
                                "timestamp_s": timestamp_s,
                            }
                        )
                    elif pteam != prev_team and seg_dist > _TURNOVER_MIN_DIST_M:
                        events.append(
                            {
                                "type": "TURNOVER",
                                "passer_id": prev_pid,
                                "passer_team": prev_team,
                                "interceptor_id": pid,
                                "interceptor_team": pteam,
                                "distance_m": seg_dist,
                                "frame_idx": frame_idx,
                                "timestamp_s": timestamp_s,
                            }
                        )
                    events.append(
                        {
                            "type": "TOUCH",
                            "player_id": pid,
                            "team_id": pteam,
                            "frame_idx": frame_idx,
                            "timestamp_s": timestamp_s,
                        }
                    )
                    self._ball_seg_dist_m = 0.0
                elif self._frames_since_control >= 10:
                    events.append(
                        {
                            "type": "TOUCH",
                            "player_id": pid,
                            "team_id": pteam,
                            "frame_idx": frame_idx,
                            "timestamp_s": timestamp_s,
                        }
                    )

                self._last_poss_player_id = pid
                self._last_poss_team = pteam
                self._frames_since_control = 0
                ball.segment_distance_m = self._ball_seg_dist_m
            else:
                carrier = None
                self._frames_since_control += 1
        else:
            self._frames_since_control += 1

        total_poss = self._possession_frames[0] + self._possession_frames[1]
        if total_poss > 0:
            p0 = round(100.0 * self._possession_frames[0] / total_poss, 1)
            possession_pct = (p0, round(100.0 - p0, 1))
        else:
            possession_pct = (50.0, 50.0)

        # 4) Defensive TeamTacticalLine for both teams
        goals_map = self._resolve_defending_goals(players, defending_goal_x)
        team_lines: dict[int, TeamTacticalLine] = {
            0: self._compute_team_line(0, players, goals_map[0]),
            1: self._compute_team_line(1, players, goals_map[1]),
        }

        # 5) Inter-player links (back-line links + ball-carrier pressing distance)
        inter_player_links: list[dict[str, Any]] = []
        for tid in (0, 1):
            tl = team_lines[tid]
            for i in range(len(tl.defender_ids) - 1):
                p1_m = tl.defender_points_m[i]
                p2_m = tl.defender_points_m[i + 1]
                inter_player_links.append(
                    {
                        "type": "BACK_LINE",
                        "p1_id": tl.defender_ids[i],
                        "p2_id": tl.defender_ids[i + 1],
                        "p1_m": [p1_m[0], p1_m[1]],
                        "p2_m": [p2_m[0], p2_m[1]],
                        "distance_m": tl.adjacent_gaps_m[i],
                        "team_id": tid,
                    }
                )

        if carrier is not None:
            opp_team = 1 - carrier.team_id
            opponents = [
                p for p in players if p.team_id == opp_team and p.role != "REF"
            ]
            if opponents:
                cx, cy = carrier.pitch_xy_m
                closest_def = min(
                    opponents, key=lambda o: math.hypot(o.pitch_xy_m[0] - cx, o.pitch_xy_m[1] - cy)
                )
                press_dist = math.hypot(
                    closest_def.pitch_xy_m[0] - cx, closest_def.pitch_xy_m[1] - cy
                )
                inter_player_links.append(
                    {
                        "type": "PRESSING",
                        "p1_id": carrier.track_id,
                        "p2_id": closest_def.track_id,
                        "p1_m": [float(cx), float(cy)],
                        "p2_m": [float(closest_def.pitch_xy_m[0]), float(closest_def.pitch_xy_m[1])],
                        "distance_m": press_dist,
                        "team_id": opp_team,
                    }
                )

        return {
            "players": players,
            "ball": ball,
            "ball_velocity_mps": self._ball_vel_mps,
            "team_lines": team_lines,
            "inter_player_links": inter_player_links,
            "possession_pct": possession_pct,
            "events": events,
            "defending_goal_x": goals_map,
            "player_histories": {tid: list(dq) for tid, dq in self._smooth_hist.items()},
        }

    def get_player_kinematics(self, track_id: int) -> dict[str, Any]:
        """Return aggregated biomechanics metrics and convex hull points for a track."""
        return {
            "total_distance_m": self._total_dist_m.get(track_id, 0.0),
            "high_intensity_m": self._high_intensity_m.get(track_id, 0.0),
            "sprint_count": self._sprint_count.get(track_id, 0),
            "top_speed_kmh": self._top_speed_kmh.get(track_id, 0.0),
            "area_covered_m2": self._area_covered_m2.get(track_id, 0.0),
            "hull_points_m": list(self._hull_points_m.get(track_id, [])),
        }


__all__ = ["LiveBiomechanicsAndTacticsEngine"]
