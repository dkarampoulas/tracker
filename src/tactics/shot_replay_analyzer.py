"""Shot geometry, calibrated xG fallback, shot detection, and replay root-cause analysis."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Callable

import numpy as np

from src.config import (
    DEFENSIVE_GAP_THRESHOLD_M,
    GOAL_CENTER_Y_M,
    GOAL_Y_MAX_M,
    GOAL_Y_MIN_M,
    LINE_BREAK_DEPTH_M,
    PENALTY_BOX_LENGTH_M,
    PENALTY_BOX_Y_MAX_M,
    PENALTY_BOX_Y_MIN_M,
    PITCH_LENGTH_M,
    SHOT_MIN_SPEED_KMH,
    SIX_YARD_LENGTH_M,
    SIX_YARD_Y_MAX_M,
    SIX_YARD_Y_MIN_M,
    UNMARKED_RADIUS_M,
)
from src.schemas import (
    BallFrameState,
    ShotEvent,
    TacticalMistake,
    TeamTacticalLine,
    TrackedPlayerFrame,
)

_SHOT_MAX_DIST_TO_GOAL_LINE_M: float = 38.0
_SHOT_IMPULSE_DELTA_KMH: float = 18.0
_SHOT_IMPULSE_MIN_SPEED_KMH: float = 28.0
_SHOT_MAX_CONE_DEV_DEG: float = 26.0
_REPLAY_LOOKBACK_S: float = 2.5
_REPLAY_LOOKAHEAD_S: float = 0.6


def compute_goal_angle_deg(
    origin_m: tuple[float, float], target_goal_x_m: float
) -> float:
    """Exact subtended shooting angle (degrees) between both goalposts."""
    ox, oy = origin_m
    v1x, v1y = target_goal_x_m - ox, GOAL_Y_MIN_M - oy
    v2x, v2y = target_goal_x_m - ox, GOAL_Y_MAX_M - oy
    cross = v1x * v2y - v1y * v2x
    dot = v1x * v2x + v1y * v2y
    return math.degrees(math.atan2(abs(cross), dot))


def _point_in_triangle(
    pt: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    eps: float = 1e-6,
) -> bool:
    def _cross(
        p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]
    ) -> float:
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

    tri_area2 = abs(_cross(a, b, c))
    if tri_area2 < 1e-5:
        return False

    d1 = _cross(pt, a, b)
    d2 = _cross(pt, b, c)
    d3 = _cross(pt, c, a)

    has_neg = (d1 < -eps) or (d2 < -eps) or (d3 < -eps)
    has_pos = (d1 > eps) or (d2 > eps) or (d3 > eps)
    return not (has_neg and has_pos)


def count_defenders_in_cone(
    origin_m: tuple[float, float],
    target_goal_x_m: float,
    defender_positions_m: list[tuple[float, float]],
) -> int:
    """Count defenders inside the triangle [origin, near_post, far_post]."""
    post_low = (target_goal_x_m, GOAL_Y_MIN_M)
    post_high = (target_goal_x_m, GOAL_Y_MAX_M)
    count = 0
    for pos in defender_positions_m:
        if _point_in_triangle(pos, origin_m, post_low, post_high):
            count += 1
    return count


def is_shot_on_target(
    origin_m: tuple[float, float],
    velocity_mps: tuple[float, float],
    target_goal_x_m: float,
) -> bool:
    """Return True if the ray origin + t*velocity hits the goal mouth [Y_MIN, Y_MAX]."""
    vx, vy = velocity_mps
    if abs(vx) < 1e-6:
        return False
    t = (target_goal_x_m - origin_m[0]) / vx
    if t <= 0.0:
        return False
    y_hit = origin_m[1] + t * vy
    return GOAL_Y_MIN_M <= y_hit <= GOAL_Y_MAX_M


def analytic_xg_fallback(
    distance_m: float,
    goal_angle_deg: float,
    closest_defender_m: float,
    defenders_in_cone: int = 1,
    play_pattern: str = "Open Play",
) -> float:
    """Calibrated logistic xG fallback when an external ML predictor is unavailable."""
    dist = max(float(distance_m), 0.5)
    angle_rad = math.radians(max(float(goal_angle_deg), 0.1))
    def_dist = min(max(float(closest_defender_m), 0.0), 6.0)
    cone_cnt = max(int(defenders_in_cone), 0)

    z = -2.35 - 0.085 * dist + 3.1 * angle_rad + 0.18 * def_dist - 0.42 * cone_cnt
    pattern_low = play_pattern.lower()
    if "penalty" in pattern_low:
        z += 1.80
    elif "corner" in pattern_low:
        z -= 0.18
    elif "free kick" in pattern_low or "foul" in pattern_low:
        z -= 0.10

    xg = 1.0 / (1.0 + math.exp(-z))
    return float(min(max(xg, 0.01), 0.95))


def _angle_between_deg(
    v1: tuple[float, float], v2: tuple[float, float]
) -> float:
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_a = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    cos_a = min(max(cos_a, -1.0), 1.0)
    return math.degrees(math.acos(cos_a))


class ShotAndReplayAnalyzer:
    """Detects live shots, computes geometry/xG, and diagnoses replay mistakes."""

    def __init__(
        self,
        fps: float = 25.0,
        xg_predictor: Callable[[dict[str, Any]], float] | None = None,
        cooldown_s: float = 2.5,
    ) -> None:
        self.fps: float = float(max(fps, 1.0))
        self.xg_predictor = xg_predictor
        self.cooldown_s: float = float(cooldown_s)

        self._buffer: deque[dict[str, Any]] = deque(maxlen=120)
        self._last_shot_t: float = -1e9
        self._last_poss_player_id: int | None = None
        self._last_poss_team: int | None = None
        self._last_poss_t: float = -1e9
        self._prev_ball_xy: tuple[float, float] | None = None
        self._prev_ball_t: float | None = None
        self._prev_ball_speed_kmh: float = 0.0
        self._next_shot_id: int = 1

    def _infer_velocity(
        self,
        timestamp_s: float,
        ball: BallFrameState,
        ball_velocity_mps: tuple[float, float] | None,
    ) -> tuple[float, float]:
        if ball_velocity_mps is not None:
            return (float(ball_velocity_mps[0]), float(ball_velocity_mps[1]))
        if (
            ball.pitch_xy_m is not None
            and self._prev_ball_xy is not None
            and self._prev_ball_t is not None
        ):
            dt = timestamp_s - self._prev_ball_t
            if 0.0 < dt <= 1.0:
                return (
                    (ball.pitch_xy_m[0] - self._prev_ball_xy[0]) / dt,
                    (ball.pitch_xy_m[1] - self._prev_ball_xy[1]) / dt,
                )
        return (0.0, 0.0)

    def _diagnose_replay_mistakes(
        self,
        timestamp_s: float,
        shooter_id: int,
        def_team: int,
        origin_m: tuple[float, float],
        target_goal_x_m: float,
        distance_m: float,
        goal_angle_deg: float,
        closest_defender_id: int | None,
        closest_defender_m: float,
        closest_defender_xy_m: tuple[float, float] | None,
        defenders_in_cone: int,
    ) -> list[TacticalMistake]:
        mistakes: list[TacticalMistake] = []
        window_snaps = [
            s for s in self._buffer if s["timestamp_s"] >= timestamp_s - _REPLAY_LOOKBACK_S
        ]

        # 1) Unmarked attacker
        if closest_defender_m > UNMARKED_RADIUS_M:
            pts = [origin_m]
            if closest_defender_xy_m is not None:
                pts.append(closest_defender_xy_m)
            resp = [closest_defender_id] if closest_defender_id is not None else []
            mistakes.append(
                TacticalMistake(
                    mistake_type="UNMARKED_ATTACKER",
                    responsible_player_ids=resp,
                    team_id=def_team,
                    metric_value=closest_defender_m,
                    metric_unit="m",
                    title_gr="Αμαρκάριστος Επιθετικός",
                    description_gr=(
                        f"Ο επιθετικός #{shooter_id} αφέθηκε ελεύθερος για "
                        f"{closest_defender_m:.1f}m χωρίς αμυντική πίεση."
                    ),
                    highlight_points_m=pts,
                )
            )

        # 2) Defensive gap across [t_shot - 2.5s, t_shot]
        max_gap = 0.0
        gap_ids: list[int] = []
        gap_pts: list[tuple[float, float]] = []
        for snap in window_snaps:
            tl: TeamTacticalLine | None = snap["team_lines"].get(def_team)
            if tl is None or len(tl.adjacent_gaps_m) == 0:
                continue
            for i, gap in enumerate(tl.adjacent_gaps_m):
                if gap > max_gap:
                    max_gap = gap
                    gap_ids = [tl.defender_ids[i], tl.defender_ids[i + 1]]
                    gap_pts = [tl.defender_points_m[i], tl.defender_points_m[i + 1]]

        if max_gap > DEFENSIVE_GAP_THRESHOLD_M:
            mistakes.append(
                TacticalMistake(
                    mistake_type="DEFENSIVE_GAP",
                    responsible_player_ids=gap_ids,
                    team_id=def_team,
                    metric_value=max_gap,
                    metric_unit="m",
                    title_gr="Κενό στην Αμυντική Γραμμή",
                    description_gr=(
                        f"Δημιουργήθηκε κενό {max_gap:.1f}m μεταξύ αμυντικών "
                        f"(#{gap_ids[0]}-#{gap_ids[1]}) στη γραμμή άμυνας."
                    ),
                    highlight_points_m=gap_pts,
                )
            )

        # 3) Broken line depth across [t_shot - 2.5s, t_shot]
        max_delta = 0.0
        broken_id: int | None = None
        broken_pt: tuple[float, float] | None = None
        for snap in window_snaps:
            tl = snap["team_lines"].get(def_team)
            if tl is None or len(tl.defender_points_m) < 3:
                continue
            depths = [abs(pt[0] - target_goal_x_m) for pt in tl.defender_points_m]
            median_d = float(np.median(depths))
            for idx, d in enumerate(depths):
                delta = abs(d - median_d)
                if delta > max_delta:
                    max_delta = delta
                    broken_id = tl.defender_ids[idx]
                    broken_pt = tl.defender_points_m[idx]

        if max_delta > LINE_BREAK_DEPTH_M and broken_id is not None and broken_pt is not None:
            mistakes.append(
                TacticalMistake(
                    mistake_type="BROKEN_LINE_DEPTH",
                    responsible_player_ids=[broken_id],
                    team_id=def_team,
                    metric_value=max_delta,
                    metric_unit="m",
                    title_gr="Σπάσιμο Ευθείας Άμυνας",
                    description_gr=(
                        f"Ο αμυντικός #{broken_id} βγήκε εκτός ευθείας άμυνας "
                        f"κατά {max_delta:.1f}m."
                    ),
                    highlight_points_m=[broken_pt],
                )
            )

        # 4) Open goal cone
        if defenders_in_cone == 0 and distance_m < 24.0:
            resp = [closest_defender_id] if closest_defender_id is not None else []
            mistakes.append(
                TacticalMistake(
                    mistake_type="OPEN_GOAL_CONE",
                    responsible_player_ids=resp,
                    team_id=def_team,
                    metric_value=goal_angle_deg,
                    metric_unit="°",
                    title_gr="Ακάλυπτος Κώνος Εστίας",
                    description_gr=(
                        f"Κανένας αμυντικός στον κώνο εκτέλεσης ({goal_angle_deg:.1f}°) "
                        f"προς την εστία."
                    ),
                    highlight_points_m=[
                        origin_m,
                        (target_goal_x_m, GOAL_Y_MIN_M),
                        (target_goal_x_m, GOAL_Y_MAX_M),
                    ],
                )
            )

        return mistakes

    def update(
        self,
        frame_idx: int,
        timestamp_s: float,
        players: list[TrackedPlayerFrame],
        ball: BallFrameState,
        ball_velocity_mps: tuple[float, float] | None = None,
        team_lines: dict[int, TeamTacticalLine] | None = None,
        defending_goal_x: dict[int, float] | None = None,
        force_shot_hint: dict[str, Any] | None = None,
    ) -> ShotEvent | None:
        """Process one frame snapshot and return a ShotEvent when a shot is detected."""
        vel = self._infer_velocity(timestamp_s, ball, ball_velocity_mps)
        tl_map = team_lines or {}
        goals_map = defending_goal_x or {0: 0.0, 1: PITCH_LENGTH_M}

        if ball.possessing_player_id is not None and ball.possessing_team in (0, 1):
            self._last_poss_player_id = ball.possessing_player_id
            self._last_poss_team = ball.possessing_team
            self._last_poss_t = timestamp_s

        # Store lightweight snapshot in rolling replay buffer
        self._buffer.append(
            {
                "frame_idx": frame_idx,
                "timestamp_s": timestamp_s,
                "ball_xy_m": ball.pitch_xy_m,
                "ball_speed_kmh": ball.speed_kmh,
                "team_lines": {k: v for k, v in tl_map.items()},
                "defending_goal_x": dict(goals_map),
            }
        )

        prev_speed = self._prev_ball_speed_kmh
        if ball.pitch_xy_m is not None:
            self._prev_ball_xy = ball.pitch_xy_m
            self._prev_ball_t = timestamp_s
            self._prev_ball_speed_kmh = ball.speed_kmh

        triggered = False
        shooter_id: int | None = None
        att_team: int | None = None
        origin_m: tuple[float, float] | None = ball.pitch_xy_m
        target_goal_x_m: float = PITCH_LENGTH_M
        shot_speed_kmh: float = ball.speed_kmh
        play_pattern: str = "Open Play"
        forced_on_target: bool | None = None

        if force_shot_hint:
            triggered = True
            shooter_id = force_shot_hint.get("shooter_id")
            att_team = force_shot_hint.get("team_id")
            if force_shot_hint.get("origin_m") is not None:
                o = force_shot_hint["origin_m"]
                origin_m = (float(o[0]), float(o[1]))
            if force_shot_hint.get("velocity_mps") is not None:
                fv = force_shot_hint["velocity_mps"]
                vel = (float(fv[0]), float(fv[1]))
            if force_shot_hint.get("shot_speed_kmh") is not None:
                shot_speed_kmh = float(force_shot_hint["shot_speed_kmh"])
            if force_shot_hint.get("target_goal_x_m") is not None:
                target_goal_x_m = float(force_shot_hint["target_goal_x_m"])
            play_pattern = str(force_shot_hint.get("play_pattern", "Open Play"))
            if "on_target" in force_shot_hint:
                forced_on_target = bool(force_shot_hint["on_target"])
        else:
            if timestamp_s - self._last_shot_t < self.cooldown_s:
                return None
            if origin_m is None:
                return None

            # Identify shooter & attacking team
            if ball.possessing_player_id is not None and ball.possessing_team in (0, 1):
                shooter_id = ball.possessing_player_id
                att_team = ball.possessing_team
            elif (timestamp_s - self._last_poss_t) <= 0.6 and self._last_poss_player_id is not None:
                shooter_id = self._last_poss_player_id
                att_team = self._last_poss_team
            else:
                candidates = [p for p in players if p.team_id in (0, 1) and p.role != "REF"]
                if candidates:
                    nearest = min(
                        candidates,
                        key=lambda p: math.hypot(
                            p.pitch_xy_m[0] - origin_m[0], p.pitch_xy_m[1] - origin_m[1]
                        ),
                    )
                    if (
                        math.hypot(
                            nearest.pitch_xy_m[0] - origin_m[0],
                            nearest.pitch_xy_m[1] - origin_m[1],
                        )
                        <= 4.5
                    ):
                        shooter_id = nearest.track_id
                        att_team = nearest.team_id

            if att_team not in (0, 1) or shooter_id is None:
                return None

            if att_team in goals_map:
                target_goal_x_m = PITCH_LENGTH_M - float(goals_map[att_team])
            else:
                target_goal_x_m = 0.0 if vel[0] < 0 else PITCH_LENGTH_M

            dist_goal_line = abs(origin_m[0] - target_goal_x_m)
            speed_ok = (shot_speed_kmh >= SHOT_MIN_SPEED_KMH) or (
                (shot_speed_kmh - prev_speed) >= _SHOT_IMPULSE_DELTA_KMH
                and shot_speed_kmh >= _SHOT_IMPULSE_MIN_SPEED_KMH
            )
            vel_mag = math.hypot(vel[0], vel[1])
            to_goal = (target_goal_x_m - origin_m[0], GOAL_CENTER_Y_M - origin_m[1])
            angle_dev = _angle_between_deg(vel, to_goal) if vel_mag > 0.5 else 180.0

            if (
                dist_goal_line <= _SHOT_MAX_DIST_TO_GOAL_LINE_M
                and speed_ok
                and angle_dev <= _SHOT_MAX_CONE_DEV_DEG
            ):
                triggered = True

        if not triggered or origin_m is None:
            return None

        # Fill missing shooter/team/goal on forced hints
        if shooter_id is None or att_team not in (0, 1):
            candidates = [p for p in players if p.team_id in (0, 1) and p.role != "REF"]
            if candidates:
                nearest = min(
                    candidates,
                    key=lambda p: math.hypot(
                        p.pitch_xy_m[0] - origin_m[0], p.pitch_xy_m[1] - origin_m[1]
                    ),
                )
                shooter_id = nearest.track_id if shooter_id is None else shooter_id
                att_team = nearest.team_id if att_team not in (0, 1) else att_team
            else:
                shooter_id = -1 if shooter_id is None else shooter_id
                att_team = 0 if att_team not in (0, 1) else att_team

        if not (force_shot_hint and force_shot_hint.get("target_goal_x_m") is not None):
            if att_team in goals_map:
                target_goal_x_m = PITCH_LENGTH_M - float(goals_map[att_team])

        def_team = 1 - att_team
        distance_m = math.hypot(
            target_goal_x_m - origin_m[0], GOAL_CENTER_Y_M - origin_m[1]
        )
        goal_angle_deg = compute_goal_angle_deg(origin_m, target_goal_x_m)

        defenders_all = [
            p for p in players if p.team_id == def_team and p.role != "REF"
        ]
        defenders_outfield = [p for p in defenders_all if p.role != "GK"]
        closest_pool = defenders_outfield if defenders_outfield else defenders_all

        closest_defender_id: int | None = None
        closest_defender_m: float = 15.0
        closest_defender_xy_m: tuple[float, float] | None = None
        if closest_pool:
            closest = min(
                closest_pool,
                key=lambda d: math.hypot(
                    d.pitch_xy_m[0] - origin_m[0], d.pitch_xy_m[1] - origin_m[1]
                ),
            )
            closest_defender_id = closest.track_id
            closest_defender_xy_m = (float(closest.pitch_xy_m[0]), float(closest.pitch_xy_m[1]))
            closest_defender_m = math.hypot(
                closest_defender_xy_m[0] - origin_m[0],
                closest_defender_xy_m[1] - origin_m[1],
            )

        defenders_in_cone = count_defenders_in_cone(
            origin_m,
            target_goal_x_m,
            [(d.pitch_xy_m[0], d.pitch_xy_m[1]) for d in defenders_all],
        )

        on_target = (
            forced_on_target
            if forced_on_target is not None
            else is_shot_on_target(origin_m, vel, target_goal_x_m)
        )

        in_penalty_box = (
            abs(origin_m[0] - target_goal_x_m) <= PENALTY_BOX_LENGTH_M
            and PENALTY_BOX_Y_MIN_M <= origin_m[1] <= PENALTY_BOX_Y_MAX_M
        )
        in_six_yard_box = (
            abs(origin_m[0] - target_goal_x_m) <= SIX_YARD_LENGTH_M
            and SIX_YARD_Y_MIN_M <= origin_m[1] <= SIX_YARD_Y_MAX_M
        )

        features = {
            "distance_m": distance_m,
            "goal_angle_deg": goal_angle_deg,
            "goal_angle_rad": math.radians(goal_angle_deg),
            "closest_defender_m": closest_defender_m,
            "defenders_in_cone": defenders_in_cone,
            "in_penalty_box": int(in_penalty_box),
            "in_six_yard_box": int(in_six_yard_box),
            "shot_speed_kmh": shot_speed_kmh,
            "origin_x_m": origin_m[0],
            "origin_y_m": origin_m[1],
            "play_pattern": play_pattern,
            "on_target": int(on_target),
        }

        if self.xg_predictor is not None:
            try:
                xg_val = float(self.xg_predictor(features))
                if not math.isfinite(xg_val):
                    raise ValueError("Non-finite xG prediction")
                xg = float(min(max(xg_val, 0.01), 0.98))
            except Exception:
                xg = analytic_xg_fallback(
                    distance_m,
                    goal_angle_deg,
                    closest_defender_m,
                    defenders_in_cone,
                    play_pattern,
                )
        else:
            xg = analytic_xg_fallback(
                distance_m,
                goal_angle_deg,
                closest_defender_m,
                defenders_in_cone,
                play_pattern,
            )

        mistakes = self._diagnose_replay_mistakes(
            timestamp_s=timestamp_s,
            shooter_id=shooter_id,
            def_team=def_team,
            origin_m=origin_m,
            target_goal_x_m=target_goal_x_m,
            distance_m=distance_m,
            goal_angle_deg=goal_angle_deg,
            closest_defender_id=closest_defender_id,
            closest_defender_m=closest_defender_m,
            closest_defender_xy_m=closest_defender_xy_m,
            defenders_in_cone=defenders_in_cone,
        )

        shot_event = ShotEvent(
            shot_id=self._next_shot_id,
            frame_idx=frame_idx,
            timestamp_s=timestamp_s,
            shooter_id=shooter_id,
            team_id=att_team,
            origin_m=origin_m,
            target_goal_x_m=target_goal_x_m,
            shot_speed_kmh=shot_speed_kmh,
            distance_m=distance_m,
            goal_angle_deg=goal_angle_deg,
            closest_defender_id=closest_defender_id,
            closest_defender_m=closest_defender_m,
            closest_defender_xy_m=closest_defender_xy_m,
            defenders_in_cone=defenders_in_cone,
            on_target=on_target,
            xg=xg,
            mistakes=mistakes,
            replay_start_frame=max(0, frame_idx - int(round(_REPLAY_LOOKBACK_S * self.fps))),
            replay_peak_frame=frame_idx,
            replay_end_frame=frame_idx + int(round(_REPLAY_LOOKAHEAD_S * self.fps)),
        )

        self._next_shot_id += 1
        self._last_shot_t = timestamp_s
        return shot_event


__all__ = [
    "ShotAndReplayAnalyzer",
    "compute_goal_angle_deg",
    "count_defenders_in_cone",
    "is_shot_on_target",
    "analytic_xg_fallback",
]
