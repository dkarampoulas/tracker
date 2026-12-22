"""Corner and free-kick detection with Hungarian marking and box gap analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment

from src.config import (
    FREE_KICK_WALL_MIN_M,
    GOAL_CENTER_Y_M,
    PITCH_CORNERS_M,
    PITCH_LENGTH_M,
    SET_PIECE_GAP_DIST_M,
    SET_PIECE_GAP_MIN_AREA_M2,
    SET_PIECE_STATIONARY_SPEED_KMH,
    UNMARKED_RADIUS_M,
)
from src.schemas import BallFrameState, SetPieceReport, TacticalMistake, TrackedPlayerFrame

_CORNER_RADIUS_M: float = 4.5
_CORNER_HOLD_S: float = 0.5
_FOUL_HOLD_S: float = 0.6
_FOUL_MIN_GOAL_LINE_M: float = 16.5
_FOUL_MAX_GOAL_LINE_M: float = 38.0
_FOUL_TAKER_RADIUS_M: float = 3.2
_WALL_PERP_HALF_WIDTH_M: float = 3.5
_WALL_MAX_DIST_FROM_BALL_M: float = 16.0
_WALL_COMPLIANT_TOL_M: float = 9.0
_MARKING_ZONE_DEPTH_M: float = 26.0
_GOAL_SIDE_TOL_M: float = 0.8
_SET_PIECE_LINE_DEV_M: float = 2.8


class SetPieceAnalyzer:
    """Detects corners/free kicks and audits wall distance, marking, and box gaps."""

    def __init__(self, fps: float = 25.0, cooldown_s: float = 3.0) -> None:
        self.fps: float = float(max(fps, 1.0))
        self.cooldown_s: float = float(cooldown_s)

        self._stationary_start_t: float | None = None
        self._stationary_kind: str | None = None
        self._last_event_t: float = -1e9
        self._next_event_id: int = 1

    def _infer_attacking_team(
        self,
        ball_xy_m: tuple[float, float],
        players: list[TrackedPlayerFrame],
        target_goal_x_m: float,
    ) -> int:
        candidates = [p for p in players if p.team_id in (0, 1) and p.role != "REF"]
        if not candidates:
            return 0
        closest = min(
            candidates,
            key=lambda p: math.hypot(
                p.pitch_xy_m[0] - ball_xy_m[0], p.pitch_xy_m[1] - ball_xy_m[1]
            ),
        )
        d_closest = math.hypot(
            closest.pitch_xy_m[0] - ball_xy_m[0], closest.pitch_xy_m[1] - ball_xy_m[1]
        )
        if d_closest <= 4.5:
            return closest.team_id
        # Fallback: attacking team is the one with fewer players closest to the goal line
        c0 = sum(1 for p in candidates if p.team_id == 0 and abs(p.pitch_xy_m[0] - target_goal_x_m) < 16.5)
        c1 = sum(1 for p in candidates if p.team_id == 1 and abs(p.pitch_xy_m[0] - target_goal_x_m) < 16.5)
        return 0 if c0 <= c1 else 1

    def update(
        self,
        frame_idx: int,
        timestamp_s: float,
        players: list[TrackedPlayerFrame],
        ball: BallFrameState,
        defending_goal_x: dict[int, float] | None = None,
    ) -> SetPieceReport | None:
        """Monitor stationary ball frames and emit a SetPieceReport when triggered."""
        del defending_goal_x  # Goal side is unambiguously nearest to the dead ball.
        if (timestamp_s - self._last_event_t) < self.cooldown_s:
            return None
        if ball.pitch_xy_m is None or ball.speed_kmh >= SET_PIECE_STATIONARY_SPEED_KMH:
            self._stationary_start_t = None
            self._stationary_kind = None
            return None

        bx, by = ball.pitch_xy_m
        target_goal_x_m = 0.0 if bx < PITCH_LENGTH_M / 2.0 else PITCH_LENGTH_M

        corner_dist = min(math.hypot(bx - cx, by - cy) for cx, cy in PITCH_CORNERS_M)
        dist_goal_line = min(bx, PITCH_LENGTH_M - bx)

        candidate_kind: str | None = None
        hold_required = _CORNER_HOLD_S

        if corner_dist <= _CORNER_RADIUS_M:
            candidate_kind = "CORNER"
            hold_required = _CORNER_HOLD_S
        elif _FOUL_MIN_GOAL_LINE_M <= dist_goal_line <= _FOUL_MAX_GOAL_LINE_M:
            att_team = self._infer_attacking_team((bx, by), players, target_goal_x_m)
            def_team = 1 - att_team
            has_taker = any(
                p.team_id == att_team
                and math.hypot(p.pitch_xy_m[0] - bx, p.pitch_xy_m[1] - by) < _FOUL_TAKER_RADIUS_M
                for p in players
            )
            def_in_zone = sum(
                1
                for p in players
                if p.team_id == def_team
                and p.role != "REF"
                and abs(p.pitch_xy_m[0] - target_goal_x_m) <= max(dist_goal_line + 2.0, 22.0)
            )
            if has_taker and def_in_zone >= 2:
                candidate_kind = "FOUL_FREE_KICK"
                hold_required = _FOUL_HOLD_S

        if candidate_kind is None:
            self._stationary_start_t = None
            self._stationary_kind = None
            return None

        if self._stationary_kind != candidate_kind or self._stationary_start_t is None:
            self._stationary_kind = candidate_kind
            self._stationary_start_t = timestamp_s
            return None

        if (timestamp_s - self._stationary_start_t) < hold_required:
            return None

        att_team = self._infer_attacking_team((bx, by), players, target_goal_x_m)
        report = self.analyze_snapshot(
            frame_idx=frame_idx,
            timestamp_s=timestamp_s,
            set_piece_type=candidate_kind,
            attacking_team=att_team,
            ball_xy_m=(bx, by),
            players=players,
            target_goal_x_m=target_goal_x_m,
        )
        self._last_event_t = timestamp_s
        self._stationary_start_t = None
        self._stationary_kind = None
        return report

    def analyze_snapshot(
        self,
        frame_idx: int,
        timestamp_s: float,
        set_piece_type: str,
        attacking_team: int,
        ball_xy_m: tuple[float, float],
        players: list[TrackedPlayerFrame],
        target_goal_x_m: float | None = None,
        event_id: int | None = None,
    ) -> SetPieceReport:
        """Analyze a single set-piece frame for wall compliance, marking, and gaps."""
        bx, by = float(ball_xy_m[0]), float(ball_xy_m[1])
        gx = (
            float(target_goal_x_m)
            if target_goal_x_m is not None
            else (0.0 if bx < PITCH_LENGTH_M / 2.0 else PITCH_LENGTH_M)
        )
        gy = GOAL_CENTER_Y_M
        ball_to_goal_m = math.hypot(gx - bx, gy - by)

        def_team = 1 - attacking_team
        attackers = [p for p in players if p.team_id == attacking_team and p.role != "REF"]
        defenders = [p for p in players if p.team_id == def_team and p.role != "REF"]

        taker: TrackedPlayerFrame | None = None
        if attackers:
            taker = min(
                attackers,
                key=lambda p: math.hypot(p.pitch_xy_m[0] - bx, p.pitch_xy_m[1] - by),
            )
        taker_id = taker.track_id if taker is not None else None

        mistakes: list[TacticalMistake] = []

        # 1) Wall check for direct/indirect free kicks
        wall_player_ids: list[int] = []
        wall_distance_m: float | None = None
        wall_compliant_915m: bool | None = None
        if set_piece_type == "FOUL_FREE_KICK" and ball_to_goal_m > 1.0:
            ux = (gx - bx) / ball_to_goal_m
            uy = (gy - by) / ball_to_goal_m
            wall_defs: list[tuple[TrackedPlayerFrame, float]] = []
            for d in defenders:
                if d.role == "GK":
                    continue
                rx = d.pitch_xy_m[0] - bx
                ry = d.pitch_xy_m[1] - by
                proj = rx * ux + ry * uy
                perp = abs(ux * ry - uy * rx)
                if (
                    0.5 <= proj <= min(_WALL_MAX_DIST_FROM_BALL_M, ball_to_goal_m - 1.0)
                    and perp <= _WALL_PERP_HALF_WIDTH_M
                ):
                    wall_defs.append((d, math.hypot(rx, ry)))

            if wall_defs:
                wall_defs.sort(key=lambda item: item[1])
                wall_player_ids = [d.track_id for d, _ in wall_defs]
                wall_distance_m = wall_defs[0][1]
                wall_compliant_915m = wall_distance_m >= _WALL_COMPLIANT_TOL_M
                if not wall_compliant_915m:
                    w_pt = wall_defs[0][0].pitch_xy_m
                    mistakes.append(
                        TacticalMistake(
                            mistake_type="BROKEN_LINE_DEPTH",
                            responsible_player_ids=list(wall_player_ids),
                            team_id=def_team,
                            metric_value=wall_distance_m,
                            metric_unit="m",
                            title_gr="ΤΕΙΧΟΣ < 9.15m",
                            description_gr=(
                                f"Το τείχος βρίσκεται στα {wall_distance_m:.2f}m από την μπάλα "
                                f"(υποχρεωτική απόσταση {FREE_KICK_WALL_MIN_M:.2f}m)."
                            ),
                            highlight_points_m=[(bx, by), (float(w_pt[0]), float(w_pt[1]))],
                        )
                    )

        # 2) Hungarian assignment for unmarked attackers
        wall_id_set = set(wall_player_ids)
        att_runners = [
            p
            for p in attackers
            if p.track_id != taker_id
            and abs(p.pitch_xy_m[0] - gx) <= _MARKING_ZONE_DEPTH_M
        ]
        def_markers = [
            p
            for p in defenders
            if p.role != "GK" and p.track_id not in wall_id_set
        ]

        unmarked_attackers: list[dict[str, Any]] = []
        matched_pairs: list[tuple[TrackedPlayerFrame, TrackedPlayerFrame]] = []

        if att_runners:
            if def_markers:
                cost = np.zeros((len(att_runners), len(def_markers)), dtype=np.float64)
                for r, att in enumerate(att_runners):
                    ax, ay = att.pitch_xy_m
                    for c, df in enumerate(def_markers):
                        cost[r, c] = math.hypot(df.pitch_xy_m[0] - ax, df.pitch_xy_m[1] - ay)

                row_ind, col_ind = linear_sum_assignment(cost)
                assigned_rows: dict[int, int] = {
                    int(r): int(c) for r, c in zip(row_ind, col_ind)
                }

                for r, att in enumerate(att_runners):
                    ax, ay = float(att.pitch_xy_m[0]), float(att.pitch_xy_m[1])
                    if r in assigned_rows:
                        c = assigned_rows[r]
                        marker = def_markers[c]
                        dist = float(cost[r, c])
                        matched_pairs.append((att, marker))
                        nd_id: int | None = marker.track_id
                    else:
                        # Unassigned attacker (outnumbered defense)
                        nearest_idx = int(np.argmin(cost[r]))
                        dist = float(cost[r, nearest_idx])
                        nd_id = def_markers[nearest_idx].track_id

                    if (r not in assigned_rows) or dist > UNMARKED_RADIUS_M:
                        unmarked_attackers.append(
                            {
                                "player_id": att.track_id,
                                "nearest_defender_id": nd_id,
                                "distance_m": dist,
                                "pos_m": [ax, ay],
                            }
                        )
                        resp = [nd_id] if nd_id is not None else []
                        mistakes.append(
                            TacticalMistake(
                                mistake_type="UNMARKED_ATTACKER",
                                responsible_player_ids=resp,
                                team_id=def_team,
                                metric_value=dist,
                                metric_unit="m",
                                title_gr="Αμαρκάριστος Επιθετικός σε Στατική Φάση",
                                description_gr=(
                                    f"Ο επιθετικός #{att.track_id} έμεινε ελεύθερος στα "
                                    f"{dist:.1f}m από τον πλησιέστερο αμυντικό."
                                ),
                                highlight_points_m=[(ax, ay)],
                            )
                        )
            else:
                for att in att_runners:
                    ax, ay = float(att.pitch_xy_m[0]), float(att.pitch_xy_m[1])
                    unmarked_attackers.append(
                        {
                            "player_id": att.track_id,
                            "nearest_defender_id": None,
                            "distance_m": 15.0,
                            "pos_m": [ax, ay],
                        }
                    )
                    mistakes.append(
                        TacticalMistake(
                            mistake_type="UNMARKED_ATTACKER",
                            responsible_player_ids=[],
                            team_id=def_team,
                            metric_value=15.0,
                            metric_unit="m",
                            title_gr="Αμαρκάριστος Επιθετικός σε Στατική Φάση",
                            description_gr=(
                                f"Ο επιθετικός #{att.track_id} δεν έχει κανέναν "
                                f"διαθέσιμο αμυντικό μαρκαρίσματος."
                            ),
                            highlight_points_m=[(ax, ay)],
                        )
                    )

        unmarked_attackers.sort(key=lambda item: -item["distance_m"])

        # 3) Defensive box gaps (1.0m grid inside |x - gx| <= 15.0, Y ∈ [18.0, 50.0])
        defensive_gaps: list[dict[str, Any]] = []
        if defenders:
            if gx >= PITCH_LENGTH_M / 2.0:
                xs = np.arange(gx - 14.5, gx, 1.0)
            else:
                xs = np.arange(gx + 0.5, gx + 15.0, 1.0)
            ys = np.arange(18.5, 50.0, 1.0)
            grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")

            def_pts = np.asarray(
                [(d.pitch_xy_m[0], d.pitch_xy_m[1]) for d in defenders], dtype=np.float64
            )
            min_dists = np.full(grid_x.shape, np.inf, dtype=np.float64)
            for dx_p, dy_p in def_pts:
                dists = np.hypot(grid_x - dx_p, grid_y - dy_p)
                min_dists = np.minimum(min_dists, dists)

            gap_mask = min_dists > SET_PIECE_GAP_DIST_M
            labels, num_features = label(gap_mask)
            for comp_id in range(1, num_features + 1):
                comp_mask = labels == comp_id
                area_m2 = float(np.sum(comp_mask))
                if area_m2 < SET_PIECE_GAP_MIN_AREA_M2:
                    continue
                cx = float(np.mean(grid_x[comp_mask]))
                cy = float(np.mean(grid_y[comp_mask]))
                radius_m = math.sqrt(area_m2 / math.pi)
                min_def_d = float(np.min(min_dists[comp_mask]))
                defensive_gaps.append(
                    {
                        "centroid_m": [cx, cy],
                        "area_m2": area_m2,
                        "radius_m": radius_m,
                        "min_defender_dist_m": min_def_d,
                    }
                )
                closest_defs = sorted(
                    defenders,
                    key=lambda d: math.hypot(d.pitch_xy_m[0] - cx, d.pitch_xy_m[1] - cy),
                )[:2]
                mistakes.append(
                    TacticalMistake(
                        mistake_type="DEFENSIVE_GAP",
                        responsible_player_ids=[d.track_id for d in closest_defs],
                        team_id=def_team,
                        metric_value=area_m2,
                        metric_unit="m²",
                        title_gr="Κενή Ζώνη στην Περιοχή",
                        description_gr=(
                            f"Ακάλυπτη επικίνδυνη ζώνη {area_m2:.1f}m² στην περιοχή "
                            f"(απόσταση αμυντικών ≥ {min_def_d:.1f}m)."
                        ),
                        highlight_points_m=[(cx, cy)],
                    )
                )

        defensive_gaps.sort(key=lambda item: -item["area_m2"])

        # 4) Out-of-position defenders: (a) goal-side error, (b) broken set-piece line depth
        out_of_position_defenders: list[dict[str, Any]] = []
        flagged_keys: set[tuple[int, str]] = set()

        for att, marker in matched_pairs:
            dist_def_goal = math.hypot(marker.pitch_xy_m[0] - gx, marker.pitch_xy_m[1] - gy)
            dist_att_goal = math.hypot(att.pitch_xy_m[0] - gx, att.pitch_xy_m[1] - gy)
            if dist_def_goal > dist_att_goal + _GOAL_SIDE_TOL_M:
                offset = dist_def_goal - dist_att_goal
                key = (marker.track_id, "GOAL_SIDE_ERROR")
                if key not in flagged_keys:
                    flagged_keys.add(key)
                    mx, my = float(marker.pitch_xy_m[0]), float(marker.pitch_xy_m[1])
                    out_of_position_defenders.append(
                        {
                            "player_id": marker.track_id,
                            "reason": "GOAL_SIDE_ERROR",
                            "offset_m": offset,
                            "pos_m": [mx, my],
                        }
                    )
                    mistakes.append(
                        TacticalMistake(
                            mistake_type="GOAL_SIDE_ERROR",
                            responsible_player_ids=[marker.track_id],
                            team_id=def_team,
                            metric_value=offset,
                            metric_unit="m",
                            title_gr="Λάθος Πλευρά Εστίας",
                            description_gr=(
                                f"Ο αμυντικός #{marker.track_id} βρίσκεται {offset:.1f}m πιο μακριά "
                                f"από την εστία σε σχέση με τον επιθετικό #{att.track_id}."
                            ),
                            highlight_points_m=[
                                (mx, my),
                                (float(att.pitch_xy_m[0]), float(att.pitch_xy_m[1])),
                            ],
                        )
                    )

        zone_defs = [
            d for d in def_markers if abs(d.pitch_xy_m[0] - gx) <= _MARKING_ZONE_DEPTH_M
        ]
        if len(zone_defs) >= 3:
            depths = [abs(d.pitch_xy_m[0] - gx) for d in zone_defs]
            med_depth = float(np.median(depths))
            for d, depth in zip(zone_defs, depths):
                signed_offset = depth - med_depth
                if abs(signed_offset) > _SET_PIECE_LINE_DEV_M:
                    key = (d.track_id, "BROKEN_LINE_DEPTH")
                    if key not in flagged_keys:
                        flagged_keys.add(key)
                        dx_m, dy_m = float(d.pitch_xy_m[0]), float(d.pitch_xy_m[1])
                        direction_gr = "πιο ψηλά" if signed_offset > 0 else "πιο βαθιά"
                        out_of_position_defenders.append(
                            {
                                "player_id": d.track_id,
                                "reason": "BROKEN_LINE_DEPTH",
                                "offset_m": abs(signed_offset),
                                "pos_m": [dx_m, dy_m],
                            }
                        )
                        mistakes.append(
                            TacticalMistake(
                                mistake_type="BROKEN_LINE_DEPTH",
                                responsible_player_ids=[d.track_id],
                                team_id=def_team,
                                metric_value=abs(signed_offset),
                                metric_unit="m",
                                title_gr="Εκτός Γραμμής Στατικής Φάσης",
                                description_gr=(
                                    f"Ο αμυντικός #{d.track_id} στέκεται {abs(signed_offset):.1f}m "
                                    f"{direction_gr} από τη μέση γραμμή άμυνας ({med_depth:.1f}m)."
                                ),
                                highlight_points_m=[(dx_m, dy_m)],
                            )
                        )

        eid = event_id if event_id is not None else self._next_event_id
        if event_id is None:
            self._next_event_id += 1

        return SetPieceReport(
            event_id=eid,
            set_piece_type=set_piece_type,
            frame_idx=frame_idx,
            timestamp_s=timestamp_s,
            attacking_team=attacking_team,
            taker_id=taker_id,
            ball_xy_m=(bx, by),
            ball_to_goal_m=ball_to_goal_m,
            wall_distance_m=wall_distance_m,
            wall_compliant_915m=wall_compliant_915m,
            wall_player_ids=wall_player_ids,
            unmarked_attackers=unmarked_attackers,
            defensive_gaps=defensive_gaps,
            out_of_position_defenders=out_of_position_defenders,
            mistakes=mistakes,
        )


__all__ = ["SetPieceAnalyzer"]
