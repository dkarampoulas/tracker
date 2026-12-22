"""Cumulative per-player match statistics, live ratings, and mistake leaderboard."""

from __future__ import annotations

from typing import Any

from src.schemas import PlayerMatchStats, ShotEvent, TacticalMistake


class PlayerRatingsAndStatsAggregator:
    """Aggregates kinematics, actions, mistakes, ratings, and team summaries."""

    def __init__(self) -> None:
        self._stats: dict[int, PlayerMatchStats] = {}
        self._team_xg: dict[int, float] = {0: 0.0, 1: 0.0}
        self._team_sot: dict[int, int] = {0: 0, 1: 0}
        self._team_soff: dict[int, int] = {0: 0, 1: 0}

    def _get_or_create(
        self,
        track_id: int,
        team_id: int = 0,
        display_name: str | None = None,
    ) -> PlayerMatchStats:
        stats = self._stats.get(track_id)
        if stats is None:
            stats = PlayerMatchStats(
                track_id=track_id,
                team_id=team_id,
                display_name=display_name or f"#{track_id}",
            )
            self._stats[track_id] = stats
        else:
            if team_id in (0, 1, 2):
                stats.team_id = team_id
            if display_name:
                stats.display_name = display_name
        return stats

    def compute_live_rating(self, stats: PlayerMatchStats) -> float:
        """Compute live match rating clamped to [3.0, 10.0]."""
        rating = 6.5
        rating += stats.xg_total * 1.4
        rating += stats.shots_on_target * 0.45
        rating -= stats.shots_off_target * 0.12
        rating += stats.interceptions * 0.35
        if stats.passes_attempted >= 2:
            rating += (stats.pass_accuracy_pct - 70.0) / 100.0 * 0.8
        rating -= stats.mistakes_total * 0.35
        return float(min(max(rating, 3.0), 10.0))

    def sync_kinematics(
        self,
        track_id: int,
        team_id: int,
        kin: dict[str, Any],
        display_name: str | None = None,
    ) -> None:
        """Synchronize running/speed/coverage metrics from the live kinematics engine."""
        if track_id is None or track_id < 0:
            return
        stats = self._get_or_create(track_id, team_id, display_name)
        if "total_distance_m" in kin:
            stats.total_distance_m = float(kin["total_distance_m"])
        if "high_intensity_m" in kin:
            stats.high_intensity_m = float(kin["high_intensity_m"])
        if "sprint_count" in kin:
            stats.sprint_count = int(kin["sprint_count"])
        if "top_speed_kmh" in kin:
            stats.top_speed_kmh = float(kin["top_speed_kmh"])
        if "area_covered_m2" in kin:
            stats.area_covered_m2 = float(kin["area_covered_m2"])
        if "hull_points_m" in kin:
            stats.hull_points_m = [
                (float(pt[0]), float(pt[1])) for pt in kin["hull_points_m"]
            ]
        stats.live_rating = self.compute_live_rating(stats)

    def record_touch(self, track_id: int, team_id: int) -> None:
        if track_id is None or track_id < 0:
            return
        stats = self._get_or_create(track_id, team_id)
        stats.touches += 1
        stats.live_rating = self.compute_live_rating(stats)

    def record_pass(self, passer_id: int, passer_team: int, completed: bool) -> None:
        if passer_id is None or passer_id < 0:
            return
        stats = self._get_or_create(passer_id, passer_team)
        stats.passes_attempted += 1
        if completed:
            stats.passes_completed += 1
        stats.pass_accuracy_pct = (
            100.0 * stats.passes_completed / stats.passes_attempted
            if stats.passes_attempted > 0
            else 0.0
        )
        stats.live_rating = self.compute_live_rating(stats)

    def record_interception(self, interceptor_id: int, interceptor_team: int) -> None:
        if interceptor_id is None or interceptor_id < 0:
            return
        stats = self._get_or_create(interceptor_id, interceptor_team)
        stats.interceptions += 1
        stats.live_rating = self.compute_live_rating(stats)

    def record_shot(self, shot: ShotEvent) -> None:
        """Record a shot's shooting/xG impact on shooter stats and team totals."""
        if shot.team_id in (0, 1):
            self._team_xg[shot.team_id] += float(shot.xg)
            if shot.on_target:
                self._team_sot[shot.team_id] += 1
            else:
                self._team_soff[shot.team_id] += 1

        if shot.shooter_id is None or shot.shooter_id < 0:
            return
        stats = self._get_or_create(shot.shooter_id, shot.team_id)
        stats.shots_total += 1
        if shot.on_target:
            stats.shots_on_target += 1
        else:
            stats.shots_off_target += 1
        stats.shot_accuracy_pct = (
            100.0 * stats.shots_on_target / stats.shots_total
            if stats.shots_total > 0
            else 0.0
        )
        stats.xg_total += float(shot.xg)
        stats.live_rating = self.compute_live_rating(stats)

    def record_mistake(self, mistake: TacticalMistake) -> None:
        """Attribute a tactical mistake to every valid responsible player ID."""
        for pid in mistake.responsible_player_ids:
            if pid is None or not isinstance(pid, int) or pid < 0:
                continue
            stats = self._get_or_create(pid, mistake.team_id)
            stats.mistakes_total += 1
            stats.mistakes_breakdown[mistake.mistake_type] = (
                stats.mistakes_breakdown.get(mistake.mistake_type, 0) + 1
            )
            stats.live_rating = self.compute_live_rating(stats)

    def get_all_stats(self) -> list[PlayerMatchStats]:
        return [self._stats[k] for k in sorted(self._stats.keys())]

    def get_most_mistakes_leaderboard(self) -> list[PlayerMatchStats]:
        """Sort descending by mistakes_total, tie-broken ascending by live_rating."""
        return sorted(
            self._stats.values(),
            key=lambda s: (-s.mistakes_total, s.live_rating, s.track_id),
        )

    def get_rating_map(self) -> dict[int, float]:
        return {tid: round(s.live_rating, 2) for tid, s in self._stats.items()}

    def get_team_summary(self) -> dict[str, Any]:
        return {
            "cumulative_xg": (round(self._team_xg[0], 3), round(self._team_xg[1], 3)),
            "shots_on_target": (self._team_sot[0], self._team_sot[1]),
            "shots_off_target": (self._team_soff[0], self._team_soff[1]),
            "teams": {
                0: {
                    "xg": round(self._team_xg[0], 3),
                    "shots_on_target": self._team_sot[0],
                    "shots_off_target": self._team_soff[0],
                    "shots_total": self._team_sot[0] + self._team_soff[0],
                },
                1: {
                    "xg": round(self._team_xg[1], 3),
                    "shots_on_target": self._team_sot[1],
                    "shots_off_target": self._team_soff[1],
                    "shots_total": self._team_sot[1] + self._team_soff[1],
                },
            },
        }


__all__ = ["PlayerRatingsAndStatsAggregator"]
