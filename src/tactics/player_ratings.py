"""Cumulative per-player match statistics, live ratings, and mistake leaderboard."""

from __future__ import annotations

from typing import Any

from src.schemas import PlayerMatchStats, ShotEvent, TacticalMistake


class PlayerRatingsAndStatsAggregator:
    """Aggregates kinematics, actions, mistakes, ratings, and team summaries."""

    def __init__(self) -> None:
        self._stats: dict[int, PlayerMatchStats] = {}
        self._merged_kin_offsets: dict[int, dict[str, float]] = {}
        self._team_xg: dict[int, float] = {0: 0.0, 1: 0.0}
        self._team_sot: dict[int, int] = {0: 0, 1: 0}
        self._team_soff: dict[int, int] = {0: 0, 1: 0}

    @staticmethod
    def _format_display_name(
        track_id: int,
        jersey_number: int | None = None,
        player_name: str | None = None,
    ) -> str:
        clean_name = player_name.strip() if isinstance(player_name, str) else ""
        if clean_name and jersey_number:
            return f"{clean_name.split()[-1]} #{int(jersey_number)}"
        if jersey_number:
            return f"#{int(jersey_number)}"
        return f"#{track_id}"

    def _get_or_create(
        self,
        track_id: int,
        team_id: int = 0,
        display_name: str | None = None,
        jersey_number: int | None = None,
        player_name: str | None = None,
        reid_merges: int | None = None,
    ) -> PlayerMatchStats:
        valid_jersey = int(jersey_number) if (jersey_number is not None and int(jersey_number) > 0) else None
        clean_name = player_name.strip() if (isinstance(player_name, str) and player_name.strip()) else None
        stats = self._stats.get(track_id)
        if stats is None:
            resolved_display = display_name or self._format_display_name(track_id, valid_jersey, clean_name)
            stats = PlayerMatchStats(
                track_id=track_id,
                team_id=team_id,
                display_name=resolved_display,
                jersey_number=valid_jersey,
                player_name=clean_name,
                reid_merges=int(reid_merges) if reid_merges is not None else 0,
            )
            self._stats[track_id] = stats
        else:
            if team_id in (0, 1, 2):
                stats.team_id = team_id
            identity_updated = False
            if valid_jersey is not None and stats.jersey_number != valid_jersey:
                stats.jersey_number = valid_jersey
                identity_updated = True
            if clean_name is not None and stats.player_name != clean_name:
                stats.player_name = clean_name
                identity_updated = True
            if reid_merges is not None:
                stats.reid_merges = max(stats.reid_merges, int(reid_merges))
            if display_name:
                stats.display_name = display_name
            elif identity_updated or (stats.display_name == f"#{stats.track_id}" and (stats.jersey_number or stats.player_name)):
                stats.display_name = self._format_display_name(stats.track_id, stats.jersey_number, stats.player_name)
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
        jersey_number: int | None = None,
        player_name: str | None = None,
        reid_merges: int | None = None,
    ) -> None:
        """Synchronize running/speed/coverage metrics from the live kinematics engine."""
        if track_id is None or track_id < 0:
            return
        stats = self._get_or_create(
            track_id,
            team_id,
            display_name=display_name,
            jersey_number=jersey_number,
            player_name=player_name,
            reid_merges=reid_merges,
        )
        offsets = self._merged_kin_offsets.get(track_id, {})
        if "total_distance_m" in kin:
            stats.total_distance_m = float(kin["total_distance_m"]) + float(offsets.get("total_distance_m", 0.0))
        if "high_intensity_m" in kin:
            stats.high_intensity_m = float(kin["high_intensity_m"]) + float(offsets.get("high_intensity_m", 0.0))
        if "sprint_count" in kin:
            stats.sprint_count = int(kin["sprint_count"]) + int(offsets.get("sprint_count", 0))
        if "top_speed_kmh" in kin:
            stats.top_speed_kmh = max(stats.top_speed_kmh, float(kin["top_speed_kmh"]))
        if "area_covered_m2" in kin:
            stats.area_covered_m2 = max(stats.area_covered_m2, float(kin["area_covered_m2"]))
        if "hull_points_m" in kin:
            stats.hull_points_m = [
                (float(pt[0]), float(pt[1])) for pt in kin["hull_points_m"]
            ]
        stats.live_rating = self.compute_live_rating(stats)

    def merge_identities(self, source_id: int, target_id: int) -> None:
        """Merge source track stats into canonical target track ID after Re-ID consolidation."""
        if source_id == target_id or source_id not in self._stats:
            return
        src = self._stats.pop(source_id)
        self._merged_kin_offsets.pop(source_id, None)
        dst = self._get_or_create(target_id, src.team_id)

        dst_off = self._merged_kin_offsets.setdefault(
            target_id,
            {"total_distance_m": 0.0, "high_intensity_m": 0.0, "sprint_count": 0.0},
        )
        dst_off["total_distance_m"] += src.total_distance_m
        dst_off["high_intensity_m"] += src.high_intensity_m
        dst_off["sprint_count"] += float(src.sprint_count)

        dst.total_distance_m += src.total_distance_m
        dst.high_intensity_m += src.high_intensity_m
        dst.sprint_count += src.sprint_count
        dst.top_speed_kmh = max(dst.top_speed_kmh, src.top_speed_kmh)
        dst.area_covered_m2 = max(dst.area_covered_m2, src.area_covered_m2)
        if not dst.hull_points_m and src.hull_points_m:
            dst.hull_points_m = list(src.hull_points_m)

        dst.touches += src.touches
        dst.passes_attempted += src.passes_attempted
        dst.passes_completed += src.passes_completed
        dst.pass_accuracy_pct = (
            100.0 * dst.passes_completed / dst.passes_attempted
            if dst.passes_attempted > 0
            else 0.0
        )

        dst.shots_total += src.shots_total
        dst.shots_on_target += src.shots_on_target
        dst.shots_off_target += src.shots_off_target
        dst.shot_accuracy_pct = (
            100.0 * dst.shots_on_target / dst.shots_total
            if dst.shots_total > 0
            else 0.0
        )
        dst.xg_total += src.xg_total
        dst.interceptions += src.interceptions

        dst.mistakes_total += src.mistakes_total
        for m_type, count in src.mistakes_breakdown.items():
            dst.mistakes_breakdown[m_type] = dst.mistakes_breakdown.get(m_type, 0) + count

        if not dst.jersey_number and src.jersey_number:
            dst.jersey_number = src.jersey_number
        if not dst.player_name and src.player_name:
            dst.player_name = src.player_name
        dst.reid_merges += 1 + src.reid_merges

        if dst.jersey_number or dst.player_name or dst.display_name == f"#{dst.track_id}":
            dst.display_name = self._format_display_name(dst.track_id, dst.jersey_number, dst.player_name)

        dst.live_rating = self.compute_live_rating(dst)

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
