"""Premier League Match Tracker: tactical analytics, shot replay, set-piece, and player rating engines."""

from src.tactics.live_metrics import LiveBiomechanicsAndTacticsEngine
from src.tactics.player_ratings import PlayerRatingsAndStatsAggregator
from src.tactics.set_piece_analyzer import SetPieceAnalyzer
from src.tactics.shot_replay_analyzer import (
    ShotAndReplayAnalyzer,
    analytic_xg_fallback,
    compute_goal_angle_deg,
    count_defenders_in_cone,
    is_shot_on_target,
)

__all__ = [
    "LiveBiomechanicsAndTacticsEngine",
    "ShotAndReplayAnalyzer",
    "SetPieceAnalyzer",
    "PlayerRatingsAndStatsAggregator",
    "compute_goal_angle_deg",
    "count_defenders_in_cone",
    "is_shot_on_target",
    "analytic_xg_fallback",
]
