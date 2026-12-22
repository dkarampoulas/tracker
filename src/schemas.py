"""Frozen shared data contracts across CV, tactical analytics, ML, and rendering modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _round_nested(obj: Any, decimals: int = 3) -> Any:
    """Recursively round floats inside dataclass dicts for compact JSON output."""
    if isinstance(obj, float):
        return round(obj, decimals)
    if isinstance(obj, tuple):
        return [_round_nested(x, decimals) for x in obj]
    if isinstance(obj, list):
        return [_round_nested(x, decimals) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_nested(v, decimals) for k, v in obj.items()}
    return obj


@dataclass
class TrackedPlayerFrame:
    track_id: int
    team_id: int  # 0 = Team A, 1 = Team B, 2 = Referee
    role: str  # "PLAYER" | "GK" | "REF"
    bbox_xyxy: tuple[float, float, float, float]
    foot_px: tuple[float, float]
    pitch_xy_m: tuple[float, float]
    contour_px: list[tuple[int, int]] = field(default_factory=list)
    speed_mps: float = 0.0
    speed_kmh: float = 0.0
    distance_run_m: float = 0.0
    area_covered_m2: float = 0.0
    live_rating: float = 6.5
    has_ball: bool = False
    raw_track_id: int | None = None
    jersey_number: int | None = None
    player_name: str | None = None
    identity_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return _round_nested(asdict(self))


@dataclass
class BallFrameState:
    bbox_xyxy: tuple[float, float, float, float] | None = None
    center_px: tuple[float, float] | None = None
    pitch_xy_m: tuple[float, float] | None = None
    speed_mps: float = 0.0
    speed_kmh: float = 0.0
    cumulative_distance_m: float = 0.0
    segment_distance_m: float = 0.0
    is_interpolated: bool = False
    possessing_team: int | None = None
    possessing_player_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return _round_nested(asdict(self))


@dataclass
class TeamTacticalLine:
    team_id: int
    line_height_m: float
    back_line_width_m: float
    defender_ids: list[int] = field(default_factory=list)
    defender_points_m: list[tuple[float, float]] = field(default_factory=list)
    adjacent_gaps_m: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _round_nested(asdict(self))


@dataclass
class TacticalMistake:
    mistake_type: str  # UNMARKED_ATTACKER | DEFENSIVE_GAP | BROKEN_LINE_DEPTH | OPEN_GOAL_CONE | TURNOVER | GOAL_SIDE_ERROR
    responsible_player_ids: list[int]
    team_id: int
    metric_value: float
    metric_unit: str
    title: str = ""
    description: str = ""
    highlight_points_m: list[tuple[float, float]] = field(default_factory=list)

    @property
    def title_gr(self) -> str:
        return self.title

    @property
    def description_gr(self) -> str:
        return self.description

    def to_dict(self) -> dict[str, Any]:
        return _round_nested(asdict(self))


@dataclass
class ShotEvent:
    shot_id: int
    frame_idx: int
    timestamp_s: float
    shooter_id: int
    team_id: int
    origin_m: tuple[float, float]
    target_goal_x_m: float
    shot_speed_kmh: float
    distance_m: float
    goal_angle_deg: float
    closest_defender_id: int | None
    closest_defender_m: float
    closest_defender_xy_m: tuple[float, float] | None
    defenders_in_cone: int
    on_target: bool
    xg: float
    mistakes: list[TacticalMistake] = field(default_factory=list)
    replay_start_frame: int = 0
    replay_peak_frame: int = 0
    replay_end_frame: int = 0

    def to_dict(self) -> dict[str, Any]:
        return _round_nested(asdict(self))


@dataclass
class SetPieceReport:
    event_id: int
    set_piece_type: str  # "CORNER" | "FOUL_FREE_KICK"
    frame_idx: int
    timestamp_s: float
    attacking_team: int
    taker_id: int | None
    ball_xy_m: tuple[float, float]
    ball_to_goal_m: float
    wall_distance_m: float | None = None
    wall_compliant_915m: bool | None = None
    wall_player_ids: list[int] = field(default_factory=list)
    unmarked_attackers: list[dict[str, Any]] = field(default_factory=list)
    defensive_gaps: list[dict[str, Any]] = field(default_factory=list)
    out_of_position_defenders: list[dict[str, Any]] = field(default_factory=list)
    mistakes: list[TacticalMistake] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return _round_nested(asdict(self))


@dataclass
class PlayerMatchStats:
    track_id: int
    team_id: int
    display_name: str
    total_distance_m: float = 0.0
    high_intensity_m: float = 0.0
    sprint_count: int = 0
    top_speed_kmh: float = 0.0
    area_covered_m2: float = 0.0
    hull_points_m: list[tuple[float, float]] = field(default_factory=list)
    touches: int = 0
    passes_attempted: int = 0
    passes_completed: int = 0
    pass_accuracy_pct: float = 0.0
    shots_total: int = 0
    shots_on_target: int = 0
    shots_off_target: int = 0
    shot_accuracy_pct: float = 0.0
    xg_total: float = 0.0
    interceptions: int = 0
    mistakes_total: int = 0
    mistakes_breakdown: dict[str, int] = field(default_factory=dict)
    live_rating: float = 6.5
    jersey_number: int | None = None
    player_name: str | None = None
    reid_merges: int = 0

    def to_dict(self) -> dict[str, Any]:
        return _round_nested(asdict(self))


@dataclass
class FrameTelemetry:
    frame_idx: int
    timestamp_s: float
    mode: str  # LIVE_OPEN_PLAY | SHOT_MODE | REPLAY_ANALYSIS | SET_PIECE_CORNER | SET_PIECE_FOUL
    players: list[TrackedPlayerFrame] = field(default_factory=list)
    ball: BallFrameState = field(default_factory=BallFrameState)
    team_lines: dict[int, TeamTacticalLine] = field(default_factory=dict)
    inter_player_links: list[dict[str, Any]] = field(default_factory=list)
    possession_pct: tuple[float, float] = (50.0, 50.0)
    cumulative_xg: tuple[float, float] = (0.0, 0.0)
    shots_on_target: tuple[int, int] = (0, 0)
    shots_off_target: tuple[int, int] = (0, 0)
    active_shot: ShotEvent | None = None
    active_set_piece: SetPieceReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_s": round(self.timestamp_s, 3),
            "mode": self.mode,
            "players": [p.to_dict() for p in self.players],
            "ball": self.ball.to_dict(),
            "team_lines": {str(k): v.to_dict() for k, v in self.team_lines.items()},
            "inter_player_links": _round_nested(self.inter_player_links),
            "possession_pct": [round(self.possession_pct[0], 1), round(self.possession_pct[1], 1)],
            "cumulative_xg": [round(self.cumulative_xg[0], 3), round(self.cumulative_xg[1], 3)],
            "shots_on_target": list(self.shots_on_target),
            "shots_off_target": list(self.shots_off_target),
            "active_shot": self.active_shot.to_dict() if self.active_shot else None,
            "active_set_piece": self.active_set_piece.to_dict() if self.active_set_piece else None,
        }
