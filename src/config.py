"""Shared FIFA/Premier League geometry, thresholds, colors, and data URLs."""

from pathlib import Path

# Workspace paths (relative paths are preferred for OpenCV / Ultralytics I/O
# because Windows non-ASCII ancestor paths can break native C++ file loaders).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path("data")
MODELS_DIR = DATA_DIR / "models"
VIDEOS_DIR = DATA_DIR / "videos"
PL_DATA_DIR = DATA_DIR / "premier_league"
OUTPUTS_DIR = Path("outputs")
ML_DIAG_DIR = OUTPUTS_DIR / "ml_diagnostics"

# Standard FIFA / Premier League Pitch Dimensions (meters)
# Origin (0, 0) = top-left corner in 2D tactical coordinates
# X ∈ [0, 105.0] (left goal line -> right goal line)
# Y ∈ [0, 68.0]  (top touchline -> bottom touchline)
PITCH_LENGTH_M: float = 105.0
PITCH_WIDTH_M: float = 68.0

GOAL_WIDTH_M: float = 7.32
GOAL_CENTER_Y_M: float = PITCH_WIDTH_M / 2.0  # 34.0
GOAL_Y_MIN_M: float = GOAL_CENTER_Y_M - GOAL_WIDTH_M / 2.0  # 30.34
GOAL_Y_MAX_M: float = GOAL_CENTER_Y_M + GOAL_WIDTH_M / 2.0  # 37.66

PENALTY_BOX_LENGTH_M: float = 16.5
PENALTY_BOX_WIDTH_M: float = 40.32
PENALTY_BOX_Y_MIN_M: float = (PITCH_WIDTH_M - PENALTY_BOX_WIDTH_M) / 2.0  # 13.84
PENALTY_BOX_Y_MAX_M: float = (PITCH_WIDTH_M + PENALTY_BOX_WIDTH_M) / 2.0  # 54.16

SIX_YARD_LENGTH_M: float = 5.5
SIX_YARD_WIDTH_M: float = 18.32
SIX_YARD_Y_MIN_M: float = (PITCH_WIDTH_M - SIX_YARD_WIDTH_M) / 2.0  # 24.84
SIX_YARD_Y_MAX_M: float = (PITCH_WIDTH_M + SIX_YARD_WIDTH_M) / 2.0  # 43.16

PENALTY_SPOT_M: float = 11.0
CENTER_CIRCLE_RADIUS_M: float = 9.15
FREE_KICK_WALL_MIN_M: float = 9.15

# Exact 32 pitch keypoints (meters) matching roboflow/sports SoccerPitchConfiguration
# vertex ordering (1-indexed in roboflow -> 0-indexed list here).
PITCH_32_VERTICES_M: list[tuple[float, float]] = [
    (0.0, 0.0),  # 1
    (0.0, PENALTY_BOX_Y_MIN_M),  # 2
    (0.0, SIX_YARD_Y_MIN_M),  # 3
    (0.0, SIX_YARD_Y_MAX_M),  # 4
    (0.0, PENALTY_BOX_Y_MAX_M),  # 5
    (0.0, PITCH_WIDTH_M),  # 6
    (SIX_YARD_LENGTH_M, SIX_YARD_Y_MIN_M),  # 7
    (SIX_YARD_LENGTH_M, SIX_YARD_Y_MAX_M),  # 8
    (PENALTY_SPOT_M, GOAL_CENTER_Y_M),  # 9
    (PENALTY_BOX_LENGTH_M, PENALTY_BOX_Y_MIN_M),  # 10
    (PENALTY_BOX_LENGTH_M, SIX_YARD_Y_MIN_M),  # 11
    (PENALTY_BOX_LENGTH_M, SIX_YARD_Y_MAX_M),  # 12
    (PENALTY_BOX_LENGTH_M, PENALTY_BOX_Y_MAX_M),  # 13
    (PITCH_LENGTH_M / 2.0, 0.0),  # 14
    (PITCH_LENGTH_M / 2.0, GOAL_CENTER_Y_M - CENTER_CIRCLE_RADIUS_M),  # 15
    (PITCH_LENGTH_M / 2.0, GOAL_CENTER_Y_M + CENTER_CIRCLE_RADIUS_M),  # 16
    (PITCH_LENGTH_M / 2.0, PITCH_WIDTH_M),  # 17
    (PITCH_LENGTH_M - PENALTY_BOX_LENGTH_M, PENALTY_BOX_Y_MIN_M),  # 18
    (PITCH_LENGTH_M - PENALTY_BOX_LENGTH_M, SIX_YARD_Y_MIN_M),  # 19
    (PITCH_LENGTH_M - PENALTY_BOX_LENGTH_M, SIX_YARD_Y_MAX_M),  # 20
    (PITCH_LENGTH_M - PENALTY_BOX_LENGTH_M, PENALTY_BOX_Y_MAX_M),  # 21
    (PITCH_LENGTH_M - PENALTY_SPOT_M, GOAL_CENTER_Y_M),  # 22
    (PITCH_LENGTH_M - SIX_YARD_LENGTH_M, SIX_YARD_Y_MIN_M),  # 23
    (PITCH_LENGTH_M - SIX_YARD_LENGTH_M, SIX_YARD_Y_MAX_M),  # 24
    (PITCH_LENGTH_M, 0.0),  # 25
    (PITCH_LENGTH_M, PENALTY_BOX_Y_MIN_M),  # 26
    (PITCH_LENGTH_M, SIX_YARD_Y_MIN_M),  # 27
    (PITCH_LENGTH_M, SIX_YARD_Y_MAX_M),  # 28
    (PITCH_LENGTH_M, PENALTY_BOX_Y_MAX_M),  # 29
    (PITCH_LENGTH_M, PITCH_WIDTH_M),  # 30
    (PITCH_LENGTH_M / 2.0 - CENTER_CIRCLE_RADIUS_M, GOAL_CENTER_Y_M),  # 31
    (PITCH_LENGTH_M / 2.0 + CENTER_CIRCLE_RADIUS_M, GOAL_CENTER_Y_M),  # 32
]

# Pitch edges (1-indexed vertex pairs matching roboflow/sports)
PITCH_EDGES: list[tuple[int, int]] = [
    (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
    (7, 8),
    (10, 11), (11, 12), (12, 13),
    (14, 15), (15, 16), (16, 17),
    (18, 19), (19, 20), (20, 21),
    (23, 24),
    (25, 26), (26, 27), (27, 28), (28, 29), (29, 30),
    (1, 14), (2, 10), (3, 7), (4, 8), (5, 13), (6, 17),
    (14, 25), (18, 26), (23, 27), (24, 28), (21, 29), (17, 30),
]

PITCH_CORNERS_M: list[tuple[float, float]] = [
    (0.0, 0.0),
    (0.0, PITCH_WIDTH_M),
    (PITCH_LENGTH_M, 0.0),
    (PITCH_LENGTH_M, PITCH_WIDTH_M),
]

# Physiological & Tactical Thresholds
MAX_PLAYER_SPEED_KMH: float = 38.5
SPRINT_THRESHOLD_KMH: float = 25.2
HIGH_INTENSITY_KMH: float = 19.8

MAX_BALL_SPEED_KMH: float = 145.0
SHOT_MIN_SPEED_KMH: float = 40.0
POSSESSION_CONTROL_RADIUS_M: float = 2.6

UNMARKED_RADIUS_M: float = 2.6
DEFENSIVE_GAP_THRESHOLD_M: float = 9.5
LINE_BREAK_DEPTH_M: float = 2.2
SET_PIECE_STATIONARY_SPEED_KMH: float = 4.5
SET_PIECE_GAP_DIST_M: float = 3.6
SET_PIECE_GAP_MIN_AREA_M2: float = 10.0

# Broadcast Premier League Visual Theme (BGR tuples for OpenCV)
COLOR_PL_PURPLE_BGR: tuple[int, int, int] = (60, 0, 55)     # #37003C
COLOR_PL_NAVY_BGR: tuple[int, int, int] = (38, 12, 22)      # #160C26
COLOR_TEAM_A_BGR: tuple[int, int, int] = (255, 229, 0)      # #00E5FF (cyan)
COLOR_TEAM_B_BGR: tuple[int, int, int] = (102, 51, 255)     # #FF3366 (coral/red)
COLOR_REF_BGR: tuple[int, int, int] = (80, 235, 255)        # #FFEB50 (ref yellow)
COLOR_BALL_BGR: tuple[int, int, int] = (102, 209, 255)      # #FFD166 (gold)
COLOR_ALERT_RED_BGR: tuple[int, int, int] = (60, 60, 255)   # warning red
COLOR_OK_GREEN_BGR: tuple[int, int, int] = (120, 255, 60)   # compliant green
COLOR_WHITE_BGR: tuple[int, int, int] = (255, 255, 255)

TEAM_COLORS_HEX: dict[int, str] = {
    0: "#00E5FF",
    1: "#FF3366",
    2: "#FFEB50",
}

TEAM_NAMES_DEFAULT: dict[int, str] = {
    0: "ARS",
    1: "MCI",
    2: "REF",
}

# Verified External Data & Model Download URLs
SAMPLE_VIDEO_0BFACC_URL: str = (
    "https://drive.usercontent.google.com/download?id=12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF&export=download&confirm=t"
)
SAMPLE_VIDEO_121364_URL: str = (
    "https://drive.usercontent.google.com/download?id=1vVwjW1dE1drIdd4ZSILfbCGPD4weoNiu&export=download&confirm=t"
)
PITCH_POSE_MODEL_URL: str = (
    "https://drive.usercontent.google.com/download?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf&export=download&confirm=t"
)
PLAYER_MODEL_URL: str = (
    "https://drive.usercontent.google.com/download?id=17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q&export=download&confirm=t"
)

FPL_BOOTSTRAP_URL: str = "https://fantasy.premierleague.com/api/bootstrap-static/"
FOOTBALL_DATA_URLS: dict[str, str] = {
    "2023-24": "https://www.football-data.co.uk/mmz4281/2324/E0.csv",
    "2024-25": "https://www.football-data.co.uk/mmz4281/2425/E0.csv",
    "2025-26": "https://www.football-data.co.uk/mmz4281/2526/E0.csv",
}
STATSBOMB_PL_MATCHES_URL: str = (
    "https://raw.githubusercontent.com/statsbomb/open-data/master/data/matches/2/27.json"
)
STATSBOMB_EVENTS_URL_TPL: str = (
    "https://raw.githubusercontent.com/statsbomb/open-data/master/data/events/{match_id}.json"
)
