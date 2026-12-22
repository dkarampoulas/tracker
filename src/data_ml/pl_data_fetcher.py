"""Fetch and cache real Premier League datasets for tactical benchmarking and xG modeling.

Sources:
1. Official Fantasy Premier League (FPL) bootstrap API (teams + players).
2. Football-Data.co.uk Premier League match CSVs (2023-24, 2024-25, 2025-26).
3. StatsBomb Open Data Premier League 2015/16 spatial shot freeze-frames & set pieces.

Each source falls back to deterministic synthetic data (tagged ``data_source="synthetic_fallback"``)
ONLY if network retrieval completely fails.
"""

from __future__ import annotations

import io
import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import (
    FOOTBALL_DATA_URLS,
    FPL_BOOTSTRAP_URL,
    GOAL_CENTER_Y_M,
    GOAL_Y_MAX_M,
    GOAL_Y_MIN_M,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    PL_DATA_DIR,
    STATSBOMB_EVENTS_URL_TPL,
    STATSBOMB_PL_MATCHES_URL,
)

logger = logging.getLogger(__name__)

_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PLMatchTracker/1.0",
    "Accept": "application/json,text/csv,*/*",
}

_SB_LENGTH_YD = 120.0
_SB_WIDTH_YD = 80.0

_MATCH_COLS = [
    "season",
    "Date",
    "HomeTeam",
    "AwayTeam",
    "FTHG",
    "FTAG",
    "FTR",
    "HS",
    "AS",
    "HST",
    "AST",
    "HC",
    "AC",
    "HF",
    "AF",
    "HY",
    "AY",
    "HR",
    "AR",
]

_FPL_POSITION_FALLBACK = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
_OPEN_PLAY_PATTERNS = {
    "Regular Play",
    "From Counter",
    "From Throw In",
    "From Goal Kick",
    "From Keeper",
    "From Kick Off",
}

_thread_local = threading.local()


def _get_session() -> requests.Session:
    """Return a thread-local requests.Session with default headers."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(_HTTP_HEADERS)
        _thread_local.session = sess
    return sess


def _get_with_retry(url: str, timeout: int = 30, max_attempts: int = 3) -> requests.Response:
    """Perform HTTP GET with modest exponential backoff for transient errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = _get_session().get(url, timeout=timeout)
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                retry_after = resp.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else 0.5 * (2 ** (attempt - 1))
                time.sleep(min(delay, 5.0))
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_attempts:
                time.sleep(0.5 * (2 ** (attempt - 1)))
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed to fetch {url}")


def _sb_to_fifa_m(x_yd: float, y_yd: float) -> tuple[float, float]:
    """Convert StatsBomb 120x80 yard coordinates to FIFA 105x68 meter coordinates."""
    return (
        float(x_yd) * PITCH_LENGTH_M / _SB_LENGTH_YD,
        float(y_yd) * PITCH_WIDTH_M / _SB_WIDTH_YD,
    )


def _cross_2d(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    """2D cross product (B - A) x (C - A)."""
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def compute_shot_geometry(x_m: float, y_m: float) -> tuple[float, float]:
    """Compute distance (m) to goal center and subtended goal angle (deg)."""
    dx = PITCH_LENGTH_M - x_m
    dy = GOAL_CENTER_Y_M - y_m
    distance_m = math.hypot(dx, dy)

    v1x, v1y = PITCH_LENGTH_M - x_m, GOAL_Y_MIN_M - y_m
    v2x, v2y = PITCH_LENGTH_M - x_m, GOAL_Y_MAX_M - y_m
    cross = abs(v1x * v2y - v1y * v2x)
    dot = v1x * v2x + v1y * v2y
    goal_angle_deg = math.degrees(math.atan2(cross, dot))
    return distance_m, goal_angle_deg


def point_in_goal_cone(
    px: float,
    py: float,
    ox: float,
    oy: float,
    p1: tuple[float, float] = (PITCH_LENGTH_M, GOAL_Y_MIN_M),
    p2: tuple[float, float] = (PITCH_LENGTH_M, GOAL_Y_MAX_M),
    eps: float = 1e-9,
) -> bool:
    """Return True if point (px, py) lies inside triangle [origin, post1, post2]."""
    area2 = abs(_cross_2d(ox, oy, p1[0], p1[1], p2[0], p2[1]))
    if area2 < 1e-6:
        return False

    c1 = _cross_2d(ox, oy, p1[0], p1[1], px, py)
    c2 = _cross_2d(p1[0], p1[1], p2[0], p2[1], px, py)
    c3 = _cross_2d(p2[0], p2[1], ox, oy, px, py)
    has_neg = (c1 < -eps) or (c2 < -eps) or (c3 < -eps)
    has_pos = (c1 > eps) or (c2 > eps) or (c3 > eps)
    return not (has_neg and has_pos)


def _normalize_play_pattern(sb_play_pattern: str, sb_shot_type: str) -> str:
    """Collapse StatsBomb play patterns into clean modeling categories."""
    if sb_shot_type == "Penalty":
        return "Penalty"
    if sb_play_pattern == "From Corner":
        return "From Corner"
    if sb_play_pattern == "From Free Kick" or sb_shot_type == "Free Kick":
        return "From Free Kick"
    if sb_play_pattern in _OPEN_PLAY_PATTERNS:
        return "Open Play"
    return "Other"


def _is_cached(path: Path, min_bytes: int = 128) -> bool:
    return path.exists() and path.stat().st_size >= min_bytes


def _synthetic_fpl_data(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic fallback FPL datasets used only if API is unreachable."""
    rng = np.random.default_rng(seed)
    clubs = [
        "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton",
        "Burnley", "Chelsea", "Crystal Palace", "Everton", "Fulham",
        "Leeds", "Liverpool", "Man City", "Man Utd", "Newcastle",
        "Nott'm Forest", "Sunderland", "Spurs", "West Ham", "Wolves",
    ]
    team_rows = []
    for idx, name in enumerate(clubs, start=1):
        strength = int(np.clip(1050 + rng.normal(0, 110), 950, 1360))
        team_rows.append(
            {
                "id": idx,
                "name": name,
                "short_name": name[:3].upper(),
                "strength": int(np.clip(round((strength - 900) / 100), 2, 5)),
                "strength_overall_home": strength,
                "strength_overall_away": strength - 15,
                "strength_attack_home": strength + int(rng.integers(-40, 60)),
                "strength_attack_away": strength + int(rng.integers(-60, 40)),
                "strength_defence_home": strength + int(rng.integers(-40, 60)),
                "strength_defence_away": strength + int(rng.integers(-60, 40)),
                "data_source": "synthetic_fallback",
            }
        )
    teams_df = pd.DataFrame(team_rows)

    positions = ["GKP", "DEF", "MID", "FWD"]
    pos_weights = [0.11, 0.34, 0.40, 0.15]
    player_rows = []
    for idx in range(1, 501):
        team_name = clubs[idx % len(clubs)]
        pos = str(rng.choice(positions, p=pos_weights))
        minutes = int(rng.integers(0, 2700))
        xg_base = {"GKP": 0.0, "DEF": 0.06, "MID": 0.22, "FWD": 0.45}[pos]
        xg = round(float(max(0.0, rng.gamma(1.5, xg_base) * (minutes / 1800.0))), 2)
        xa = round(float(max(0.0, rng.gamma(1.3, 0.14 if pos in {"MID", "FWD"} else 0.05) * (minutes / 1800.0))), 2)
        goals = int(rng.poisson(xg))
        assists = int(rng.poisson(xa))
        threat = round(float(xg * 210 + rng.uniform(0, 40)), 1)
        creativity = round(float(xa * 240 + rng.uniform(0, 40)), 1)
        influence = round(float((goals * 35 + assists * 22 + minutes * 0.12) + rng.uniform(0, 30)), 1)
        player_rows.append(
            {
                "id": idx,
                "web_name": f"Player_{idx:03d}",
                "team_name": team_name,
                "position": pos,
                "minutes": minutes,
                "goals_scored": goals,
                "assists": assists,
                "expected_goals": xg,
                "expected_assists": xa,
                "expected_goal_involvements": round(xg + xa, 2),
                "threat": threat,
                "creativity": creativity,
                "influence": influence,
                "ict_index": round((threat + creativity + influence) / 10.0, 1),
                "now_cost": int(rng.integers(40, 130)),
                "data_source": "synthetic_fallback",
            }
        )
    return teams_df, pd.DataFrame(player_rows)


def _fetch_fpl_data(out_dir: Path, force_refresh: bool) -> tuple[Path, Path]:
    teams_path = out_dir / "fpl_teams_2025_26.csv"
    players_path = out_dir / "fpl_players_2025_26.csv"
    if not force_refresh and _is_cached(teams_path) and _is_cached(players_path):
        logger.info("Using cached FPL datasets in %s", out_dir)
        return teams_path, players_path

    try:
        logger.info("Fetching official FPL bootstrap API: %s", FPL_BOOTSTRAP_URL)
        resp = _get_session().get(FPL_BOOTSTRAP_URL, timeout=30)
        resp.raise_for_status()
        payload = resp.json()

        raw_teams = payload.get("teams", [])
        raw_elements = payload.get("elements", [])
        raw_types = payload.get("element_types", [])
        if not raw_teams or not raw_elements:
            raise ValueError("FPL API returned empty teams/elements payload.")

        team_map = {int(t["id"]): str(t["name"]) for t in raw_teams}
        pos_map = {
            int(et["id"]): str(et.get("singular_name_short", _FPL_POSITION_FALLBACK.get(int(et["id"]), "UNK")))
            for et in raw_types
        }

        team_rows = []
        for t in raw_teams:
            team_rows.append(
                {
                    "id": t.get("id"),
                    "name": t.get("name"),
                    "short_name": t.get("short_name"),
                    "code": t.get("code"),
                    "strength": t.get("strength"),
                    "strength_overall_home": t.get("strength_overall_home"),
                    "strength_overall_away": t.get("strength_overall_away"),
                    "strength_attack_home": t.get("strength_attack_home"),
                    "strength_attack_away": t.get("strength_attack_away"),
                    "strength_defence_home": t.get("strength_defence_home"),
                    "strength_defence_away": t.get("strength_defence_away"),
                    "played": t.get("played"),
                    "win": t.get("win"),
                    "draw": t.get("draw"),
                    "loss": t.get("loss"),
                    "points": t.get("points"),
                    "data_source": "fpl_official_api",
                }
            )
        teams_df = pd.DataFrame(team_rows).sort_values("name").reset_index(drop=True)

        player_rows = []
        for el in raw_elements:
            et_id = int(el.get("element_type", 0))
            player_rows.append(
                {
                    "id": el.get("id"),
                    "web_name": el.get("web_name"),
                    "team_name": team_map.get(int(el.get("team", -1)), "Unknown"),
                    "position": pos_map.get(et_id, _FPL_POSITION_FALLBACK.get(et_id, "UNK")),
                    "minutes": el.get("minutes", 0),
                    "goals_scored": el.get("goals_scored", 0),
                    "assists": el.get("assists", 0),
                    "expected_goals": el.get("expected_goals", 0.0),
                    "expected_assists": el.get("expected_assists", 0.0),
                    "expected_goal_involvements": el.get("expected_goal_involvements", 0.0),
                    "threat": el.get("threat", 0.0),
                    "creativity": el.get("creativity", 0.0),
                    "influence": el.get("influence", 0.0),
                    "ict_index": el.get("ict_index", 0.0),
                    "now_cost": el.get("now_cost", 0),
                    "data_source": "fpl_official_api",
                }
            )
        players_df = pd.DataFrame(player_rows)
        numeric_cols = [
            "minutes", "goals_scored", "assists", "expected_goals",
            "expected_assists", "expected_goal_involvements",
            "threat", "creativity", "influence", "ict_index", "now_cost",
        ]
        for col in numeric_cols:
            players_df[col] = pd.to_numeric(players_df[col], errors="coerce")
        players_df = players_df.sort_values(
            ["expected_goal_involvements", "minutes"], ascending=[False, False]
        ).reset_index(drop=True)
    except Exception as exc:
        logger.warning("FPL API fetch failed (%s). Using deterministic synthetic fallback.", exc)
        teams_df, players_df = _synthetic_fpl_data()

    teams_df.to_csv(teams_path, index=False, encoding="utf-8")
    players_df.to_csv(players_path, index=False, encoding="utf-8")
    logger.info("Saved %s (%d clubs) and %s (%d players)", teams_path, len(teams_df), players_path, len(players_df))
    return teams_path, players_path


def _synthetic_matches_data(seed: int = 42) -> pd.DataFrame:
    """Deterministic fallback match results used only if Football-Data.co.uk is unreachable."""
    rng = np.random.default_rng(seed)
    clubs = [
        "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton",
        "Chelsea", "Crystal Palace", "Everton", "Fulham", "Liverpool",
        "Man City", "Man United", "Newcastle", "Nott'm Forest", "Tottenham",
        "West Ham", "Wolves", "Ipswich", "Leicester", "Southampton",
    ]
    rows = []
    for season in ("2023-24", "2024-25"):
        for home in clubs:
            for away in clubs:
                if home == away:
                    continue
                hs = int(np.clip(rng.poisson(14), 3, 30))
                as_ = int(np.clip(rng.poisson(11), 2, 26))
                hst = int(np.clip(rng.binomial(hs, 0.35), 0, hs))
                ast = int(np.clip(rng.binomial(as_, 0.33), 0, as_))
                fthg = int(rng.binomial(hst, 0.30))
                ftag = int(rng.binomial(ast, 0.28))
                ftr = "H" if fthg > ftag else ("A" if ftag > fthg else "D")
                rows.append(
                    {
                        "season": season,
                        "Date": "01/01/2025",
                        "HomeTeam": home,
                        "AwayTeam": away,
                        "FTHG": fthg,
                        "FTAG": ftag,
                        "FTR": ftr,
                        "HS": hs,
                        "AS": as_,
                        "HST": hst,
                        "AST": ast,
                        "HC": int(rng.poisson(5.8)),
                        "AC": int(rng.poisson(4.5)),
                        "HF": int(rng.poisson(10.8)),
                        "AF": int(rng.poisson(11.4)),
                        "HY": int(rng.poisson(1.9)),
                        "AY": int(rng.poisson(2.1)),
                        "HR": int(rng.binomial(1, 0.05)),
                        "AR": int(rng.binomial(1, 0.06)),
                        "data_source": "synthetic_fallback",
                    }
                )
    return pd.DataFrame(rows)


def _compute_team_benchmarks(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate club-level offensive, set-piece, and disciplinary benchmarks."""
    home = pd.DataFrame(
        {
            "team": matches_df["HomeTeam"],
            "season": matches_df["season"],
            "gf": matches_df["FTHG"],
            "ga": matches_df["FTAG"],
            "shots_for": matches_df["HS"],
            "sot_for": matches_df["HST"],
            "corners_for": matches_df["HC"],
            "fouls": matches_df["HF"],
            "yellows": matches_df["HY"],
            "reds": matches_df["HR"],
            "points": np.where(matches_df["FTR"] == "H", 3, np.where(matches_df["FTR"] == "D", 1, 0)),
            "data_source": matches_df["data_source"],
        }
    )
    away = pd.DataFrame(
        {
            "team": matches_df["AwayTeam"],
            "season": matches_df["season"],
            "gf": matches_df["FTAG"],
            "ga": matches_df["FTHG"],
            "shots_for": matches_df["AS"],
            "sot_for": matches_df["AST"],
            "corners_for": matches_df["AC"],
            "fouls": matches_df["AF"],
            "yellows": matches_df["AY"],
            "reds": matches_df["AR"],
            "points": np.where(matches_df["FTR"] == "A", 3, np.where(matches_df["FTR"] == "D", 1, 0)),
            "data_source": matches_df["data_source"],
        }
    )
    long_df = pd.concat([home, away], ignore_index=True)

    num_cols = ["gf", "ga", "shots_for", "sot_for", "corners_for", "fouls", "yellows", "reds", "points"]
    for col in num_cols:
        long_df[col] = pd.to_numeric(long_df[col], errors="coerce")

    grouped = (
        long_df.groupby("team", as_index=False)
        .agg(
            matches_played=("gf", "count"),
            seasons_included=("season", lambda s: ",".join(sorted(set(s.astype(str))))),
            goals_for_total=("gf", "sum"),
            goals_against_total=("ga", "sum"),
            shots_for_total=("shots_for", "sum"),
            sot_for_total=("sot_for", "sum"),
            corners_for_total=("corners_for", "sum"),
            fouls_total=("fouls", "sum"),
            yellows_total=("yellows", "sum"),
            reds_total=("reds", "sum"),
            points_total=("points", "sum"),
            avg_shots_for=("shots_for", "mean"),
            avg_sot_for=("sot_for", "mean"),
            avg_corners_for=("corners_for", "mean"),
            avg_fouls=("fouls", "mean"),
            avg_yellows=("yellows", "mean"),
            avg_reds=("reds", "mean"),
            goals_per_match=("gf", "mean"),
            goals_against_per_match=("ga", "mean"),
            points_per_match=("points", "mean"),
            data_source=("data_source", lambda s: ",".join(sorted(set(s.astype(str))))),
        )
    )
    grouped["shot_conversion_pct"] = (
        100.0 * grouped["goals_for_total"] / grouped["shots_for_total"].replace(0, np.nan)
    ).fillna(0.0)
    grouped["sot_ratio_pct"] = (
        100.0 * grouped["sot_for_total"] / grouped["shots_for_total"].replace(0, np.nan)
    ).fillna(0.0)
    grouped["sot_conversion_pct"] = (
        100.0 * grouped["goals_for_total"] / grouped["sot_for_total"].replace(0, np.nan)
    ).fillna(0.0)

    round_cols = [
        "avg_shots_for", "avg_sot_for", "avg_corners_for", "avg_fouls",
        "avg_yellows", "avg_reds", "goals_per_match", "goals_against_per_match",
        "points_per_match", "shot_conversion_pct", "sot_ratio_pct", "sot_conversion_pct",
    ]
    grouped[round_cols] = grouped[round_cols].round(3)
    grouped = grouped.sort_values(["goals_per_match", "avg_shots_for"], ascending=[False, False]).reset_index(drop=True)
    return grouped


def _fetch_football_data_matches(out_dir: Path, force_refresh: bool) -> tuple[Path, Path]:
    matches_path = out_dir / "pl_matches_combined.csv"
    benchmarks_path = out_dir / "pl_team_benchmarks.csv"
    if not force_refresh and _is_cached(matches_path) and _is_cached(benchmarks_path):
        logger.info("Using cached Premier League match datasets in %s", out_dir)
        return matches_path, benchmarks_path

    frames: list[pd.DataFrame] = []
    for season, url in FOOTBALL_DATA_URLS.items():
        try:
            logger.info("Downloading Football-Data PL %s: %s", season, url)
            resp = _get_session().get(url, timeout=30)
            resp.raise_for_status()
            raw_bytes = resp.content
            text: str | None = None
            for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
                try:
                    text = raw_bytes.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            if text is None:
                raise ValueError(f"Could not decode CSV for season {season}")

            df = pd.read_csv(io.StringIO(text))
            df["season"] = season
            for col in _MATCH_COLS:
                if col not in df.columns:
                    df[col] = np.nan
            df = df[_MATCH_COLS].copy()
            df = df.dropna(subset=["HomeTeam", "AwayTeam"]).copy()
            df["HomeTeam"] = df["HomeTeam"].astype(str).str.strip()
            df["AwayTeam"] = df["AwayTeam"].astype(str).str.strip()
            df = df[(df["HomeTeam"] != "") & (df["AwayTeam"] != "")]
            num_cols = [c for c in _MATCH_COLS if c not in {"season", "Date", "HomeTeam", "AwayTeam", "FTR"}]
            for col in num_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["data_source"] = "football_data_co_uk"
            if len(df) > 0:
                frames.append(df)
                logger.info("Loaded %d matches for PL season %s", len(df), season)
        except Exception as exc:
            logger.warning("Failed to fetch Football-Data PL %s (%s): %s", season, url, exc)

    if frames:
        matches_df = pd.concat(frames, ignore_index=True)
    else:
        logger.warning("All Football-Data URLs failed. Using deterministic synthetic fallback.")
        matches_df = _synthetic_matches_data()

    benchmarks_df = _compute_team_benchmarks(matches_df)
    matches_df.to_csv(matches_path, index=False, encoding="utf-8")
    benchmarks_df.to_csv(benchmarks_path, index=False, encoding="utf-8")
    logger.info(
        "Saved %s (%d matches) and %s (%d clubs)",
        matches_path, len(matches_df), benchmarks_path, len(benchmarks_df),
    )
    return matches_path, benchmarks_path


def _parse_single_sb_match(match_id: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Download and parse shots (with freeze-frame geometry) and set pieces for one StatsBomb match."""
    url = STATSBOMB_EVENTS_URL_TPL.format(match_id=match_id)
    resp = _get_with_retry(url, timeout=30, max_attempts=3)
    events = resp.json()

    shot_rows: list[dict[str, Any]] = []
    set_piece_rows: list[dict[str, Any]] = []

    for ev in events:
        ev_type = (ev.get("type") or {}).get("name", "")
        team_name = (ev.get("team") or {}).get("name", "Unknown")
        minute = int(ev.get("minute", 0))
        loc = ev.get("location")
        if not loc or len(loc) < 2:
            continue
        x_m, y_m = _sb_to_fifa_m(float(loc[0]), float(loc[1]))

        if ev_type == "Pass":
            pass_info = ev.get("pass") or {}
            pass_type = (pass_info.get("type") or {}).get("name", "")
            if pass_type in {"Corner", "Free Kick"}:
                outcome = (pass_info.get("outcome") or {}).get("name", "Complete")
                set_piece_rows.append(
                    {
                        "match_id": int(match_id),
                        "team": team_name,
                        "set_piece_type": pass_type,
                        "minute": minute,
                        "x_m": round(x_m, 3),
                        "y_m": round(y_m, 3),
                        "outcome": outcome,
                        "data_source": "statsbomb_open_data_pl_2015_16",
                    }
                )
            continue

        if ev_type != "Shot":
            continue

        shot = ev.get("shot") or {}
        outcome_name = (shot.get("outcome") or {}).get("name", "")
        if outcome_name == "Own Goal":
            continue

        sb_shot_type = (shot.get("type") or {}).get("name", "")
        sb_play_pattern = (ev.get("play_pattern") or {}).get("name", "Other")
        play_pattern = _normalize_play_pattern(sb_play_pattern, sb_shot_type)

        if sb_shot_type == "Free Kick":
            set_piece_rows.append(
                {
                    "match_id": int(match_id),
                    "team": team_name,
                    "set_piece_type": "Direct Free Kick",
                    "minute": minute,
                    "x_m": round(x_m, 3),
                    "y_m": round(y_m, 3),
                    "outcome": outcome_name or "Unknown",
                    "data_source": "statsbomb_open_data_pl_2015_16",
                }
            )

        distance_m, goal_angle_deg = compute_shot_geometry(x_m, y_m)
        freeze_frame = shot.get("freeze_frame") or []

        non_gk_opp_dists: list[float] = []
        any_opp_dists: list[float] = []
        gk_dists: list[float] = []
        defenders_in_cone = 0

        for actor in freeze_frame:
            if actor.get("teammate", False):
                continue
            a_loc = actor.get("location")
            if not a_loc or len(a_loc) < 2:
                continue
            ax_m, ay_m = _sb_to_fifa_m(float(a_loc[0]), float(a_loc[1]))
            d = math.hypot(ax_m - x_m, ay_m - y_m)
            any_opp_dists.append(d)

            pos_name = (actor.get("position") or {}).get("name", "")
            if pos_name == "Goalkeeper":
                gk_dists.append(d)
            else:
                non_gk_opp_dists.append(d)

            if point_in_goal_cone(ax_m, ay_m, x_m, y_m):
                defenders_in_cone += 1

        if non_gk_opp_dists:
            closest_defender_m: float = min(non_gk_opp_dists)
        elif any_opp_dists:
            closest_defender_m = min(any_opp_dists)
        else:
            closest_defender_m = float("nan")

        gk_distance_m = min(gk_dists) if gk_dists else float("nan")
        body_part = (shot.get("body_part") or {}).get("name", "")
        is_header = 1 if body_part == "Head" else 0
        sb_xg_raw = shot.get("statsbomb_xg")
        statsbomb_xg = float(sb_xg_raw) if sb_xg_raw is not None else float("nan")
        is_goal = 1 if outcome_name == "Goal" else 0

        shot_rows.append(
            {
                "match_id": int(match_id),
                "team": team_name,
                "player": (ev.get("player") or {}).get("name", "Unknown"),
                "minute": minute,
                "x_m": round(x_m, 4),
                "y_m": round(y_m, 4),
                "distance_m": round(distance_m, 4),
                "goal_angle_deg": round(goal_angle_deg, 4),
                "closest_defender_m": round(closest_defender_m, 4) if math.isfinite(closest_defender_m) else np.nan,
                "defenders_in_cone": int(defenders_in_cone),
                "gk_distance_m": round(gk_distance_m, 4) if math.isfinite(gk_distance_m) else np.nan,
                "is_header": int(is_header),
                "play_pattern": play_pattern,
                "sb_play_pattern": sb_play_pattern,
                "shot_type": sb_shot_type,
                "statsbomb_xg": round(statsbomb_xg, 6) if math.isfinite(statsbomb_xg) else np.nan,
                "is_goal": int(is_goal),
                "data_source": "statsbomb_open_data_pl_2015_16",
            }
        )

    return shot_rows, set_piece_rows


def _synthetic_statsbomb_data(max_sb_matches: int = 380, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic fallback spatial shots & set pieces if GitHub raw is unreachable."""
    rng = np.random.default_rng(seed)
    teams = ["Leicester City", "Arsenal", "Tottenham Hotspur", "Manchester City", "Liverpool", "Chelsea"]
    patterns = ["Open Play", "From Corner", "From Free Kick", "Penalty", "Other"]
    pattern_probs = [0.76, 0.13, 0.06, 0.02, 0.03]

    shots = []
    set_pieces = []
    for m_idx in range(1, max_sb_matches + 1):
        match_id = 9000000 + m_idx
        n_shots = int(rng.integers(18, 32))
        for s_idx in range(n_shots):
            team = str(rng.choice(teams))
            pp = str(rng.choice(patterns, p=pattern_probs))
            if pp == "Penalty":
                x_m, y_m = 94.0, 34.0
                closest_def = np.nan
                gk_dist = np.nan
                cone = 1
                is_header = 0
            else:
                x_m = float(np.clip(rng.normal(89.0, 8.5), 65.0, 104.2))
                y_m = float(np.clip(rng.normal(34.0, 10.5), 5.0, 63.0))
                closest_def = float(np.clip(rng.gamma(2.2, 1.3), 0.3, 12.0))
                gk_dist = float(np.clip(math.hypot(103.5 - x_m, 34.0 - y_m) + rng.normal(0, 1.2), 0.8, 38.0))
                cone = int(np.clip(rng.poisson(1.5), 0, 6))
                is_header = int(rng.binomial(1, 0.45 if pp == "From Corner" else 0.14))

            dist_m, angle_deg = compute_shot_geometry(x_m, y_m)
            logit = (
                -1.35
                - 0.13 * dist_m
                + 0.035 * angle_deg
                + 0.12 * (11.0 if np.isnan(closest_def) else closest_def)
                - 0.25 * cone
                - 0.35 * is_header
                + (2.7 if pp == "Penalty" else 0.0)
            )
            prob = float(1.0 / (1.0 + math.exp(-logit)))
            is_goal = int(rng.binomial(1, prob))
            shots.append(
                {
                    "match_id": match_id,
                    "team": team,
                    "player": f"Synth_Player_{(m_idx + s_idx) % 60:02d}",
                    "minute": int(rng.integers(1, 95)),
                    "x_m": round(x_m, 4),
                    "y_m": round(y_m, 4),
                    "distance_m": round(dist_m, 4),
                    "goal_angle_deg": round(angle_deg, 4),
                    "closest_defender_m": round(closest_def, 4) if math.isfinite(closest_def) else np.nan,
                    "defenders_in_cone": cone,
                    "gk_distance_m": round(gk_dist, 4) if math.isfinite(gk_dist) else np.nan,
                    "is_header": is_header,
                    "play_pattern": pp,
                    "sb_play_pattern": pp,
                    "shot_type": "Penalty" if pp == "Penalty" else "Open Play",
                    "statsbomb_xg": round(prob, 6),
                    "is_goal": is_goal,
                    "data_source": "synthetic_fallback",
                }
            )
        for sp_idx in range(18):
            sp_type = "Corner" if sp_idx % 2 == 0 else "Free Kick"
            set_pieces.append(
                {
                    "match_id": match_id,
                    "team": str(rng.choice(teams)),
                    "set_piece_type": sp_type,
                    "minute": int(rng.integers(1, 95)),
                    "x_m": 105.0 if sp_type == "Corner" else round(float(rng.uniform(40.0, 95.0)), 3),
                    "y_m": (0.0 if sp_idx % 4 == 0 else 68.0) if sp_type == "Corner" else round(float(rng.uniform(4.0, 64.0)), 3),
                    "outcome": str(rng.choice(["Complete", "Incomplete", "Out"])),
                    "data_source": "synthetic_fallback",
                }
            )
    return pd.DataFrame(shots), pd.DataFrame(set_pieces)


def _fetch_statsbomb_pl_data(
    out_dir: Path,
    max_sb_matches: int = 380,
    force_refresh: bool = False,
) -> tuple[Path, Path]:
    shots_path = out_dir / "pl_shots_freeze_frames.csv"
    set_pieces_path = out_dir / "pl_set_pieces_summary.csv"
    if not force_refresh and _is_cached(shots_path) and _is_cached(set_pieces_path):
        try:
            cached_matches = pd.read_csv(shots_path, usecols=["match_id"])["match_id"].nunique()
            min_required = 300 if int(max_sb_matches) >= 300 else int(max_sb_matches)
            if cached_matches >= min_required:
                logger.info(
                    "Using cached StatsBomb PL datasets (%d matches) in %s",
                    cached_matches, out_dir,
                )
                return shots_path, set_pieces_path
        except Exception:
            pass

    all_shots: list[dict[str, Any]] = []
    all_set_pieces: list[dict[str, Any]] = []
    succeeded_matches = 0
    failed_matches = 0

    try:
        logger.info("Fetching StatsBomb PL 2015/16 match index: %s", STATSBOMB_PL_MATCHES_URL)
        resp = _get_with_retry(STATSBOMB_PL_MATCHES_URL, timeout=30, max_attempts=3)
        matches = resp.json()
        if not matches:
            raise ValueError("StatsBomb PL matches JSON is empty.")

        matches_sorted = sorted(
            matches,
            key=lambda m: (str(m.get("match_date", "")), int(m["match_id"])),
        )
        n_pick = max(1, min(int(max_sb_matches), len(matches_sorted)))
        if n_pick == len(matches_sorted):
            selected_ids = [int(m["match_id"]) for m in matches_sorted]
        else:
            indices = np.linspace(0, len(matches_sorted) - 1, n_pick, dtype=int)
            selected_ids = [int(matches_sorted[i]["match_id"]) for i in indices]

        logger.info("Downloading %d StatsBomb PL matches with 12 worker threads...", len(selected_ids))
        with ThreadPoolExecutor(max_workers=12) as executor:
            futures = {executor.submit(_parse_single_sb_match, mid): mid for mid in selected_ids}
            for fut in as_completed(futures):
                mid = futures[fut]
                try:
                    s_rows, sp_rows = fut.result()
                    all_shots.extend(s_rows)
                    all_set_pieces.extend(sp_rows)
                    succeeded_matches += 1
                except Exception as exc:
                    failed_matches += 1
                    logger.warning("StatsBomb match %d failed: %s", mid, exc)

        if succeeded_matches == 0 or not all_shots:
            raise RuntimeError(f"Zero StatsBomb matches parsed successfully (failed={failed_matches}).")

        shots_df = pd.DataFrame(all_shots).sort_values(["match_id", "minute"]).reset_index(drop=True)
        set_pieces_df = pd.DataFrame(all_set_pieces).sort_values(["match_id", "minute"]).reset_index(drop=True)
        logger.info(
            "Parsed %d/%d StatsBomb PL matches (%d failed): %d shots, %d set-piece events.",
            succeeded_matches, len(selected_ids), failed_matches, len(shots_df), len(set_pieces_df),
        )
    except Exception as exc:
        logger.warning("StatsBomb Open Data fetch failed (%s). Using deterministic synthetic fallback.", exc)
        shots_df, set_pieces_df = _synthetic_statsbomb_data(max_sb_matches=max_sb_matches)

    shots_df.to_csv(shots_path, index=False, encoding="utf-8")
    set_pieces_df.to_csv(set_pieces_path, index=False, encoding="utf-8")
    logger.info("Saved %s (%d shots) and %s (%d set pieces)", shots_path, len(shots_df), set_pieces_path, len(set_pieces_df))
    return shots_path, set_pieces_path


def fetch_all_premier_league_data(
    max_sb_matches: int = 380,
    force_refresh: bool = False,
) -> dict[str, Path]:
    """Download, parse, and cache all Premier League datasets into ``data/premier_league/``."""
    PL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    fpl_teams_path, fpl_players_path = _fetch_fpl_data(PL_DATA_DIR, force_refresh=force_refresh)
    matches_path, benchmarks_path = _fetch_football_data_matches(PL_DATA_DIR, force_refresh=force_refresh)
    shots_path, set_pieces_path = _fetch_statsbomb_pl_data(
        PL_DATA_DIR, max_sb_matches=max_sb_matches, force_refresh=force_refresh
    )
    result = {
        "fpl_teams": fpl_teams_path,
        "fpl_players": fpl_players_path,
        "pl_matches": matches_path,
        "pl_team_benchmarks": benchmarks_path,
        "pl_shots": shots_path,
        "pl_set_pieces": set_pieces_path,
    }
    try:
        from src.data_ml.roster_resolver import fetch_premier_league_rosters

        roster_path = fetch_premier_league_rosters(
            output_csv=PL_DATA_DIR / "pl_squad_rosters_2025_26.csv",
            force_refresh=force_refresh,
            fpl_players_csv=fpl_players_path,
        )
        result["pl_squad_rosters"] = roster_path
    except Exception as exc:
        logger.warning("PL squad roster refresh skipped due to error: %s", exc)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    paths = fetch_all_premier_league_data(max_sb_matches=380, force_refresh=False)
    for key, p in paths.items():
        print(f"{key}: {p} ({p.stat().st_size} bytes)")
