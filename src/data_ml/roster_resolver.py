"""Live Premier League squad roster fetcher, FPL cross-join, and jersey-to-name resolver."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger(__name__)

DEFAULT_ROSTER_CSV = Path("data/premier_league/pl_squad_rosters_2025_26.csv")
DEFAULT_FPL_PLAYERS_CSV = Path("data/premier_league/fpl_players_2025_26.csv")

_ESPN_TEAMS_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/teams"
_ESPN_ROSTER_URL_TPL = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/teams/{team_id}/roster"

_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PLMatchTracker/1.0",
    "Accept": "application/json,*/*",
}

_CLUB_CODE_ALIASES: dict[str, str] = {
    "ARS": "ARS",
    "AVL": "AVL",
    "AST": "AVL",
    "BOU": "BOU",
    "BRE": "BRE",
    "BHA": "BHA",
    "BRG": "BHA",
    "BRI": "BHA",
    "BUR": "BUR",
    "CHE": "CHE",
    "COV": "COV",
    "CRY": "CRY",
    "CPAL": "CRY",
    "EVE": "EVE",
    "FUL": "FUL",
    "HUL": "HUL",
    "IPS": "IPS",
    "LEE": "LEE",
    "LEI": "LEI",
    "LIV": "LIV",
    "MCI": "MCI",
    "MNC": "MCI",
    "MUN": "MUN",
    "MAN": "MUN",
    "MNU": "MUN",
    "NEW": "NEW",
    "NCL": "NEW",
    "NFO": "NFO",
    "NOT": "NFO",
    "NTM": "NFO",
    "SOU": "SOU",
    "SUN": "SUN",
    "TOT": "TOT",
    "SPU": "TOT",
    "THFC": "TOT",
    "WHU": "WHU",
    "WST": "WHU",
    "WOL": "WOL",
    "WLV": "WOL",
}

_CLUB_NAME_ALIASES: dict[str, str] = {
    "arsenal": "ARS",
    "aston villa": "AVL",
    "bournemouth": "BOU",
    "afc bournemouth": "BOU",
    "brentford": "BRE",
    "brighton": "BHA",
    "brighton hove albion": "BHA",
    "brighton and hove albion": "BHA",
    "burnley": "BUR",
    "chelsea": "CHE",
    "coventry": "COV",
    "coventry city": "COV",
    "crystal palace": "CRY",
    "c palace": "CRY",
    "everton": "EVE",
    "fulham": "FUL",
    "hull": "HUL",
    "hull city": "HUL",
    "ipswich": "IPS",
    "ipswich town": "IPS",
    "leeds": "LEE",
    "leeds united": "LEE",
    "leicester": "LEI",
    "leicester city": "LEI",
    "liverpool": "LIV",
    "man city": "MCI",
    "manchester city": "MCI",
    "man utd": "MUN",
    "man united": "MUN",
    "manchester united": "MUN",
    "newcastle": "NEW",
    "newcastle united": "NEW",
    "nottm forest": "NFO",
    "nottingham forest": "NFO",
    "southampton": "SOU",
    "sunderland": "SUN",
    "spurs": "TOT",
    "tottenham": "TOT",
    "tottenham hotspur": "TOT",
    "west ham": "WHU",
    "west ham united": "WHU",
    "wolves": "WOL",
    "wolverhampton": "WOL",
    "wolverhampton wanderers": "WOL",
}

_CANONICAL_CLUB_NAMES: dict[str, str] = {
    "ARS": "Arsenal",
    "AVL": "Aston Villa",
    "BOU": "AFC Bournemouth",
    "BRE": "Brentford",
    "BHA": "Brighton & Hove Albion",
    "BUR": "Burnley",
    "CHE": "Chelsea",
    "COV": "Coventry City",
    "CRY": "Crystal Palace",
    "EVE": "Everton",
    "FUL": "Fulham",
    "HUL": "Hull City",
    "IPS": "Ipswich Town",
    "LEE": "Leeds United",
    "LEI": "Leicester City",
    "LIV": "Liverpool",
    "MCI": "Manchester City",
    "MUN": "Manchester United",
    "NEW": "Newcastle United",
    "NFO": "Nottingham Forest",
    "SOU": "Southampton",
    "SUN": "Sunderland",
    "TOT": "Tottenham Hotspur",
    "WHU": "West Ham United",
    "WOL": "Wolverhampton Wanderers",
}

_FALLBACK_SQUADS: dict[str, tuple[str, list[tuple[int, str, str, str]]]] = {
    "ARS": (
        "Arsenal",
        [
            (1, "David Raya", "Raya", "GKP"),
            (2, "William Saliba", "Saliba", "DEF"),
            (4, "Ben White", "White", "DEF"),
            (6, "Gabriel Magalhaes", "Gabriel", "DEF"),
            (7, "Bukayo Saka", "Saka", "FWD"),
            (8, "Martin Odegaard", "Odegaard", "MID"),
            (11, "Gabriel Martinelli", "Martinelli", "FWD"),
            (12, "Jurrien Timber", "Timber", "DEF"),
            (19, "Leandro Trossard", "Trossard", "FWD"),
            (29, "Kai Havertz", "Havertz", "FWD"),
            (33, "Riccardo Calafiori", "Calafiori", "DEF"),
            (41, "Declan Rice", "Rice", "MID"),
        ],
    ),
    "MCI": (
        "Manchester City",
        [
            (3, "Ruben Dias", "Dias", "DEF"),
            (5, "John Stones", "Stones", "DEF"),
            (6, "Nathan Ake", "Ake", "DEF"),
            (9, "Erling Haaland", "Haaland", "FWD"),
            (10, "Jack Grealish", "Grealish", "MID"),
            (11, "Jeremy Doku", "Doku", "FWD"),
            (16, "Rodri", "Rodri", "MID"),
            (20, "Bernardo Silva", "Silva", "MID"),
            (24, "Josko Gvardiol", "Gvardiol", "DEF"),
            (26, "Savinho", "Savinho", "FWD"),
            (31, "Ederson", "Ederson", "GKP"),
            (47, "Phil Foden", "Foden", "MID"),
        ],
    ),
    "LIV": (
        "Liverpool",
        [
            (1, "Alisson Becker", "Alisson", "GKP"),
            (4, "Virgil van Dijk", "van Dijk", "DEF"),
            (5, "Ibrahima Konate", "Konate", "DEF"),
            (7, "Luis Diaz", "Diaz", "FWD"),
            (8, "Dominik Szoboszlai", "Szoboszlai", "MID"),
            (9, "Darwin Nunez", "Nunez", "FWD"),
            (10, "Alexis Mac Allister", "Mac Allister", "MID"),
            (11, "Mohamed Salah", "Salah", "FWD"),
            (17, "Curtis Jones", "Jones", "MID"),
            (18, "Cody Gakpo", "Gakpo", "FWD"),
            (26, "Andy Robertson", "Robertson", "DEF"),
            (38, "Ryan Gravenberch", "Gravenberch", "MID"),
        ],
    ),
    "CHE": (
        "Chelsea",
        [
            (1, "Robert Sanchez", "Sanchez", "GKP"),
            (3, "Marc Cucurella", "Cucurella", "DEF"),
            (6, "Levi Colwill", "Colwill", "DEF"),
            (7, "Pedro Neto", "Neto", "FWD"),
            (8, "Enzo Fernandez", "Fernandez", "MID"),
            (10, "Mykhailo Mudryk", "Mudryk", "FWD"),
            (15, "Nicolas Jackson", "Jackson", "FWD"),
            (20, "Cole Palmer", "Palmer", "MID"),
            (24, "Reece James", "James", "DEF"),
            (25, "Moises Caicedo", "Caicedo", "MID"),
            (27, "Malo Gusto", "Gusto", "DEF"),
            (29, "Wesley Fofana", "Fofana", "DEF"),
        ],
    ),
}

_POSITION_MAP: dict[str, str] = {
    "G": "GKP",
    "GK": "GKP",
    "GKP": "GKP",
    "GOALKEEPER": "GKP",
    "D": "DEF",
    "DF": "DEF",
    "DEF": "DEF",
    "DEFENDER": "DEF",
    "M": "MID",
    "MF": "MID",
    "MID": "MID",
    "MIDFIELDER": "MID",
    "F": "FWD",
    "FW": "FWD",
    "FWD": "FWD",
    "FORWARD": "FWD",
    "STRIKER": "FWD",
}

_TRANSLIT_MAP = str.maketrans(
    {
        "\u00df": "ss",
        "\u00f8": "o",
        "\u00d8": "o",
        "\u0142": "l",
        "\u0141": "l",
        "\u00e6": "ae",
        "\u00c6": "ae",
        "\u0111": "d",
        "\u0110": "d",
    }
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_thread_local = threading.local()


def _get_session() -> requests.Session:
    """Return a thread-local requests session with default headers."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(_HTTP_HEADERS)
        _thread_local.session = sess
    return sess


def _get_with_retry(url: str, timeout: int = 20, max_attempts: int = 3) -> requests.Response:
    """HTTP GET with exponential backoff for transient errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = _get_session().get(url, timeout=timeout)
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                retry_after = resp.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else 0.5 * (2 ** (attempt - 1))
                time.sleep(min(delay, 4.0))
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


def _normalize_text_token(text: str) -> str:
    """Strip diacritics, lowercase, and collapse punctuation for fuzzy surname matching."""
    cleaned = str(text or "").translate(_TRANSLIT_MAP)
    norm = unicodedata.normalize("NFKD", cleaned)
    ascii_str = "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()
    return _NON_ALNUM_RE.sub(" ", ascii_str).strip()


def normalize_club_code(raw: str | None) -> str | None:
    """Normalize a Premier League club code or display name to a canonical 3-letter code."""
    if raw is None:
        return None
    stripped = str(raw).strip()
    if not stripped:
        return None

    upper = stripped.upper()
    if upper in _CLUB_CODE_ALIASES:
        return _CLUB_CODE_ALIASES[upper]

    norm_name = _normalize_text_token(stripped)
    if norm_name in _CLUB_NAME_ALIASES:
        return _CLUB_NAME_ALIASES[norm_name]

    for alias_name, code in _CLUB_NAME_ALIASES.items():
        if alias_name in norm_name or norm_name in alias_name:
            if len(norm_name) >= 4:
                return code

    if len(upper) == 3 and upper.isalpha():
        return upper
    return None


def _derive_short_name(full_name: str, last_name: str | None = None) -> str:
    """Derive a concise display surname/token for overlays."""
    if last_name and str(last_name).strip():
        return str(last_name).strip()
    parts = str(full_name or "").strip().split()
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    particles = {"van", "von", "de", "del", "da", "dos", "di", "la"}
    if len(parts) >= 3 and parts[-2].lower() in particles:
        return f"{parts[-2]} {parts[-1]}"
    return parts[-1]


def _normalize_position(raw_pos: Any) -> str:
    """Normalize ESPN or fallback position info into GKP/DEF/MID/FWD/UNK."""
    if isinstance(raw_pos, dict):
        abbr = str(raw_pos.get("abbreviation") or "").strip().upper()
        name = str(raw_pos.get("name") or raw_pos.get("displayName") or "").strip().upper()
        if abbr in _POSITION_MAP:
            return _POSITION_MAP[abbr]
        if name in _POSITION_MAP:
            return _POSITION_MAP[name]
        return abbr or "UNK"
    key = str(raw_pos or "").strip().upper()
    return _POSITION_MAP.get(key, key or "UNK")


def _build_fallback_rows() -> list[dict[str, Any]]:
    """Convert built-in concise fallback squads into roster table rows."""
    rows: list[dict[str, Any]] = []
    for club_code, (club_name, players) in _FALLBACK_SQUADS.items():
        for num, full_name, short_name, pos in players:
            rows.append(
                {
                    "club_code": club_code,
                    "club_name": club_name,
                    "jersey_number": int(num),
                    "player_name": full_name,
                    "short_name": short_name,
                    "position": pos,
                    "fpl_expected_goals": float("nan"),
                    "fpl_expected_assists": float("nan"),
                    "fpl_minutes": float("nan"),
                    "data_source": "builtin_fallback",
                }
            )
    return rows


def _extract_fpl_surname(web_name: str) -> str:
    """Normalize FPL web_name such as 'B.Fernandes' or 'Gro\u00df' to surname token."""
    raw = str(web_name or "").strip()
    if "." in raw:
        raw = raw.split(".")[-1].strip()
    tokens = _normalize_text_token(raw).split()
    return tokens[-1] if tokens else ""


def _attach_fpl_metrics(df: pd.DataFrame, fpl_csv: Path) -> pd.DataFrame:
    """Cross-join roster rows with FPL player metrics using normalized club and surname."""
    out = df.copy()
    for col in ("fpl_expected_goals", "fpl_expected_assists", "fpl_minutes"):
        if col not in out.columns:
            out[col] = float("nan")

    if not fpl_csv.exists() or fpl_csv.stat().st_size == 0 or out.empty:
        return out

    try:
        fpl = pd.read_csv(fpl_csv)
    except Exception as exc:
        logger.warning("Failed to read FPL CSV %s for roster cross-join: %s", fpl_csv, exc)
        return out

    required_cols = {"web_name", "team_name", "expected_goals", "expected_assists", "minutes"}
    if not required_cols.issubset(set(fpl.columns)):
        return out

    fpl_lookup: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in fpl.to_dict("records"):
        club_code = normalize_club_code(str(row.get("team_name", "")))
        if not club_code:
            continue
        surname = _extract_fpl_surname(str(row.get("web_name", "")))
        if not surname:
            continue
        fpl_lookup.setdefault((club_code, surname), []).append(
            {
                "web_name": str(row.get("web_name", "")),
                "xg": pd.to_numeric(row.get("expected_goals"), errors="coerce"),
                "xa": pd.to_numeric(row.get("expected_assists"), errors="coerce"),
                "minutes": pd.to_numeric(row.get("minutes"), errors="coerce"),
            }
        )

    matched = 0
    xg_vals: list[float] = []
    xa_vals: list[float] = []
    min_vals: list[float] = []

    for row in out.to_dict("records"):
        club_code = str(row["club_code"])
        short_tokens = _normalize_text_token(str(row["short_name"])).split()
        full_tokens = _normalize_text_token(str(row["player_name"])).split()
        candidates: list[dict[str, Any]] = []

        if short_tokens:
            candidates = fpl_lookup.get((club_code, short_tokens[-1]), [])
        if not candidates and full_tokens:
            candidates = fpl_lookup.get((club_code, full_tokens[-1]), [])
        if not candidates and full_tokens:
            candidates = fpl_lookup.get((club_code, full_tokens[0]), [])

        if not candidates:
            xg_vals.append(float("nan"))
            xa_vals.append(float("nan"))
            min_vals.append(float("nan"))
            continue

        chosen = candidates[0]
        if len(candidates) > 1 and full_tokens:
            first_init = full_tokens[0][:1]
            init_matches = [
                c for c in candidates if _normalize_text_token(c["web_name"])[:1] == first_init
            ]
            if len(init_matches) == 1:
                chosen = init_matches[0]
            else:
                chosen = max(
                    candidates,
                    key=lambda c: float(c["minutes"]) if pd.notna(c["minutes"]) else -1.0,
                )

        matched += 1
        xg_vals.append(float(chosen["xg"]) if pd.notna(chosen["xg"]) else float("nan"))
        xa_vals.append(float(chosen["xa"]) if pd.notna(chosen["xa"]) else float("nan"))
        min_vals.append(float(chosen["minutes"]) if pd.notna(chosen["minutes"]) else float("nan"))

    out["fpl_expected_goals"] = xg_vals
    out["fpl_expected_assists"] = xa_vals
    out["fpl_minutes"] = min_vals
    logger.info("Cross-joined %d/%d roster entries with FPL metrics.", matched, len(out))
    return out


def _fetch_single_team_roster(team_meta: dict[str, str]) -> list[dict[str, Any]]:
    """Fetch and parse squad roster entries for one ESPN PL club."""
    espn_id = team_meta["espn_id"]
    club_code = team_meta["club_code"]
    club_name = team_meta["club_name"]
    url = _ESPN_ROSTER_URL_TPL.format(team_id=espn_id)
    resp = _get_with_retry(url, timeout=20, max_attempts=3)
    payload = resp.json()
    athletes = payload.get("athletes") or []

    rows_by_num: dict[int, dict[str, Any]] = {}
    for ath in athletes:
        jersey_raw = ath.get("jersey")
        if jersey_raw is None:
            continue
        try:
            jersey_num = int(str(jersey_raw).strip())
        except (TypeError, ValueError):
            continue
        if not (1 <= jersey_num <= 99):
            continue

        full_name = str(ath.get("fullName") or ath.get("displayName") or "").strip()
        if not full_name:
            continue
        last_name = str(ath.get("lastName") or "").strip() or None
        short_name = _derive_short_name(full_name, last_name)
        position = _normalize_position(ath.get("position"))

        row = {
            "club_code": club_code,
            "club_name": club_name,
            "jersey_number": jersey_num,
            "player_name": full_name,
            "short_name": short_name,
            "position": position,
            "data_source": "espn_pl_api",
        }
        if jersey_num not in rows_by_num or rows_by_num[jersey_num]["position"] == "UNK":
            rows_by_num[jersey_num] = row

    return [rows_by_num[k] for k in sorted(rows_by_num)]


def _atomic_write_csv(df: pd.DataFrame, output_path: Path) -> None:
    """Atomically write a DataFrame to CSV via a temporary sibling file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(str(tmp_path), str(output_path))


def fetch_premier_league_rosters(
    output_csv: str | Path = DEFAULT_ROSTER_CSV,
    force_refresh: bool = False,
    fpl_players_csv: str | Path = DEFAULT_FPL_PLAYERS_CSV,
) -> Path:
    """Fetch live Premier League club rosters from ESPN API, cross-join FPL stats, and cache CSV."""
    out_path = Path(output_csv)
    if not force_refresh and out_path.exists() and out_path.stat().st_size >= 128:
        logger.info("Using cached PL squad rosters: %s", out_path)
        return out_path

    all_rows: list[dict[str, Any]] = []
    try:
        logger.info("Fetching ESPN Premier League teams index: %s", _ESPN_TEAMS_URL)
        resp = _get_with_retry(_ESPN_TEAMS_URL, timeout=20, max_attempts=3)
        payload = resp.json()
        raw_teams = payload["sports"][0]["leagues"][0]["teams"]

        team_metas: list[dict[str, str]] = []
        for entry in raw_teams:
            team = entry.get("team") or {}
            espn_id = str(team.get("id") or "").strip()
            raw_abbr = str(team.get("abbreviation") or "").strip()
            raw_name = str(team.get("displayName") or team.get("name") or raw_abbr).strip()
            if not espn_id:
                continue
            code = normalize_club_code(raw_abbr) or normalize_club_code(raw_name) or raw_abbr.upper()[:3]
            team_metas.append(
                {
                    "espn_id": espn_id,
                    "club_code": code,
                    "club_name": _CANONICAL_CLUB_NAMES.get(code, raw_name),
                }
            )

        if not team_metas:
            raise ValueError("ESPN teams endpoint returned zero Premier League clubs.")

        logger.info("Fetching rosters for %d PL clubs with 8 worker threads...", len(team_metas))
        failed = 0
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(_fetch_single_team_roster, tm): tm for tm in team_metas}
            for fut in as_completed(futures):
                tm = futures[fut]
                try:
                    club_rows = fut.result()
                    all_rows.extend(club_rows)
                except Exception as exc:
                    failed += 1
                    logger.warning("Roster fetch failed for %s (%s): %s", tm["club_code"], tm["espn_id"], exc)

        if not all_rows:
            raise RuntimeError(f"Zero PL roster entries fetched (failed_clubs={failed}).")

        df = pd.DataFrame(all_rows).sort_values(["club_code", "jersey_number"]).reset_index(drop=True)
        df = _attach_fpl_metrics(df, Path(fpl_players_csv))
        _atomic_write_csv(df, out_path)
        logger.info(
            "Saved %s (%d clubs, %d players, failed_clubs=%d).",
            out_path,
            df["club_code"].nunique(),
            len(df),
            failed,
        )
        return out_path
    except Exception as exc:
        logger.warning("ESPN PL roster fetch failed: %s", exc)
        if out_path.exists() and out_path.stat().st_size >= 128:
            logger.info("Retaining existing cached roster CSV: %s", out_path)
            return out_path
        fallback_df = pd.DataFrame(_build_fallback_rows())
        fallback_df = _attach_fpl_metrics(fallback_df, Path(fpl_players_csv))
        _atomic_write_csv(fallback_df, out_path)
        logger.warning(
            "Wrote built-in fallback roster CSV (%d clubs, %d players) to %s.",
            fallback_df["club_code"].nunique(),
            len(fallback_df),
            out_path,
        )
        return out_path


class SquadRosterResolver:
    """Resolve (team_id, jersey_number) pairs to real Premier League player names."""

    def __init__(
        self,
        home_club: str | None = None,
        away_club: str | None = None,
        roster_csv: str | Path = DEFAULT_ROSTER_CSV,
        custom_rosters: dict[int, dict[int, str]] | None = None,
    ) -> None:
        self.home_club = normalize_club_code(home_club)
        self.away_club = normalize_club_code(away_club)
        self.roster_csv = Path(roster_csv)

        self._rosters: dict[int, dict[int, dict[str, Any]]] = {0: {}, 1: {}}
        club_tables = self._load_club_tables(self.roster_csv)

        for team_id, club_code in ((0, self.home_club), (1, self.away_club)):
            if club_code and club_code in club_tables:
                self._rosters[team_id] = dict(club_tables[club_code])

        if custom_rosters:
            for team_id_raw, mapping in custom_rosters.items():
                team_id = int(team_id_raw)
                bucket = self._rosters.setdefault(team_id, {})
                for jersey_raw, player_name in mapping.items():
                    try:
                        num = int(jersey_raw)
                    except (TypeError, ValueError):
                        continue
                    if not (1 <= num <= 99):
                        continue
                    full = str(player_name).strip()
                    if not full:
                        continue
                    bucket[num] = {
                        "player_name": full,
                        "short_name": _derive_short_name(full),
                        "position": None,
                    }

    @staticmethod
    def _load_club_tables(roster_csv: Path) -> dict[str, dict[int, dict[str, Any]]]:
        """Load cached roster CSV grouped by normalized club code, with built-in fallback."""
        tables: dict[str, dict[int, dict[str, Any]]] = {}
        if roster_csv.exists() and roster_csv.stat().st_size >= 128:
            try:
                df = pd.read_csv(roster_csv)
                for row in df.to_dict("records"):
                    code = normalize_club_code(str(row.get("club_code", "")))
                    if not code:
                        continue
                    try:
                        num = int(row["jersey_number"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not (1 <= num <= 99):
                        continue
                    full_name = str(row.get("player_name", "")).strip()
                    if not full_name:
                        continue
                    short_raw = str(row.get("short_name", "")).strip()
                    short_name = short_raw if short_raw and short_raw.lower() != "nan" else _derive_short_name(full_name)
                    pos_raw = row.get("position")
                    pos = str(pos_raw).strip() if pd.notna(pos_raw) and str(pos_raw).strip() else None
                    tables.setdefault(code, {})[num] = {
                        "player_name": full_name,
                        "short_name": short_name,
                        "position": pos,
                    }
            except Exception as exc:
                logger.warning("Failed to load roster CSV %s: %s", roster_csv, exc)

        for code, (_, players) in _FALLBACK_SQUADS.items():
            if code not in tables:
                tables[code] = {
                    int(num): {
                        "player_name": full_name,
                        "short_name": short_name,
                        "position": pos,
                    }
                    for num, full_name, short_name, pos in players
                }
        return tables

    @staticmethod
    def list_available_clubs(roster_csv: str | Path = DEFAULT_ROSTER_CSV) -> list[dict[str, str]]:
        """Return sorted list of available clubs as [{'code': 'ARS', 'name': 'Arsenal'}, ...]."""
        path = Path(roster_csv)
        clubs: dict[str, str] = {}
        if path.exists() and path.stat().st_size >= 128:
            try:
                df = pd.read_csv(path, usecols=["club_code", "club_name"])
                for row in df.drop_duplicates().to_dict("records"):
                    code = normalize_club_code(str(row.get("club_code", "")))
                    name = str(row.get("club_name", "")).strip()
                    if code:
                        clubs[code] = name or _CANONICAL_CLUB_NAMES.get(code, code)
            except Exception as exc:
                logger.warning("Failed reading available clubs from %s: %s", path, exc)

        if not clubs:
            for code, (name, _) in _FALLBACK_SQUADS.items():
                clubs[code] = name

        return [{"code": code, "name": clubs[code]} for code in sorted(clubs)]

    def resolve(self, team_id: int, jersey_number: int | None) -> dict[str, Any] | None:
        """Resolve a team ID and jersey number into player metadata and display label."""
        if jersey_number is None:
            return None
        try:
            num = int(jersey_number)
        except (TypeError, ValueError):
            return None
        if not (1 <= num <= 99):
            return None

        entry = self._rosters.get(int(team_id), {}).get(num)
        if entry is not None:
            short = str(entry.get("short_name") or _derive_short_name(entry["player_name"]))
            return {
                "player_name": str(entry["player_name"]),
                "short_name": short,
                "display_label": f"{short} #{num}",
                "position": entry.get("position"),
                "jersey_number": num,
            }
        return {
            "player_name": None,
            "short_name": None,
            "display_label": f"#{num}",
            "position": None,
            "jersey_number": num,
        }
