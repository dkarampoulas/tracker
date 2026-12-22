"""Premier League data ingestion and calibrated Expected Goals (xG) ML package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .pl_data_fetcher import fetch_all_premier_league_data
    from .xg_model import PremierLeagueXGPredictor, train_and_evaluate_xg_model

__all__ = [
    "fetch_all_premier_league_data",
    "train_and_evaluate_xg_model",
    "PremierLeagueXGPredictor",
]


def __getattr__(name: str) -> Any:
    if name == "fetch_all_premier_league_data":
        from .pl_data_fetcher import fetch_all_premier_league_data

        return fetch_all_premier_league_data
    if name in {"train_and_evaluate_xg_model", "PremierLeagueXGPredictor"}:
        from . import xg_model

        return getattr(xg_model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
