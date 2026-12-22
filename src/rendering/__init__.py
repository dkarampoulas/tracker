"""Premier League Match Tracker broadcast HUD, video analysis pipeline, and showcase generator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.rendering.broadcast_hud import BroadcastHUDRenderer
from src.rendering.scenario_generator import generate_showcase_video
from src.rendering.video_pipeline import MatchVideoAnalyzer

if TYPE_CHECKING:
    from src.rendering.live_capture import LiveMatchOverlayEngine

__all__ = [
    "BroadcastHUDRenderer",
    "LiveMatchOverlayEngine",
    "MatchVideoAnalyzer",
    "generate_showcase_video",
]


def __getattr__(name: str) -> Any:
    if name == "LiveMatchOverlayEngine":
        from src.rendering.live_capture import LiveMatchOverlayEngine

        return LiveMatchOverlayEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
