"""ActuCore `corridornavi` — SLAM-free long-corridor and landmark navigation card."""

from __future__ import annotations

__all__ = ["CorridorNaviPlugin"]


def __getattr__(name: str):
    if name == "CorridorNaviPlugin":
        from .plugin import CorridorNaviPlugin
        return CorridorNaviPlugin
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
