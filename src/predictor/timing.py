"""Duration formatting and ETA estimation for the training loop (stdlib only)."""

from __future__ import annotations


def format_duration(seconds: float) -> str:
    """Format non-negative seconds as ``H:MM:SS``; hours are not wrapped into days."""
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def estimate_remaining(elapsed: float, completed: int, total: int) -> float:
    """Seconds left, assuming the remaining epochs take the average time so far."""
    if not 1 <= completed <= total:
        raise ValueError("require 1 <= completed <= total")
    return elapsed / completed * (total - completed)
