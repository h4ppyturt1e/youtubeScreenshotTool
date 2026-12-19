"""Parse and format timestamps such as ``90``, ``1:30`` or ``1:02:03.5``."""

from __future__ import annotations

import math


def parse_timecode(text: str | None) -> float | None:
    """Return seconds for ``S``, ``M:SS`` or ``H:MM:SS``; ``None`` for blank input.

    Raises ``ValueError`` with a user-facing message on malformed input.
    """
    if text is None or not text.strip():
        return None
    parts = text.strip().split(":")
    error = ValueError(f"Invalid time {text.strip()!r}. Use seconds, M:SS or H:MM:SS.")
    if len(parts) > 3 or any(not p for p in parts):
        raise error
    try:
        values = [float(p) for p in parts]
    except ValueError:
        raise error from None
    if any(not math.isfinite(v) or v < 0 for v in values) or any(v >= 60 for v in values[1:]):
        raise error
    seconds = 0.0
    for value in values:
        seconds = seconds * 60 + value
    return seconds


def format_timecode(seconds: float) -> str:
    """Format seconds as ``M:SS``, or ``H:MM:SS`` from one hour up."""
    total = max(0, int(round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
