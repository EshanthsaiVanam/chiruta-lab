"""One warm-up day in front of an evaluation window. Not a capability (underscore
prefix: skipped by analyses.discover()).

WHY. The frozen engine (`chiruta/engine/engine.py`) loops
`for t in range(1, len(days))`: row 0 is seeded with `AUM_0` and receives no
signal, no trade and no return. A window handed to the engine starting on its
own first day therefore never evaluates that day.

THE REMEDY is a warm-up, not a wider window. The engine is handed the source
day immediately before the window, so the window's first day is a `t >= 1` day
like any other. Row 0 (the warm-up day) stays the AUM seed: it carries no trade,
and returns taken from the AUM path cover exactly the window's days.

When the window starts on the very first day of the data there is no
predecessor. The window is then genuinely one day short, and callers must say
so (`first_day_evaluated` is False) rather than borrow a day from nowhere.
"""
from __future__ import annotations

import pandas as pd


def warm_up_day(days: pd.DatetimeIndex, start: pd.Timestamp) -> pd.Timestamp:
    """The source day immediately before `start`, or `start` when there is none."""
    pos = int(days.searchsorted(start))
    return pd.Timestamp(days[pos - 1]) if pos > 0 else pd.Timestamp(start)


def window_with_warm_up(frame: pd.DataFrame, start: pd.Timestamp,
                        day_col: str = "day") -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """Rows of `frame` from the warm-up day onward, plus that day.

    Returns (window, warm_day). `warm_day` is None when `frame` has no day before
    `start`; the window then starts at `start` and its first day is not evaluated.
    """
    start = pd.Timestamp(start)
    days = pd.DatetimeIndex(sorted(pd.to_datetime(frame[day_col]).unique()))
    warm = warm_up_day(days, start)
    has_warm = warm < start
    lo = warm if has_warm else start
    return frame[pd.to_datetime(frame[day_col]) >= lo], (warm if has_warm else None)


def window_day_count(results: pd.DataFrame, start: pd.Timestamp) -> int:
    """Number of engine result rows dated on or after `start` (the window's own days)."""
    return int((pd.to_datetime(results["Date"]) >= pd.Timestamp(start)).sum())
