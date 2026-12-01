"""Setup-window contiguity predicate. Not a capability (underscore
prefix: skipped by analyses.discover()).

The hazard: the engine's setup window is `day_data.iloc[:setup_bars]`
(chiruta/engine/engine.py) — it indexes
ROWS, not minutes. On a data source whose minute grid can be sparse, a
"5-minute opening range" quietly becomes something else. A day that opens at
09:50 anchors the range twenty minutes late; worse and far less visible, a day
whose first bar IS 09:30 but which is missing 09:32 yields a five-ROW range
spanning six MINUTES. An opening-range breakout's entry, stop level and
therefore its position size
all derive from that window, so the corruption reaches P&L while every
artifact still looks well-formed.

This module lives at the analyses layer because the predicate is parameterized
by `setup_bars`, which a provider cannot see (Context.config.setup_bars is the
first place the bar grid and the window length are visible together). The
provider MEASURES sparsity and refuses nothing — its `data_late_open_pct` is a
PROXY that passes windows which are still corrupt.
"""
from __future__ import annotations

import pandas as pd

# Single source for the session open: chiruta/engine/data.py, hash-pinned so
# it cannot drift silently behind us.
from chiruta.engine.data import _MARKET_OPEN

#: Rows carried for each failing day in the artifact/table.
FAILING_DAY_FIELDS = ("day", "n_rows", "first_bar", "last_bar", "minutes")


def _session_open_offset() -> pd.Timedelta:
    return pd.Timedelta(hours=_MARKET_OPEN.hour, minutes=_MARKET_OPEN.minute)


def setup_window_contiguity(frame: pd.DataFrame, setup_bars: int) -> dict:
    """Do the first `setup_bars` rows of each day span `setup_bars` consecutive
    minutes from the session open?

    Returns {n_days, n_fail, fail_pct, failing_days: [...]}. A day fails if it
    has fewer than `setup_bars` rows, opens late, or has any interior hole
    inside the window — the three shapes a sparse minute grid produces.
    """
    if setup_bars < 1:
        raise ValueError(f"setup_bars must be >= 1, got {setup_bars!r}")
    if frame.empty:
        return {"n_days": 0, "n_fail": 0, "fail_pct": 0.0, "failing_days": []}

    f = frame[["caldt", "day"]].sort_values("caldt").reset_index(drop=True)
    rank = f.groupby("day").cumcount()
    head = f[rank < setup_bars].copy()
    head["_rank"] = rank[rank < setup_bars]
    # Where each of the first setup_bars bars MUST sit: open + 0,1,2,... minutes.
    head["_expected"] = (head["day"] + _session_open_offset()
                         + pd.to_timedelta(head["_rank"], unit="m"))

    misplaced = set(head.loc[head["caldt"] != head["_expected"], "day"])
    counts = f.groupby("day").size()
    short = set(counts[counts < setup_bars].index)
    failing = sorted(misplaced | short)

    details = []
    for day in failing:
        window = head.loc[head["day"] == day, "caldt"]
        details.append({
            "day": pd.Timestamp(day).strftime("%Y-%m-%d"),
            "n_rows": int(counts.get(day, 0)),
            "first_bar": window.min().strftime("%H:%M") if len(window) else "",
            "last_bar": window.max().strftime("%H:%M") if len(window) else "",
            "minutes": ",".join(window.dt.strftime("%H:%M")),
        })

    n_days = int(counts.size)
    return {
        "n_days": n_days,
        "n_fail": len(failing),
        "fail_pct": round(100.0 * len(failing) / n_days, 4) if n_days else 0.0,
        "failing_days": details,
    }


def coverage_scalars(frame: pd.DataFrame, setup_bars: int) -> dict:
    """Flat scalars for Context.data_coverage — measured on EVERY run.

    Extends the provider's own coverage statistics to the one figure a
    provider cannot compute, so a report reader of any
    RunResult sees the grid the setup window was cut from. The tolerance is
    deliberately null here: this layer measures, it does not gate — the same
    statement the provider makes with `data_late_open_tolerance`.
    """
    stats = setup_window_contiguity(frame, setup_bars)
    return {
        "data_setup_bars": int(setup_bars),
        "data_setup_contiguity_n_days": stats["n_days"],
        "data_setup_contiguity_n_fail": stats["n_fail"],
        "data_setup_contiguity_fail_pct": stats["fail_pct"],
        "data_setup_contiguity_tolerance": None,
    }
