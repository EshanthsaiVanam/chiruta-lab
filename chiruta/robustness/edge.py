"""Edge over time: per-year and rolling-window means with HAC t-statistics.

An overall t-statistic can hide that all of the edge came from two good
years. These tables show where it came from. HAC (Newey-West) t-statistics
are used because trade and daily returns are usually autocorrelated and
heteroskedastic; see `chiruta.stats.inference`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from chiruta.stats.inference import hac_t


def _summary(x: np.ndarray, lags: int | None) -> dict:
    n = int(x.size)
    if n < 3:
        return {"n": n, "mean": float(np.mean(x)) if n else np.nan,
                "hac_t": np.nan, "share_positive": float(np.mean(x > 0)) if n else np.nan}
    mean, t, _ = hac_t(x, lags)
    return {"n": n, "mean": mean, "hac_t": t, "share_positive": float(np.mean(x > 0))}


def yearly_edge(returns: pd.Series, lags: int | None = None) -> pd.DataFrame:
    """One row per calendar year of a date-indexed return series."""
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("returns needs a DatetimeIndex")
    r = returns.dropna()
    rows = {y: _summary(g.to_numpy(), lags) for y, g in r.groupby(r.index.year)}
    return pd.DataFrame(rows).T.rename_axis("year")


def rolling_edge(returns: pd.Series, window: int, step: int = 1,
                 lags: int | None = None) -> pd.DataFrame:
    """Mean and HAC t over trailing windows of `window` observations,
    evaluated every `step` observations. Index = the window's last label."""
    if window < 3:
        raise ValueError("window must be >= 3")
    r = returns.dropna()
    x = r.to_numpy()
    rows, idx = [], []
    for end in range(window, len(x) + 1, step):
        rows.append(_summary(x[end - window:end], lags))
        idx.append(r.index[end - 1])
    return pd.DataFrame(rows, index=idx)
