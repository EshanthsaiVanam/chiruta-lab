"""Book diagnostics for a date x member frame of daily returns (or daily R).

* correlation on all days, on the book's worst days, and in rolling windows
  (correlations rise in sell-offs: the all-days number flatters a book);
* same-day losses: how often several members lose together;
* leave-one-out marginal contribution to the book's Sharpe;
* drawdown overlap: how often two members are under water at the same time;
* a book-level deflated Sharpe ratio.

Missing values mean "not trading that day" and are treated as 0 for the
book; correlations use pairwise-complete days. All thresholds (worst-day
share, window length, trial count) are required arguments.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from chiruta.stats.sharpe import deflated_sharpe, sharpe


def book_returns(returns: pd.DataFrame, weights: Mapping[str, float] | None = None) -> pd.Series:
    r = returns.fillna(0.0)
    if weights is None:
        weights = {c: 1.0 / r.shape[1] for c in r.columns}
    w = pd.Series(weights, dtype=float).reindex(r.columns).fillna(0.0)
    return r @ w


def corr_all_days(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr(min_periods=2)


def corr_worst_days(returns: pd.DataFrame, share: float,
                    weights: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Correlation on the `share` (e.g. 0.10) of days on which the BOOK did
    worst. Selecting on the book's outcome is deliberate: it asks how the
    members co-move when it hurts."""
    if not 0 < share < 1:
        raise ValueError("share must be in (0, 1)")
    b = book_returns(returns, weights)
    k = max(2, int(np.ceil(share * len(b))))
    worst = b.nsmallest(k).index
    return returns.loc[worst].corr(min_periods=2)


def rolling_corr(returns: pd.DataFrame, a: str, b: str, window: int) -> pd.Series:
    return returns[a].rolling(window, min_periods=window).corr(returns[b])


def same_day_losses(returns: pd.DataFrame) -> pd.Series:
    """Distribution of the number of members losing on the same day
    (index = number losing, value = number of days)."""
    losing = (returns < 0).sum(axis=1)
    return losing.value_counts().sort_index()


def pairwise_joint_loss(returns: pd.DataFrame) -> pd.DataFrame:
    """P(both lose | both traded) for each pair."""
    cols = list(returns.columns)
    out = pd.DataFrame(np.nan, index=cols, columns=cols)
    for i in cols:
        for j in cols:
            if i == j:
                s = returns[i].dropna()
                out.loc[i, j] = float((s < 0).mean()) if len(s) else np.nan
                continue
            both = returns[[i, j]].dropna()
            if len(both):
                out.loc[i, j] = float(((both[i] < 0) & (both[j] < 0)).mean())
    return out


def leave_one_out(returns: pd.DataFrame) -> pd.DataFrame:
    """Book Sharpe (equal weight) with all members vs without each one.
    A positive `contribution` means the member improves the book."""
    full = sharpe(book_returns(returns))
    rows = []
    for c in returns.columns:
        rest = returns.drop(columns=c)
        without = sharpe(book_returns(rest)) if rest.shape[1] else float("nan")
        rows.append({"member": c, "book_sharpe": full, "without": without,
                     "contribution": full - without})
    return pd.DataFrame(rows).set_index("member")


def underwater(r: pd.Series, compounding: bool = False) -> pd.Series:
    """Drawdown path (<= 0). Additive by default (suits R units)."""
    r = r.fillna(0.0)
    eq = (1 + r).cumprod() if compounding else r.cumsum()
    peak = eq.cummax()
    if compounding:
        return eq / peak - 1.0
    return eq - np.maximum(peak, 0.0)


def drawdown_overlap(returns: pd.DataFrame, compounding: bool = False) -> pd.DataFrame:
    """Share of days on which both members of a pair are in drawdown,
    divided by the share on which either is (Jaccard overlap)."""
    uw = pd.DataFrame({c: underwater(returns[c], compounding) < 0 for c in returns.columns})
    cols = list(uw.columns)
    out = pd.DataFrame(np.nan, index=cols, columns=cols)
    for i in cols:
        for j in cols:
            either = (uw[i] | uw[j]).sum()
            out.loc[i, j] = float((uw[i] & uw[j]).sum() / either) if either else 0.0
    return out


def book_deflated_sharpe(returns: pd.DataFrame, n_trials: int, var_sr: float,
                         weights: Mapping[str, float] | None = None) -> dict:
    """Deflated Sharpe of the combined book. `n_trials` must count every
    book construction you tried (weightings, member sets, caps), not just the
    final one; `var_sr` is the variance of those tries' per-period Sharpes."""
    return deflated_sharpe(book_returns(returns, weights).to_numpy(), n_trials, var_sr)
