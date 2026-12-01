"""Book weighting: equal risk, handcrafted buckets with a diversification
multiplier, and equal-risk-contribution (ERC) sleeves.

References
----------
- Carver, R. (2015). Systematic Trading. Harriman House. Ch. 4
  ("handcrafting": equal weights inside a group, then equal weights across
  groups, recursively) and the instrument/forecast diversification
  multiplier 1 / sqrt(w' C w), with negative correlations floored at zero
  and the multiplier capped at 2.5.
- Maillard, S., Roncalli, T. & Teiletche, J. (2010). The properties of
  equally weighted risk contribution portfolios. Journal of Portfolio
  Management 36(4), 60-70.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

#: Carver (2015): cap on the diversification multiplier.
DM_CAP_CARVER = 2.5


def equal_risk(vols: Mapping[str, float]) -> dict[str, float]:
    """Inverse-volatility weights: each member contributes equal standalone
    risk (ignores correlation)."""
    v = pd.Series(vols, dtype=float)
    if (v <= 0).any() or not np.isfinite(v).all():
        raise ValueError("volatilities must be positive and finite")
    w = 1.0 / v
    return (w / w.sum()).to_dict()


def handcraft(tree) -> dict[str, float]:
    """Carver-style handcrafting. `tree` is a nested mapping of YOUR bucket
    names to sub-buckets, with lists of member names at the leaves, e.g.
    {"trend": ["a", "b"], "carry": {"currencies": ["c"], "rates": ["d", "e"]}}.
    Each level splits its weight equally among its children."""
    out: dict[str, float] = {}

    def walk(node, weight: float) -> None:
        if isinstance(node, Mapping):
            if not node:
                raise ValueError("empty bucket")
            for child in node.values():
                walk(child, weight / len(node))
        else:
            members = list(node)
            if not members:
                raise ValueError("empty bucket")
            for m in members:
                if m in out:
                    raise ValueError(f"member {m!r} appears twice")
                out[m] = weight / len(members)

    walk(tree, 1.0)
    return out


def diversification_multiplier(weights: Mapping[str, float], corr: pd.DataFrame,
                               cap: float = DM_CAP_CARVER,
                               floor_negative: bool = True) -> float:
    """1 / sqrt(w' C w) (Carver 2015), negatives floored at 0 by default,
    capped at `cap`."""
    names = list(weights)
    w = np.array([weights[n] for n in names], dtype=float)
    c = corr.loc[names, names].to_numpy(dtype=float)
    if floor_negative:
        c = np.maximum(c, 0.0)
    np.fill_diagonal(c, 1.0)
    return float(min(cap, 1.0 / np.sqrt(w @ c @ w)))


def erc_weights(cov: pd.DataFrame, tol: float = 1e-12, max_iter: int = 10_000) -> dict[str, float]:
    """Long-only equal-risk-contribution weights for covariance `cov`:
    w_i (C w)_i equal for all i, sum w = 1 (Maillard et al. 2010). Solved by
    the fixed-point iteration w_i <- 1 / (C w)_i, normalised."""
    names = list(cov.index)
    c = cov.to_numpy(dtype=float)
    if not np.allclose(c, c.T):
        raise ValueError("covariance must be symmetric")
    if np.any(np.linalg.eigvalsh(c) <= 0):
        raise ValueError("covariance must be positive definite")
    w = 1.0 / np.sqrt(np.diag(c))
    w /= w.sum()
    for _ in range(max_iter):
        new = 1.0 / (c @ w)
        new /= new.sum()
        new = 0.5 * (w + new)                     # damped for stability
        if np.max(np.abs(new - w)) < tol:
            w = new
            break
        w = new
    else:
        raise RuntimeError("ERC iteration did not converge")
    return dict(zip(names, w))


def risk_contributions(weights: Mapping[str, float], cov: pd.DataFrame) -> dict[str, float]:
    """Each member's share of portfolio variance: w_i (C w)_i / (w' C w)."""
    names = list(weights)
    w = np.array([weights[n] for n in names])
    c = cov.loc[names, names].to_numpy(dtype=float)
    rc = w * (c @ w)
    return dict(zip(names, rc / rc.sum()))


def erc_sleeves(returns: pd.DataFrame, sleeves: Mapping[str, list[str]],
                min_overlap: int) -> dict[str, dict[str, float]]:
    """ERC weights inside each sleeve of members that trade the SAME dates.

    `returns` is a date x member frame (NaN = not trading that day). For each
    sleeve the covariance is estimated on the dates where every member has a
    value; fewer than `min_overlap` such dates is refused, because a
    covariance from a handful of shared days is noise."""
    out = {}
    for sleeve, members in sleeves.items():
        sub = returns[members].dropna()
        if len(sub) < min_overlap:
            raise ValueError(f"sleeve {sleeve!r}: only {len(sub)} shared dates (< {min_overlap})")
        out[sleeve] = erc_weights(sub.cov())
    return out
