"""Group caps and an open-risk cap.

* `apply_group_caps` limits the total weight of each group (e.g. "no more
  than 40% in one asset class") and hands the excess to uncapped groups in
  proportion to their weight. Caps are YOUR numbers (required).
* `open_risk_cap` limits the book's OPEN RISK -- the sum, over positions
  open on a day, of what each loses if it hits its stop (or its worst-point
  budget) -- to a fraction of equity, in the spirit of the "open risk" or
  "portfolio heat" limits used by position-sizing practitioners (Tom Basso is
  often credited). New entries are scaled down so the cap is never exceeded;
  positions already open are never resized. The cap is a required argument.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd


def apply_group_caps(weights: Mapping[str, float], groups: Mapping[str, str],
                     caps: Mapping[str, float], tol: float = 1e-12,
                     max_iter: int = 100) -> dict[str, float]:
    """Cap each group's total weight; redistribute the excess pro rata to
    groups below their cap. Weights must sum to 1; result sums to 1. Raises
    if the caps cannot hold 100% of the weight."""
    w = pd.Series(weights, dtype=float)
    if not np.isclose(w.sum(), 1.0):
        raise ValueError("weights must sum to 1")
    g = pd.Series({m: groups[m] for m in w.index})
    cap = {k: float(v) for k, v in caps.items()}
    total_cap = sum(cap.get(x, 1.0) for x in g.unique())
    if total_cap < 1.0 - 1e-12:
        raise ValueError("caps sum to less than 100%: infeasible")
    fixed: set[str] = set()
    for _ in range(max_iter):
        gw = w.groupby(g).sum()
        over = [x for x in gw.index if gw[x] > cap.get(x, 1.0) + tol]
        if not over:
            return w.to_dict()
        for x in over:
            members = g.index[g == x]
            w[members] *= cap[x] / gw[x]
            fixed.add(x)
        free = g.index[~g.isin(fixed)]
        excess = 1.0 - w.sum()
        if len(free) == 0 or w[free].sum() == 0:
            raise ValueError("no uncapped group can absorb the excess weight")
        w[free] += excess * w[free] / w[free].sum()
    raise RuntimeError("group caps did not converge")


def open_risk_cap(trades: pd.DataFrame, equity: float, cap: float) -> pd.DataFrame:
    """Scale new entries so open risk never exceeds `cap` x equity.

    `trades` columns: `entry` (timestamp), `exit` (timestamp, exclusive),
    `risk` (money lost at the stop at full size). Processed in entry order;
    returns a copy with `scale` in [0, 1] and `scaled_risk`. Equity is held
    fixed (pass the equity you size from)."""
    if cap <= 0:
        raise ValueError("cap must be positive")
    t = trades.sort_values("entry").reset_index(drop=True).copy()
    if (t["risk"] < 0).any():
        raise ValueError("risk must be >= 0")
    limit = cap * equity
    scales = np.zeros(len(t))
    for i, row in t.iterrows():
        open_now = (t["entry"] <= row["entry"]) & (t["exit"] > row["entry"]) & (t.index < i)
        used = float((t.loc[open_now, "risk"] * scales[open_now.to_numpy()]).sum())
        room = max(0.0, limit - used)
        scales[i] = 1.0 if row["risk"] == 0 else min(1.0, room / row["risk"])
    t["scale"] = scales
    t["scaled_risk"] = t["risk"] * t["scale"]
    return t


def max_open_risk(trades: pd.DataFrame, risk_col: str = "scaled_risk") -> float:
    """Largest total open risk at any entry instant."""
    best = 0.0
    for ts in trades["entry"]:
        live = (trades["entry"] <= ts) & (trades["exit"] > ts)
        best = max(best, float(trades.loc[live, risk_col].sum()))
    return best
