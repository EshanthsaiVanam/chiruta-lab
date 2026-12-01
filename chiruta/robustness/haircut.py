"""Out-of-sample haircut applied as a per-trade mean shift on GROSS edge.

Backtested edges shrink out of sample. A haircut models that by lowering
each trade's GROSS return by the same amount, `h x mean(gross)`, and THEN
subtracting costs. This is deliberately not path scaling (multiplying every
return by 1 - h):

* scaling shrinks losses too, so drawdowns and volatility fall with the
  edge -- an optimistic, wrong picture of a decayed strategy;
* scaling net returns haircuts the costs as well, but costs do not decay.

With the mean-shift form the spread of outcomes is unchanged, the edge
shrinks by exactly h, and costs are charged in full. The size of h is your
call and a required argument; Harvey & Liu (2015) discuss haircuts of
around 50% for strategies selected after multiple testing, as context.

Reference: Harvey, C. R. & Liu, Y. (2015). Backtesting. Journal of
Portfolio Management 42(1), 13-28.
"""
from __future__ import annotations

import numpy as np


def apply_haircut(gross, cost, h: float) -> dict:
    """Return shifted gross and net arrays. `cost` is per trade (array or
    scalar, positive = you pay)."""
    if not 0.0 <= h <= 1.0:
        raise ValueError("h must be in [0, 1]")
    g = np.asarray(gross, float)
    c = np.broadcast_to(np.asarray(cost, float), g.shape)
    if np.any(c < 0):
        raise ValueError("costs must be >= 0")
    shift = h * g.mean()
    shifted = g - shift
    return {"gross_shifted": shifted, "net": shifted - c, "shift_per_trade": float(shift),
            "gross_mean_before": float(g.mean()), "gross_mean_after": float(shifted.mean()),
            "net_mean_after": float((shifted - c).mean())}


def breakeven_haircut(gross, cost) -> float:
    """The haircut h at which the mean net return reaches zero (may exceed
    1 or be negative; read it as 'how much of the gross edge may vanish')."""
    g = np.asarray(gross, float)
    c = np.broadcast_to(np.asarray(cost, float), g.shape)
    gm = g.mean()
    if gm == 0:
        return float("nan")
    return float((gm - c.mean()) / gm)
