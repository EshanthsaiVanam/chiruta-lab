"""Per-trade sizing to a worst-point quantile.

Idea: size each trade so that a chosen quantile of its WORST INTRA-TRADE
POINT (maximum adverse excursion, MAE) costs a fixed fraction of the account.
A stop-based strategy's worst point is roughly its stop; a strategy without a
hard stop (time exits, signal exits, overnight holds) can go well past "1 R",
and sizing off the stop then under-states risk. The quantile is YOUR choice
and a required argument: there is no literature default.

Inputs are per-trade adverse excursions measured in units of "fraction of
entry price per unit of position" (e.g. 0.012 = the trade went 1.2% against
you at its worst). All functions are pure.
"""
from __future__ import annotations

import numpy as np


def worst_point_quantile(mae_frac, q: float) -> float:
    """The q-quantile (0 < q < 1, e.g. 0.95) of the adverse excursions.
    Uses the 'higher' order statistic so the quantile is never understated."""
    x = np.asarray(mae_frac, dtype=float)
    if x.size == 0:
        raise ValueError("no excursions given")
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    if np.any(x < 0) or not np.isfinite(x).all():
        raise ValueError("adverse excursions must be finite and >= 0")
    return float(np.quantile(x, q, method="higher"))


def notional_fraction(mae_frac, q: float, budget: float) -> float:
    """Position notional as a fraction of account equity such that the
    q-quantile worst point loses `budget` (e.g. 0.01 = 1% of equity)."""
    if budget <= 0:
        raise ValueError("budget must be positive")
    wq = worst_point_quantile(mae_frac, q)
    if wq == 0:
        raise ValueError("the q-quantile excursion is 0; sizing would be unbounded")
    return budget / wq


def size_units(equity: float, price: float, mae_frac, q: float, budget: float,
               point_value: float = 1.0, max_leverage: float | None = None,
               lot: float = 1.0) -> float:
    """Units to trade, rounded DOWN to `lot`, optionally capped by leverage."""
    frac = notional_fraction(mae_frac, q, budget)
    if max_leverage is not None:
        frac = min(frac, max_leverage)
    units = equity * frac / (price * point_value)
    return float(np.floor(units / lot) * lot)


def realised_worst_point_breaches(mae_frac, notional_frac: float, budget: float) -> float:
    """Share of trades whose worst point lost more than `budget` at the given
    notional fraction: the empirical check of the quantile you chose."""
    x = np.asarray(mae_frac, dtype=float)
    return float(np.mean(x * notional_frac > budget + 1e-15))
