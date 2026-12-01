"""Planted-fault generators: data and signals whose right answer is known.

A check you have never seen fail is a check you cannot trust. Each generator
here produces a case where the correct verdict is known in advance:

* `synthetic_minute_bars` + `plant_continuation_edge` -- minute bars with a
  KNOWN edge planted after the opening window. A strategy that trades that
  pattern must find it; a test pipeline that cannot is broken.
* `synthetic_minute_bars` alone, and the `random_side` signal -- PLACEBOS:
  zero edge by construction. Anything "significant" here is a false positive.
* `leak_future` and the `peek_last_setup_close` signal -- planted LOOKAHEAD
  cheats. A lookahead audit that does not flag them is broken. A deliberately
  leaked feature should also look better than the honest one, which proves
  the comparison can see lookahead at all.
* `planted_trade_returns` -- per-trade returns with a known mean, for
  statistical checks that do not need the engine.
* `truncation_check` -- the cut-at-decision-time test: a feature computed on
  history cut at day t must equal the full-history feature on day t.

Signal files usable as a strategy's `signal_ref` live in
`chiruta/guards/planted_signals/`.

Everything is seeded and pure; nothing reads or writes files.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

SESSION_MINUTES = 390


def synthetic_minute_bars(start: str, end: str, seed: int,
                          minute_vol: float = 0.0006,
                          start_price: float = 100.0,
                          gap_vol: float = 0.004) -> pd.DataFrame:
    """Seeded random-walk minute bars, 09:30-15:59 ET, business days in
    [start, end). Zero drift: a placebo series by construction."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end) - pd.Timedelta(days=1))
    frames = []
    price = float(start_price)
    for day in days:
        price *= float(np.exp(rng.normal(0.0, gap_vol)))
        rets = rng.normal(0.0, minute_vol, SESSION_MINUTES)
        closes = price * np.exp(np.cumsum(rets))
        opens = np.concatenate(([price], closes[:-1]))
        wick = np.abs(rng.normal(0.0, minute_vol * 0.5, SESSION_MINUTES)) * opens
        frames.append(pd.DataFrame({
            "caldt": pd.date_range(day + pd.Timedelta(hours=9, minutes=30),
                                   periods=SESSION_MINUTES, freq="min"),
            "open": opens,
            "high": np.maximum(opens, closes) + wick,
            "low": np.minimum(opens, closes) - wick,
            "close": closes,
            "volume": rng.integers(1_000, 50_000, SESSION_MINUTES).astype("int64"),
        }))
        price = float(closes[-1])
    if not frames:
        raise ValueError("no business days in [start, end)")
    return pd.concat(frames, ignore_index=True)


def plant_continuation_edge(bars: pd.DataFrame, setup_bars: int,
                            theta: float) -> pd.DataFrame:
    """Return a NEW frame in which, after the first `setup_bars` minutes of
    each day, price drifts by a total log move of `theta` (e.g. 0.002 = 20 bp)
    in the direction of the setup window's move (last setup close vs first
    open), spread evenly over the rest of the session.

    Prices after the setup window are multiplied by a smooth factor, so bars
    stay valid (low <= open, close <= high). theta = 0 returns a copy.

    The factor is NOT carried into the next day: the next open gaps back by
    about -side x theta. The edge is therefore INTRADAY only; close-to-close
    or overnight analyses see the planted drift cancel.
    """
    if setup_bars < 1:
        raise ValueError("setup_bars must be >= 1")
    out = bars.copy()
    day = out["caldt"].dt.normalize()
    cols = ["open", "high", "low", "close"]
    factor = np.ones(len(out))
    for _, idx in out.groupby(day).indices.items():
        if len(idx) <= setup_bars:
            continue
        first_open = out["open"].iat[idx[0]]
        setup_close = out["close"].iat[idx[setup_bars - 1]]
        side = np.sign(setup_close - first_open)
        n_after = len(idx) - setup_bars
        steps = np.arange(1, n_after + 1) / n_after
        factor[idx[setup_bars:]] = np.exp(side * theta * steps)
    for c in cols:
        out[c] = out[c].to_numpy() * factor
    return out


def planted_trade_returns(n: int, mean: float, sd: float, seed: int,
                          ar: float = 0.0) -> np.ndarray:
    """`n` per-trade returns with a known `mean`, Gaussian noise of standard
    deviation `sd`, and optional AR(1) dependence `ar`."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, sd * np.sqrt(1.0 - ar ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0.0, sd)
    for t in range(1, n):
        x[t] = ar * x[t - 1] + e[t]
    return x + mean


def leak_future(feature: pd.Series, periods: int = 1) -> pd.Series:
    """The planted cheat for feature analyses: the same feature, shifted
    `periods` rows into the FUTURE (so day t sees day t + periods)."""
    if periods < 1:
        raise ValueError("periods must be >= 1")
    return feature.shift(-periods)


def truncation_check(feature_fn: Callable[[pd.DataFrame], pd.Series],
                     frame: pd.DataFrame, cut_rows, atol: float = 0.0
                     ) -> list[dict]:
    """Recompute `feature_fn` on `frame.iloc[:cut + 1]` for each cut and
    compare its LAST value with the full-history value at that row.

    Returns the mismatches (empty list = no lookahead detected at these
    cuts). A causal feature returns []; a feature that reads later rows
    returns one entry per cut where the later rows changed the answer.
    """
    full = feature_fn(frame)
    bad = []
    for cut in cut_rows:
        cut = int(cut)
        part = feature_fn(frame.iloc[: cut + 1])
        a, b = full.iloc[cut], part.iloc[-1]
        both_nan = pd.isna(a) and pd.isna(b)
        if not both_nan and (pd.isna(a) or pd.isna(b) or abs(a - b) > atol):
            bad.append({"row": cut, "full_history": a, "truncated": b})
    return bad
