"""Trend/chop statistics and the named volatility regimes built on them. Not a
capability (underscore prefix: skipped by chiruta.analyses.discover()).

METHOD SOURCES.
  * Andrew W. Lo & A. Craig MacKinlay, "Stock Market Prices Do Not Follow
    Random Walks: Evidence from a Simple Specification Test", Review of
    Financial Studies 1(1), 1988, 41-66. The variance ratio and its
    heteroskedasticity-consistent statistic z* — used here in the
    OVERLAPPING form with their unbiased scaling, which is what their paper
    recommends and what makes the statistic comparable across q.
  * Perry J. Kaufman, *Smarter Trading* (McGraw-Hill, 1995), and *Trading
    Systems and Methods*: the efficiency ratio, net move over gross travel
    across the same window. A number between 0 and 1 that says how much of a
    window's motion went somewhere.

WHY THE LABELS ARE EXPANDING-WINDOW AND NOTHING ELSE. A regime label is
offered to other capabilities as a CONDITION — something to bin trades on —
and this repository's condition rule is that a condition may use only
information available before entry. A tercile cut computed on the whole
sample's quantiles would put the last day of the sample into the definition of
what "high volatility" meant on the first, and every downstream analysis that
binned on it would inherit that. So today's label is today's value ranked
against the days BEFORE AND INCLUDING today and nothing else, the conditioning
column is that label SHIFTED ONE DAY, and a perturbation test pins it: change
one late day's realized variance by a factor of 500, and every earlier label
must be identical.

THE COST OF THAT CHOICE, STATED. Expanding ranks are unstable early — the
100th day is ranked against 100 observations, the 2000th against 2000 — so the
first year's labels are noisier than the last's, and a `WARMUP` label covers
the period before `min_history` rather than pretending the ranking is
meaningful there. The alternative (a fixed threshold from the literature) does
not exist for realized variance at the daily horizon on an arbitrary
instrument, and inventing one would be exactly the unregistered hurdle this
repository refuses to emit verdicts against.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

#: The vocabulary. Spelled once here so no capability, note or chart can coin
#: a synonym for a label another one already owns.
VOL_REGIMES = ("LOW_VOL", "MID_VOL", "HIGH_VOL")
TREND_REGIMES = ("TREND", "CHOP")
REGIME_NAMES = tuple(f"{v}_{t}" for v in VOL_REGIMES for t in TREND_REGIMES)
#: What a day before `min_history` is called. A LABEL, not a null: "we have not
#: seen enough history to say" is a different statement from "mid volatility",
#: and a downstream bin that silently absorbed the warm-up into the middle
#: bucket would be reporting the warm-up as a finding.
WARMUP = "WARMUP"

#: Tercile cuts on the expanding percentile rank.
VOL_CUTS = (1.0 / 3.0, 2.0 / 3.0)
#: Trend/chop split on the expanding percentile rank of the efficiency ratio.
TREND_CUT = 0.5


def variance_ratio(log_returns, q: int) -> dict:
    """Lo & MacKinlay (1988) overlapping variance ratio and its robust z*.

    VR(q) = sigma_c^2(q) / (sigma_a^2), where sigma_a^2 is the unbiased
    one-period variance around the estimated drift and sigma_c^2 is the
    q-period variance from OVERLAPPING sums with their m = q(T-q+1)(1 - q/T)
    normalisation. VR > 1 is positive serial correlation (trending); VR < 1 is
    mean reversion.

    z* is the heteroskedasticity-consistent statistic, not the homoskedastic
    one: daily equity returns are conditionally heteroskedastic and the
    homoskedastic statistic would reject a random walk on volatility
    clustering alone. Returns NaN for both where the sample has no variance to
    ratio — 0/0 is not 1.
    """
    r = np.asarray(log_returns, dtype=float)
    r = r[~np.isnan(r)]
    t = len(r)
    q = int(q)
    if q < 2 or t < q + 1:
        raise ValueError(
            f"variance ratio needs q >= 2 and more than q returns; got q={q} "
            f"with {t} returns")
    mu = float(np.mean(r))
    dev = r - mu
    var_a = float(np.sum(dev ** 2) / (t - 1))
    # THE GUARD IS RELATIVE, AND `var_a <= 0` WOULD NOT HAVE FIRED.
    # A constant return series does not produce deviations of exactly zero:
    # `np.mean` of a hundred identical 0.001s differs from 0.001 in the last
    # bits, so var_a lands around 1e-38 — positive, and the ratio of two such
    # numbers is meaningless: without this guard a perfectly constant series
    # yields a large, meaningless variance ratio (a test pins this). Zero is
    # therefore "smaller than floating-point noise at this
    # sample's own scale", not "not greater than zero".
    scale = float(np.mean(r ** 2))
    if var_a <= np.finfo(float).eps * max(scale, np.finfo(float).tiny):
        return {"q": q, "n": t, "vr": float("nan"), "z_star": float("nan"),
                "theta": float("nan")}

    cum = np.concatenate(([0.0], np.cumsum(r)))
    qsum = cum[q:] - cum[:-q]                       # T-q+1 overlapping sums
    m = q * (t - q + 1) * (1.0 - q / t)
    var_c = float(np.sum((qsum - q * mu) ** 2) / m)
    vr = var_c / var_a

    denom = float(np.sum(dev ** 2)) ** 2
    theta = 0.0
    for j in range(1, q):
        delta = float(np.sum(dev[j:] ** 2 * dev[:-j] ** 2)) / denom
        theta += (2.0 * (q - j) / q) ** 2 * delta
    z = (vr - 1.0) / math.sqrt(theta) if theta > 0 else float("nan")
    return {"q": q, "n": t, "vr": float(vr), "z_star": float(z),
            "theta": float(theta)}


def efficiency_ratio(prices: pd.Series, window: int = 10) -> pd.Series:
    """Kaufman's efficiency ratio: |net move| / gross travel over `window`.

    1.0 is a straight line; 0.0 is a path that ended where it started. A window
    with ZERO travel returns NaN, not 1.0: a flat market is not perfectly
    efficient, it is a case the ratio has nothing to say about.
    """
    p = prices.astype(float)
    net = (p - p.shift(window)).abs()
    travel = p.diff().abs().rolling(window, min_periods=window).sum()
    out = net / travel.where(travel > 0)
    return out.rename(f"efficiency_ratio_{window}d")


def _expanding_rank(s: pd.Series) -> pd.Series:
    """Today's value's percentile rank among every value up to and including
    today. Never among later ones — that is the whole point."""
    return s.expanding().rank(pct=True)


def classify_regimes(rv: pd.Series, er: pd.Series,
                     min_history: int = 252) -> pd.DataFrame:
    """Named regimes from realized variance and the efficiency ratio.

    Returns [rv_rank, er_rank, vol_regime, trend_regime, regime, regime_prev]
    indexed by day. `regime_prev` is the column a condition analysis bins on:
    it is `regime` shifted one day, so a trade on day t is classified by what
    was known at the close of t-1.

    Both ranks are expanding percentile ranks — see the module docstring for
    why nothing here may see the whole sample.
    """
    rv = rv.sort_index()
    er = er.reindex(rv.index)
    out = pd.DataFrame(index=rv.index)
    out["rv_rank"] = _expanding_rank(rv)
    out["er_rank"] = _expanding_rank(er)

    low, high = VOL_CUTS
    vol = np.where(out["rv_rank"] <= low, VOL_REGIMES[0],
                   np.where(out["rv_rank"] <= high, VOL_REGIMES[1],
                            VOL_REGIMES[2]))
    trend = np.where(out["er_rank"] > TREND_CUT, TREND_REGIMES[0],
                     TREND_REGIMES[1])

    warm = np.arange(len(out)) < min_history
    unknown = warm | out["rv_rank"].isna().to_numpy() | \
        out["er_rank"].isna().to_numpy()
    out["vol_regime"] = np.where(unknown, WARMUP, vol)
    out["trend_regime"] = np.where(unknown, WARMUP, trend)
    out["regime"] = np.where(unknown, WARMUP,
                             pd.Series(vol, index=out.index) + "_"
                             + pd.Series(trend, index=out.index))
    out["regime_prev"] = out["regime"].shift(1)
    return out
