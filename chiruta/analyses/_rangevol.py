"""Range-based daily volatility estimators. Not a capability (underscore
prefix: skipped by analyses.discover()).

WHY THESE EXIST BESIDE REALIZED VARIANCE. A range estimator asks how much
information about a session's volatility survives in four numbers — open,
high, low, close — instead of 390. Parkinson's answer is that the range alone
is roughly five times as efficient as the squared close-to-close return, which
is why an estimator built from a daily bar can be worth having even where
minute bars exist: it is the one this repository could compute for a source
that serves no intraday grid, and comparing it against the intraday realized
variance on the SAME sessions is the only honest way to learn how much it
costs.

METHOD SOURCES.
  * Michael Parkinson, "The Extreme Value Method for Estimating the Variance of
    the Rate of Return", Journal of Business 53(1), 1980, 61-65.
  * Mark B. Garman & Michael J. Klass, "On the Estimation of Security Price
    Volatilities from Historical Data", Journal of Business 53(1), 1980, 67-78.
    The form used here is their practical estimator
    0.5*(ln H/L)^2 - (2 ln 2 - 1)*(ln C/O)^2.
  * L.C.G. Rogers & S.E. Satchell, "Estimating Variance From High, Low and
    Closing Prices", Annals of Applied Probability 1(4), 1991, 504-512. The
    one of the four that is unbiased in the presence of DRIFT.
  * Dennis Yang & Qiang Zhang, "Drift-Independent Volatility Estimation Based
    on High, Low, Open, and Close Prices", Journal of Business 73(3), 2000,
    477-491. The only one of the four that measures the OVERNIGHT gap; the
    weight k = 0.34/(1.34 + (n+1)/(n-1)) is theirs, chosen to minimise the
    estimator's variance.

WHAT ALL FOUR ASSUME, AND WHERE MINUTE BARS BREAK IT. Parkinson, Garman-Klass
and Rogers-Satchell are derived for a CONTINUOUSLY observed price path. A
session sampled as 390 one-minute bars observes a strict subset of the true
path, so its high is never above and its low never below the true extremes:
every range estimator here is biased DOWNWARD, and the bias grows as the
sampling grid coarsens. Parkinson and Garman-Klass additionally assume ZERO
DRIFT and attribute a trending session's whole move to diffusion, which is
exactly the case Rogers-Satchell was written to fix — a test pins that a bar
opening at its low and closing at its high has Rogers-Satchell variance of
exactly zero while the other two report a large one.

ONE PRICE BASIS. The OHLC these consume is `_realized.session_ohlc`, built
from the same RTH minute grid the realized variance is built from, never the
frame's separately fetched daily bar. An estimator compared against a realized
variance measured over a different session definition would be measuring the
session difference.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

#: Garman-Klass's second-term weight, written once.
GK_WEIGHT = 2.0 * math.log(2.0) - 1.0
#: Parkinson's normalising constant.
PARKINSON_SCALE = 1.0 / (4.0 * math.log(2.0))


def _cols(ohlc: pd.DataFrame):
    o = ohlc["open"].astype(float)
    h = ohlc["high"].astype(float)
    low = ohlc["low"].astype(float)
    c = ohlc["close"].astype(float)
    return o, h, low, c


def parkinson(ohlc: pd.DataFrame) -> pd.Series:
    """(ln(H/L))^2 / (4 ln 2) — Parkinson (1980), per session."""
    _o, h, low, _c = _cols(ohlc)
    return (np.log(h / low) ** 2 * PARKINSON_SCALE).rename("parkinson")


def garman_klass(ohlc: pd.DataFrame) -> pd.Series:
    """0.5(ln H/L)^2 - (2 ln 2 - 1)(ln C/O)^2 — Garman & Klass (1980)."""
    o, h, low, c = _cols(ohlc)
    return (0.5 * np.log(h / low) ** 2
            - GK_WEIGHT * np.log(c / o) ** 2).rename("garman_klass")


def rogers_satchell(ohlc: pd.DataFrame) -> pd.Series:
    """ln(H/C)ln(H/O) + ln(L/C)ln(L/O) — Rogers & Satchell (1991).

    Exactly zero for a session that opens at its low and closes at its high (or
    the mirror image): both products carry a zero factor. That is not a
    degenerate case to guard against, it is the estimator working — a pure
    trend contributes no diffusion variance, which is the whole difference
    from Parkinson.
    """
    o, h, low, c = _cols(ohlc)
    return (np.log(h / c) * np.log(h / o)
            + np.log(low / c) * np.log(low / o)).rename("rogers_satchell")


def yang_zhang_k(window: int) -> float:
    """k = 0.34 / (1.34 + (n+1)/(n-1)) — Yang & Zhang (2000)."""
    if window < 2:
        raise ValueError(
            f"yang_zhang window must be >= 2, got {window}: (n+1)/(n-1) is "
            "undefined at n=1 and there is no published weight for it")
    return 0.34 / (1.34 + (window + 1) / (window - 1))


def yang_zhang_parts(ohlc: pd.DataFrame, window: int) -> pd.DataFrame:
    """The three components Yang-Zhang combines, each as its own column.

    Returned separately rather than only as the total because the split is
    informative in its own right: it says how much of a session's variance the market
    made while the exchange was closed, which is the one thing no other
    estimator here can see.

    * `v_overnight` — rolling variance of ln(O_t / C_{t-1}), ddof=1.
    * `v_open_close` — rolling variance of ln(C_t / O_t), ddof=1.
    * `v_rs` — rolling MEAN of the per-session Rogers-Satchell variance.
    """
    o, _h, _low, c = _cols(ohlc)
    overnight = np.log(o / c.shift(1))
    open_close = np.log(c / o)
    return pd.DataFrame({
        "v_overnight": overnight.rolling(window, min_periods=window).var(ddof=1),
        "v_open_close": open_close.rolling(window, min_periods=window).var(ddof=1),
        "v_rs": rogers_satchell(ohlc).rolling(window, min_periods=window).mean(),
    })


def yang_zhang(ohlc: pd.DataFrame, window: int = 20) -> pd.Series:
    """V_o + k*V_c + (1-k)*V_rs — Yang & Zhang (2000), rolling over `window`.

    NaN until the window is full: `min_periods=window`, matching the frozen
    data layer's ATR convention. A partial-window value under a
    named estimator's label is a different number wearing the same name.
    """
    parts = yang_zhang_parts(ohlc, window)
    k = yang_zhang_k(window)
    return (parts["v_overnight"] + k * parts["v_open_close"]
            + (1.0 - k) * parts["v_rs"]).rename(f"yang_zhang_{window}d")


def yang_zhang_overnight_share(parts: pd.DataFrame, window: int) -> pd.Series:
    """Overnight variance as a share of the YANG-ZHANG total, per day.

    THE DENOMINATOR IS THE ESTIMATOR, NOT THE SUM OF THE PARTS. Yang-Zhang is
    `V_o + k*V_c + (1-k)*V_rs`, so the overnight term's contribution to the
    quantity that carries their name is measured against that weighted total.
    Dividing by `V_o + V_c + V_rs` measures a share of something Yang & Zhang
    never compute, and it is wrong by more than a rounding: with all three raw
    parts equal to 1 the weighted total is `1 + k + (1-k) = 2` exactly, so the
    overnight share is 50% and the unweighted form reports 33.33%.
    """
    k = yang_zhang_k(window)
    total = (parts["v_overnight"] + k * parts["v_open_close"]
             + (1.0 - k) * parts["v_rs"])
    return (parts["v_overnight"] / total).rename("yz_overnight_share")


#: The estimators a capability iterates, in the order they were published.
ESTIMATORS = (("parkinson", parkinson), ("garman_klass", garman_klass),
              ("rogers_satchell", rogers_satchell))
