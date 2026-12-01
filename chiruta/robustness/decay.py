"""Decay-curve fit: is the edge flat, slowly fading, or did it fall off a
cliff? Plus a floor test on the edge that remains.

Three mean models for a return series in time order (t scaled to [0, 1]):

* flat  : mean = a
* fade  : mean = a + b t              (a slow, steady decline or rise)
* cliff : mean = a + c 1{t >= tau}    (one step; tau searched, trimmed 15%)

They are compared by BIC (the cliff pays for its searched break date), so a
plain series is not over-explained. `floor_test` asks whether the edge in
the most recent stretch is still above a floor YOU set (for example your
round-trip cost), with a one-sided HAC t-test.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as _st

from chiruta.robustness.breaks import TRIM_ANDREWS
from chiruta.stats.inference import ols_hac


def _bic(ssr: float, n: int, k: int) -> float:
    return n * math.log(max(ssr, 1e-300) / n) + k * math.log(n)


def fit_decay(x, trim: float = TRIM_ANDREWS) -> dict:
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 20:
        raise ValueError("need at least 20 observations")
    t = np.arange(n) / (n - 1)
    flat_ssr = float(((x - x.mean()) ** 2).sum())
    X = np.column_stack([np.ones(n), t])
    beta, *_ = np.linalg.lstsq(X, x, rcond=None)
    fade_ssr = float(((x - X @ beta) ** 2).sum())
    lo, hi = int(math.floor(trim * n)), int(math.ceil((1 - trim) * n))
    best = (math.inf, None, None, None)
    c = np.cumsum(x)
    for k in range(max(lo, 2), min(hi, n - 2) + 1):
        m1, m2 = c[k - 1] / k, (c[-1] - c[k - 1]) / (n - k)
        ssr = float(((x[:k] - m1) ** 2).sum() + ((x[k:] - m2) ** 2).sum())
        if ssr < best[0]:
            best = (ssr, k, m1, m2)
    cliff_ssr, tau, m_before, m_after = best
    bic = {"flat": _bic(flat_ssr, n, 1), "fade": _bic(fade_ssr, n, 2),
           "cliff": _bic(cliff_ssr, n, 3)}
    return {"model": min(bic, key=bic.get), "bic": bic,
            "flat": {"mean": float(x.mean())},
            "fade": {"start": float(beta[0]), "end": float(beta[0] + beta[1]),
                     "slope_per_series": float(beta[1])},
            "cliff": {"break_index": int(tau), "before": float(m_before), "after": float(m_after)}}


def floor_test(x, floor: float, recent: int, lags: int | None = None) -> dict:
    """One-sided HAC test of H0: mean of the last `recent` observations
    <= floor. A small p-value means the recent edge is still above the floor."""
    x = np.asarray(x, dtype=float)
    if recent < 10 or recent > x.size:
        raise ValueError("recent must be between 10 and len(x)")
    tail = x[-recent:]
    res = ols_hac(tail - floor, None, lags)
    t = float(res.t[0])
    return {"recent_n": int(recent), "recent_mean": float(tail.mean()), "floor": floor,
            "hac_t": t, "p_one_sided": float(_st.norm.sf(t))}
