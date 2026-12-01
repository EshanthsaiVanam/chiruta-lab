"""Structural breaks in the mean of a return series.

* `chow_test` -- known break date(s) (Chow 1960). Classic F version, plus a
  HAC-robust Wald version (regress on a post-break dummy, Newey-West SE),
  which is the one to trust for autocorrelated returns.
* `sup_wald` -- unknown single break: the largest Chow F over candidate
  dates in the trimmed middle of the sample (Andrews 1993; the "QLR"
  statistic). The p-value is simulated under an iid-normal null of the same
  length; the textbook critical values for one restriction and 15% trimming
  are given for reference.
* `bai_perron_mean` -- unknown multiple breaks in the mean by dynamic
  programming over segment sums of squares, with the number of breaks chosen
  by BIC (Bai & Perron 2003; Yao 1988).

References
----------
- Chow, G. C. (1960). Tests of equality between sets of coefficients in two
  linear regressions. Econometrica 28(3), 591-605.
- Andrews, D. W. K. (1993). Tests for parameter instability and structural
  change with unknown change point. Econometrica 61(4), 821-856.
- Stock, J. H. & Watson, M. W. Introduction to Econometrics, QLR critical
  values table (q = 1, 15% trimming): 10% 7.12, 5% 8.68, 1% 12.16.
- Bai, J. & Perron, P. (2003). Computation and analysis of multiple
  structural change models. Journal of Applied Econometrics 18(1), 1-22.
  (Trimming 0.15 and at most 5 breaks are their standard settings.)
- Yao, Y.-C. (1988). Estimating the number of change-points via Schwarz'
  criterion. Statistics & Probability Letters 6(3), 181-189.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as _st

from chiruta.stats.inference import ols_hac

#: Andrews (1993) trimming, as used by Stock & Watson and Bai & Perron.
TRIM_ANDREWS = 0.15
#: Stock & Watson QLR critical values, one restriction, 15% trimming.
QLR_CRITICAL_Q1 = {0.10: 7.12, 0.05: 8.68, 0.01: 12.16}
#: Bai & Perron (2003) default maximum number of breaks with 15% trimming.
MAX_BREAKS_BAI_PERRON = 5


def _ssr(x: np.ndarray) -> float:
    return float(((x - x.mean()) ** 2).sum()) if x.size else 0.0


def chow_test(x, break_index: int, lags: int | None = None) -> dict:
    """Mean-shift test at a known break (first post-break observation =
    `break_index`). Returns the classic F (and its p-value) and the HAC Wald
    (chi-square, 1 df) with its p-value and the estimated shift."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if not 2 <= break_index <= n - 2:
        raise ValueError("break_index must leave >= 2 observations on each side")
    s_pool = _ssr(x)
    s_split = _ssr(x[:break_index]) + _ssr(x[break_index:])
    k = 1
    f = ((s_pool - s_split) / k) / (s_split / (n - 2 * k))
    dummy = (np.arange(n) >= break_index).astype(float)
    res = ols_hac(x, np.column_stack([np.ones(n), dummy]), lags)
    wald = float(res.t[1] ** 2)
    return {"break_index": int(break_index), "F": float(f),
            "p_F": float(_st.f.sf(f, k, n - 2 * k)), "shift": float(res.params[1]),
            "hac_wald": wald, "p_hac_wald": float(_st.chi2.sf(wald, 1))}


def _sup_f(x: np.ndarray, lo: int, hi: int) -> tuple[float, int]:
    n = x.size
    c = np.cumsum(x)
    total, s_pool = c[-1], _ssr(x)
    k = np.arange(lo, hi + 1)
    n1, n2 = k, n - k
    m1, m2 = c[k - 1] / n1, (total - c[k - 1]) / n2
    mean = total / n
    explained = n1 * (m1 - mean) ** 2 + n2 * (m2 - mean) ** 2
    s_split = s_pool - explained
    f = explained / (s_split / (n - 2))
    j = int(np.argmax(f))
    return float(f[j]), int(k[j])


def sup_wald(x, trim: float = TRIM_ANDREWS, n_sims: int = 0, seed: int = 0) -> dict:
    """Largest Chow F over break candidates in [trim n, (1 - trim) n].

    With `n_sims > 0` a p-value is simulated from iid normal series of the
    same length (the statistic is scale-free, so the null mean and variance
    do not matter). Returns the statistic, the arg-max break index, the
    reference critical values and the simulated p-value (or None)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    lo, hi = max(2, int(math.floor(trim * n))), min(n - 2, int(math.ceil((1 - trim) * n)))
    if hi <= lo:
        raise ValueError("series too short for this trimming")
    stat, at = _sup_f(x, lo, hi)
    p = None
    if n_sims:
        rng = np.random.default_rng(seed)
        null = np.array([_sup_f(rng.standard_normal(n), lo, hi)[0] for _ in range(n_sims)])
        p = float((1 + (null >= stat).sum()) / (n_sims + 1))
    return {"sup_F": stat, "break_index": at, "trim": trim,
            "critical_values_q1": QLR_CRITICAL_Q1 if math.isclose(trim, 0.15) else None,
            "p_simulated": p}


def bai_perron_mean(x, trim: float = TRIM_ANDREWS,
                    max_breaks: int = MAX_BREAKS_BAI_PERRON) -> dict:
    """Mean breaks by least squares with BIC selection. Returns the chosen
    number of breaks, their indices (first observation of each new regime),
    the segment means and the BIC for every candidate count."""
    x = np.asarray(x, dtype=float)
    n = x.size
    h = max(2, int(math.ceil(trim * n)))
    m_max = min(max_breaks, n // h - 1)
    if m_max < 0:
        raise ValueError("series too short for this trimming")
    c1 = np.concatenate(([0.0], np.cumsum(x)))
    c2 = np.concatenate(([0.0], np.cumsum(x * x)))

    def seg(i: int, j: int) -> float:          # SSR of x[i:j]
        s, s2, m = c1[j] - c1[i], c2[j] - c2[i], j - i
        return s2 - s * s / m

    INF = float("inf")
    # best[m][j] = min SSR of x[:j] split into m+1 segments, each >= h long
    best = [[INF] * (n + 1) for _ in range(m_max + 1)]
    arg = [[-1] * (n + 1) for _ in range(m_max + 1)]
    for j in range(h, n + 1):
        best[0][j] = seg(0, j)
    for m in range(1, m_max + 1):
        for j in range((m + 1) * h, n + 1):
            cands = range(m * h, j - h + 1)
            vals = [best[m - 1][i] + seg(i, j) for i in cands]
            k = int(np.argmin(vals))
            best[m][j], arg[m][j] = vals[k], cands[k]
    bic = {}
    for m in range(m_max + 1):
        ssr = max(best[m][n], 1e-300)
        k_params = 2 * m + 1                   # m+1 means + m break dates
        bic[m] = n * math.log(ssr / n) + k_params * math.log(n)
    m_star = min(bic, key=bic.get)
    breaks, j = [], n
    for m in range(m_star, 0, -1):
        i = arg[m][j]
        breaks.append(i)
        j = i
    breaks = sorted(breaks)
    edges = [0, *breaks, n]
    means = [float(x[a:b].mean()) for a, b in zip(edges[:-1], edges[1:])]
    return {"n_breaks": m_star, "breaks": breaks, "segment_means": means,
            "bic": bic, "min_segment": h}
