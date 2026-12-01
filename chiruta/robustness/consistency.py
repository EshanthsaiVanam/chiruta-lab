"""Distribution consistency: does the strategy behave the same way across
periods, and is its losing pattern ordinary?

* `ks_two_periods`   -- Kolmogorov-Smirnov test, period A vs period B.
* `win_rate_test`    -- exact binomial test of the win rate against p0.
* `runs_test`        -- Wald-Wolfowitz runs test on win/loss signs: too few
                        runs = streaky (wins and losses cluster).
* `drawdown_vs_bootstrap` -- where the observed maximum drawdown falls in
                        the distribution of drawdowns from a block bootstrap
                        of the same returns. A drawdown deep in the tail says
                        the losses clustered more than the bootstrap's
                        dependence allows.

References: Wald, A. & Wolfowitz, J. (1940). On a test whether two samples
are from the same population. Annals of Mathematical Statistics 11(2),
147-162. Politis & Romano (1994) for the stationary bootstrap.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as _st

from chiruta.stats.inference import stationary_bootstrap_indices


def ks_two_periods(a, b) -> dict:
    r = _st.ks_2samp(np.asarray(a, float), np.asarray(b, float))
    return {"ks_stat": float(r.statistic), "p_value": float(r.pvalue)}


def win_rate_test(x, p0: float) -> dict:
    x = np.asarray(x, float)
    x = x[x != 0]
    if x.size == 0:
        raise ValueError("no non-zero results to test")
    wins = int((x > 0).sum())
    r = _st.binomtest(wins, x.size, p0)
    return {"n": int(x.size), "wins": wins, "win_rate": wins / x.size if x.size else np.nan,
            "p0": p0, "p_value": float(r.pvalue)}


def runs_test(x) -> dict:
    s = np.sign(np.asarray(x, float))
    s = s[s != 0]
    n1, n2 = int((s > 0).sum()), int((s < 0).sum())
    n = n1 + n2
    if n1 == 0 or n2 == 0:
        raise ValueError("need both wins and losses")
    runs = 1 + int((s[1:] != s[:-1]).sum())
    mu = 2.0 * n1 * n2 / n + 1.0
    var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n) / (n * n * (n - 1.0))
    z = (runs - mu) / math.sqrt(var)
    return {"runs": runs, "expected": mu, "z": z, "p_two_sided": float(2 * _st.norm.sf(abs(z)))}


def max_drawdown_additive(x) -> float:
    eq = np.cumsum(np.asarray(x, float))
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    return float(np.max(peak - eq)) if eq.size else 0.0


def drawdown_vs_bootstrap(x, mean_block: float, n_boot: int, seed: int) -> dict:
    """Percentile of the observed max drawdown (additive, e.g. in R) among
    `n_boot` stationary-bootstrap resamples. `p_value` = share of resamples
    with a drawdown at least as deep."""
    x = np.asarray(x, float)
    obs = max_drawdown_additive(x)
    rng = np.random.default_rng(seed)
    boot = np.array([max_drawdown_additive(x[stationary_bootstrap_indices(x.size, mean_block, rng)])
                     for _ in range(int(n_boot))])
    return {"max_drawdown": obs, "p_value": float((1 + (boot >= obs).sum()) / (n_boot + 1)),
            "bootstrap_median": float(np.median(boot)),
            "bootstrap_p95": float(np.quantile(boot, 0.95))}
