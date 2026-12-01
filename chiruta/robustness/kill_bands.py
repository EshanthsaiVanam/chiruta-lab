"""Kill bands: rules that say "stop trading this" from live results.

Each rule takes the LIVE return stream (per trade or per day, in time order)
and returns the index at which it first fires, or None. Each compares live
results with what the strategy's own HISTORY says is normal. Calibrate any
rule before relying on it (`chiruta.robustness.calibration`): its false-fire
rate on a healthy stream and its detection delay on a decayed one depend on
the horizon, the dependence in the data and every parameter here.

* `rolling_expectancy_band` -- the rolling mean of the last `window` live
  results falls below the `alpha` quantile of `window`-length means drawn
  from history by block bootstrap.
* `cusum_lower` -- one-sided lower CUSUM (Page 1954) on standardised results.
  Defaults k = 0.5 and h = 5 standard deviations are the textbook choices for
  detecting a one-sigma downward shift (Montgomery, Introduction to
  Statistical Quality Control, "tabular CUSUM": k = 1/2 with h = 4 or 5).
* `sprt` -- Wald's sequential probability ratio test between "edge as in
  history" (mu0) and "edge gone" (mu1) for Gaussian results with known sd.
* `drawdown_band` -- the live running drawdown exceeds the `q` quantile of
  maximum drawdowns over the same number of results, from a block bootstrap
  of history.

References: Page, E. S. (1954). Continuous inspection schemes. Biometrika
41(1/2), 100-115. Wald, A. (1945). Sequential tests of statistical
hypotheses. Annals of Mathematical Statistics 16(2), 117-186.
"""
from __future__ import annotations

import math

import numpy as np

from chiruta.robustness.consistency import max_drawdown_additive
from chiruta.stats.inference import stationary_bootstrap_indices

#: Montgomery's recommended tabular-CUSUM reference value and decision
#: interval, in standard deviations.
CUSUM_K = 0.5
CUSUM_H = 5.0


def _boot_window_stat(history: np.ndarray, length: int, stat, n_boot: int,
                      mean_block: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = history.size
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = stationary_bootstrap_indices(max(n, length), mean_block, rng) % n
        out[b] = stat(history[idx[:length]])
    return out


def rolling_expectancy_band(history, window: int, alpha: float, n_boot: int,
                            seed: int, mean_block: float = 1.0) -> dict:
    """The band: lower `alpha` quantile of bootstrapped `window`-means."""
    h = np.asarray(history, float)
    if window < 2 or h.size < window:
        raise ValueError("need window >= 2 and at least `window` history points")
    means = _boot_window_stat(h, window, np.mean, n_boot, mean_block, seed)
    return {"window": window, "alpha": alpha, "lower": float(np.quantile(means, alpha))}


def fire_rolling_expectancy(live, band: dict) -> int | None:
    x = np.asarray(live, float)
    w = band["window"]
    if x.size < w:
        return None
    c = np.concatenate(([0.0], np.cumsum(x)))
    roll = (c[w:] - c[:-w]) / w
    hits = np.flatnonzero(roll < band["lower"])
    return int(hits[0] + w - 1) if hits.size else None


def cusum_lower(live, target_mean: float, sd: float, k: float = CUSUM_K,
                h: float = CUSUM_H) -> int | None:
    """Fires when S_t = max(0, S_{t-1} - z_t - k) exceeds h, with
    z_t = (x_t - target_mean) / sd."""
    if sd <= 0:
        raise ValueError("sd must be positive")
    s = 0.0
    for t, xt in enumerate(np.asarray(live, float)):
        s = max(0.0, s - (xt - target_mean) / sd - k)
        if s > h:
            return t
    return None


def sprt(live, mu0: float, mu1: float, sd: float, alpha: float, beta: float) -> dict:
    """Wald SPRT of H0: mean = mu0 (healthy) vs H1: mean = mu1 (decayed).
    Returns {"decision": "decayed" | "healthy" | None, "index": t or None}.
    `alpha` = P(declare decayed | healthy), `beta` = P(declare healthy | decayed)."""
    if sd <= 0 or not (0 < alpha < 1 and 0 < beta < 1) or mu0 == mu1:
        raise ValueError("bad SPRT parameters")
    upper, lower = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))
    llr = 0.0
    for t, xt in enumerate(np.asarray(live, float)):
        llr += ((xt - mu0) ** 2 - (xt - mu1) ** 2) / (2 * sd * sd)
        if llr >= upper:
            return {"decision": "decayed", "index": t}
        if llr <= lower:
            return {"decision": "healthy", "index": t}
    return {"decision": None, "index": None}


def drawdown_band(history, horizon: int, q: float, n_boot: int, seed: int,
                  mean_block: float = 1.0) -> dict:
    """The band: q quantile of max drawdown over `horizon` results."""
    h = np.asarray(history, float)
    if horizon < 2 or horizon > h.size:
        raise ValueError("need 2 <= horizon <= len(history): a longer horizon would "
                         "wrap the history and break the bootstrap's block structure")
    dd = _boot_window_stat(h, horizon, max_drawdown_additive, n_boot, mean_block, seed)
    return {"horizon": horizon, "q": q, "limit": float(np.quantile(dd, q))}


def fire_drawdown(live, band: dict) -> int | None:
    eq = np.cumsum(np.asarray(live, float)[: band["horizon"]])
    peak = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    hits = np.flatnonzero(peak - eq > band["limit"])
    return int(hits[0]) if hits.size else None
