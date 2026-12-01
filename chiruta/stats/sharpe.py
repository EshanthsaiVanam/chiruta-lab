"""Probabilistic and deflated Sharpe ratios.

References
----------
- Bailey, D. H. & López de Prado, M. (2012). The Sharpe ratio efficient
  frontier. Journal of Risk 15(2), 3-44.  (Probabilistic Sharpe ratio.)
- Bailey, D. H. & López de Prado, M. (2014). The deflated Sharpe ratio:
  correcting for selection bias, backtest overfitting and non-normality.
  Journal of Portfolio Management 40(5), 94-107.

All Sharpe ratios here are PER PERIOD (not annualised); kurtosis is the raw
(non-excess) fourth standardised moment, so a normal series has 3.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as _st

EULER_GAMMA = 0.5772156649015329


def sharpe(x) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else float("nan")


def moments(x) -> tuple[float, float]:
    """(skewness, raw kurtosis) of a sample."""
    x = np.asarray(x, dtype=float)
    return float(_st.skew(x, bias=False)), float(_st.kurtosis(x, fisher=False, bias=False))


def probabilistic_sharpe(sr: float, sr_ref: float, n: int, skew: float, kurt: float) -> float:
    """P(true SR > sr_ref) given an observed per-period `sr` over `n` periods."""
    if n < 2:
        raise ValueError("need n >= 2")
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom <= 0:
        raise ValueError("non-positive variance term; check the moments")
    return float(_st.norm.cdf((sr - sr_ref) * math.sqrt(n - 1) / math.sqrt(denom)))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum of `n_trials` independent per-period Sharpe ratios
    with true value 0 and cross-trial variance `var_sr` (Bailey & LdP 2014)."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    if var_sr < 0:
        raise ValueError("var_sr must be >= 0")
    z1 = _st.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = _st.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(x, n_trials: int, var_sr: float) -> dict:
    """DSR of return series `x` after `n_trials` tries whose Sharpe ratios had
    cross-trial variance `var_sr` (per period). Returns the inputs and DSR."""
    x = np.asarray(x, dtype=float)
    sr = sharpe(x)
    sk, ku = moments(x)
    sr0 = expected_max_sharpe(n_trials, var_sr)
    return {"sharpe": sr, "n": int(x.size), "skew": sk, "kurtosis": ku,
            "n_trials": int(n_trials), "sr0": sr0,
            "dsr": probabilistic_sharpe(sr, sr0, x.size, sk, ku)}
