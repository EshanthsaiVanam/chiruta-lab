"""Power check for "no decay" claims.

"The recent period is not significantly worse" is only evidence of no decay
if the test COULD have seen a decay of the size you care about. These
functions give the power of a one-sided two-sample comparison of means
(earlier period vs recent period) to detect a drop of `delta`, and the
minimum detectable drop at a target power. The conventional 80% power is
Cohen's (1988) default.

Reference: Cohen, J. (1988). Statistical Power Analysis for the Behavioral
Sciences (2nd ed.). Lawrence Erlbaum.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as _st

from chiruta.stats.inference import ols_hac

#: Cohen (1988) conventional target power.
POWER_COHEN = 0.80


def power_mean_drop(n_before: int, n_after: int, sd: float, delta: float,
                    alpha: float) -> float:
    """Power of the one-sided z-test of a drop of `delta` in the mean
    (normal approximation, common sd)."""
    if min(n_before, n_after) < 2 or sd <= 0:
        raise ValueError("need n >= 2 in both periods and sd > 0")
    se = sd * math.sqrt(1.0 / n_before + 1.0 / n_after)
    return float(_st.norm.cdf(delta / se - _st.norm.ppf(1.0 - alpha)))


def minimum_detectable_drop(n_before: int, n_after: int, sd: float, alpha: float,
                            power: float = POWER_COHEN) -> float:
    se = sd * math.sqrt(1.0 / n_before + 1.0 / n_after)
    return float(se * (_st.norm.ppf(1.0 - alpha) + _st.norm.ppf(power)))


def no_decay_claim(x, split: int, delta: float, alpha: float,
                   power: float = POWER_COHEN, lags: int | None = None) -> dict:
    """Test before (x[:split]) vs after (x[split:]) for a drop, and say
    whether a "no decay" reading is supported: only if the test is not
    significant AND it had at least `power` to detect a drop of `delta`.
    The dependence-robust (HAC) standard error of the difference is used."""
    x = np.asarray(x, float)
    n = x.size
    if not 10 <= split <= n - 10:
        raise ValueError("need at least 10 observations on each side")
    after = (np.arange(n) >= split).astype(float)
    res = ols_hac(x, np.column_stack([np.ones(n), after]), lags)
    diff, se = float(res.params[1]), float(res.se[1])
    z = diff / se
    p_drop = float(_st.norm.cdf(z))                    # one-sided: after < before
    pw = float(_st.norm.cdf(delta / se - _st.norm.ppf(1.0 - alpha)))
    significant = p_drop < alpha
    return {"difference": diff, "se": se, "p_drop": p_drop, "power_at_delta": pw,
            "delta": delta, "significant_drop": significant,
            "verdict": ("drop detected" if significant else
                        "no decay detected, and the test had the power to see one"
                        if pw >= power else
                        "UNDERPOWERED: absence of a significant drop is not evidence of no decay")}
