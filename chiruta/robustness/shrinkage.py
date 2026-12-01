"""Bayesian shrinkage of an estimated edge toward a skeptical prior.

Normal-normal model: prior edge ~ N(prior_mean, prior_sd^2); the observed
mean has standard error `se` (HAC by default). The posterior mean is the
precision-weighted average of the prior mean and the observed mean.

A SKEPTICAL prior (Spiegelhalter, Freedman & Parmar 1994) is centred on "no
edge" and is just wide enough that the prior probability of an edge at least
as large as a target you name is small; their convention is 5%.
`skeptical_prior_sd(target)` returns that width. The target is yours: there
is no universal "plausible edge".

Reference: Spiegelhalter, D. J., Freedman, L. S. & Parmar, M. K. B. (1994).
Bayesian approaches to randomized trials. Journal of the Royal Statistical
Society A 157(3), 357-416.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as _st

from chiruta.stats.inference import ols_hac

#: Spiegelhalter et al. (1994): prior probability of the alternative.
SKEPTICAL_TAIL_PROB = 0.05


def skeptical_prior_sd(target_effect: float, tail_prob: float = SKEPTICAL_TAIL_PROB) -> float:
    """Prior sd such that P(edge > target_effect) = tail_prob under N(0, sd^2)."""
    if target_effect <= 0 or not 0 < tail_prob < 0.5:
        raise ValueError("target_effect must be > 0 and tail_prob in (0, 0.5)")
    return float(target_effect / _st.norm.ppf(1.0 - tail_prob))


def shrink(x, prior_sd: float, prior_mean: float = 0.0, se: float | None = None,
           lags: int | None = None) -> dict:
    """Posterior of the edge given returns `x`. `se=None` uses the HAC
    standard error of the mean."""
    x = np.asarray(x, float)
    if prior_sd <= 0:
        raise ValueError("prior_sd must be positive")
    xbar = float(x.mean())
    if se is None:
        se = float(ols_hac(x, None, lags).se[0])
    if not se > 0:
        raise ValueError("the standard error of the mean is zero (constant input?)")
    w_prior, w_data = 1.0 / prior_sd ** 2, 1.0 / se ** 2
    post_var = 1.0 / (w_prior + w_data)
    post_mean = post_var * (w_prior * prior_mean + w_data * xbar)
    post_sd = math.sqrt(post_var)
    return {"observed_mean": xbar, "se": se, "prior_mean": prior_mean, "prior_sd": prior_sd,
            "posterior_mean": post_mean, "posterior_sd": post_sd,
            "shrinkage": w_prior / (w_prior + w_data),
            "p_edge_positive": float(_st.norm.sf(0.0, post_mean, post_sd))}
