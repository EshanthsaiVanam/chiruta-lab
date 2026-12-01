"""What `har_rv` SAYS about a Diebold-Mariano statistic that does not exist.

`test_harrv` pins the statistic. What is pinned HERE is the served sentence in
the branch the synthetic run and typical data both miss: two
forecasts that made literally the same errors have NO statistic, and the note
must say so rather than take the `else` branch of a comparison NaN loses.
"""
from __future__ import annotations

import math

import numpy as np

from chiruta.analyses import har_rv as HARCAP
from chiruta.analyses import _harrv as H

FINITE = {"har_dm_stat": -2.5, "har_dm_p_value": 0.0124, "har_dm_lag": 3}


def test_an_unavailable_dm_statistic_is_never_called_distinguishable():
    """NaN compares false, so `p > 0.05` sends an ABSENT p to the else branch.

    `diebold_mariano` returns (nan, nan, lag) when the loss differential has no
    usable long-run variance — the case where the two forecasts made the same
    errors — and the note printed "p = nan" followed by "statistically
    distinguishable from zero at the 5% level".
    """
    stat, p, lag = H.diebold_mariano(np.array([1.0, 1.0, 1.0]), lag=0)
    assert math.isnan(stat) and math.isnan(p)
    line = HARCAP._dm_line({"har_dm_stat": stat, "har_dm_p_value": p,
                            "har_dm_lag": lag})
    assert "distinguishable from zero at the 5% level" not in line
    assert "nan" not in line.lower()
    assert "UNAVAILABLE" in line


def test_a_finite_p_below_five_percent_is_still_reported_as_significant():
    line = HARCAP._dm_line(dict(FINITE))
    assert "distinguishable from zero at the 5% level" in line
    assert "-2.5000" in line


def test_a_finite_p_above_five_percent_is_reported_as_not_distinguishable():
    line = HARCAP._dm_line(dict(FINITE, har_dm_p_value=0.4200))
    assert "not distinguishable from zero at any conventional level" in line
