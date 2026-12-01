"""The range_vol capability's derived shares, which the estimator tests do not
reach.

`test_rangevol` pins the four published estimators. What is pinned HERE is the
one number the capability DERIVES from them — the Yang-Zhang overnight share —
because a share is only as meaningful as its denominator, and the denominator
of a Yang-Zhang share is the WEIGHTED total, not the sum of the raw parts.
"""
from __future__ import annotations

import pandas as pd
import pytest

from chiruta.analyses import _rangevol as RANGE

WINDOW = 20


def test_the_overnight_share_divides_by_the_yang_zhang_total():
    """Closed form: all three raw parts equal 1, window 20.

    Yang-Zhang totals V_o + k*V_c + (1-k)*V_rs = 1 + k + (1-k) = 2 exactly,
    whatever k is, so the overnight contribution to the estimator NAMED by the
    metric is 50%. Dividing by the unweighted sum of the three parts gives
    33.33% — a share of a quantity Yang-Zhang never computes.
    """
    parts = pd.DataFrame({"v_overnight": [1.0], "v_open_close": [1.0],
                          "v_rs": [1.0]})
    share = RANGE.yang_zhang_overnight_share(parts, WINDOW)
    assert float(share.iloc[0]) == pytest.approx(0.5, rel=1e-12)


def test_the_overnight_share_denominator_is_the_estimator_itself():
    """The share's denominator must be `yang_zhang` on the same parts.

    Asymmetric parts, so the weighted and unweighted denominators differ by
    more than a rounding: k multiplies the open-close term and 1-k the
    Rogers-Satchell term, exactly as `yang_zhang` combines them.
    """
    parts = pd.DataFrame({"v_overnight": [3.0], "v_open_close": [10.0],
                          "v_rs": [1.0]})
    k = RANGE.yang_zhang_k(WINDOW)
    total = 3.0 + k * 10.0 + (1.0 - k) * 1.0
    share = RANGE.yang_zhang_overnight_share(parts, WINDOW)
    assert float(share.iloc[0]) == pytest.approx(3.0 / total, rel=1e-12)
