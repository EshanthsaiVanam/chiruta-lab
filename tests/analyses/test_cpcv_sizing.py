"""`cpcv.sizing_measurements`, on hand-built engine result rows.

`test_cpcv` runs the capability end to end. What is pinned HERE is the one
measurement in it that has to be RECONSTRUCTED rather than read: which of the
two terms in the engine's sizing `min` (`chiruta/engine/engine.py`) was the
binding one. The engine
floors the minimum, so post-floor margin utilisation cannot answer it, and the
rows below are hand-worked arithmetic.
"""
from __future__ import annotations

import pandas as pd
import pytest

from chiruta.analyses import cpcv as CP


def _traded(shares, margin) -> pd.DataFrame:
    return pd.DataFrame({"in_trade": [1] * len(shares),
                         "shares": [float(s) for s in shares],
                         "margin_pct": [float(m) for m in margin]})


def test_the_leverage_capacity_is_reconstructed_exactly_from_the_result_row():
    """`margin_pct = shares*entry/(prev_aum*max_Lev)*100`, so the capacity
    `max_Lev*prev_aum/entry` is `100*shares/margin_pct` — prev_aum, entry and
    max_Lev all cancel and nothing has to be guessed.

    The row: prev AUM 100, max_Lev 1, entry 30. The unrounded
    leverage capacity is 100/30 = 3.3333 shares; flooring gives 3 and
    `margin_pct` 90%.
    """
    capacity = CP.leverage_capacity(_traded([3], [90.0]))
    assert float(capacity.iloc[0]) == pytest.approx(100.0 / 30.0, rel=1e-12)


def test_a_floored_leverage_bound_day_is_counted():
    """THE CASE. prev AUM 100, max_Lev 1, entry 30, risk-based
    capacity 10 shares. The leverage capacity of 3.3333 IS the minimum, so
    max_Lev bound that day; flooring leaves margin utilisation at 90%, which a
    `margin_pct >= 99.99` test counts as no binding day at all.
    """
    m = CP.sizing_measurements(_traded([3], [90.0]))
    assert m["cpcv_maxlev_binding_days"] == 1


def test_a_position_far_inside_its_leverage_capacity_is_not_counted():
    """The control. A 3-share position against a 100-share leverage capacity:
    the leverage term cannot have been the minimum, because flooring it would
    have given 100 shares and not 3."""
    m = CP.sizing_measurements(_traded([3], [3.0]))
    assert m["cpcv_maxlev_binding_days"] == 0


def test_the_count_still_covers_the_days_that_exhausted_the_margin():
    """A fully-utilised day was counted before and must still be counted:
    100% utilisation means the position IS the capacity."""
    m = CP.sizing_measurements(_traded([3, 3], [100.0, 3.0]))
    assert m["cpcv_maxlev_binding_days"] == 1
