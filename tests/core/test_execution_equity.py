"""A6 intraday equity: `engine.track_intraday_equity: true`.

Floating equity per bar = start-of-day AUM + realized P&L + the open position
marked to its LIQUIDATION quote, net of the open trade's round-trip
commission. Longs are marked at the bid close; shorts at the ASK close under
bid_ask (never at the bid — the error this mark exists to avoid). The adverse mark uses
each bar's worst quote for the position (long: bid low; short: ask high).
Every literal is worked by hand from the bars in the comments.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.core.test_execution_spread import (LONG_EOD, SHORT_EOD, config,
                                              run)

CASE3_ZERO_SIGNAL = [
    (150.00, 150.20, 149.80, 150.10),
    (150.10, 150.30, 149.90, 150.00),
    (150.05, 150.15, 149.95, 150.05),
]


class TestLong:

    def test_close_and_adverse_marks_of_a_long(self):
        # 208 sh from bid 100.70 (bar 2), commission 0.208 deducted while open
        # close marks: 25000, 25000, 25041.392, 25082.992, 25145.392
        # adverse (bid lows 100.50/100.70/101.00): 24958.192, 24999.792,
        # 25062.192
        row, _, diag = run(config(track_intraday_equity=True), LONG_EOD)
        assert row["min_intraday_equity"] == pytest.approx(25000.0, abs=1e-9)
        assert row["max_intraday_equity"] == pytest.approx(25145.392,
                                                           abs=1e-6)
        assert row["min_intraday_equity_adverse"] == pytest.approx(
            24958.192, abs=1e-6)
        assert row["AUM"] == pytest.approx(25145.392, abs=1e-6)


class TestShortIsMarkedAtTheAsk:

    def test_a_short_is_marked_at_the_ask_close_not_the_bid(self):
        # 178 sh from bid 198.90; ask closes 198.90, 198.60, 198.50
        # -> 24999.822, 25053.222, 25071.022 (a bid mark would read 25035.422
        # at bar 2)
        row, _, _ = run(config(spread_model="bid_ask",
                               track_intraday_equity=True),
                        SHORT_EOD, spread=[2, 2, 2, 2, 4])
        assert row["min_intraday_equity"] == pytest.approx(24999.822,
                                                           abs=1e-6)
        assert row["max_intraday_equity"] == pytest.approx(25071.022,
                                                           abs=1e-6)
        # ask highs 199.30, 199.10, 199.00 -> 24928.622 is the low-water
        assert row["min_intraday_equity_adverse"] == pytest.approx(
            24928.622, abs=1e-6)

    def test_a_short_bar_with_no_spread_is_marked_at_bid_and_counted(self):
        _, _, diag = run(config(spread_model="bid_ask",
                                track_intraday_equity=True),
                         SHORT_EOD, spread=[2, 2, 2, np.nan, 4])
        assert diag["equity_marks_without_spread"] == 1


class TestDefaultAndFlatDays:

    def test_nothing_is_stored_by_default(self):
        _, results, diag = run(config(), LONG_EOD)
        assert "min_intraday_equity" not in results.columns
        assert "equity_marks_without_spread" not in diag

    def test_a_day_without_a_trade_is_flat_at_its_start_equity(self):
        row, _, _ = run(config(track_intraday_equity=True), CASE3_ZERO_SIGNAL)
        assert row["min_intraday_equity"] == 25000.0
        assert row["max_intraday_equity"] == 25000.0
        assert row["min_intraday_equity_adverse"] == 25000.0

    def test_the_flag_must_be_true(self):
        from chiruta.engine.engine import EngineConfigError
        with pytest.raises(EngineConfigError, match="track_intraday_equity"):
            config(track_intraday_equity="yes")


def test_a_carried_session_marks_net_of_the_deferred_commission():
    """A4 x A6: equity is a liquidation value, so on a session that ends
    with the position carried it sits 2*c*shares below the MTM AUM row.
    d1: 357 sh from 101.0; closes 101.1, 101.3 -> 25035.343, 25106.743
    (AUM row 25107.1, commission 357*0.0005*2 = 0.357 deferred)."""
    from tests.core.test_execution_overnight import (BUY, D1, D2, D3_GAP_DOWN,
                                                     hold, run_days)
    results, _ = run_days(hold(track_intraday_equity=True),
                          [D1, D2, D3_GAP_DOWN], BUY)
    assert results.loc[1, "AUM"] == pytest.approx(25107.1, abs=1e-6)
    assert results.loc[1, "max_intraday_equity"] == pytest.approx(
        25106.743, abs=1e-6)
    assert results.loc[1, "min_intraday_equity"] == pytest.approx(
        25035.343, abs=1e-6)
    # d3 closes on the gap: its last close equals the booked AUM
    assert results.loc[3, "min_intraday_equity"] <= results.loc[3, "AUM"]
