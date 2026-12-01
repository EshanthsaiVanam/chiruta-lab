"""A5 pending-order entries: `engine.pending_orders: true` lets a
stop_trigger signal's candidates carry a 5th element, "stop" or "limit".

Buy legs are tested against the ASK (A1), sell legs against the bid. A stop
fills on a touch, as the reference stop_trigger does; a limit fills only on
strict PENETRATION. Both fill at the order price. Every literal is worked by
hand from the bars in the comments.
"""
from __future__ import annotations

import numpy as np
import pytest

from chiruta.engine.engine import EngineConfigError
from tests.core.test_execution_spread import (FLAT_UP, _stop_trigger_signal,
                                              config, run)


def pending(**extra):
    return config("stop_trigger", "exact", setup_bars=1, pending_orders=True,
                  **extra)


BUY_LIMIT = _stop_trigger_signal([(1, 100.0, 99.3, None, "limit")])
# b1 low 99.9 < 100.0 -> fill 100.0; risk 0.7 -> 357 sh; EOD b2 100.5
# 357*0.5 - 0.357 = 178.143 -> 25178.143
LIMIT_FILLS = [(100.5, 100.8, 100.2, 100.4), (100.4, 100.5, 99.9, 100.1),
               (100.1, 100.6, 100.0, 100.5)]
LIMIT_TOUCHES = [(100.5, 100.8, 100.2, 100.4), (100.4, 100.5, 100.0, 100.1),
                 (100.1, 100.6, 100.05, 100.5)]


class TestLimits:

    def test_a_buy_limit_fills_at_its_price_on_penetration(self):
        row, _, diag = run(pending(), LIMIT_FILLS, generate=BUY_LIMIT)
        assert row["shares"] == 357
        assert row["AUM"] == pytest.approx(25178.143, abs=1e-6)
        assert diag["n_long"] == 1

    def test_a_touch_is_not_a_limit_fill(self):
        _, _, diag = run(pending(), LIMIT_TOUCHES, generate=BUY_LIMIT)
        assert diag["n_no_trade"] == 1

    def test_a_buy_limit_is_tested_against_the_ask(self):
        # ask lows 100.4, 100.1, 100.2 never go below 100.0
        _, _, diag = run(pending(spread_model="bid_ask"), LIMIT_FILLS,
                         spread=[2, 2, 2], generate=BUY_LIMIT)
        assert diag["n_no_trade"] == 1

    def test_a_sell_limit_fills_when_the_bid_high_penetrates(self):
        # b1 high 101.2 > 101.0 -> short 357 at 101.0; EOD b2 100.6
        # 357*0.4 - 0.357 = 142.443
        gen = _stop_trigger_signal([(-1, 101.0, 101.7, None, "limit")])
        bars = [(100.5, 100.9, 100.4, 100.8), (100.8, 101.2, 100.7, 101.0),
                (101.0, 101.1, 100.5, 100.6)]
        row, _, diag = run(pending(), bars, generate=gen)
        assert row["AUM"] == pytest.approx(25142.443, abs=1e-6)
        assert diag["n_short"] == 1


class TestStopsAndAmbiguity:

    def test_a_pending_buy_stop_is_the_A1_ask_trigger(self):
        # the A1 test's literal: fill 101.0, 227 sh, EOD 100.6 -> 24908.973
        gen = _stop_trigger_signal([(1, 101.0, 99.9, None, "stop")])
        row, _, _ = run(pending(spread_model="bid_ask"), FLAT_UP,
                        spread=[2, 2, 2], generate=gen)
        assert row["AUM"] == pytest.approx(24908.973, abs=1e-6)

    def test_two_orders_filled_on_one_bar_is_no_trade(self):
        gen = _stop_trigger_signal([(1, 100.0, 99.3, None, "limit"),
                                    (-1, 99.95, 100.6, None, "stop")])
        _, _, diag = run(pending(), LIMIT_FILLS, generate=gen)
        assert diag["n_no_trade"] == 1

    def test_a_buy_limit_scanned_over_a_missing_spread_is_counted(self):
        _, _, diag = run(pending(spread_model="bid_ask"), LIMIT_FILLS,
                         spread=[np.nan, 2, 2], generate=BUY_LIMIT)
        assert diag["entry_scans_over_missing_spread"] == 1


class TestValidation:

    def test_pending_orders_need_stop_trigger(self):
        with pytest.raises(EngineConfigError, match="pending_orders"):
            config(pending_orders=True)

    def test_pending_orders_must_be_true(self):
        with pytest.raises(EngineConfigError, match="pending_orders"):
            config("stop_trigger", "exact", setup_bars=1,
                   pending_orders="yes")

    def test_an_unknown_order_kind_is_refused(self):
        gen = _stop_trigger_signal([(1, 100.0, 99.3, None, "market")])
        with pytest.raises(EngineConfigError, match="pending order kind"):
            run(pending(), LIMIT_FILLS, generate=gen)
