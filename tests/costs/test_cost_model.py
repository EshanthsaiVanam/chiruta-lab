"""Cost model: hand-computed cases. Each would fail on the usual mistakes
(charging the full spread per side, rounding in the trader's favour, a
missing triple-swap night, a forgotten commission minimum)."""
import math

import pandas as pd
import pytest

from chiruta.costs import (CostModel, commission, fill_price, round_to_tick,
                           round_trip_cost_bp, rollover_nights, trade_costs)


def test_zero_model_is_free_and_says_so():
    m = CostModel()
    tc = trade_costs(1, 100, 50.0, 51.0, m)
    assert tc.net == tc.gross == 100.0
    assert "ALL COSTS ZERO" in m.describe()


def test_half_spread_per_side_and_adverse_ticks():
    m = CostModel(spread=0.02, tick_size=0.01)
    assert fill_price(100.0, True, m) == pytest.approx(100.01)
    assert fill_price(100.0, False, m) == pytest.approx(99.99)
    assert round_to_tick(100.004, 0.01, buying=True) == pytest.approx(100.01)
    assert round_to_tick(100.006, 0.01, buying=False) == pytest.approx(100.00)


def test_round_trip_hand_calculation():
    # spread 0.02 (0.01 per side), slippage 1 tick of 0.01 per side,
    # commission 0.005/share per side with a 1.00 minimum
    m = CostModel(spread=0.02, slippage_ticks=1, tick_size=0.01,
                  commission_per_unit=0.005, commission_min=1.0)
    tc = trade_costs(1, 100, 50.00, 51.00, m)
    assert tc.entry_fill == pytest.approx(50.02)
    assert tc.exit_fill == pytest.approx(50.98)
    assert tc.gross == pytest.approx(100.0)
    assert tc.spread_and_slippage == pytest.approx(4.0)       # 0.04 x 100
    assert tc.commission == pytest.approx(2.0)                # 2 x max(0.5, 1.0)
    assert tc.net == pytest.approx(94.0)
    assert tc.net == pytest.approx(tc.gross - tc.total_cost)


def test_short_side_is_symmetric():
    m = CostModel(spread=0.02, tick_size=0.01)
    tc = trade_costs(-1, 10, 51.0, 50.0, m)
    assert tc.gross == pytest.approx(10.0)
    assert tc.net == pytest.approx(10.0 - 0.2)


def test_bp_costs_and_point_value():
    m = CostModel(commission_bp=1.0, point_value=50.0)      # 1 bp per side
    assert commission(4000.0, 2, m) == pytest.approx(2 * 4000 * 50 * 1e-4)
    assert round_trip_cost_bp(4000.0, CostModel(spread_bp=2.0)) == pytest.approx(2.0)


def test_scaled_doubles_every_cost_exactly():
    m = CostModel(spread=0.02, commission_per_unit=0.005, swap_long_bp=1.0)
    t1 = trade_costs(1, 100, 50, 51, m, "2024-01-08 10:00", "2024-01-09 10:00")
    t2 = trade_costs(1, 100, 50, 51, m.scaled(2), "2024-01-08 10:00", "2024-01-09 10:00")
    assert t2.total_cost == pytest.approx(2 * t1.total_cost)


@pytest.mark.parametrize("entry,exit,expected", [
    ("2024-01-08 10:00", "2024-01-08 16:00", 0),   # intraday
    ("2024-01-08 10:00", "2024-01-09 10:00", 1),   # Mon -> Tue
    ("2024-01-10 10:00", "2024-01-11 10:00", 3),   # Wed rollover counts 3
    ("2024-01-12 10:00", "2024-01-15 10:00", 1),   # Fri -> Mon: one rollover
    ("2024-01-08 10:00", "2024-01-15 10:00", 7),   # a full week = 7 nights
])
def test_rollover_nights_with_wednesday_triple(entry, exit, expected):
    assert rollover_nights(pd.Timestamp(entry), pd.Timestamp(exit), CostModel()) == expected


def test_calendar_night_convention():
    m = CostModel(triple_weekday=None, charge_weekends=True)
    assert rollover_nights(pd.Timestamp("2024-01-12 10:00"), pd.Timestamp("2024-01-15 10:00"), m) == 3


def test_swap_money():
    m = CostModel(swap_long_bp=2.0, swap_short_bp=0.5)
    tl = trade_costs(1, 10, 100.0, 100.0, m, "2024-01-10 10:00", "2024-01-11 10:00")
    ts = trade_costs(-1, 10, 100.0, 100.0, m, "2024-01-10 10:00", "2024-01-11 10:00")
    assert tl.swap == pytest.approx(3 * 2.0e-4 * 1000)
    assert ts.swap == pytest.approx(3 * 0.5e-4 * 1000)


@pytest.mark.parametrize("kw", [{"spread": -1.0}, {"slippage_ticks": 1.0},
                                {"tick_size": 0.0}, {"commission_bp": math.inf}])
def test_bad_models_are_refused(kw):
    with pytest.raises(ValueError):
        CostModel(**kw)


# -- v0.1.2: an undeclared swap is refused, never charged as zero ------------

def test_overnight_trade_with_undeclared_swap_is_refused():
    """Planted: a long held over one rollover with no swap rate declared."""
    with pytest.raises(ValueError, match="swap_long_bp is not declared"):
        trade_costs(1, 10, 100.0, 101.0, CostModel(), "2024-01-08 10:00", "2024-01-09 10:00")
    # only the long side declared: the short side is still unknown
    with pytest.raises(ValueError, match="swap_short_bp is not declared"):
        trade_costs(-1, 10, 100.0, 99.0, CostModel(swap_long_bp=1.0),
                    "2024-01-08 10:00", "2024-01-09 10:00")


def test_explicit_zero_swap_keeps_the_old_behaviour():
    t = trade_costs(1, 10, 100.0, 101.0, CostModel(swap_long_bp=0.0, swap_short_bp=0.0),
                    "2024-01-08 10:00", "2024-01-09 10:00")
    assert t.nights == 1 and t.swap == 0.0


def test_intraday_and_untimed_trades_need_no_swap():
    """Quiet case: nothing is held over a rollover, so nothing is refused."""
    intraday = trade_costs(1, 10, 100.0, 101.0, CostModel(), "2024-01-08 10:00", "2024-01-08 15:00")
    untimed = trade_costs(1, 10, 100.0, 101.0, CostModel())
    assert intraday.swap == 0.0 and intraday.nights == 0
    assert untimed.swap == 0.0 and untimed.nights == 0


def test_scaled_keeps_an_undeclared_swap_undeclared():
    m = CostModel(spread=0.02).scaled(2)
    assert m.swap_long_bp is None and m.swap_short_bp is None
    assert CostModel(swap_long_bp=1.5, swap_short_bp=-0.5).scaled(2).swap_long_bp == pytest.approx(3.0)
