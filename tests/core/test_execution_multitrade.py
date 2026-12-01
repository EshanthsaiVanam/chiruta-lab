"""A2 multi-trade days: `one_trade_per_day: false` together with
`max_trades_per_day: N >= 2`.

Re-entry reuses the day's ONE signal output (no second generate() call), scans
from the bar after the exit (no same-bar re-entry), follows a stopped or target
exit (never EOD), and sizes every trade from start-of-day AUM. Every literal
was worked by hand from the bars in the comments.
"""
from __future__ import annotations

import pytest

from chiruta.engine.engine import EngineConfigError
from tests.core.test_execution_spread import (LONG_EOD, _stop_trigger_signal,
                                              config, run)

BUY = _stop_trigger_signal([(1, 101.0, 100.3, None)])   # risk 0.7 -> 357 sh

# trade 1: fills 101.0 at b0, stopped at b1 (low 100.2): 357*-0.7 - 0.357
#          = -250.257. b1's high 101.1 would re-trigger on the SAME bar.
# trade 2: b2 high 100.9 < 101; triggers b3, EOD b4 101.5: 357*0.5 - 0.357
#          = 178.143.   day = -72.114 -> AUM 24927.886, pnl_R -0.288456
TWO_TRADES = [
    (100.8, 101.2, 100.7, 101.1),
    (101.1, 101.1, 100.2, 100.6),
    (100.6, 100.9, 100.5, 100.8),
    (100.8, 101.3, 100.8, 101.2),
    (101.2, 101.6, 101.1, 101.5),
]
# three stop-trigger longs are available: b0 fill/b1 stop, b2 fill/b3 stop,
# b4 fill -> EOD b5 101.1 (357*0.1 - 0.357 = 35.343)
THREE_AVAILABLE = [
    (100.8, 101.2, 100.7, 101.1),
    (101.1, 101.1, 100.2, 100.6),
    (100.6, 101.2, 100.6, 101.0),
    (101.0, 101.0, 100.2, 100.4),
    (100.4, 101.2, 100.9, 101.1),
    (101.1, 101.2, 101.0, 101.1),
]


def st(max_trades=None, one=None):
    extra = {}
    if max_trades is not None:
        extra["max_trades_per_day"] = max_trades
        extra["one_trade_per_day"] = False
    if one is not None:
        extra["one_trade_per_day"] = one
    return config("stop_trigger", "exact", setup_bars=1, **extra)


class TestReentry:

    def test_a_stopped_trade_re_enters_on_the_same_signal(self):
        row, results, diag = run(st(2), TWO_TRADES, generate=BUY)
        assert row["AUM"] == pytest.approx(24927.886, abs=1e-6)
        assert row["pnl_R"] == pytest.approx(-0.288456, abs=1e-9)
        assert row["n_trades_day"] == 2
        assert row["in_trade"] == 1 and row["shares"] == 357
        assert (diag["n_long"], diag["n_stopped"], diag["n_eod"]) == (2, 1, 1)

    def test_one_trade_per_day_is_the_default(self):
        row, results, diag = run(st(), TWO_TRADES, generate=BUY)
        assert row["AUM"] == pytest.approx(24749.743, abs=1e-6)
        assert "n_trades_day" not in results.columns
        assert diag["n_long"] == 1

    def test_the_cap_stops_further_entries(self):
        row, _, diag = run(st(2), THREE_AVAILABLE, generate=BUY)
        assert row["n_trades_day"] == 2
        assert row["AUM"] == pytest.approx(24499.486, abs=1e-6)

    def test_a_higher_cap_takes_the_third(self):
        row, _, diag = run(st(3), THREE_AVAILABLE, generate=BUY)
        assert row["n_trades_day"] == 3
        assert row["AUM"] == pytest.approx(24534.829, abs=1e-6)
        assert (diag["n_stopped"], diag["n_eod"]) == (2, 1)

    def test_the_signal_is_generated_once_per_day(self):
        calls = []

        def counting(setup_bars, daily_ctx, params):
            calls.append(len(setup_bars))
            return [(1, 101.0, 100.3, None)]

        run(st(2), TWO_TRADES, generate=counting)
        assert calls == [1]      # the traded day only; day 0 seeds AUM


class TestNextBarOpenReentry:
    # ORB long, OR low 99.50. Trade 1 enters b2 open 100.70, stopped on b2
    # (low 99.4) at ~99.50: 208*-1.2 - 0.208 = -249.808.
    # Re-entry at b3 open 99.95 (level still below): risk 0.45 -> 555 sh,
    # EOD b4 100.5: 555*0.55 - 0.555 = 304.695.  day 54.887 -> 25054.887
    BASE = LONG_EOD[:2] + [(100.70, 101.00, 99.40, 99.80)]

    def test_re_enters_at_the_next_bar_open(self):
        bars = self.BASE + [(99.95, 100.30, 99.80, 100.20),
                            (100.20, 100.60, 100.10, 100.50)]
        cfg = config(one_trade_per_day=False, max_trades_per_day=2)
        row, _, diag = run(cfg, bars)
        assert row["n_trades_day"] == 2
        assert row["AUM"] == pytest.approx(25054.887, abs=1e-6)

    def test_no_re_entry_when_the_level_is_on_the_wrong_side(self):
        bars = self.BASE + [(99.40, 99.60, 99.30, 99.50),
                            (99.50, 99.70, 99.40, 99.60)]
        cfg = config(one_trade_per_day=False, max_trades_per_day=2)
        row, _, _ = run(cfg, bars)
        assert row["n_trades_day"] == 1
        assert row["AUM"] == pytest.approx(24750.192, abs=1e-6)


class TestValidation:

    def test_false_without_a_cap_is_refused(self):
        with pytest.raises(EngineConfigError, match="max_trades_per_day"):
            st(one=False)

    def test_a_cap_with_one_trade_true_is_refused(self):
        with pytest.raises(EngineConfigError, match="one_trade_per_day"):
            config("stop_trigger", "exact", setup_bars=1,
                   max_trades_per_day=2)

    @pytest.mark.parametrize("bad", [1, 0, 2.5, "3", True])
    def test_a_cap_must_be_an_integer_of_at_least_two(self, bad):
        with pytest.raises(EngineConfigError, match="max_trades_per_day"):
            st(bad)


def test_zero_spread_bid_ask_multi_trade_equals_bid_only_multi_trade():
    cols = ["AUM", "pnl_R", "side", "in_trade", "shares", "n_trades_day"]
    _, a, _ = run(st(2), TWO_TRADES, spread=[0.0] * 5, generate=BUY)
    cfg = config("stop_trigger", "exact", setup_bars=1, spread_model="bid_ask",
                 one_trade_per_day=False, max_trades_per_day=2)
    _, b, _ = run(cfg, TWO_TRADES, spread=[0.0] * 5, generate=BUY)
    assert a[cols].equals(b[cols])
    assert b.iloc[1]["n_trades_day"] == 2
