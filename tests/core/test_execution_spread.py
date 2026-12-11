"""A1 spread-at-fill: `engine.spread_model: bid_only | bid_ask`.

OHLC are BID; ask = bid + spread * 0.1. Buy legs trigger and fill on ask, sell
legs on bid. Every expected value below was worked by hand from the bar
literals (the working is in each test's comment); none is computed by the code
under test.
"""
from __future__ import annotations

import copy
import importlib

import numpy as np
import pandas as pd
import pytest

from chiruta.engine.engine import EngineConfigError, build_config, run_backtest
from chiruta.examples.orb_demo.signal import generate as orb_generate

SPEC = {
    "contract": "strategy_spec.v2", "schema_version": 2, "name": "SPREAD_TEST",
    "version": 1, "symbol": "TEST",
    "dates": {"start": "2026-01-05", "is_end": "2026-01-07", "end": "2026-01-07"},
    "params": {},
    "costs": {"commission": {"value": 0.0005, "unit": "per_share"},
              "slippage": {"value": 0.0, "unit": "per_share"}},
    "signal_ref": "chiruta/examples/orb_demo/signal.py",
    "execution": {"entry_type": "next_bar_open", "stop_fill": "gap_aware",
                  "atr_period": 14, "daily_adjustment": "raw"},
}
ENGINE = {"setup_bars": 2, "risk": 0.01, "max_Lev": 4, "AUM_0": 25000,
          "one_trade_per_day": True, "stop_tp_conflict": "earliest_hit_wins"}


def config(entry_type="next_bar_open", stop_fill="gap_aware", setup_bars=2,
           **extra):
    spec = copy.deepcopy(SPEC)
    spec["execution"]["entry_type"] = entry_type
    spec["execution"]["stop_fill"] = stop_fill
    return build_config(spec, {**ENGINE, "setup_bars": setup_bars, **extra})


def day_frame(day, bars, spread=None):
    ts = pd.Timestamp(day)
    frame = pd.DataFrame({
        "caldt": [ts + pd.Timedelta(hours=9, minutes=30 + i)
                  for i in range(len(bars))],
        "open": [b[0] for b in bars], "high": [b[1] for b in bars],
        "low": [b[2] for b in bars], "close": [b[3] for b in bars],
        "volume": 1000, "day": ts, "dOpen": bars[0][0],
        "ATR": np.nan, "prev_close": np.nan, "prev_day_ret": np.nan,
    })
    if spread is not None:
        frame["spread"] = [float(s) for s in spread]
    return frame


SEED = [(100.0, 100.0, 100.0, 100.0)] * 3


def run(cfg, bars, spread=None, generate=orb_generate, params=None):
    seed_spread = None if spread is None else [1.0] * len(SEED)
    p = pd.concat([day_frame("2026-01-05", SEED, seed_spread),
                   day_frame("2026-01-06", bars, spread)], ignore_index=True)
    results, diag = run_backtest(p, cfg, params or {}, generate)
    return results.iloc[1], results, diag


# tests/core/test_engine.py CASE1: long, OR low 99.50, bid entry 100.70
LONG_EOD = [
    (100.00, 100.50, 99.50, 100.40),
    (100.40, 100.80, 100.20, 100.60),
    (100.70, 101.00, 100.50, 100.90),
    (100.90, 101.20, 100.70, 101.10),
    (101.10, 101.50, 101.00, 101.40),
]
# short: OR close 199.00 < open 200.00, stop = OR high 200.30, bid entry 198.90
SHORT_EOD = [
    (200.00, 200.30, 199.00, 199.20),
    (199.20, 199.50, 198.80, 199.00),
    (198.90, 199.10, 198.50, 198.70),
    (198.70, 198.90, 198.20, 198.40),
    (198.40, 198.60, 198.00, 198.10),
]
SHORT_ASK_STOP = [
    (200.00, 200.30, 199.00, 199.20),
    (199.20, 199.50, 198.80, 199.00),
    (198.90, 199.10, 198.50, 198.70),
    (199.00, 200.20, 198.80, 199.90),   # bid high 200.20 < 200.30 < ask 200.40
    (199.90, 200.00, 199.50, 199.60),
]


class TestLongPaysTheEntryBarSpread:

    def test_next_bar_open_long_fills_at_the_entry_bar_ask(self):
        # ask entry 100.70 + 5*0.1 = 101.20; risk distance 101.20-99.50 = 1.70
        # shares floor(250/1.70) = 147; exit bid close 101.40
        # pnl 147*0.20 - 147*0.0005*2 = 29.40 - 0.147 = 29.253
        row, _, diag = run(config(spread_model="bid_ask"), LONG_EOD,
                           spread=[3, 3, 5, 3, 3])
        assert row["shares"] == 147
        assert row["AUM"] == pytest.approx(25029.253, abs=1e-6)
        assert row["pnl_R"] == pytest.approx(0.117012, abs=1e-9)
        assert diag["n_long"] == 1 and diag["n_eod"] == 1

    def test_the_engine_charged_spread_is_recorded_per_trade(self):
        # 147 shares * 5 steps * 0.1 = 73.5 dollars at the crossing leg
        row, _, _ = run(config(spread_model="bid_ask"), LONG_EOD,
                        spread=[3, 3, 5, 3, 3])
        assert row["fill_bar_spread_cost"] == pytest.approx(73.5, abs=1e-9)


class TestShortPaysTheExitBarSpread:

    def test_short_eod_exit_buys_at_the_ask_close(self):
        # entry bid 198.90; 178 shares (250/1.40); exit ask 198.10+0.4=198.50
        # pnl 178*0.40 - 0.178 = 71.022
        row, _, diag = run(config(spread_model="bid_ask"), SHORT_EOD,
                           spread=[2, 2, 2, 2, 4])
        assert row["shares"] == 178
        assert row["AUM"] == pytest.approx(25071.022, abs=1e-6)
        assert row["fill_bar_spread_cost"] == pytest.approx(178 * 0.4,
                                                            abs=1e-9)
        assert diag["n_short"] == 1 and diag["n_eod"] == 1

    def test_short_stop_triggers_on_the_ask_high(self):
        # bar 3: ask high 200.20+0.2 = 200.40 >= 200.30 -> stopped; ask open
        # 199.20 is inside the stop, so the fill is the stop 200.30
        # pnl 178*(198.90-200.30) - 0.178 = -249.378
        row, _, diag = run(config(spread_model="bid_ask"), SHORT_ASK_STOP,
                           spread=[2, 2, 2, 2, 2])
        assert diag["n_stopped"] == 1 and diag["n_eod"] == 0
        assert row["AUM"] == pytest.approx(24750.622, abs=1e-6)

    def test_bid_only_does_not_stop_on_the_same_bars(self):
        # bid high 200.20 never reaches 200.30; EOD bid 199.60
        # pnl 178*(198.90-199.60) - 0.178 = -124.778
        row, _, diag = run(config(), SHORT_ASK_STOP, spread=[2, 2, 2, 2, 2])
        assert diag["n_eod"] == 1 and diag["n_stopped"] == 0
        assert row["AUM"] == pytest.approx(24875.222, abs=1e-6)


def _stop_trigger_signal(candidates):
    def generate(setup_bars, daily_ctx, params):
        return list(candidates)
    return generate


FLAT_UP = [
    (100.0, 100.9, 100.2, 100.5),   # bid high 100.9 < 101.0 <= ask high 101.1
    (100.5, 100.8, 100.3, 100.6),
    (100.6, 100.7, 100.4, 100.6),
]


class TestSpreadAwareTriggering:

    def test_a_buy_stop_triggers_on_the_ask_high_and_fills_at_its_level(self):
        # fill 101.0 (the order price is an ask quote; no s*P added)
        # risk distance 101.0-99.9 = 1.1 -> floor(227.27) = 227 shares
        # exit exact, EOD bid 100.6: 227*(-0.4) - 0.227 = -91.027
        gen = _stop_trigger_signal([(1, 101.0, 99.9, None)])
        cfg = config("stop_trigger", "exact", setup_bars=1,
                     spread_model="bid_ask")
        row, _, diag = run(cfg, FLAT_UP, spread=[2, 2, 2], generate=gen)
        assert diag["n_long"] == 1
        assert row["shares"] == 227
        assert row["AUM"] == pytest.approx(24908.973, abs=1e-6)

    def test_bid_only_never_triggers_that_buy_stop(self):
        gen = _stop_trigger_signal([(1, 101.0, 99.9, None)])
        cfg = config("stop_trigger", "exact", setup_bars=1)
        row, _, diag = run(cfg, FLAT_UP, spread=[2, 2, 2], generate=gen)
        assert diag["n_no_trade"] == 1 and row["in_trade"] == 0

    def test_a_sell_stop_triggers_on_the_raw_bid_low(self):
        # bid low 98.95 <= 99.0 -> triggers; an ask low (99.15) would not
        bars = [(99.5, 99.6, 98.95, 99.1), (99.1, 99.3, 99.0, 99.2)]
        gen = _stop_trigger_signal([(-1, 99.0, 100.0, None)])
        cfg = config("stop_trigger", "exact", setup_bars=1,
                     spread_model="bid_ask")
        _, _, diag = run(cfg, bars, spread=[2, 2], generate=gen)
        assert diag["n_short"] == 1


class TestMissingSpread:

    def test_a_nan_fill_bar_fills_at_bid_and_is_counted(self):
        # entry bar spread missing -> fill at bid 100.70: the bid_only result
        # of tests/core/test_engine.py case 1 (208 shares, 25145.392)
        row, _, diag = run(config(spread_model="bid_ask"), LONG_EOD,
                           spread=[3, 3, np.nan, 3, 3])
        assert row["shares"] == 208
        assert row["AUM"] == pytest.approx(25145.392, abs=1e-6)
        assert diag["trades_filled_without_spread"] == 1
        assert row["fill_bar_spread_cost"] == 0.0

    def test_a_zero_spread_fill_bar_is_counted_and_fills_as_recorded(self):
        # v0.1.2, planted: the entry bar records spread 0.
        # The fill is unchanged (ask = bid + 0 = 100.70, the same 208 shares and
        # AUM as the NaN case above); only the new counter records it.
        row, _, diag = run(config(spread_model="bid_ask"), LONG_EOD,
                           spread=[3, 3, 0, 3, 3])
        assert row["shares"] == 208
        assert row["AUM"] == pytest.approx(25145.392, abs=1e-6)
        assert diag["trades_filled_at_nonpositive_spread"] == 1
        assert diag["trades_filled_without_spread"] == 0
        assert row["fill_bar_spread_cost"] == 0.0

    def test_positive_spreads_leave_the_new_counters_at_zero(self):
        # quiet case: every bar recorded a positive spread
        _, _, diag = run(config(spread_model="bid_ask"), LONG_EOD,
                         spread=[3, 3, 5, 3, 3])
        assert diag["trades_filled_at_nonpositive_spread"] == 0
        assert diag["entry_scans_over_nonpositive_spread"] == 0

    def test_bid_ask_refuses_a_frame_with_no_spread_column(self):
        with pytest.raises(EngineConfigError, match="spread"):
            run(config(spread_model="bid_ask"), LONG_EOD, spread=None)


class TestDefaultIsUntouched:

    def test_undeclared_spread_model_adds_nothing_to_diag_or_results(self):
        row, results, diag = run(config(), LONG_EOD, spread=[3, 3, 5, 3, 3])
        assert "spread_model" not in diag
        assert "trades_filled_without_spread" not in diag
        assert "trades_filled_at_nonpositive_spread" not in diag
        assert "fill_bar_spread_cost" not in results.columns
        assert row["AUM"] == pytest.approx(25145.392, abs=1e-6)

    def test_declared_bid_only_equals_undeclared_and_is_recorded(self):
        _, a, _ = run(config(), LONG_EOD, spread=[3, 3, 5, 3, 3])
        _, b, diag = run(config(spread_model="bid_only"), LONG_EOD,
                         spread=[3, 3, 5, 3, 3])
        pd.testing.assert_frame_equal(a, b)
        assert diag["spread_model"] == "bid_only"
        assert diag["trades_filled_without_spread"] == 0

    def test_bid_ask_is_recorded_in_diag(self):
        _, _, diag = run(config(spread_model="bid_ask"), LONG_EOD,
                         spread=[3, 3, 5, 3, 3])
        assert diag["spread_model"] == "bid_ask"

    @pytest.mark.parametrize("bars", [LONG_EOD, SHORT_EOD, SHORT_ASK_STOP])
    def test_zero_spread_bid_ask_reproduces_bid_only_exactly(self, bars):
        zeros = [0.0] * len(bars)
        _, a, _ = run(config(), bars, spread=zeros)
        _, b, _ = run(config(spread_model="bid_ask"), bars, spread=zeros)
        cols = ["Date", "AUM", "pnl_R", "side", "in_trade", "shares",
                "margin_pct"]
        pd.testing.assert_frame_equal(a[cols], b[cols])

    def test_unknown_spread_model_is_refused(self):
        with pytest.raises(EngineConfigError, match="spread_model"):
            config(spread_model="mid")

    def test_setup_bars_reach_the_signal_bid_quoted(self):
        seen = []

        def spy(setup_bars, daily_ctx, params):
            seen.append(setup_bars[["open", "high", "low", "close"]]
                        .to_numpy().tolist())
            return orb_generate(setup_bars, daily_ctx, params)

        run(config(spread_model="bid_ask"), LONG_EOD, spread=[3, 3, 5, 3, 3],
            generate=spy)
        assert seen[-1] == [[100.00, 100.50, 99.50, 100.40],
                            [100.40, 100.80, 100.20, 100.60]]


class TestEntryDecisionsOnMissingSpread:
    """A buy-side trigger test that ran on a bar with no recorded spread may have decided whether a trade
    EXISTS, so such days are counted, traded or not."""

    def test_a_buy_scan_across_a_nan_bar_is_counted_even_with_no_trade(self):
        gen = _stop_trigger_signal([(1, 101.0, 99.9, None)])
        cfg = config("stop_trigger", "exact", setup_bars=1,
                     spread_model="bid_ask")
        # bar 0 has no spread (bid high 100.9 < 101.0); bars 1-2 ask highs
        # 100.9 and 100.8 stay below the level -> no trade, but bar 0's
        # verdict could have been different with a recorded spread
        _, _, diag = run(cfg, FLAT_UP, spread=[np.nan, 1, 1], generate=gen)
        assert diag["n_no_trade"] == 1
        assert diag["entry_scans_over_missing_spread"] == 1

    def test_a_buy_scan_across_a_zero_spread_bar_is_counted_separately(self):
        # v0.1.2, planted: the same no-trade day as above, but bar 0 records
        # spread 0 instead of none. ask high = 100.9 + 0 < 101.0, as at bid, so
        # the decision is the same; the new counter records it, the NaN one does not.
        gen = _stop_trigger_signal([(1, 101.0, 99.9, None)])
        cfg = config("stop_trigger", "exact", setup_bars=1,
                     spread_model="bid_ask")
        _, _, diag = run(cfg, FLAT_UP, spread=[0, 1, 1], generate=gen)
        assert diag["n_no_trade"] == 1
        assert diag["entry_scans_over_nonpositive_spread"] == 1
        assert diag["entry_scans_over_missing_spread"] == 0

    def test_a_nan_bar_after_the_trigger_bar_did_not_decide_anything(self):
        gen = _stop_trigger_signal([(1, 101.0, 99.9, None)])
        cfg = config("stop_trigger", "exact", setup_bars=1,
                     spread_model="bid_ask")
        _, _, diag = run(cfg, FLAT_UP, spread=[2, np.nan, np.nan],
                         generate=gen)
        assert diag["n_long"] == 1
        assert diag["entry_scans_over_missing_spread"] == 0

    def test_a_sell_only_scan_reads_raw_bid_and_is_not_counted(self):
        bars = [(99.5, 99.6, 98.95, 99.1), (99.1, 99.3, 99.0, 99.2)]
        gen = _stop_trigger_signal([(-1, 99.0, 100.0, None)])
        cfg = config("stop_trigger", "exact", setup_bars=1,
                     spread_model="bid_ask")
        _, _, diag = run(cfg, bars, spread=[np.nan, np.nan], generate=gen)
        assert diag["entry_scans_over_missing_spread"] == 0

    def test_next_bar_open_has_no_trigger_test_to_count(self):
        _, _, diag = run(config(spread_model="bid_ask"), LONG_EOD,
                         spread=[np.nan] * 5)
        assert diag["entry_scans_over_missing_spread"] == 0
        assert diag["trades_filled_without_spread"] == 1
