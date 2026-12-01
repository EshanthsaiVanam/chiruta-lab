"""A4 overnight holds: `hold_overnight: true` + `max_hold_sessions`.

A position open at a session's last bar is carried to the next SERVED session
instead of exiting at EOD. AUM rows are marked to market at each session close
(bid for longs; ask for shorts under bid_ask); the commission round trip is
charged on the session the trade closes. The first bar of a carried session
fills gap-aware. The position is forced flat at the last bar of the window the
engine was given, so none crosses the IS/OOS split. Every literal is worked by
hand from the bars in the comments.
"""
from __future__ import annotations

import pandas as pd
import pytest

from chiruta.engine.engine import EngineConfigError, run_backtest
from tests.core.test_execution_spread import (SEED, _stop_trigger_signal,
                                              config, day_frame)

BUY = _stop_trigger_signal([(1, 101.0, 100.3, None)])    # 357 sh, risk 0.7
SELL = _stop_trigger_signal([(-1, 99.0, 99.7, None)])    # 357 sh, risk 0.7

D1 = [(100.8, 101.2, 100.7, 101.1), (101.1, 101.4, 101.0, 101.3)]  # fill 101
D2 = [(101.5, 101.8, 101.4, 101.7), (101.7, 101.9, 101.6, 101.8)]
D3_GAP_DOWN = [(100.0, 100.2, 99.8, 100.1), (100.1, 100.3, 100.0, 100.2)]


def hold(max_sessions=3, **extra):
    return config("stop_trigger", "exact", setup_bars=1, hold_overnight=True,
                  max_hold_sessions=max_sessions, **extra)


def run_days(cfg, days, generate, spreads=None):
    frames = [day_frame("2026-01-05", SEED,
                        None if spreads is None else [1.0] * len(SEED))]
    for i, bars in enumerate(days):
        frames.append(day_frame(f"2026-01-0{6 + i}", bars,
                                None if spreads is None else spreads[i]))
    p = pd.concat(frames, ignore_index=True)
    return run_backtest(p, cfg, {}, generate)


class TestCarry:

    def test_a_long_is_carried_and_marked_at_each_close(self):
        # d1: MTM 357*(101.3-101.0) = 107.1 (commission deferred)
        # d2: 357*(101.8-101.3) = 178.5 ; d3 opens 100.0 below the 100.3
        #     stop: the carried session's first bar fills at the open even
        #     under exact: 357*(100.0-101.8) - 0.357 = -642.957
        results, diag = run_days(hold(), [D1, D2, D3_GAP_DOWN], BUY)
        aum = results["AUM"].tolist()
        assert aum[1] == pytest.approx(25107.1, abs=1e-6)
        assert aum[2] == pytest.approx(25285.6, abs=1e-6)
        assert aum[3] == pytest.approx(24642.643, abs=1e-6)
        assert results.loc[2, "pnl_R"] == pytest.approx(
            178.5 / 251.071, abs=1e-12)
        assert (diag["n_long"], diag["n_stopped"], diag["n_eod"]) == (1, 1, 0)
        assert diag["n_overnight_holds"] == 2

    def test_rows_show_the_trade_on_its_entry_session_only(self):
        results, _ = run_days(hold(), [D1, D2, D3_GAP_DOWN], BUY)
        assert results["in_trade"].tolist() == [0, 1, 0, 0]
        assert results["carried_position"].tolist() == [0, 0, 1, 1]

    def test_max_hold_sessions_closes_at_that_session_eod(self):
        # closes at d2 EOD: 178.5 - 0.357 = 178.143 -> 25285.243; d3 has no
        # position and no trigger (highs < 101)
        results, diag = run_days(hold(2), [D1, D2, D3_GAP_DOWN], BUY)
        assert results["AUM"].tolist()[2:] == pytest.approx(
            [25285.243, 25285.243], abs=1e-6)
        assert diag["n_eod"] == 1

    def test_the_last_session_of_the_window_is_forced_flat(self):
        results, diag = run_days(hold(), [D1, D2], BUY)
        assert results["AUM"].iloc[-1] == pytest.approx(25285.243, abs=1e-6)
        assert diag["n_eod"] == 1
        assert "_open_position" not in diag

    def test_a_carried_session_takes_no_new_entry(self):
        # d2's bar 0 high 101.8 would trigger the 101.0 buy stop again
        _, diag = run_days(hold(), [D1, D2, D3_GAP_DOWN], BUY)
        assert diag["n_long"] == 1
        assert diag["n_entries_blocked_by_carry"] == 1

    def test_the_default_exits_at_eod(self):
        # d1 EOD: 357*0.3 - 0.357 = 106.743
        results, diag = run_days(config("stop_trigger", "exact", setup_bars=1),
                                 [D1], BUY)
        assert results["AUM"].iloc[-1] == pytest.approx(25106.743, abs=1e-6)
        assert "carried_position" not in results.columns


class TestShortUnderBidAsk:

    def test_a_short_is_marked_and_closed_at_the_ask(self):
        # d1: fill 99.0; ask close 98.9+0.2 = 99.1 -> MTM 357*-0.1 = -35.7
        # d2 (last): EOD ask close 98.3+0.4 = 98.7 -> 357*(99.1-98.7) - 0.357
        #     = 142.443 -> 25106.743 ; spread charged 357*0.4 = 142.8
        d1 = [(99.3, 99.4, 98.95, 99.1), (99.1, 99.2, 98.8, 98.9)]
        d2 = [(98.5, 98.6, 98.3, 98.4), (98.4, 98.5, 98.2, 98.3)]
        results, diag = run_days(hold(spread_model="bid_ask"), [d1, d2], SELL,
                                 spreads=[[2, 2], [2, 4]])
        assert results["AUM"].tolist()[1:] == pytest.approx(
            [24964.3, 25106.743], abs=1e-6)
        assert results["fill_bar_spread_cost"].tolist()[1:] == pytest.approx(
            [0.0, 142.8], abs=1e-9)


class TestValidation:

    @pytest.mark.parametrize("extra", [
        {"hold_overnight": True},
        {"hold_overnight": True, "max_hold_sessions": 1},
        {"hold_overnight": "yes", "max_hold_sessions": 3},
        {"max_hold_sessions": 3},
        {"hold_overnight": True, "max_hold_sessions": 3,
         "partials": [{"at_R": 1.0, "fraction": 0.5}]},
    ])
    def test_bad_overnight_keys_are_refused(self, extra):
        with pytest.raises(EngineConfigError, match="hold_overnight|max_hold"):
            config("stop_trigger", "exact", setup_bars=1, **extra)
