"""A3 partials: `engine.partials: [{at_R, fraction}, ...]`.

Scale-out legs are take-profit levels at entry*(1 +/- at_R*stop). The stop
wins any bar it shares with a partial level, for ALL remaining shares. Every
literal was worked by hand from the bars in the comments.
"""
from __future__ import annotations

import pytest

from chiruta.engine.engine import EngineConfigError
from tests.core.test_execution_spread import _stop_trigger_signal, config, run

BUY = _stop_trigger_signal([(1, 101.0, 100.3, None)])    # 357 sh, risk 0.7
SELL = _stop_trigger_signal([(-1, 99.0, 99.7, None)])    # 357 sh, risk 0.7
HALF_AT_1R = [{"at_R": 1.0, "fraction": 0.5}]            # 178 sh leg, 179 run


def st(**extra):
    return config("stop_trigger", "exact", setup_bars=1, **extra)


# b0 fills 101.0; b1 high 101.8 > 101.7 fills the 1R leg; EOD b3 101.4
# leg 178*0.7 = 124.6, runner 179*0.4 = 71.6, commission 357*0.001 = 0.357
# -> 195.843, AUM 25195.843
PARTIAL_THEN_EOD = [
    (100.8, 101.2, 100.7, 101.1),
    (101.1, 101.8, 101.0, 101.6),
    (101.6, 101.7, 101.2, 101.4),
    (101.4, 101.6, 101.3, 101.4),
]


class TestLongScaleOut:

    def test_a_partial_fills_at_its_level_and_the_runner_rides_to_eod(self):
        row, _, diag = run(st(partials=HALF_AT_1R), PARTIAL_THEN_EOD,
                           generate=BUY)
        assert row["shares"] == 357
        assert row["AUM"] == pytest.approx(25195.843, abs=1e-6)
        assert diag["n_partial_fills"] == 1
        assert diag["n_eod"] == 1

    def test_without_partials_the_whole_position_rides(self):
        # 357*0.4 - 0.357 = 142.443
        row, _, _ = run(st(), PARTIAL_THEN_EOD, generate=BUY)
        assert row["AUM"] == pytest.approx(25142.443, abs=1e-6)

    def test_the_stop_beats_a_partial_on_the_same_bar(self):
        bars = [PARTIAL_THEN_EOD[0], (101.1, 101.8, 100.2, 100.5),
                (100.5, 100.6, 100.4, 100.5)]
        # all 357 at the stop: 357*-0.7 - 0.357 = -250.257
        row, _, diag = run(st(partials=HALF_AT_1R), bars, generate=BUY)
        assert row["AUM"] == pytest.approx(24749.743, abs=1e-6)
        assert diag["n_partial_fills"] == 0 and diag["n_stopped"] == 1

    def test_a_partial_then_a_stop_on_the_runner(self):
        bars = PARTIAL_THEN_EOD[:2] + [(101.6, 101.6, 100.2, 100.4),
                                       (100.4, 100.5, 100.3, 100.4)]
        # 124.6 - 179*0.7 - 0.357 = -1.057
        row, _, diag = run(st(partials=HALF_AT_1R), bars, generate=BUY)
        assert row["AUM"] == pytest.approx(24998.943, abs=1e-6)
        assert (diag["n_partial_fills"], diag["n_stopped"]) == (1, 1)

    def test_per_leg_R_sums_to_the_trade_R(self):
        row, _, diag = run(st(partials=HALF_AT_1R), PARTIAL_THEN_EOD,
                           generate=BUY)
        legs = diag["partial_leg_R"]
        # leg: 178*(0.7-0.001)/250 = 0.497688 ; runner 179*(0.4-0.001)/250
        # = 0.285684 ; sum 0.783372 = 195.843/250
        assert [round(leg["R"], 6) for leg in legs] == [0.497688, 0.285684]
        assert [leg["leg"] for leg in legs] == ["partial_1", "runner"]
        assert row["pnl_R"] == pytest.approx(0.783372, abs=1e-9)


class TestShortScaleOutUnderBidAsk:

    def test_a_short_partial_triggers_on_the_ask_low(self):
        # sell stop fills 99.0 at b0 (bid low 98.95); level 98.3
        # b1 bid low 98.2 but ask low 98.4: NOT hit; b2 ask low 98.2: hit
        # leg 178*0.7 = 124.6; runner EOD at ask close 98.2: 179*0.8 = 143.2
        # total 267.8 - 0.357 = 267.443 (the whole 357 at 98.2 would be
        # 285.243) ; spread 178*0.2 + 179*0.2 = 71.4
        bars = [(99.3, 99.4, 98.95, 99.1), (98.6, 98.7, 98.2, 98.5),
                (98.3, 98.4, 97.9, 98.0)]
        cfg = st(partials=HALF_AT_1R, spread_model="bid_ask")
        row, _, diag = run(cfg, bars, spread=[2, 2, 2], generate=SELL)
        assert row["AUM"] == pytest.approx(25267.443, abs=1e-6)
        assert row["fill_bar_spread_cost"] == pytest.approx(71.4, abs=1e-9)
        assert diag["n_partial_fills"] == 1


class TestValidation:

    @pytest.mark.parametrize("bad", [
        [],
        [{"at_R": 1.0, "fraction": 1.0}],
        [{"at_R": 1.0, "fraction": 0.0}],
        [{"at_R": 0.0, "fraction": 0.5}],
        [{"at_R": 2.0, "fraction": 0.3}, {"at_R": 1.0, "fraction": 0.3}],
        [{"at_R": 1.0, "fraction": 0.6}, {"at_R": 2.0, "fraction": 0.4}],
        [{"at_R": 1.0}],
        "half",
    ])
    def test_bad_partials_are_refused(self, bad):
        with pytest.raises(EngineConfigError, match="partials"):
            st(partials=bad)


@pytest.mark.parametrize("gap_aware", [True, False])
@pytest.mark.parametrize("side", [1, -1])
def test_the_scale_out_walk_with_no_legs_is_the_reference_exit(gap_aware,
                                                               side):
    """The walk re-states the reference exits' per-bar order (stop first,
    then target). With no partial legs it must agree with them exactly, on
    random bars, for both fills, both sides, with and without a target."""
    import numpy as np

    from chiruta.engine.engine import _exit_exact, _exit_gap_aware
    from chiruta.engine.execution import _scale_out
    reference = _exit_gap_aware if gap_aware else _exit_exact
    rng = np.random.default_rng(7)
    for trial in range(400):
        n = int(rng.integers(1, 12))
        opens = 100 + rng.normal(0, 1, n).cumsum()
        closes = opens + rng.normal(0, 0.5, n)
        highs = np.maximum(opens, closes) + rng.random(n)
        lows = np.minimum(opens, closes) - rng.random(n)
        post = np.column_stack([opens, highs, lows, closes])
        entry, stop = 100.0, 0.01
        stop_price = entry * (1 - stop) if side == 1 else entry * (1 + stop)
        target_r = None if trial % 2 else 1.5
        pnl, kind, idx = reference(post, side, entry, stop, stop_price,
                                   target_r)
        fills = _scale_out(post, side, entry, stop, stop_price, target_r, 10,
                           (), gap_aware)
        assert len(fills) == 1
        _, shares, got_pnl, got_idx, got_kind = fills[0]
        assert (shares, got_pnl, got_idx, got_kind) == (10, pnl, idx, kind)
