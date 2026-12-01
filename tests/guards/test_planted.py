"""Planted-fault tests: each one has a known right answer and can fail.

* planted edge  -> the real engine + HAC t must find it (t > 3)
* placebo       -> zero-edge data, and a coin-flip signal on zero-edge
                   data, must NOT look significant; and over many zero-edge draws
                   the false-positive rate must sit near the nominal 5%
* lookahead     -> the shipped cheat signal must fail the lookahead audit,
                   the honest signal must pass; a future-leaked feature must
                   fail the truncation check and must look *better* than the
                   honest feature (proof the comparison can see lookahead)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import make_context, run_capability
from chiruta.data.frame_provider import FrameProvider
from chiruta.guards.planted import (leak_future, plant_continuation_edge,
                                    planted_trade_returns,
                                    synthetic_minute_bars, truncation_check)
from chiruta.stats.inference import hac_t

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO = REPO_ROOT / "chiruta" / "examples" / "orb_demo" / "strategy.yaml"
START, IS_END, END = "2022-01-03", "2023-01-03", "2023-02-01"


def _strategy(tmp: Path, name: str, signal_ref: str, entry_type="next_bar_open",
              stop_fill="gap_aware", params=None) -> Path:
    doc = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
    doc["spec"].update(name=name, symbol="SYN", signal_ref=signal_ref,
                       dates={"start": START, "is_end": IS_END, "end": END},
                       params=params or {"or_candles": 5})
    doc["spec"]["execution"].update(entry_type=entry_type, stop_fill=stop_fill)
    d = tmp / name
    d.mkdir(parents=True)
    (d / "strategy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    return d


def _trade_R(tmp, name, bars, signal_ref, **kw) -> np.ndarray:
    sdir = _strategy(tmp, name, signal_ref, **kw)
    ctx = make_context(sdir, FrameProvider(bars, "SYN"), results_root=tmp / "results",
                       root=REPO_ROOT, timestamp="t0")
    result = run_capability("backtest", ctx)
    csv = next(a["uri"] for a in result["artifacts"] if a["type"] == "csv")
    df = pd.read_csv(csv, float_precision="round_trip")
    return df.loc[df["in_trade"] == 1, "pnl_R"].to_numpy()


@pytest.fixture(scope="module")
def placebo_bars():
    return synthetic_minute_bars("2021-11-01", END, seed=7)


@pytest.fixture(scope="module")
def edged_bars(placebo_bars):
    return plant_continuation_edge(placebo_bars, setup_bars=5, theta=0.015)


def test_planted_bars_stay_valid(edged_bars):
    b = edged_bars
    assert (b["low"] <= b[["open", "close"]].min(axis=1) + 1e-9).all()
    assert (b["high"] >= b[["open", "close"]].max(axis=1) - 1e-9).all()


def test_planted_edge_is_detected_by_the_engine(tmp_path, edged_bars):
    r = _trade_R(tmp_path, "EDGE", edged_bars, "chiruta/examples/orb_demo/signal.py")
    mean, t, _ = hac_t(r)
    assert len(r) > 150
    assert mean > 0 and t > 3.0, (mean, t)


def test_zero_edge_data_shows_nothing(tmp_path, placebo_bars):
    r = _trade_R(tmp_path, "NULL", placebo_bars, "chiruta/examples/orb_demo/signal.py")
    _, t, _ = hac_t(r)
    assert abs(t) < 2.5, t


def test_coin_flip_signal_on_zero_edge_data_shows_nothing(tmp_path, placebo_bars):
    r = _trade_R(tmp_path, "COIN", placebo_bars,
                 "chiruta/guards/planted_signals/random_side.py",
                 params={"or_candles": 5, "placebo_seed": 3})
    _, t, _ = hac_t(r)
    assert abs(t) < 2.5, t


def test_a_coin_flip_is_not_a_placebo_on_trending_data(tmp_path, edged_bars):
    """A known trap, pinned so nobody relies on it: with stops at the opening
    range, a random side still harvests a planted trend (wrong-side trades
    lose about 1 R, right-side trades win several R). A placebo SIGNAL is only
    neutral on data with no structure the exit can capture."""
    r = _trade_R(tmp_path, "COIN_TREND", edged_bars,
                 "chiruta/guards/planted_signals/random_side.py",
                 params={"or_candles": 5, "placebo_seed": 3})
    _, t, _ = hac_t(r)
    assert t > 2.0, t


def test_false_positive_rate_on_zero_edge_draws_is_near_nominal():
    hits = sum(abs(hac_t(planted_trade_returns(250, 0.0, 1.0, seed=s, ar=0.2))[1]) > 1.96
               for s in range(400))
    assert 0.02 <= hits / 400 <= 0.09, hits / 400


def test_planted_trade_returns_carry_the_planted_mean():
    _, t, _ = hac_t(planted_trade_returns(1000, 0.3, 1.0, seed=1))
    assert t > 6


def _lookahead_verdict(tmp, name, bars, signal_ref, **kw) -> str:
    sdir = _strategy(tmp, name, signal_ref, **kw)
    ctx = make_context(sdir, FrameProvider(bars, "SYN"), results_root=tmp / "results",
                       root=REPO_ROOT, timestamp="t0")
    result = run_capability("lookahead", ctx)
    return result["verdicts"][0]["verdict"]


def test_lookahead_cheat_is_caught_and_honest_signal_passes(tmp_path, placebo_bars):
    bars = placebo_bars[placebo_bars["caldt"] >= "2022-09-01"]
    cheat = _lookahead_verdict(tmp_path, "CHEAT", bars,
                               "chiruta/guards/planted_signals/peek_last_setup_close.py",
                               entry_type="stop_trigger", stop_fill="exact")
    honest = _lookahead_verdict(tmp_path, "HONEST", bars, "chiruta/examples/orb_demo/signal.py")
    assert cheat == "fail"
    assert honest == "pass"


def _daily(bars):
    d = bars.groupby(bars["caldt"].dt.normalize())["close"].last()
    return pd.DataFrame({"close": d.values}, index=d.index)


def test_truncation_check_flags_a_leaked_feature_and_passes_a_causal_one(placebo_bars):
    daily = _daily(placebo_bars)

    def causal(f):
        return f["close"].pct_change().shift(1)

    def leaked(f):
        return leak_future(f["close"].pct_change().shift(1), periods=1)

    cuts = range(30, len(daily) - 5, 17)
    assert truncation_check(causal, daily, cuts) == []
    assert len(truncation_check(leaked, daily, cuts)) == len(list(cuts))


def test_a_leaked_feature_looks_better_than_the_honest_one(placebo_bars):
    """The deliberately broken version must look better; if it does not, the
    comparison could not have seen lookahead in the first place."""
    daily = _daily(placebo_bars)
    today = daily["close"].pct_change()
    honest = today.shift(1)                 # yesterday's return
    cheat = leak_future(honest, periods=1)  # = today's return
    ok = honest.notna() & cheat.notna() & today.notna()
    assert abs(np.corrcoef(cheat[ok], today[ok])[0, 1]) > 0.99
    assert abs(np.corrcoef(honest[ok], today[ok])[0, 1]) < 0.2
