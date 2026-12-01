"""Tests for the signal_size condition capability (chiruta/analyses/signal_size.py).

The tamper test encodes the same-day-but-pre-entry doctrine: post-entry bars
are forbidden, setup-window bars are legitimately consumed (the reverse of
the volume case).
"""
import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, get, make_context, run_capability
from chiruta.analyses.signal_size import signal_size_conditions
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]
SETUP_BARS = STRATEGY_DOC["engine"]["setup_bars"]

# Standard widened window shared with the sibling condition tests (49 IS
# business days; signal_size itself needs only prev_close, valid from day 1).
SS_DOC = copy.deepcopy(STRATEGY_DOC)
SS_DOC["spec"]["dates"] = {"start": "2025-11-03", "is_end": "2026-01-09",
                           "end": "2026-01-13"}
IS_END = pd.Timestamp(SS_DOC["spec"]["dates"]["is_end"])


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("signal_size")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(SS_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260713_000000")


def test_signal_size_capability(ctx):
    registry = discover()
    assert registry["signal_size"].category == "condition"
    assert registry["signal_size"].stage == "conditions"

    result = run_capability("signal_size", ctx)
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "signal_size"
    assert result["metrics"]["n_trades"] >= 25, "synthetic run should trade"

    outdir = (Path(ctx.results_root) / "ORB_SYN" / "signal_size"
              / "20260713_000000")
    for fname in ("01_signal_size_quintiles.png",
                  "02_signal_size_deciles_pnl.png",
                  "03_signal_size_deciles_winrate.png", "result.json"):
        assert (outdir / fname).exists(), fname
        assert (outdir / fname).stat().st_size > 0, fname

    for b in [f"q{i}" for i in range(1, 6)] + [f"d{i}" for i in range(1, 11)]:
        assert f"signal_size_{b}_mean_pnl_r" in result["metrics"], b
        assert f"signal_size_{b}_count" in result["metrics"], b
    for i in range(1, 11):
        wr = result["metrics"][f"signal_size_d{i}_win_rate_pct"]
        assert 0.0 <= wr <= 100.0, (i, wr)

    on_disk = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_signal_size_matches_hand_computation(ctx):
    """Pin the formula: (OR_high - OR_low) / (prev_close x split_adj), with
    the OR window = first setup_bars bars and split_adj == 1.0 exactly on
    synthetic data (first intraday open == dOpen)."""
    frame = ctx.frame[ctx.frame["day"] < IS_END]
    conds = signal_size_conditions(frame, SETUP_BARS).set_index("day")

    by_day = frame.sort_values("caldt").groupby("day")
    daily_view = frame.drop_duplicates(subset="day").set_index("day")
    assert len(conds) > 25

    for i, (day, bars) in enumerate(by_day):
        setup = bars.iloc[:SETUP_BARS]
        or_high, or_low = setup["high"].max(), setup["low"].min()
        prev_close = daily_view.loc[day, "prev_close"]
        # split_adj == 1.0 exactly: synthetic daily bars aggregate the same
        # minutes, so dOpen IS the first intraday open
        assert setup["open"].iloc[0] == daily_view.loc[day, "dOpen"]
        if i == 0:
            assert pd.isna(prev_close) and pd.isna(
                conds.loc[day, "signal_size"])
        else:
            assert conds.loc[day, "signal_size"] == pytest.approx(
                (or_high - or_low) / prev_close, rel=1e-12)


def test_signal_size_ignores_post_entry_data(ctx):
    """THE distinction test. Post-entry bars (index >= setup_bars) are
    forbidden inputs: garbling them must change nothing. Setup-window bars
    are LEGITIMATE inputs (same-day but pre-entry — the reverse of the
    volume case): the positive control proves the condition actually reads
    them, so the exemption is exact, not vacuous.
    """
    frame = (ctx.frame[ctx.frame["day"] < IS_END]
             .sort_values("caldt").reset_index(drop=True))
    base = signal_size_conditions(frame, SETUP_BARS)
    last_day = frame["day"].max()
    day_rows = frame.index[frame["day"] == last_day]

    # Garble ONLY post-entry bars of the last IS day -> unchanged.
    tampered = frame.copy()
    post_entry = day_rows[SETUP_BARS:]
    tampered.loc[post_entry, ["open", "high", "low", "close", "volume"]] *= 10
    pd.testing.assert_frame_equal(
        signal_size_conditions(tampered, SETUP_BARS), base)

    # POSITIVE CONTROL: garble one setup-window bar's high -> the last
    # day's signal_size must change.
    control = frame.copy()
    control.loc[day_rows[1], "high"] *= 10.0
    changed = signal_size_conditions(control, SETUP_BARS).set_index("day")
    base_val = base.set_index("day").loc[last_day, "signal_size"]
    assert changed.loc[last_day, "signal_size"] != pytest.approx(base_val)


def test_split_adj_in_denominator():
    """Pin the prev_close x split_adj denominator with a hand-built frame
    where dOpen == 2 x first open (split_adj = 0.5 -> signal_size doubles
    vs the unadjusted ratio)."""
    day = pd.Timestamp("2026-01-05")
    frame = pd.DataFrame({
        "caldt": pd.date_range("2026-01-05 09:30", periods=6, freq="1min"),
        "day": [day] * 6,
        "open": [100.0, 101.0, 102.0, 101.5, 100.5, 101.0],
        "high": [101.0, 102.0, 103.0, 102.0, 101.0, 101.5],
        "low": [99.0, 100.5, 101.5, 100.0, 100.0, 100.5],
        "close": [100.5] * 6,
        "prev_close": [98.0] * 6,
        "dOpen": [200.0] * 6,  # split_adj = 100/200 = 0.5
    })
    conds = signal_size_conditions(frame, 5)
    # setup = bars 0..4: or_high = 103, or_low = 99; denom = 98 * 0.5 = 49
    assert conds["signal_size"].iloc[0] == pytest.approx((103.0 - 99.0) / 49.0)


def test_declines_stop_trigger(ctx):
    ctx2 = dataclasses.replace(
        ctx, config=dataclasses.replace(ctx.config,
                                        entry_type="stop_trigger"))
    with pytest.raises(ValueError, match="next_bar_open"):
        get("signal_size").fn(ctx2)
