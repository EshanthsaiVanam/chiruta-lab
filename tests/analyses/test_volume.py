"""Tests for the volume condition capability (chiruta/analyses/volume.py).

Includes the dedicated prior-day-not-current-day regression test guarding
against same-day-volume lookahead.
"""
import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses._conditions import run_backtest_trades
from chiruta.analyses.volume import volume_conditions
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

# rvol needs a 20-day rolling mean plus the double shift (first valid at
# 0-based trading day 21) — same widened window as trend/vix/volatility:
# 49 IS business days, 28 rvol-valid.
VOLUME_DOC = copy.deepcopy(STRATEGY_DOC)
VOLUME_DOC["spec"]["dates"] = {"start": "2025-11-03", "is_end": "2026-01-09",
                               "end": "2026-01-13"}
IS_END = pd.Timestamp(VOLUME_DOC["spec"]["dates"]["is_end"])


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("volume")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(VOLUME_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260713_000000")


def _daily_vol(frame: pd.DataFrame) -> pd.Series:
    """Per-day summed intraday volume, indexed by day (sorted)."""
    return frame.groupby("day")["volume"].sum().astype(float)


def test_volume_capability(ctx):
    registry = discover()
    assert registry["volume"].category == "condition"
    assert registry["volume"].stage == "conditions"

    result = run_capability("volume", ctx)
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "volume"
    assert result["metrics"]["n_trades"] >= 25, "synthetic run should trade"

    outdir = (Path(ctx.results_root) / "ORB_SYN" / "volume"
              / "20260713_000000")
    for fname in ("01_volume_quintiles.png", "02_volume_deciles.png",
                  "03_rvol_quintiles.png", "04_rvol_deciles.png",
                  "result.json"):
        assert (outdir / fname).exists(), fname
        assert (outdir / fname).stat().st_size > 0, fname

    q_and_d = [f"q{i}" for i in range(1, 6)] + [f"d{i}" for i in range(1, 11)]
    for prefix in ("volume_", "rvol_"):
        for b in q_and_d:
            assert f"{prefix}{b}_mean_pnl_r" in result["metrics"], (prefix, b)
            assert f"{prefix}{b}_count" in result["metrics"], (prefix, b)
    # rvol bins see only post-warm-up trades (first valid rvol at trading
    # day 21) — still enough for deciles.
    rvol_binned = sum(result["metrics"][f"rvol_q{i}_count"]
                      for i in range(1, 6))
    assert rvol_binned >= 10

    on_disk = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_volume_conditions_match_hand_computation(ctx):
    """Pin both columns by independent recomputation: every input is a
    completed PRIOR day (dVolume = v(t-1); rvol = v(t-1)/mean(v[t-21..t-2]),
    the original's double shift)."""
    frame = ctx.frame[ctx.frame["day"] < IS_END]
    conds = volume_conditions(frame).set_index("day")
    v = _daily_vol(frame)
    assert len(conds) == len(v) > 25

    for i, day in enumerate(v.index):
        # dVolume(t) = v(t-1) — prior day's full-day volume only
        if i >= 1:
            assert conds.loc[day, "dVolume"] == pytest.approx(
                v.iloc[i - 1], rel=1e-12)
        else:
            assert pd.isna(conds.loc[day, "dVolume"])
        # rvol(t) = v(t-1) / mean(v[t-21..t-2]) — 20-day window ending two
        # days back; first valid at 0-based row 21
        if i >= 21:
            expected = v.iloc[i - 1] / v.iloc[i - 21:i - 1].mean()
            assert conds.loc[day, "rvol"] == pytest.approx(expected,
                                                           rel=1e-12)
        else:
            assert pd.isna(conds.loc[day, "rvol"])
    assert pd.notna(conds["dVolume"].iloc[1])
    assert pd.notna(conds["rvol"].iloc[21])


def test_volume_condition_is_prior_day_not_current_day(ctx):
    """REGRESSION GUARD against same-day-volume lookahead:
    each trade's bound volume condition must
    equal the PRIOR day's total volume and must NOT equal the current
    day's. Same check for rvol vs its same-day-numerator variant.
    """
    trades = run_backtest_trades(ctx)
    frame = ctx.frame[ctx.frame["day"] < IS_END]
    trades = (trades.merge(volume_conditions(frame),
                           left_on="Date", right_on="day", how="left")
              .drop(columns="day"))  # exactly run()'s merge
    v = _daily_vol(frame)
    positions = {day: i for i, day in enumerate(v.index)}

    checked_dvol = checked_rvol = 0
    for _, trade in trades.iterrows():
        i = positions[trade["Date"]]
        if i >= 1:
            assert trade["dVolume"] == pytest.approx(v.iloc[i - 1]), \
                "dVolume must be the PRIOR day's volume"
            assert trade["dVolume"] != pytest.approx(v.iloc[i]), \
                "dVolume must NOT be the current day's volume (lookahead)"
            checked_dvol += 1
        if i >= 21:
            prior = v.iloc[i - 1] / v.iloc[i - 21:i - 1].mean()
            same_day = v.iloc[i] / v.iloc[i - 20:i].mean()
            assert trade["rvol"] == pytest.approx(prior), \
                "rvol must use the PRIOR day's volume"
            assert trade["rvol"] != pytest.approx(same_day), \
                "rvol must NOT use the current day's volume (lookahead)"
            checked_rvol += 1
    assert checked_dvol >= 25 and checked_rvol >= 10


def test_volume_conditions_ignore_same_day_volume(ctx):
    """Standard tamper test, no exemptions (volume conditions consume
    nothing from the current day): garbling the last IS day's volume must
    leave every condition value unchanged."""
    frame = ctx.frame[ctx.frame["day"] < IS_END]
    base = volume_conditions(frame)
    tampered = frame.copy()
    tampered.loc[tampered["day"] == tampered["day"].max(), "volume"] *= 10
    pd.testing.assert_frame_equal(volume_conditions(tampered), base)
