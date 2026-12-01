"""Tests for the trend condition capability (chiruta/analyses/trend.py)."""
import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.trend import trend_conditions
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

# Trend needs > 20 IS trading days (20d-high warm-up); the shared 4-day doc
# is too short, so this doc widens the window: ~49 IS business days.
TREND_DOC = copy.deepcopy(STRATEGY_DOC)
TREND_DOC["spec"]["dates"] = {"start": "2025-11-03", "is_end": "2026-01-09",
                              "end": "2026-01-13"}
IS_END = pd.Timestamp(TREND_DOC["spec"]["dates"]["is_end"])


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("trend")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(TREND_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260713_000000")


def test_trend_capability(ctx):
    registry = discover()
    assert registry["trend"].category == "condition"
    assert registry["trend"].stage == "conditions"

    result = run_capability("trend", ctx)
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "trend"
    assert result["metrics"]["n_trades"] >= 25, "synthetic run should trade"

    outdir = (Path(ctx.results_root) / "ORB_SYN" / "trend"
              / "20260713_000000")
    for fname in ("01_prior_day_ret_quintiles.png",
                  "02_prior_day_ret_deciles.png",
                  "03_cum_ret_5d_quintiles.png",
                  "04_dist_20d_high_quintiles.png",
                  "result.json"):
        assert (outdir / fname).exists(), fname
        assert (outdir / fname).stat().st_size > 0, fname

    expected_bins = (("prev_day_ret_", [f"q{i}" for i in range(1, 6)]
                      + [f"d{i}" for i in range(1, 11)]),
                     ("cum_ret_5d_", [f"q{i}" for i in range(1, 6)]),
                     ("dist_20d_high_", [f"q{i}" for i in range(1, 6)]))
    for prefix, bins in expected_bins:
        for b in bins:
            assert f"{prefix}{b}_mean_pnl_r" in result["metrics"]
            assert f"{prefix}{b}_count" in result["metrics"]

    on_disk = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_trend_conditions_match_hand_computation(ctx):
    """Pin the shift on all three condition columns by independent
    recomputation from raw intraday bars (valid on SyntheticProvider: daily
    bars aggregate the same minutes, and TREND_DOC uses daily_adjustment=raw).
    """
    frame = ctx.frame[ctx.frame["day"] < IS_END]
    conds = trend_conditions(frame).set_index("day")
    daily = frame.groupby("day").agg(close=("close", "last"),
                                     high=("high", "max"))
    assert len(daily) > 25

    for i, day in enumerate(daily.index):
        # prev_day_ret uses closes of days t-1, t-2 only
        pdr = frame.loc[frame["day"] == day, "prev_day_ret"].iloc[0]
        if i >= 2:
            assert pdr == pytest.approx(
                daily["close"].iloc[i - 1] / daily["close"].iloc[i - 2] - 1,
                rel=1e-12)
        # cum_ret_5d uses closes of days t-1, t-6 only
        if i >= 6:
            assert conds.loc[day, "cum_ret_5d"] == pytest.approx(
                daily["close"].iloc[i - 1] / daily["close"].iloc[i - 6] - 1,
                rel=1e-12)
        else:
            assert pd.isna(conds.loc[day, "cum_ret_5d"])
        # dist_20d_high uses highs of days t-20..t-1 and close of t-1 only
        if i >= 20:
            roll = daily["high"].iloc[i - 20:i].max()  # window ends at t-1
            prev = daily["close"].iloc[i - 1]
            assert conds.loc[day, "dist_20d_high"] == pytest.approx(
                (roll - prev) / prev, rel=1e-12)
        else:
            assert pd.isna(conds.loc[day, "dist_20d_high"])


def test_trend_conditions_ignore_same_day_data(ctx):
    """No condition column may use same-day data: garbling the last IS day's
    bars must leave every condition value unchanged (the last day's own row
    sees only t-1-and-earlier data; earlier days cannot see the future).
    Trips if anyone removes a shift. prev_day_ret's shift is pinned by the
    hand-computation test — it is a frozen-layer column untouched here.
    """
    frame = ctx.frame[ctx.frame["day"] < IS_END]
    base = trend_conditions(frame)
    tampered = frame.copy()
    mask = tampered["day"] == tampered["day"].max()
    tampered.loc[mask, ["open", "high", "low", "close"]] *= 10.0
    pd.testing.assert_frame_equal(trend_conditions(tampered), base)
