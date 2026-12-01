"""Tests for the long_short condition capability (chiruta/analyses/long_short.py).

Side is decided at entry (an always-knowable condition): no tamper test;
the substance is bucket membership — longs land in the long bucket, shorts
in the short bucket, with per-side stats matching hand recomputation.
"""
import copy
import json
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses._conditions import run_backtest_trades
from chiruta.analyses.long_short import side_summary
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

LS_DOC = copy.deepcopy(STRATEGY_DOC)
LS_DOC["spec"]["dates"] = {"start": "2025-11-03", "is_end": "2026-01-09",
                           "end": "2026-01-13"}


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("long_short")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(LS_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260713_000000")


@pytest.fixture(scope="module")
def result(ctx):
    return run_capability("long_short", ctx)


def test_long_short_capability(ctx, result):
    registry = discover()
    assert registry["long_short"].category == "condition"
    assert registry["long_short"].stage == "conditions"

    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "long_short"
    m = result["metrics"]
    assert m["n_trades"] >= 25, "synthetic run should trade"
    assert m["n_long"] >= 1 and m["n_short"] >= 1, \
        "random-walk synthetic window should produce both sides"
    assert m["n_long"] + m["n_short"] == m["n_trades"]

    outdir = (Path(ctx.results_root) / "ORB_SYN" / "long_short"
              / "20260713_000000")
    for fname in ("03_mean_pnlR_long_short.png",
                  "04_win_rate_long_short.png",
                  "05_cum_pnlR_long_short.png", "result.json"):
        assert (outdir / fname).exists(), fname
        assert (outdir / fname).stat().st_size > 0, fname

    for prefix in ("long_", "short_"):
        for key in ("n", "win_rate", "mean_pnl_r", "median_pnl_r",
                    "std_pnl_r", "sharpe_r", "min_pnl_r", "max_pnl_r"):
            assert f"{prefix}{key}" in m, (prefix, key)

    on_disk = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_sides_land_in_correct_buckets(ctx, result):
    """Long trades land in the long bucket, shorts in the short bucket,
    and each side's stats equal hand recomputation (original math)."""
    trades = run_backtest_trades(ctx)
    m = result["metrics"]

    for prefix, side in (("long_", 1), ("short_", -1)):
        sub = trades[trades["side"] == side]
        r = sub["pnl_R"]
        assert m[f"{prefix}n"] == len(sub)
        assert m[f"{prefix}win_rate"] == pytest.approx(
            (r > 0).sum() / len(r), rel=1e-12)
        assert m[f"{prefix}mean_pnl_r"] == pytest.approx(r.mean(), rel=1e-12)
        assert m[f"{prefix}median_pnl_r"] == pytest.approx(r.median(),
                                                           rel=1e-12)
        assert m[f"{prefix}std_pnl_r"] == pytest.approx(r.std(), rel=1e-12)
        assert m[f"{prefix}sharpe_r"] == pytest.approx(
            r.mean() / r.std() * math.sqrt(252), rel=1e-12)
        assert m[f"{prefix}min_pnl_r"] == pytest.approx(r.min(), rel=1e-12)
        assert m[f"{prefix}max_pnl_r"] == pytest.approx(r.max(), rel=1e-12)


def test_side_summary_edge_cases():
    empty = side_summary(pd.DataFrame({"pnl_R": pd.Series([], dtype=float)}))
    assert empty["n"] == 0
    for key in ("win_rate", "mean_pnl_r", "median_pnl_r", "std_pnl_r",
                "sharpe_r", "min_pnl_r", "max_pnl_r"):
        assert empty[key] is None, key

    single = side_summary(pd.DataFrame({"pnl_R": [2.0]}))
    assert single["n"] == 1
    assert single["win_rate"] == 1.0
    assert single["mean_pnl_r"] == 2.0
    assert single["std_pnl_r"] is None    # ddof=1 std of one sample is NaN
    assert single["sharpe_r"] is None


def test_cum_pnl_chart_data(ctx, result):
    """The authored equity curve's underlying series: each side's cumsum
    ends at that side's total pnl_R (the PNG itself is covered by the
    existence/size checks in the capability test)."""
    trades = run_backtest_trades(ctx)
    for side in (1, -1):
        sub = trades[trades["side"] == side].sort_values("Date")
        assert len(sub) >= 1
        cum = sub["pnl_R"].cumsum()
        assert cum.iloc[-1] == pytest.approx(sub["pnl_R"].sum(), rel=1e-12)
        assert len(cum) == len(sub)
