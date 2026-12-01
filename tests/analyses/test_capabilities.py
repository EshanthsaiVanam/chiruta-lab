"""Registry + backtest + distribution capabilities on SyntheticProvider."""
import json
from pathlib import Path

import pytest
import yaml

from chiruta import analyses
from chiruta.analyses import Context, discover, get, make_context, register, run_capability
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

REPO_ROOT = Path(__file__).resolve().parents[2]

STRATEGY_DOC = {
    "spec": {
        "contract": "strategy_spec.v2",
        "schema_version": 2,
        "name": "ORB_SYN",
        "version": 1,
        "symbol": "SYN",
        "dates": {"start": "2026-01-05", "is_end": "2026-01-09",
                  "end": "2026-01-13"},
        "params": {"or_candles": 5},
        "costs": {
            "commission": {"value": 0.0005, "unit": "per_share"},
            "slippage": {"value": 0.0, "unit": "per_share"},
        },
        "signal_ref": "chiruta/examples/orb_demo/signal.py",
        "execution": {
            "entry_type": "next_bar_open",
            "stop_fill": "gap_aware",
            "atr_period": 14,
            "daily_adjustment": "raw",
        },
    },
    "engine": {
        "setup_bars": 5,
        "risk": 0.01,
        "max_Lev": 4,
        "AUM_0": 25000,
        "one_trade_per_day": True,
        "stop_tp_conflict": "earliest_hit_wins",
    },
}


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cap")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260712_000000")


def test_registry_discovers_both_capabilities():
    registry = discover()
    assert {"backtest", "distribution"} <= set(registry)
    assert registry["backtest"].stage == "backtest"
    assert registry["distribution"].category == "condition"
    assert registry["distribution"].stage == "conditions"


def test_duplicate_registration_raises():
    with pytest.raises(ValueError, match="twice"):
        register("backtest", "x", "y", "z")(lambda ctx: {})


def test_unknown_capability_raises():
    with pytest.raises(KeyError, match="unknown capability"):
        get("no_such_capability")


def test_backtest_capability(ctx):
    result = run_capability("backtest", ctx)
    validate(result)  # run_result.v1, dispatched on the contract field
    assert result["status"] == "pass"
    assert result["capability"] == "backtest"
    assert result["metrics"]["n_days"] >= 3
    outdir = Path(ctx.results_root) / "ORB_SYN" / "backtest" / ctx.timestamp
    for name in ("results.csv", "equity.png", "result.json"):
        assert (outdir / name).exists() and (outdir / name).stat().st_size > 0
    on_disk = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result
    # Only IS days appear: Jan 5-8 are before is_end Jan 9.
    import pandas as pd
    dates = pd.read_csv(outdir / "results.csv")["Date"]
    assert pd.to_datetime(dates).max() < pd.Timestamp("2026-01-09")


def test_distribution_capability(ctx):
    result = run_capability("distribution", ctx)
    validate(result)
    assert result["status"] == "pass"
    assert result["metrics"]["n_trades"] >= 1, "synthetic run should trade"
    outdir = Path(ctx.results_root) / "ORB_SYN" / "distribution" / ctx.timestamp
    assert (outdir / "01_hist_all.png").exists()
    assert (outdir / "04_best20.csv").exists()
    assert (outdir / "05_worst20.csv").exists()
    assert (outdir / "result.json").exists()


def test_usage_log_lines(ctx):
    log = Path(ctx.results_root) / "usage_log.jsonl"
    lines = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) >= 2  # backtest + distribution ran in this module
    assert {"capability", "status", "duration"} == set(lines[0])
    assert {l["capability"] for l in lines} >= {"backtest", "distribution"}
    assert all(l["status"] == "pass" for l in lines)


# -- decline shape -----------------------------------------------------------

DECLINE_CONSTRUCTORS = (
    ("param_sweep", lambda: __import__(
        "chiruta.analyses.param_sweep", fromlist=["_decline"])._decline({"a": 1})),
    ("spa_rc", lambda: __import__(
        "chiruta.analyses.spa_rc", fromlist=["_decline"])._decline({"a": 1})),
    ("spa_rc", lambda: __import__(
        "chiruta.analyses.spa_rc", fromlist=["_decline_degenerate"]
    )._decline_degenerate(3)),
    ("slippage", lambda: __import__(
        "chiruta.analyses.slippage", fromlist=["_decline"])._decline()),
    ("book_corr", lambda: __import__(
        "chiruta.analyses.book_corr", fromlist=["_decline"])._decline("CAND")),
    ("portfolio_corr", lambda: __import__(
        "chiruta.analyses.portfolio_corr", fromlist=["_decline"])._decline("why")),
)


@pytest.mark.parametrize("name,make", DECLINE_CONSTRUCTORS,
                         ids=[f"{n}-{i}" for i, (n, _)
                              in enumerate(DECLINE_CONSTRUCTORS)])
def test_every_decline_object_carries_the_documented_shape(name, make):
    """`chiruta/analyses/_conditions.py` documents the decline
    object as `{"reason": ..., "requested_capability": ...}` and passes
    whatever it is given through untouched, so a constructor that omits the
    second key produces a result that does not have the documented shape."""
    obj = make()
    assert set(obj) == {"reason", "requested_capability"}
    assert obj["requested_capability"] == name
    assert obj["reason"]
