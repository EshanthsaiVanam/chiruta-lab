"""Tests for the sensitivity validation capability
(chiruta/analyses/sensitivity.py).

Covers the acceptance criteria: sweeps produce the expected rows;
SENS-NEIGHBOR/SENS-COST verdicts compute correctly on synthetic sweep tables (pass-both,
fail-SENS-NEIGHBOR neighbor collapse, fail-SENS-COST negative at 7x); every sweep point runs
the FROZEN engine with a modified config (spy proof) on IS-only data.
"""
import copy
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

import chiruta.analyses.sensitivity
from chiruta import analyses
from chiruta.analyses import discover, get, make_context, run_capability
from chiruta.analyses.sensitivity import (COST_MULTIPLIERS, cost_sweep, param_sweep,
                                  param_values, s1_verdict, s2_verdict)
from chiruta.contracts.loader import validate
from chiruta.engine import guards
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

# Same widened window as volume/trend: 49 IS business days for stable
# sweeps, and dates.end PAST is_end so the IS-only proof is non-vacuous.
SENS_DOC = copy.deepcopy(STRATEGY_DOC)
SENS_DOC["spec"]["dates"] = {"start": "2025-11-03", "is_end": "2026-01-09",
                             "end": "2026-01-13"}
IS_END = pd.Timestamp(SENS_DOC["spec"]["dates"]["is_end"])
BASE_COMMISSION = SENS_DOC["spec"]["costs"]["commission"]["value"]


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sensitivity")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(SENS_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260713_000000")


@pytest.fixture(scope="module")
def result(ctx):
    return run_capability("sensitivity", ctx)


def _outdir(ctx) -> Path:
    return Path(ctx.results_root) / "ORB_SYN" / "sensitivity" / ctx.timestamp


def test_registry_metadata():
    registry = discover()
    assert registry["sensitivity"].category == "validation"
    assert registry["sensitivity"].stage == "sensitivity"
    assert registry["sensitivity"].stage in guards.IS_ONLY_STAGES


def test_sensitivity_capability(ctx, result):
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "sensitivity"
    assert result["category"] == "validation"

    for fname in ("01_param_sweep.png", "02_cost_sweep.png",
                  "param_sweep.csv", "cost_sweep.csv", "result.json"):
        assert (_outdir(ctx) / fname).exists(), fname
        assert (_outdir(ctx) / fname).stat().st_size > 0, fname

    metrics = result["metrics"]
    assert metrics["base_setup_bars"] == 5
    assert metrics["base_commission"] == pytest.approx(BASE_COMMISSION)
    assert metrics["n_param_points"] == 5
    assert metrics["n_cost_points"] == 3
    for v in (3, 4, 5, 6, 7):
        for key in ("sharpe", "cagr", "mdd", "n_trades"):
            assert f"param_{v}_{key}" in metrics, (v, key)
    for m in COST_MULTIPLIERS:
        for key in ("sharpe", "cagr", "mdd", "n_trades"):
            assert f"cost_{m}x_{key}" in metrics, (m, key)
    assert metrics["base_sharpe"] == metrics["param_5_sharpe"]
    # the cost sweep's 1x point is the base config: same run, same Sharpe
    assert metrics["cost_1x_sharpe"] == pytest.approx(metrics["base_sharpe"])
    assert metrics["s1_pass"] in (True, False)
    assert metrics["s2_pass"] in (True, False)

    assert [v["item"] for v in result["verdicts"]] == ["SENS-NEIGHBOR", "SENS-COST"]
    for verdict in result["verdicts"]:
        assert verdict["source"] == "auto"
        assert verdict["verdict"] in ("pass", "fail")
        assert verdict["detail"]

    on_disk = json.loads(
        (_outdir(ctx) / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_sweep_rows(ctx, result):
    param_df = pd.read_csv(_outdir(ctx) / "param_sweep.csv")
    assert len(param_df) == 5
    assert param_df["setup_bars"].tolist() == [3, 4, 5, 6, 7]
    assert param_df["n_trades"].min() >= 25, "every sweep point should trade"

    cost_df = pd.read_csv(_outdir(ctx) / "cost_sweep.csv")
    assert len(cost_df) == 3
    assert cost_df["multiplier"].tolist() == [1, 3, 7]
    assert cost_df["commission"].tolist() == pytest.approx(
        [0.0005, 0.0015, 0.0035])
    # higher commission can only reduce the equity outcome
    assert cost_df["sharpe"].is_monotonic_decreasing


def test_engine_called_per_sweep_point_is_only(ctx, monkeypatch):
    """THE frozen-engine proof: every sweep point delegates to
    chiruta.engine.engine.run_backtest with a modified EngineConfig, on data strictly
    before is_end (the fixture's dates.end extends PAST is_end)."""
    real = analyses.sensitivity.run_backtest
    calls = []

    def spy(frame, config, params, generate):
        calls.append((frame["day"].max(), config.setup_bars,
                      config.commission))
        return real(frame, config, params, generate)

    monkeypatch.setattr(analyses.sensitivity, "run_backtest", spy)
    ctx2 = dataclasses.replace(ctx, timestamp="20260713_000001")
    result = get("sensitivity").fn(ctx2)
    validate(result)

    assert len(calls) == 8  # 5 param points + 3 cost points
    combos = sorted((sb, comm) for _, sb, comm in calls)
    # (5, base) appears twice: param-sweep base point + cost-sweep 1x point
    # (the original runs 5 + 3 independent backtests; no dedupe)
    expected = sorted([(v, BASE_COMMISSION) for v in (3, 4, 5, 6, 7)]
                      + [(5, m * BASE_COMMISSION) for m in COST_MULTIPLIERS])
    assert combos == expected
    assert all(max_day < IS_END for max_day, _, _ in calls), \
        "sensitivity must never consume data on/after is_end"
    assert ctx.frame["day"].max() >= IS_END, \
        "fixture must extend past is_end or the IS-only proof is vacuous"


def test_stop_trigger_cost_sweep_only(ctx, monkeypatch):
    """By design, stop_trigger strategies get the cost sweep only,
    SENS-NEIGHBOR = na. The engine is faked here — the ORB signal's return
    shape is invalid for the real stop_trigger path."""
    calls = []
    aum = pd.Series([25000.0, 25150.0, 25200.0, 25420.0, 25500.0])

    def fake(frame, config, params, generate):
        calls.append(config)
        return (pd.DataFrame({"AUM": aum, "in_trade": [0, 1, 1, 1, 0]}),
                {})

    monkeypatch.setattr(analyses.sensitivity, "run_backtest", fake)
    ctx2 = dataclasses.replace(
        ctx, config=dataclasses.replace(ctx.config,
                                        entry_type="stop_trigger"),
        timestamp="20260713_000002")
    result = get("sensitivity").fn(ctx2)
    validate(result)

    assert len(calls) == 3
    assert all(c.setup_bars == 5 for c in calls)
    assert sorted(c.commission for c in calls) == pytest.approx(
        sorted(m * BASE_COMMISSION for m in COST_MULTIPLIERS))

    s1, s2 = result["verdicts"]
    assert s1["item"] == "SENS-NEIGHBOR" and s1["verdict"] == "na"
    assert "stop_trigger" in s1["detail"]
    assert s2["item"] == "SENS-COST" and s2["verdict"] == "pass"
    assert result["metrics"]["s1_pass"] is None
    assert result["metrics"]["n_param_points"] == 0
    assert not [k for k in result["metrics"] if k.startswith("param_")]
    assert not [a for a in result["artifacts"]
                if "param_sweep" in a["uri"]]
    assert not (_outdir(ctx2) / "param_sweep.csv").exists()


# -- pure verdict logic (hand-built synthetic PASS/FAIL cases) ----------------

#: n_trades column for the synthetic sweeps below; distinct per row so a
#: test can tell WHICH row's count a sentence quoted (the trade-count disclosure rule).
S1_COUNTS = [81, 82, 84, 86, 88]
S2_COUNTS = [84, 83, 80]


def test_s1_pass():
    verdict = s1_verdict([3, 4, 5, 6, 7], [0.9, 0.8, 1.0, 0.7, 0.6], 5,
                         S1_COUNTS)
    assert verdict == {"item": "SENS-NEIGHBOR", "verdict": "pass", "source": "auto",
                       "detail": verdict["detail"]}
    assert "0.500" in verdict["detail"]  # 0.5 * base 1.0


def test_s1_fail_neighbor_collapse():
    verdict = s1_verdict([3, 4, 5, 6, 7], [0.9, 0.3, 1.0, 0.7, 0.6], 5,
                         S1_COUNTS)
    assert verdict["verdict"] == "fail"
    assert "curve-fit" in verdict["detail"]
    # non-adjacent values never gate SENS-NEIGHBOR: only index-distance-1 neighbors
    assert s1_verdict([3, 4, 5, 6, 7], [-9.0, 0.8, 1.0, 0.7, -9.0], 5,
                      S1_COUNTS)["verdict"] == "pass"


def test_s1_fail_nonpositive_base():
    verdict = s1_verdict([3, 4, 5, 6, 7], [0.9, 0.8, -0.1, 0.7, 0.6], 5,
                         S1_COUNTS)
    assert verdict["verdict"] == "fail"
    assert "<= 0" in verdict["detail"]


def test_s1_states_the_base_and_neighbour_counts():
    """The trade-count disclosure rule, prose venue: every Sharpe the sentence names carries ITS OWN
    row's count. One count for the sentence would attribute three separate
    backtests to a single sample."""
    verdict = s1_verdict([3, 4, 5, 6, 7], [0.9, 0.8, 1.0, 0.7, 0.6], 5,
                         S1_COUNTS)
    detail = verdict["detail"]
    assert "n=84" in detail, "base row's count"
    assert "n=82" in detail and "n=86" in detail, "both neighbours' counts"
    # the non-neighbour rows are not claimed about, so are not stated
    assert "n=81" not in detail and "n=88" not in detail


def test_s1_nonpositive_base_still_states_its_count():
    verdict = s1_verdict([3, 4, 5, 6, 7], [0.9, 0.8, -0.1, 0.7, 0.6], 5,
                         S1_COUNTS)
    assert "n=84" in verdict["detail"]


def test_s1_rejects_misaligned_counts():
    with pytest.raises(ValueError, match="same length"):
        s1_verdict([3, 4, 5], [0.9, 0.8, 1.0], 4, [81, 82])


def test_s2_pass():
    verdict = s2_verdict([1, 3, 7], [1.2, 0.8, 0.1], S2_COUNTS)
    assert verdict["verdict"] == "pass"
    assert verdict["source"] == "auto"


def test_s2_fail_negative_at_7x():
    verdict = s2_verdict([1, 3, 7], [1.2, 0.8, -0.2], S2_COUNTS)
    assert verdict["verdict"] == "fail"
    assert "do not deploy" in verdict["detail"]


@pytest.mark.parametrize("sharpes", [[1.2, 0.8, 0.1], [1.2, 0.8, -0.2]])
def test_s2_states_the_highest_multiplier_rows_count(sharpes):
    """The claim is the Sharpe at 7x, so the count is the 7x row's (80) — the
    base run's 84 describes a different backtest."""
    detail = s2_verdict([1, 3, 7], sharpes, S2_COUNTS)["detail"]
    assert "n=80" in detail and "n=84" not in detail


def test_s2_rejects_misaligned_counts():
    with pytest.raises(ValueError, match="same length"):
        s2_verdict([1, 3, 7], [1.2, 0.8, 0.1], [84, 83])


def test_param_values_clamped():
    assert param_values(5) == [3, 4, 5, 6, 7]
    assert param_values(2) == [1, 2, 3, 4]
    assert param_values(1) == [1, 2, 3]
