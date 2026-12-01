"""Tests for the montecarlo validation capability (chiruta/analyses/montecarlo.py).

Covers the acceptance criteria: MC runs end-to-end on synthetic
(consuming the real IS backtest + OOS results.csv), RunResult validates,
seeded reproducibility (same seed -> same percentiles), sane ruin/percentiles,
and that the FROZEN engine primitives are reused (not reimplemented).
"""
import copy
import csv as csvmod
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import chiruta.analyses.montecarlo
from chiruta import analyses
from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.montecarlo import (BLOCK_SIZE, N_SIMS, find_results_csv,
                                 load_combined_returns, observed_metrics,
                                 simulate)
from chiruta.contracts.loader import validate
from chiruta.engine import guards
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

MC_DOC = copy.deepcopy(STRATEGY_DOC)
MC_DOC["spec"]["dates"] = {"start": "2025-09-01", "is_end": "2025-12-01",
                           "end": "2026-04-01"}


@pytest.fixture(scope="module")
def prereq(tmp_path_factory):
    """Honest chain producing both input CSVs in one results_root:
    backtest (IS results.csv) -> lock -> oos (OOS results.csv). Returns a
    montecarlo-ready ctx (fresh timestamp) plus the results_root."""
    tmp = tmp_path_factory.mktemp("mc")
    sdir = tmp / "ORB_SYN"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(MC_DOC),
                                        encoding="utf-8")
    results_root = tmp / "results"
    ctx = make_context(sdir, SyntheticProvider(seed=42),
                       results_root=results_root, root=REPO_ROOT,
                       timestamp="20260714_000000")
    run_capability("backtest", ctx)  # IS results.csv

    manifest_path = sdir / "manifest.json"
    m = guards.load_manifest(manifest_path, ctx.strategy)
    m = guards.record_stage(m, "backtest", ctx.lock_hash, ctx.data_hash)
    m = guards.lock_oos(m, ctx.spec, lock_hash=ctx.lock_hash)
    guards.save_manifest(manifest_path, m)
    octx = dataclasses.replace(ctx, manifest_path=manifest_path,
                               timestamp="20260714_000001")
    run_capability("oos", octx)  # OOS results.csv

    return dataclasses.replace(ctx, timestamp="20260714_000002"), results_root


@pytest.fixture(scope="module")
def mc_result(prereq):
    ctx, _ = prereq
    return run_capability("montecarlo", ctx), ctx


def _outdir(ctx) -> Path:
    return Path(ctx.results_root) / "ORB_SYN" / "montecarlo" / ctx.timestamp


# -- registry -------------------------------------------------------------------

def test_registry_metadata():
    registry = discover()
    assert registry["montecarlo"].category == "validation"
    assert registry["montecarlo"].stage == "montecarlo"
    # montecarlo consumes OOS by design — must NOT be IS-only gated
    assert registry["montecarlo"].stage not in guards.IS_ONLY_STAGES


# -- happy path -----------------------------------------------------------------

def test_montecarlo_capability(mc_result):
    result, ctx = mc_result
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "montecarlo"
    assert result["category"] == "validation"
    assert result["verdicts"] == []  # descriptive: no rubric

    for fname in ("equity_fan.png", "sharpe_dist.png", "mdd_dist.png",
                  "summary.csv", "result.json"):
        assert (_outdir(ctx) / fname).exists(), fname
        assert (_outdir(ctx) / fname).stat().st_size > 0, fname

    metrics = result["metrics"]
    assert metrics["n_sims"] == N_SIMS and metrics["block_size"] == BLOCK_SIZE
    assert metrics["aum_0"] == ctx.config.aum_0
    for key in ("final_aum", "cagr", "sharpe", "mdd"):
        for p in ("p5", "p50", "p95"):
            assert f"{key}_{p}" in metrics, (key, p)
        assert f"observed_{key}" in metrics
    assert metrics["is_source"].endswith("backtest/20260714_000000/results.csv")
    assert metrics["oos_source"].endswith("oos/20260714_000001/results.csv")

    on_disk = json.loads((_outdir(ctx) / "result.json").read_text(
        encoding="utf-8"))
    assert on_disk == result


def test_reuses_core_primitives(prereq, monkeypatch):
    """Prove the FROZEN engine simulation is reused, not reimplemented."""
    ctx, _ = prereq
    real_bb = analyses.montecarlo.block_bootstrap
    real_cpm = analyses.montecarlo.compute_path_metrics
    calls = {}

    def bb_spy(returns, n_sim, block_size, rng):
        calls["bb"] = (n_sim, block_size)
        return real_bb(returns, n_sim, block_size, rng)

    def cpm_spy(sim_returns, aum_0, ruin_threshold=0.50):
        calls["cpm"] = sim_returns.shape
        return real_cpm(sim_returns, aum_0, ruin_threshold)

    monkeypatch.setattr(analyses.montecarlo, "block_bootstrap", bb_spy)
    monkeypatch.setattr(analyses.montecarlo, "compute_path_metrics", cpm_spy)
    ctx2 = dataclasses.replace(ctx, timestamp="20260714_000003")
    run_capability("montecarlo", ctx2)
    assert calls["bb"] == (N_SIMS, BLOCK_SIZE)
    assert calls["cpm"][0] == N_SIMS  # (n_sim, T)


def test_summary_csv_shape(mc_result):
    _result, ctx = mc_result
    with (_outdir(ctx) / "summary.csv").open(encoding="utf-8") as fh:
        rows = list(csvmod.reader(fh))
    assert rows[0] == ["Metric", "Observed", "p5", "Median", "p95"]
    assert [r[0] for r in rows[1:]] == ["Final AUM", "CAGR", "Sharpe", "MDD"]


def test_metrics_sane(mc_result):
    result, _ctx = mc_result
    metrics = result["metrics"]
    assert 0.0 <= metrics["prob_ruin"] <= 1.0
    for key in ("final_aum", "cagr", "sharpe", "mdd"):
        assert metrics[f"{key}_p5"] <= metrics[f"{key}_p50"] <= \
            metrics[f"{key}_p95"]
        assert np.isfinite(metrics[f"observed_{key}"])
    assert metrics["n_days"] == metrics["n_is_days"] + metrics["n_oos_days"]
    assert metrics["n_is_days"] > 0 and metrics["n_oos_days"] > 0


def test_n_trades_is_the_in_trade_sum_of_the_two_csvs(mc_result):
    """Trade-count disclosure rule: montecarlo states the trade count behind P(ruin) and the
    Sharpe percentiles, read from the SAME two results.csv files its return
    series came from — not summed at the report layer from other stages'
    metrics, which may belong to different runs."""
    result, _ctx = mc_result
    metrics = result["metrics"]
    expected = sum(int(pd.read_csv(metrics[k])["in_trade"].sum())
                   for k in ("is_source", "oos_source"))
    assert metrics["n_trades"] == expected
    assert 0 < metrics["n_trades"] <= metrics["n_days"]


# -- seeded reproducibility -----------------------------------------------------

def test_seeded_reproducibility(prereq):
    ctx, _ = prereq
    is_csv = find_results_csv(ctx.results_root, ctx.strategy, "backtest",
                              ctx.spec_hash)
    oos_csv = find_results_csv(ctx.results_root, ctx.strategy, "oos",
                               ctx.spec_hash)
    returns, _obs = load_combined_returns(is_csv, oos_csv)
    a = simulate(returns, ctx.config.aum_0)
    b = simulate(returns, ctx.config.aum_0)
    assert a["percentiles"] == b["percentiles"]
    assert a["prob_ruin"] == b["prob_ruin"]


def test_capability_matches_pure_simulate(mc_result, prereq):
    """The capability's percentile metrics equal a direct simulate() on the
    same combined series (same seed) — no hidden nondeterminism."""
    result, _ = mc_result
    ctx, _ = prereq
    is_csv = find_results_csv(ctx.results_root, ctx.strategy, "backtest",
                              ctx.spec_hash)
    oos_csv = find_results_csv(ctx.results_root, ctx.strategy, "oos",
                               ctx.spec_hash)
    returns, _obs = load_combined_returns(is_csv, oos_csv)
    sim = simulate(returns, ctx.config.aum_0)
    for key in ("final_aum", "cagr", "sharpe", "mdd"):
        p5, p50, p95 = sim["percentiles"][key]
        assert result["metrics"][f"{key}_p5"] == p5
        assert result["metrics"][f"{key}_p50"] == p50
        assert result["metrics"][f"{key}_p95"] == p95
    assert result["metrics"]["prob_ruin"] == sim["prob_ruin"]


# -- pure helpers ---------------------------------------------------------------

def _write_csv(path: Path, aum: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"Date": pd.date_range("2026-01-01", periods=len(aum)),
                          "AUM": aum, "pnl_R": 0.0, "in_trade": 0,
                          "shares": 0, "margin_pct": 0.0})
    frame.to_csv(path, index=False)


def test_combined_returns(tmp_path):
    is_csv = tmp_path / "is.csv"
    oos_csv = tmp_path / "oos.csv"
    _write_csv(is_csv, [100.0, 110.0, 121.0])   # +10%, +10%
    _write_csv(oos_csv, [200.0, 180.0])          # -10%
    returns, observed_aum = load_combined_returns(is_csv, oos_csv)
    np.testing.assert_allclose(returns, [0.10, 0.10, -0.10])
    # observed_aum: IS [100,110,121] then chained OOS: scale=121/200
    assert len(observed_aum) == len(returns) + 1  # T+1
    np.testing.assert_allclose(observed_aum, [100.0, 110.0, 121.0,
                                              180.0 * 121.0 / 200.0])


def test_observed_metrics_rebased_to_aum0():
    returns = np.array([0.10, 0.10, -0.10])
    obs = observed_metrics(returns, 25000.0)
    assert obs["final_aum"] == pytest.approx(25000.0 * 1.10 * 1.10 * 0.90)


def test_ruin_probability_definition():
    # a >50% first-step crash guarantees ruin in every bootstrap path
    # (len == block_size, so every path is the whole series); nonconstant
    # so path std > 0
    crash = np.array([-0.6, -0.1, -0.2, -0.1, -0.1])
    ruined = simulate(crash, 25000.0, n_sims=200, block_size=5)
    assert ruined["prob_ruin"] == 1.0
    # a benign series (tiny positive returns, nonzero variance) never
    # breaches 50%
    benign = np.linspace(0.0005, 0.0015, 60)
    safe = simulate(benign, 25000.0, n_sims=200, block_size=5)
    assert safe["prob_ruin"] == 0.0


# -- provenance sanity ----------------------------------------------------------

def test_find_results_csv_spec_hash_mismatch_raises(tmp_path):
    folder = tmp_path / "S" / "backtest" / "20260101_000000"
    folder.mkdir(parents=True)
    (folder / "results.csv").write_text("Date,AUM\n", encoding="utf-8")
    (folder / "result.json").write_text(
        json.dumps({"spec_hash": "a" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="spec_hash"):
        find_results_csv(tmp_path, "S", "backtest", "b" * 64)


def test_find_results_csv_missing_result_raises(tmp_path):
    with pytest.raises(ValueError, match="no backtest result"):
        find_results_csv(tmp_path, "S", "backtest", "b" * 64)


def test_find_results_csv_missing_csv_raises(tmp_path):
    folder = tmp_path / "S" / "oos" / "20260101_000000"
    folder.mkdir(parents=True)
    (folder / "result.json").write_text(
        json.dumps({"spec_hash": "b" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="no results.csv"):
        find_results_csv(tmp_path, "S", "oos", "b" * 64)
