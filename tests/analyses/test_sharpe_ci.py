"""Tests for the sharpe_ci validation capability
(chiruta/analyses/sharpe_ci.py).

The anchor is a replay, not a self-referential restatement: the interval is
re-derived from the results.csv the capability actually read, through the
metrics module's own estimator, using only what result.json records. The
test therefore compares the capability against the producer and not against
a description of it.
"""
import copy
import dataclasses
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import chiruta.analyses.sharpe_ci
from chiruta import analyses
from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.sharpe_ci import CI_LEVEL, METHOD, N_RESAMPLES, SEED, WINDOW
from chiruta.contracts.loader import validate
from chiruta.engine import guards
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    """A context whose results tree carries a synthetic backtest run, so the
    capability selects its input through exactly the production path."""
    tmp = tmp_path_factory.mktemp("sharpe_ci")
    sdir = tmp / "ORB_SYN"
    sdir.mkdir()
    doc = copy.deepcopy(STRATEGY_DOC)
    # Long enough for the ATR warm-up to leave no-trade days, so the day count
    # and the trade count are different populations.
    doc["spec"]["dates"] = {"start": "2025-09-01", "is_end": "2026-01-09",
                            "end": "2026-01-13"}
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    results_root = tmp / "results"
    c = make_context(sdir, SyntheticProvider(seed=42),
                     results_root=results_root, root=REPO_ROOT,
                     timestamp="20260806_000001")
    run_capability("backtest", dataclasses.replace(c, timestamp="20260806_000000"))
    return c


@pytest.fixture(scope="module")
def result(ctx):
    return run_capability("sharpe_ci", ctx)


def _outdir(ctx) -> Path:
    return Path(ctx.results_root) / "ORB_SYN" / "sharpe_ci" / ctx.timestamp


# -- the skip itself, because a skip that over-triggers is silent ---------------


def test_registered_with_expected_stage_and_category():
    registry = discover()
    assert registry["sharpe_ci"].category == "validation"
    assert registry["sharpe_ci"].stage == "sensitivity"
    # The stage's one live consequence: this capability is IS-only, so the
    # stage string it carries must be one that says so.
    assert registry["sharpe_ci"].stage in guards.IS_ONLY_STAGES


# -- the baseline backtest artifact -----------------------------------------------

def test_result_validates_against_run_result_v1(result, ctx):
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "sharpe_ci"
    assert result["category"] == "validation"
    assert result["verdicts"] == []  # descriptive: no gate, no rubric item
    for fname in ("sharpe_ci.md", "result.json"):
        assert (_outdir(ctx) / fname).exists(), fname
        assert (_outdir(ctx) / fname).stat().st_size > 0, fname
    on_disk = json.loads((_outdir(ctx) / "result.json").read_text(
        encoding="utf-8"))
    assert on_disk == result


def test_interval_brackets_the_point_estimate(result):
    m = result["metrics"]
    assert m["sharpe_ci_low"] < m["sharpe_point"] < m["sharpe_ci_high"]


# -- provenance: the interval must be re-derivable from its own result.json -----

#: Everything a reader needs to re-derive the interval from result.json alone,
#: plus the two labels that say what the interval IS. Asserted as presence
#: first so a dropped key fails here rather than raising KeyError further down
#: (a mutation must fail an assertion, not raise somewhere else).
PROVENANCE_KEYS = ("seed", "n_resamples", "ci_level", "sharpe_ci_method",
                   "sharpe_ci_window", "n_days", "n_trades", "is_source")


def test_provenance_metrics_are_emitted(result, ctx):
    m = result["metrics"]
    for key in PROVENANCE_KEYS:
        assert key in m, (
            f"{key} absent from result.json metrics — the interval is no "
            f"longer re-derivable from its own result")
    assert m["seed"] == SEED == 42
    assert m["n_resamples"] == N_RESAMPLES == 1000
    assert m["ci_level"] == CI_LEVEL == 0.95
    # The independence assumption travels with the numbers, not only in docs.
    assert m["sharpe_ci_method"] == METHOD == "iid_percentile_bootstrap"
    assert m["sharpe_ci_window"] == WINDOW == "is"
    # is_source names the CSV actually read, not a guess at where it lives.
    expected = (Path(ctx.results_root) / "ORB_SYN" / "backtest" /
                "20260806_000000" / "results.csv")
    assert m["is_source"] == expected.as_posix()


def test_metrics_alone_re_derive_the_interval(result, ctx):
    """The provenance claim, executed: replay the estimator using ONLY what
    result.json records, and land on the same interval."""
    from chiruta.engine.metrics import bootstrap_sharpe_ci, price2return
    m = result["metrics"]
    aum = pd.read_csv(m["is_source"])["AUM"].values
    point, lo, hi = bootstrap_sharpe_ci(price2return(aum),
                                        n_resamples=m["n_resamples"],
                                        ci=m["ci_level"], seed=m["seed"])
    assert (point, lo, hi) == (m["sharpe_point"], m["sharpe_ci_low"],
                               m["sharpe_ci_high"])


# -- trade-count disclosure rule -------------------------------------------------

def test_c1_count_is_the_resampled_population(result, ctx):
    """The bootstrap resamples DAYS, so n_days is this claim's own count —
    the population actually drawn from, after the NaN price2return leaves."""
    m = result["metrics"]
    rows = len(pd.read_csv(m["is_source"]))
    assert m["n_days"] == rows - 1, (
        "n_days must be the resampled population (post-NaN), not the CSV row "
        f"count ({rows})")
    # n_trades is context, a DIFFERENT population — emitted so n_days alone
    # cannot make a thin strategy read as well sampled. (On this synthetic
    # fixture every day trades, so the two counts can coincide.)
    assert m["n_trades"] == int(pd.read_csv(m["is_source"])["in_trade"].sum())
    # The count is stated at the human venue too, beside the interval.
    body = (_outdir(ctx) / "sharpe_ci.md").read_text(encoding="utf-8")
    assert f"n={m['n_days']:,}" in body
    assert "iid" in body.lower()


# -- IS only --------------------------------------------------------------------

def test_reads_only_the_backtest_stage(ctx, monkeypatch):
    """IS-only in its behavioural form: the capability asks for the backtest
    stage and nothing else. There is no oos/ directory in this results tree,
    so a montecarlo-shaped OOS read would raise rather than be missed."""
    seen = []
    real = analyses.sharpe_ci.find_results_csv

    def spy(results_root, strategy, capability, spec_hash):
        seen.append(capability)
        return real(results_root, strategy, capability, spec_hash)

    monkeypatch.setattr(analyses.sharpe_ci, "find_results_csv", spy)
    import dataclasses
    analyses.sharpe_ci.run(dataclasses.replace(ctx,
                                               timestamp="20260806_000002"))
    assert seen == ["backtest"]
    assert not (Path(ctx.results_root) / "ORB_SYN" / "oos").exists()


# -- inherited refusals ---------------------------------------------------------

def test_refuses_on_spec_hash_mismatch(ctx, tmp_path):
    """The shared find_results_csv provenance bind still fires: an interval
    must never be computed over another spec's data."""
    import dataclasses
    other = tmp_path / "results"
    bt = other / "ORB_SYN" / "backtest" / "20260806_000000"
    bt.mkdir(parents=True)
    src = next(Path(ctx.results_root).glob("ORB_SYN/backtest/*/*.csv"))
    shutil.copyfile(src, bt / "results.csv")
    (bt / "result.json").write_text(
        json.dumps({"capability": "backtest", "spec_hash": "0" * 64}),
        encoding="utf-8")
    with pytest.raises(ValueError, match="spec_hash mismatch"):
        analyses.sharpe_ci.run(dataclasses.replace(
            ctx, results_root=other, timestamp="20260806_000003"))


def test_refuses_a_one_row_series(tmp_path):
    csv = tmp_path / "results.csv"
    pd.DataFrame({"AUM": [25000.0], "in_trade": [0]}).to_csv(csv, index=False)
    with pytest.raises(ValueError, match=">= 2 AUM rows"):
        analyses.sharpe_ci.load_is_returns(csv)


# -- manifest -------------------------------------------------------------------

