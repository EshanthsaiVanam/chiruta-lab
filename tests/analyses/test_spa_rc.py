"""Tests for the spa_rc validation capability (chiruta/analyses/spa_rc.py).

REQUIRES param_sweep: spa_rc re-derives param_sweep's exact trial set via
param_sweep's own producer functions (declared_parameters,
chiruta.analyses._trials.signal_param_grid) rather than reading a prior
run's file, so it declines under the identical condition param_sweep
declines under. Covers: the pure RC/SPA statistic functions on
hand-computable numbers (independent of the bootstrap RNG), the decline
path, and a real end-to-end run on the same synthetic fixture param_sweep's
tests use.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, get, make_context, run_capability
from chiruta.analyses.spa_rc import (rc_bootstrap_stats, rc_pvalue, rc_statistic,
                             spa_bootstrap_stats, spa_omega, spa_pvalue,
                             spa_recentering, spa_statistic,
                             trial_matrix_for_ctx)
from chiruta.analyses.param_sweep import declared_parameters
from chiruta.analyses._trials import signal_param_grid
from chiruta.contracts.loader import validate
from chiruta.engine import guards
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC
from tests.analyses.test_param_sweep import DECLINE_DOC, SWEEP_DOC, IS_END

REPO_ROOT = Path(__file__).resolve().parents[2]


def _ctx_for(doc, tmp_path_factory, name, timestamp):
    tmp = tmp_path_factory.mktemp(name)
    strategy_dir = tmp / doc["spec"]["name"]
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(yaml.safe_dump(doc),
                                                 encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp=timestamp)


@pytest.fixture(scope="module")
def decline_ctx(tmp_path_factory):
    doc = copy.deepcopy(DECLINE_DOC)
    doc["spec"]["name"] = "ORB_SPA_DECLINE_SYN"
    return _ctx_for(doc, tmp_path_factory, "sparc_decline", "20260901_100000")


@pytest.fixture(scope="module")
def run_ctx(tmp_path_factory):
    doc = copy.deepcopy(SWEEP_DOC)
    doc["spec"]["name"] = "BAND_SPA_SYN"
    return _ctx_for(doc, tmp_path_factory, "sparc_run", "20260901_100001")


@pytest.fixture(scope="module")
def decline_result(decline_ctx):
    return run_capability("spa_rc", decline_ctx)


@pytest.fixture(scope="module")
def run_result(run_ctx):
    return run_capability("spa_rc", run_ctx)


def _outdir(ctx, strategy) -> Path:
    return Path(ctx.results_root) / strategy / "spa_rc" / ctx.timestamp


# -- registration ---------------------------------------------------------

def test_registry_metadata():
    registry = discover()
    assert registry["spa_rc"].category == "validation"
    assert registry["spa_rc"].stage == "sensitivity"
    assert registry["spa_rc"].stage in guards.IS_ONLY_STAGES


# -- pure statistics, hand-computable (independent of the bootstrap RNG) -----

def test_rc_statistic_is_sqrt_n_times_max_mean():
    f_bar = np.array([0.01, -0.02, 0.03])
    assert rc_statistic(f_bar, n=100) == pytest.approx(0.3)


def test_rc_bootstrap_stats_centers_at_zero_and_takes_the_row_max():
    f_bar = np.zeros(2)
    boot_means = np.array([[0.1, 0.2], [0.05, 0.05], [-0.1, 0.3]])
    got = rc_bootstrap_stats(f_bar, n=4, boot_means=boot_means)
    # centered = 2*(boot_means - 0) = 2*boot_means; row max:
    assert got == pytest.approx([0.4, 0.1, 0.6])


def test_rc_pvalue_uses_the_plus_one_convention():
    """(1 + #{as extreme}) / (B + 1) — Davison & Hinkley (1997) sec 4.2.2,
    the same convention chiruta/analyses/permutation.py already uses, so a p-value
    here is never reported as exactly zero."""
    v_star = np.array([0.4, 0.1, 0.6])
    assert rc_pvalue(0.3, v_star) == pytest.approx((1 + 2) / (3 + 1))
    assert rc_pvalue(10.0, v_star) == pytest.approx(1 / 4)  # nothing as extreme


def test_spa_omega_is_the_sample_std_of_the_centered_bootstrap_means():
    f_bar = np.zeros(2)
    boot_means = np.array([[0.1, 0.2], [-0.1, -0.2], [0.0, 0.0]])
    got = spa_omega(f_bar, n=1, boot_means=boot_means)
    assert got == pytest.approx([0.1, 0.2])


def test_spa_statistic_is_the_max_studentized_mean_floored_at_zero():
    f_bar = np.array([0.02, 0.06])
    omega = np.array([0.1, 0.2])
    assert spa_statistic(f_bar, n=1, omega=omega) == pytest.approx(0.3)


def test_spa_statistic_floors_at_zero_when_every_trial_is_negative():
    f_bar = np.array([-0.02, -0.06])
    omega = np.array([0.1, 0.2])
    assert spa_statistic(f_bar, n=1, omega=omega) == pytest.approx(0.0)


def test_spa_recentering_consistent_rule():
    """Hansen (2005)'s g^c: a trial's own mean survives the recentering only
    if its studentized statistic is at or BELOW -sqrt(2*log(log(n))) -- i.e.
    only if it is clearly WORSE than the benchmark. Everything else is shrunk
    to 0, so the bootstrap null is not dragged down by obviously-bad
    alternatives.

    The complement, [0.5, 0.0, -0.05] (keeping the winner and the near-zero
    trial and zeroing the loser), is NOT Hansen's indicator."""
    n = 100
    omega = np.ones(3)
    f_bar = np.array([0.5, -0.5, -0.05])   # z = 10*f_bar/omega = [5, -5, -0.5]
    # threshold = -sqrt(2*log(log(100))) = -1.7476...; only z=-5 is <= it.
    got = spa_recentering(f_bar, n, omega)
    assert got == pytest.approx([0.0, -0.5, 0.0])


def test_spa_bootstrap_stats_and_pvalue():
    f_bar = np.zeros(2)
    omega = np.array([1.0, 1.0])
    g = np.zeros(2)
    boot_means = np.array([[0.1, 0.2], [-0.1, -0.2], [0.0, 0.0]])
    got = spa_bootstrap_stats(f_bar, n=1, omega=omega, g=g,
                              boot_means=boot_means)
    # centered = boot_means (f_bar=g=0, n=1); z = centered/omega = centered;
    # row max, floored at 0: [0.2, 0.0, 0.0]
    assert got == pytest.approx([0.2, 0.0, 0.0])
    assert spa_pvalue(0.15, got) == pytest.approx((1 + 1) / (3 + 1))


# -- trial_matrix_for_ctx: param_sweep's own producer, re-derived not re-read -

def test_trial_matrix_matches_param_sweeps_own_trial_count(run_ctx):
    is_end = pd.Timestamp(run_ctx.spec["dates"]["is_end"])
    frame = run_ctx.frame[run_ctx.frame["day"] < is_end]
    declared = declared_parameters(run_ctx.spec["params"])
    matrix = trial_matrix_for_ctx(frame, run_ctx.config, run_ctx.params,
                                  run_ctx.generate, declared)
    expected_n = sum(len(signal_param_grid(v)) for v in declared.values())
    assert matrix.shape[1] == expected_n


# -- decline path ------------------------------------------------------------

def test_decline_when_x1_has_no_trial_set(decline_result):
    validate(decline_result)
    assert decline_result["status"] == "declined"
    assert decline_result["capability"] == "spa_rc"
    assert decline_result["verdicts"] == []
    assert "param_sweep" in decline_result["decline"]["reason"]


def test_decline_writes_no_bootstrap_artifacts(decline_ctx, decline_result):
    out = _outdir(decline_ctx, "ORB_SPA_DECLINE_SYN")
    assert not list(out.glob("*.csv"))


# -- the real run --------------------------------------------------------

def test_run_validates_and_reports_no_verdict(run_result):
    validate(run_result)
    assert run_result["status"] == "pass"
    assert run_result["capability"] == "spa_rc"
    assert run_result["verdicts"] == []


def test_run_metrics_are_well_formed(run_result):
    m = run_result["metrics"]
    assert m["spa_rc_n_trials"] == 10  # same 10 trials as param_sweep's own fixture
    assert 0.0 <= m["spa_rc_rc_pvalue"] <= 1.0
    assert 0.0 <= m["spa_rc_spa_pvalue"] <= 1.0
    # V_RC = sqrt(n) * max_k(f_bar_k) (White 2000). Its SIGN is data, not
    # definition (negative whenever every trial loses), so the identity is
    # asserted rather than a sign that only holds on some synthetic draws.
    trial_means = [v for k, v in m.items()
                   if k.startswith("spa_rc_trial_") and k.endswith("_mean_return")]
    assert len(trial_means) == m["spa_rc_n_trials"]
    assert m["spa_rc_best_trial_mean_return"] == max(trial_means)
    assert m["spa_rc_rc_statistic"] == pytest.approx(
        math.sqrt(m["spa_rc_n_days"]) * m["spa_rc_best_trial_mean_return"],
        rel=1e-12)
    assert m["spa_rc_spa_statistic"] >= 0.0
    assert m["spa_rc_block_length"] >= 1.0
    assert m["spa_rc_n_bootstrap"] > 0
    assert m["spa_rc_benchmark"] == "flat"


def test_run_is_deterministic_given_the_fixed_seed(run_ctx):
    r1 = get("spa_rc").fn(
        __import__("dataclasses").replace(run_ctx, timestamp="20260901_100002"))
    r2 = get("spa_rc").fn(
        __import__("dataclasses").replace(run_ctx, timestamp="20260901_100003"))
    assert r1["metrics"]["spa_rc_rc_pvalue"] == r2["metrics"]["spa_rc_rc_pvalue"]
    assert r1["metrics"]["spa_rc_spa_pvalue"] == r2["metrics"]["spa_rc_spa_pvalue"]


def test_never_touches_data_at_or_after_is_end(run_ctx, monkeypatch):
    import chiruta.analyses.spa_rc as mod
    seen_max_days = []
    real_run_config = mod.run_config

    def spy(frame, config, params, generate):
        seen_max_days.append(frame["day"].max())
        return real_run_config(frame, config, params, generate)

    monkeypatch.setattr(mod, "run_config", spy)
    result = get("spa_rc").fn(
        __import__("dataclasses").replace(run_ctx, timestamp="20260901_100004"))
    validate(result)
    assert seen_max_days
    assert all(d < IS_END for d in seen_max_days)


def test_every_artifact_exists_and_pngs_are_pngs(run_result):
    png_magic = b"\x89PNG\r\n\x1a\n"
    for art in run_result["artifacts"]:
        path = Path(art["uri"])
        assert path.exists()
        assert path.stat().st_size > 0
        if path.suffix.lower() == ".png":
            assert path.read_bytes()[:8] == png_magic


# -- Hansen's consistent recentering -----------------------------------------

def test_recentering_keeps_the_mean_only_below_the_negative_threshold():
    """Hansen (2005): mu-c_k = d_bar_k * 1{n^(1/2)
    d_bar_k / omega_k <= -sqrt(2 log log n)} -- the mean is kept for CLEARLY
    LOSING trials, and shrunk to zero otherwise. The shipped predicate was
    `z > threshold`, which is the exact complement: it kept profitable and
    near-zero trials and zeroed the losers.

    The reviewer's own case: n=100, f_bar=[0.1, -1], omega=[1, 1] gives
    z=[1, -10] against a threshold of -1.7476..., so only the second trial
    is below it."""
    f_bar = np.array([0.1, -1.0])
    omega = np.array([1.0, 1.0])
    g = spa_recentering(f_bar, 100, omega)
    assert g == pytest.approx(np.array([0.0, -1.0]), abs=1e-12)


def test_recentering_moves_the_bootstrap_statistic_to_the_hansen_value():
    """The recentering fix, end to end. With one bootstrap mean equal to
    f_bar the replication statistic is driven entirely by g: the shipped
    g=[0.1, 0] gives 1.0, Hansen's g=[0, -1] gives 0.0."""
    f_bar = np.array([0.1, -1.0])
    omega = np.array([1.0, 1.0])
    g = spa_recentering(f_bar, 100, omega)
    stats = spa_bootstrap_stats(f_bar, 100, omega, g, f_bar[None, :])
    assert stats == pytest.approx(np.array([0.0]), abs=1e-12)


# -- zero-dispersion trials --------------------------------------------------

def test_spa_statistic_excludes_a_zero_dispersion_trial_not_scores_it_infinite():
    """Hansen assumes var(d_k,t) > 0 for every k, so a
    trial whose bootstrap distribution has zero dispersion is OUTSIDE the
    statistic's domain. It was scored +inf when its mean was positive, which
    made it win the max outright. It is now excluded, and the statistic is the
    max over the trials the statistic is actually defined for: sqrt(100) *
    0.5 / 1.0 = 5.0."""
    got = spa_statistic(np.array([0.01, 0.5]), 100, np.array([0.0, 1.0]))
    assert got == pytest.approx(5.0)
    assert math.isfinite(got)


def test_spa_statistic_refuses_when_every_trial_is_degenerate():
    """With no well-defined trial there is no statistic
    to report -- returning a number here would be inventing one."""
    with pytest.raises(ValueError, match="zero-dispersion"):
        spa_statistic(np.array([0.01, 0.02]), 100, np.zeros(2))


def test_a_degenerate_trial_never_serialises_a_non_json_number():
    """RFC 8259 admits no Infinity or NaN, and
    result.json is written with json.dumps' defaults, which emit them
    happily. `allow_nan=False` is the check the writer does not do."""
    stat = spa_statistic(np.array([0.01, 0.5]), 100, np.array([0.0, 1.0]))
    json.dumps({"spa_rc_spa_statistic": float(stat)}, allow_nan=False)


# -- spa_rc shares param_sweep's eligibility decision ------------------------

from tests.analyses.test_param_sweep import INERT_DOC  # noqa: E402


@pytest.fixture(scope="module")
def inert_ctx(tmp_path_factory):
    doc = copy.deepcopy(INERT_DOC)
    doc["spec"]["name"] = "ORB_SPA_INERT_SYN"
    return _ctx_for(doc, tmp_path_factory, "sparc_inert", "20260902_000000")


def test_spa_rc_declines_whenever_param_sweep_declines_for_inertness(
        inert_ctx):
    """spa_rc once declined only when
    `declared_parameters` was empty; a spec that DECLARES a parameter its
    signal never reads made param_sweep decline (on inertness) while spa_rc
    ran and tested five duplicate columns as though they were five trials.
    spa_rc now shares param_sweep's own eligibility functions rather than
    re-deriving a second, looser rule."""
    ps_result = run_capability("param_sweep", inert_ctx)
    spa_result = run_capability("spa_rc", inert_ctx)
    assert ps_result["status"] == "declined"
    assert spa_result["status"] == "declined"
    assert spa_result["verdicts"] == []
    assert "bogus_threshold" in spa_result["decline"]["reason"]


# -- the note states the implemented rule, not its complement ---------------

def test_note_states_that_losing_trials_keep_their_mean(run_result):
    """The served note once read 'shrinks a clearly-losing
    trial's recentering to zero rather than letting it drag the null
    distribution down' -- the exact complement of spa_recentering, which
    keeps the mean for CLEARLY LOSING trials and zeroes everything else."""
    uri = next(a["uri"] for a in run_result["artifacts"]
              if a["uri"].endswith("spa_rc.md"))
    text = Path(uri).read_text(encoding="utf-8")
    assert "keeps a clearly-losing trial's own mean" in text
    assert "shrinks a clearly-losing trial's recentering to zero" not in text
