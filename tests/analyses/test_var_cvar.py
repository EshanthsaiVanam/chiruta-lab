"""Tests for the var_cvar capability. RED FIRST.

The Cornish-Fisher coefficients are written out longhand in
`test_cornish_fisher_matches_the_published_expansion` from the published form
rather than being read back from the module, so a transposed sign or a 24 that
should be a 36 fails here instead of silently shifting every tail estimate.

The tests that matter most are the ones about the expansion's DOMAIN: the
expansion is not a distribution and its quantile function stops being
monotone at moderate skew and kurtosis, which is exactly where a fat-tailed
trading series lives.
"""
import copy
import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses._conditions import find_results_csv
from chiruta.analyses.var_cvar import (LEVELS, _note, cornish_fisher_in_domain,
                               cornish_fisher_var, cornish_fisher_z,
                               historical_cvar, historical_var, normal_z,
                               tail_estimates)
from chiruta.analyses._series_window import SeriesWindow
from chiruta.contracts.loader import validate
from chiruta.engine import guards
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

VC_DOC = copy.deepcopy(STRATEGY_DOC)
VC_DOC["spec"]["dates"] = {"start": "2025-09-01", "is_end": "2025-12-01",
                           "end": "2026-04-01"}


@pytest.fixture(scope="module")
def prereq(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vc")
    sdir = tmp / "ORB_SYN"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(VC_DOC),
                                        encoding="utf-8")
    ctx = make_context(sdir, SyntheticProvider(seed=42),
                       results_root=tmp / "results", root=REPO_ROOT,
                       timestamp="20260826_100000")
    run_capability("backtest", ctx)
    manifest_path = sdir / "manifest.json"
    m = guards.load_manifest(manifest_path, ctx.strategy)
    m = guards.record_stage(m, "backtest", ctx.lock_hash, ctx.data_hash)
    m = guards.lock_oos(m, ctx.spec, lock_hash=ctx.lock_hash)
    guards.save_manifest(manifest_path, m)
    run_capability("oos", dataclasses.replace(
        ctx, manifest_path=manifest_path, timestamp="20260826_100001"))
    return ctx


@pytest.fixture(scope="module")
def vc_result(prereq):
    ctx = dataclasses.replace(prereq, timestamp="20260826_100002")
    return run_capability("var_cvar", ctx), ctx


def _outdir(ctx) -> Path:
    return Path(ctx.results_root) / "ORB_SYN" / "var_cvar" / ctx.timestamp


# -- historical estimates --------------------------------------------------------

def test_historical_var_and_cvar_hand_checked():
    """100 returns, -1 through -100 in the tail order that makes the answer
    countable: the worst 5 of 100 are -100..-96, so the 95% VaR is the 5th
    percentile and the 95% CVaR is the mean of everything at or below it.

    VaR and CVaR are reported as POSITIVE LOSSES, the convention every
    published definition uses: "a 95% VaR of 4.2R" means losing 4.2R, not
    gaining it.
    """
    losses = np.arange(-100.0, 0.0)          # -100 ... -1
    var95 = historical_var(losses, 0.95)
    cvar95 = historical_cvar(losses, 0.95)
    assert var95 == pytest.approx(95.05, abs=0.5)
    assert cvar95 > var95
    assert cvar95 == pytest.approx(98.0, abs=1.0)


def test_cvar_takes_the_tail_MASS_and_not_every_day_tied_at_the_cutoff():
    """Expected Shortfall is the mean of the worst tail MASS, not of every
    tied day. This once asserted 80/13 = 6.15R, on the reasoning that
    Expected Shortfall is the mean of every day at or below the VaR cutoff. It is not: it is the mean of
    exactly the worst `1 - level` of the probability MASS, and taking every
    tied day instead sweeps in far more mass than the level asked for.

    3 days at -10R, 10 at -5R, 87 flat. The 95% quantile is -5R, so the tied
    set is 13 days and its mean is 6.15R -- a 13% tail wearing a 5% tail's
    label. The worst 5% of 100 days is 5 days: three at -10R and two at -5R,
    Expected Shortfall (3x10 + 2x5)/5 = 8R.
    """
    series = np.array([-10.0] * 3 + [-5.0] * 10 + [0.0] * 87)
    assert historical_var(series, 0.95) == pytest.approx(5.0)
    assert historical_cvar(series, 0.95) == pytest.approx(8.0)


def test_cvar_is_never_smaller_than_var():
    """CVaR is the mean of the tail beyond VaR, so it cannot be the smaller
    number. If it ever is, a sign or a comparison has flipped."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        x = rng.standard_t(4, 500)
        for level in LEVELS:
            assert historical_cvar(x, level) >= historical_var(x, level) - 1e-9


def test_a_series_of_mostly_flat_days_reports_a_zero_var_and_it_is_real():
    """A daily R series has a large point mass at exactly zero. If fewer than
    5% of days are active, the 95% quantile IS zero, and the honest answer is
    zero rather than the 95th percentile of the active days -- which would be
    a different statistic under the same name."""
    series = np.zeros(1000)
    series[:20] = -5.0
    assert historical_var(series, 0.95) == 0.0
    assert historical_var(series, 0.99) > 0.0


# -- Cornish-Fisher --------------------------------------------------------------

def test_cornish_fisher_reduces_to_the_normal_quantile_with_no_skew_or_kurtosis():
    for p in (0.90, 0.95, 0.99):
        z = normal_z(1 - p)
        assert cornish_fisher_z(z, 0.0, 0.0) == pytest.approx(z)


def test_cornish_fisher_matches_the_published_expansion():
    """Cornish & Fisher (1937), the standard fourth-order form:

        z_cf = z + (z^2 - 1)S/6 + (z^3 - 3z)K/24 - (2z^3 - 5z)S^2/36

    written out here from the published expression rather than read back from
    the module, so a transposed sign or a 24 where a 36 belongs fails.
    """
    for z, s, k in ((-1.6449, -0.5, 2.0), (-2.3263, 0.3, 1.0),
                    (-1.2816, -1.2, 4.0)):
        expected = (z + (z ** 2 - 1) * s / 6
                    + (z ** 3 - 3 * z) * k / 24
                    - (2 * z ** 3 - 5 * z) * s ** 2 / 36)
        assert cornish_fisher_z(z, s, k) == pytest.approx(expected)


def test_negative_skew_pushes_the_left_tail_further_out():
    """The whole point of the adjustment: a left-skewed series has a worse
    5% day than a Gaussian with the same mean and variance."""
    z = normal_z(0.05)
    assert cornish_fisher_z(z, -1.0, 0.0) < z


def test_the_domain_check_accepts_a_normal_series_and_rejects_a_wild_one():
    """The expansion is a polynomial in z, not a distribution: past moderate
    skew and kurtosis its quantile function stops increasing, which means it
    assigns a WORSE loss to a LESS extreme probability. That is the failure
    mode the domain check exists to catch."""
    assert cornish_fisher_in_domain(0.0, 0.0) is True
    assert cornish_fisher_in_domain(-0.3, 0.8) is True
    assert cornish_fisher_in_domain(3.0, 20.0) is False
    assert cornish_fisher_in_domain(0.0, 30.0) is False


def test_out_of_domain_really_is_non_monotone():
    """The domain check is not a taste: at the moments it rejects, the
    quantile function genuinely reverses. Pinned by evaluating it."""
    s, k = 3.0, 20.0
    assert cornish_fisher_in_domain(s, k) is False
    zs = np.linspace(-3.0, 3.0, 400)
    cf = np.array([cornish_fisher_z(z, s, k) for z in zs])
    assert np.any(np.diff(cf) < 0), "rejected moments were monotone after all"

    s2, k2 = -0.3, 0.8
    assert cornish_fisher_in_domain(s2, k2) is True
    cf2 = np.array([cornish_fisher_z(z, s2, k2) for z in zs])
    assert np.all(np.diff(cf2) > 0), "accepted moments were non-monotone"


def test_cornish_fisher_var_is_withheld_out_of_domain_not_silently_returned():
    """Out of range the modified VaR is None, and the caller has to say so.
    Returning a number computed from a non-monotone quantile function would be
    a confident answer from a function that has stopped being one."""
    wild = np.concatenate([np.zeros(400), np.full(6, -80.0),
                          np.full(3, 250.0)])
    assert cornish_fisher_var(wild, 0.95) is None
    tame = np.random.default_rng(5).normal(0.0, 1.0, 5000)
    assert cornish_fisher_var(tame, 0.95) is not None


def test_tail_estimates_names_the_fallback_it_took():
    """When Cornish-Fisher is out of range the row still carries a number --
    the historical one -- and says, in the row, which estimator produced it."""
    wild = np.concatenate([np.zeros(400), np.full(6, -80.0),
                          np.full(3, 250.0)])
    rows = tail_estimates(wild)
    assert rows
    for row in rows:
        assert row["cf_in_domain"] is False
        assert row["cornish_fisher_var"] is None
        assert row["reported_var"] == pytest.approx(row["historical_var"])
        assert row["reported_estimator"] == "historical"


# -- the capability --------------------------------------------------------------

def test_registry_metadata():
    registry = discover()
    assert registry["var_cvar"].stage == "montecarlo"
    assert registry["var_cvar"].category == "validation"


def test_capability_runs_and_emits_no_verdicts(vc_result):
    result, ctx = vc_result
    validate(result)
    assert result["status"] == "pass"
    assert result["verdicts"] == []
    for fname in ("var_cvar.md", "tail_estimates.csv", "result.json",
                  "01_tail.png"):
        assert (_outdir(ctx) / fname).exists(), fname
        assert (_outdir(ctx) / fname).stat().st_size > 0, fname


def test_metrics_carry_every_level_and_the_domain_flag(vc_result):
    result, _ctx = vc_result
    m = result["metrics"]
    for level in LEVELS:
        key = f"{level * 100:g}".replace(".", "_")
        for stat in ("historical_var", "historical_cvar", "reported_var",
                     "reported_estimator"):
            assert f"{stat}_{key}" in m, f"{stat}_{key}"
    assert "cf_in_domain" in m
    assert "skew" in m and "excess_kurtosis" in m
    assert m["var_units"] == "R"


def test_the_note_states_the_expansions_limits_and_the_fallback(vc_result):
    _result, ctx = vc_result
    note = (_outdir(ctx) / "var_cvar.md").read_text(encoding="utf-8")
    for phrase in ("Cornish", "1937", "monotone", "out of range",
                   "historical", "no verdict"):
        assert phrase.lower() in note.lower(), phrase


def test_the_note_says_var_is_not_coherent_and_cvar_is(vc_result):
    """Artzner et al. (1999): VaR is not subadditive, so two books' VaRs do
    not add up and a reader must not treat one as a risk budget. CVaR is
    coherent. Served, because the difference decides how the number may be
    used."""
    _result, ctx = vc_result
    note = (_outdir(ctx) / "var_cvar.md").read_text(encoding="utf-8")
    assert "subadditiv" in note.lower()
    assert "Artzner" in note


def test_reproducible(prereq):
    a = run_capability("var_cvar", dataclasses.replace(
        prereq, timestamp="20260826_100003"))
    b = run_capability("var_cvar", dataclasses.replace(
        prereq, timestamp="20260826_100004"))
    assert a["metrics"] == b["metrics"]


def test_result_json_on_disk_matches(vc_result):
    result, ctx = vc_result
    on_disk = json.loads((_outdir(ctx) / "result.json").read_text(
        encoding="utf-8"))
    assert on_disk == result


# -- IS-only degradation ---------------------------------------------------------

@pytest.fixture(scope="module")
def is_only_ctx(tmp_path_factory):
    """A strategy with a recorded backtest and NO oos stage — the state every
    permitted strategy in this repository is actually in."""
    tmp = tmp_path_factory.mktemp("vc_is")
    sdir = tmp / "ORB_SYN"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(VC_DOC),
                                        encoding="utf-8")
    ctx = make_context(sdir, SyntheticProvider(seed=42),
                       results_root=tmp / "results", root=REPO_ROOT,
                       timestamp="20260826_300000")
    run_capability("backtest", ctx)
    return ctx


def _is_rows(ctx) -> int:
    csv = find_results_csv(ctx.results_root, ctx.strategy, "backtest",
                           ctx.spec_hash)
    return len(pd.read_csv(csv))


def test_runs_on_a_strategy_that_has_no_oos_stage(is_only_ctx):
    ctx = dataclasses.replace(is_only_ctx, timestamp="20260826_300001")
    result = run_capability("var_cvar", ctx)
    validate(result)
    assert result["status"] == "pass"
    assert result["metrics"]["series_window"] == "is_only"
    assert result["metrics"]["has_oos"] is False
    assert result["metrics"]["n_days"] == _is_rows(ctx)
    assert result["metrics"]["n_oos_days"] == 0
    # the statistic itself is still a real one, not a placeholder
    assert result["metrics"]["historical_var_95"] > 0


def test_uses_the_combined_series_when_an_oos_stage_exists(vc_result, prereq):
    result, _ctx = vc_result
    m = result["metrics"]
    assert m["series_window"] == "is_plus_oos"
    assert m["has_oos"] is True
    assert m["n_is_days"] == _is_rows(prereq)
    assert m["n_oos_days"] > 0
    assert m["n_days"] == m["n_is_days"] + m["n_oos_days"]


def test_a_foreign_oos_result_still_refuses_and_does_not_fall_back(
        prereq, tmp_path):
    """Absence and MISMATCH are different facts, and only absence is
    tolerable. A recorded `oos` belonging to another spec must RAISE, not be
    read as "no OOS" and quietly answered from the in-sample window.

    Moving `ctx.spec_hash` alone would be VACUOUS: it makes the BACKTEST bind
    fail first, so `optional_results_csv` is never reached and replacing its
    body with a bare `except ValueError: return None` — the exact mutation
    this exists to catch — would stay green. The tree is forged
    instead, so only the oos result carries a foreign spec_hash and the
    refusal can come from nowhere else.
    """
    root = tmp_path / "forged"
    shutil.copytree(Path(prereq.results_root), root)
    oos_results = list((root / "ORB_SYN" / "oos").glob("*/result.json"))
    assert oos_results, "the fixture recorded no oos result to forge"
    for path in oos_results:
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["spec_hash"] == prereq.spec_hash
        doc["spec_hash"] = "f" * 64
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    # the backtest still binds: proving the refusal below is the OOS one
    assert find_results_csv(root, "ORB_SYN", "backtest", prereq.spec_hash)

    forged = dataclasses.replace(prereq, results_root=root,
                                 timestamp="20260826_300002")
    with pytest.raises(ValueError, match="spec_hash mismatch"):
        run_capability("var_cvar", forged)


def test_the_note_names_the_window_it_used(is_only_ctx, vc_result):
    ctx = dataclasses.replace(is_only_ctx, timestamp="20260826_300003")
    run_capability("var_cvar", ctx)
    is_note = (Path(ctx.results_root) / "ORB_SYN" / "var_cvar" / ctx.timestamp
               / "var_cvar.md").read_text(encoding="utf-8")
    assert "in-sample only" in is_note
    assert "no out-of-sample stage" in is_note.lower()
    assert "propfirm" in is_note and "montecarlo" in is_note

    _result, combined_ctx = vc_result
    combined = (_outdir(combined_ctx) / "var_cvar.md").read_text(
        encoding="utf-8")
    assert "in-sample + out-of-sample" in combined
    assert "in-sample only" not in combined


def test_cvar_averages_exactly_the_worst_one_minus_level_probability_mass():
    """Including EVERY observation tied at the
    VaR cutoff does not compute Expected Shortfall for a discrete
    distribution: it averages whatever mass the ties happen to carry, which
    can be far more than the requested tail.

    The failing case: 100 days, four -1R losses and 96 zeros. The 95%
    VaR is 0, so "at or beyond the cutoff" selects all 100 days and reports
    CVaR = 0.04R. The worst 5% is four losses plus one zero, and its Expected
    Shortfall is (4 x 1 + 1 x 0) / 5 = 0.8R.
    """
    series = np.array([-1.0] * 4 + [0.0] * 96)
    assert historical_var(series, 0.95) == pytest.approx(0.0)
    assert historical_cvar(series, 0.95) == pytest.approx(0.8)


def test_cvar_weights_a_boundary_observation_fractionally():
    """The tail mass n(1-level) need not land on an order statistic. With 10
    observations at 95% the mass is 0.5 of one day, so the Expected Shortfall
    is the worst day alone; with 10 at 75% it is 2.5 days -- the two worst in
    full plus half of the third, divided by 2.5."""
    x = np.array([-10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    assert historical_cvar(x, 0.95) == pytest.approx(10.0)
    assert historical_cvar(x, 0.75) == pytest.approx(
        (10.0 + 8.0 + 0.5 * 6.0) / 2.5)


def _flat_window(n: int = 100) -> SeriesWindow:
    return SeriesWindow(pnl_R=np.zeros(n), n_trades=0, window="is_only",
                        has_oos=False, n_is_days=n, n_oos_days=0,
                        sources=("synthetic",))


def test_a_zero_variance_series_is_unavailable_not_in_range(tmp_path):
    """The domain flag measures MONOTONICITY of
    `z -> z_cf`, which for a zero-variance series is the identity map and so
    passes. Computability is a separate question, and `cornish_fisher_var`
    answers it with None because sigma is 0. A note that printed both facts
    through one flag would contradict itself: the table cell saying "out of
    range" while the paragraph says "in range ... computed and reported".

    Zero variance is neither. It is UNAVAILABLE, with a reason.
    """
    rows = tail_estimates(np.zeros(100))
    assert rows[0]["cf_in_domain"] is True, "the identity map is monotone"
    assert rows[0]["cornish_fisher_var"] is None, "sigma == 0"

    note_path = tmp_path / "n"
    note_path.mkdir()
    _note(note_path, "FLAT", rows, [], 0, _flat_window())
    note = (note_path / "var_cvar.md").read_text(encoding="utf-8")
    assert "expansion is in range" not in note, (
        "a series whose modified VaR was never computed is not 'in range ... "
        "computed and reported'")
    assert "expansion is out of range" not in note
    assert "computed and reported" not in note
    assert "UNAVAILABLE" in note and "zero variance" in note
    # the table cell says the same thing the paragraph does
    assert "unavailable (zero variance)" in note
    assert rows[0]["cf_computable"] is False
    assert rows[0]["cf_unavailable_reason"] == "zero_variance"


def test_out_of_range_is_still_reported_as_out_of_range(tmp_path):
    """The mirror of the zero-variance case: a series with a real variance
    whose `z -> z_cf` reverses is OUT OF RANGE, and the note and the table say
    that and not "unavailable"."""
    wild = np.concatenate([np.zeros(400), np.full(6, -80.0),
                           np.full(3, 250.0)])
    rows = tail_estimates(wild)
    assert rows[0]["cf_computable"] is True
    assert rows[0]["cf_in_domain"] is False
    assert rows[0]["cf_unavailable_reason"] == "not_monotone"

    note_path = tmp_path / "w"
    note_path.mkdir()
    win = SeriesWindow(pnl_R=wild, n_trades=9, window="is_only", has_oos=False,
                       n_is_days=len(wild), n_oos_days=0,
                       sources=("synthetic",))
    _note(note_path, "WILD", rows, [], 9, win)
    note = (note_path / "var_cvar.md").read_text(encoding="utf-8")
    assert "expansion is out of range" in note
    assert "zero variance" not in note
    assert "| out of range |" in note


def test_metrics_carry_computability_beside_the_domain_flag(vc_result):
    """A reader of `result.json` alone must be
    able to tell "the map is monotone" from "a modified VaR exists"."""
    result, _ctx = vc_result
    m = result["metrics"]
    assert "cf_in_domain" in m and "cf_computable" in m
    assert "cf_unavailable_reason" in m
    assert m["cf_unavailable_reason"] in (None, "zero_variance",
                                          "not_monotone")
    if m["cf_unavailable_reason"] is None:
        assert m["cf_in_domain"] is True and m["cf_computable"] is True


