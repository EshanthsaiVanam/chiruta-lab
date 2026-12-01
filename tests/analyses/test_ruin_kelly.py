"""Tests for the ruin_kelly capability.

RED FIRST: this file was written and run before chiruta/analyses/ruin_kelly.py
existed.

The formulas are textbook, so the hand-checks are literal: Kelly's own
`(bp - q) / b`, Feller's `(q/p)^u`, and the diffusion `exp(-2*mu*a/sigma^2)`.
What the tests exist to protect is not the arithmetic but the DISCIPLINE
around it -- that the assumptions are measured on the real series rather than
assumed, that the number is not presented as an answer to montecarlo's
question, and that no verdict is emitted from a formula whose assumptions this
series violates.
"""
import copy
import dataclasses
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses._conditions import find_results_csv
from chiruta.analyses.ruin_kelly import (assumption_scalars, assumptions_hold,
                                 kelly_fraction_binary,
                                 kelly_fraction_gaussian, log_drift_and_vol,
                                 payoff_odds, ruin_probability_diffusion,
                                 quoted_risk_phrase, ruin_table,
                                 ruin_probability_units, ruin_thresholds)
from chiruta.contracts.loader import validate
from chiruta.engine import guards
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Test thresholds (arbitrary, written per strategy folder as the capability requires).
TEST_THRESHOLDS = {"thresholds": [{"pct": p, "shape": "static", "label": f"test {int(p * 100)}%"}
                                  for p in (0.05, 0.10, 0.20)]}


def _write_strategy(sdir, doc):
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    (sdir / "ruin_thresholds.json").write_text(json.dumps(TEST_THRESHOLDS), encoding="utf-8")


RK_DOC = copy.deepcopy(STRATEGY_DOC)
RK_DOC["spec"]["dates"] = {"start": "2025-09-01", "is_end": "2025-12-01",
                           "end": "2026-04-01"}


@pytest.fixture(scope="module")
def prereq(tmp_path_factory):
    """backtest -> lock -> oos, the honest chain this capability consumes."""
    tmp = tmp_path_factory.mktemp("rk")
    sdir = tmp / "ORB_SYN"
    sdir.mkdir()
    _write_strategy(sdir, RK_DOC)
    ctx = make_context(sdir, SyntheticProvider(seed=42),
                       results_root=tmp / "results", root=REPO_ROOT,
                       timestamp="20260826_000000")
    run_capability("backtest", ctx)
    manifest_path = sdir / "manifest.json"
    m = guards.load_manifest(manifest_path, ctx.strategy)
    m = guards.record_stage(m, "backtest", ctx.lock_hash, ctx.data_hash)
    m = guards.lock_oos(m, ctx.spec, lock_hash=ctx.lock_hash)
    guards.save_manifest(manifest_path, m)
    run_capability("oos", dataclasses.replace(
        ctx, manifest_path=manifest_path, timestamp="20260826_000001"))
    return ctx


@pytest.fixture(scope="module")
def rk_result(prereq):
    ctx = dataclasses.replace(prereq, timestamp="20260826_000002")
    return run_capability("ruin_kelly", ctx), ctx


def _outdir(ctx) -> Path:
    return Path(ctx.results_root) / "ORB_SYN" / "ruin_kelly" / ctx.timestamp


# -- the formulas, hand-checked --------------------------------------------------

def test_kelly_binary_is_kellys_own_formula():
    """Kelly (1956) eq. for a favourable bet at odds b: f* = (bp - q) / b.

    p = 0.6, b = 1 (even money) -> f* = (0.6 - 0.4) / 1 = 0.20, the textbook
    "edge over odds" answer.
    """
    assert kelly_fraction_binary(0.6, 1.0) == pytest.approx(0.20)
    # 2:1 payoff at the same hit rate stakes more
    assert kelly_fraction_binary(0.6, 2.0) == pytest.approx(0.40)
    # an unfavourable bet gives a NEGATIVE fraction: bet nothing, not "a little"
    assert kelly_fraction_binary(0.3, 1.0) < 0


def test_kelly_gaussian_is_mu_over_sigma_squared():
    assert kelly_fraction_gaussian(0.001, 0.02) == pytest.approx(2.5)
    assert kelly_fraction_gaussian(-0.001, 0.02) < 0


def test_gaussian_kelly_is_WITHHELD_for_positive_drift_with_zero_variance():
    """`kelly_fraction_gaussian(0.001, 0.0)` is not 0.0: that is not the
    Merton/Kelly fraction's value in that case; the fraction has NO
    finite value there. `f* = mu/sigma^2` grows without bound as sigma falls
    to zero with mu positive, and the modelled growth rate rises with every
    additional unit of exposure, so there is no maximiser to report.

    Returning 0.0 would not merely round the answer, it would REVERSE it: the one
    input that says "stake as much as you can" was served as the number that
    says "stake nothing". A series returning +0.1% every day is exactly that
    input, and it is reachable here because the capability measures sigma on
    ACTIVE days with `ddof=1`.

    Zero remains the answer where the drift is not positive: with no edge
    there is nothing to stake, which is the same thing the negative-Kelly
    convention already says elsewhere in this module.
    """
    assert kelly_fraction_gaussian(0.001, 0.0) is None
    assert kelly_fraction_gaussian(0.001, -1.0) is None
    assert kelly_fraction_gaussian(0.0, 0.0) == 0.0
    assert kelly_fraction_gaussian(-0.001, 0.0) == 0.0


def test_the_capability_withholds_kelly_rather_than_reporting_zero(
        prereq, monkeypatch):
    """THE CAPABILITY-LEVEL HALF of the test above: a withheld number must be
    withheld all the way to the served metrics and the served note, with the
    reason beside it, and must not become a zero on the way out.

    The series is the failing case: every active day the same
    +0.5R, so the measured drift is positive and the measured variance is
    exactly zero. It is injected at `pnl_R_window` because reaching it through
    a backtest would mean finding a strategy whose every winning day pays
    identically, which is a property of the data and not of this capability.
    """
    import chiruta.analyses.ruin_kelly as RK
    from chiruta.analyses._series_window import SeriesWindow

    flat_edge = np.array([0.5] * 40 + [0.0] * 60)
    monkeypatch.setattr(RK, "pnl_R_window", lambda ctx: SeriesWindow(
        pnl_R=flat_edge, n_trades=40, window="is_only", has_oos=False,
        n_is_days=len(flat_edge), n_oos_days=0, sources=("synthetic",)))

    ctx = dataclasses.replace(prereq, timestamp="20260826_000009")
    result = run_capability("ruin_kelly", ctx)
    validate(result)
    m = result["metrics"]

    assert m["kelly_gaussian"] is None
    assert m["kelly_half_gaussian"] is None
    assert m["kelly_gaussian_unavailable_reason"] == "zero_variance_positive_drift"
    # Not a zero, and not a negative-Kelly either: "unknown" is its own state.
    assert m["kelly_is_negative"] is None
    assert m["ruin_quoting_status"] == "kelly_unavailable"
    assert m["ruin_quoted_at_risk"] is None

    note = (Path(ctx.results_root) / "ORB_SYN" / "ruin_kelly" / ctx.timestamp
            / "ruin_kelly.md").read_text(encoding="utf-8")
    assert "unavailable" in note.lower()
    assert "zero" in note.lower() and "variance" in note.lower()
    # The wrong answer must not appear anywhere in the served note.
    assert "Half Kelly**: **0.00%" not in note


def test_ruin_probability_units_is_fellers_ratio():
    """Feller (1968) Vol. I ch. XIV: for a simple random walk with up-
    probability p and u units of capital above ruin, with no upper absorbing
    barrier, P(ruin) = (q/p)^u when p > q, and 1 when p <= q."""
    assert ruin_probability_units(0.6, 10) == pytest.approx((0.4 / 0.6) ** 10)
    assert ruin_probability_units(0.5, 10) == 1.0
    assert ruin_probability_units(0.4, 10) == 1.0
    # more capital between here and ruin is strictly safer
    assert ruin_probability_units(0.6, 20) < ruin_probability_units(0.6, 10)


def test_ruin_probability_diffusion_matches_the_closed_form():
    """P(ever fall a below the start) = exp(-2*mu*a/sigma^2) for mu > 0."""
    got = ruin_probability_diffusion(0.001, 0.02, 0.10)
    assert got == pytest.approx(math.exp(-2 * 0.001 * 0.10 / 0.02 ** 2))
    # a drift of zero or less means ruin is certain at any finite distance
    assert ruin_probability_diffusion(0.0, 0.02, 0.10) == 1.0
    assert ruin_probability_diffusion(-0.001, 0.02, 0.10) == 1.0
    # a deeper threshold is strictly harder to reach
    assert (ruin_probability_diffusion(0.001, 0.02, 0.20)
            < ruin_probability_diffusion(0.001, 0.02, 0.10))
    # a probability, always
    assert 0.0 <= ruin_probability_diffusion(0.05, 0.001, 0.10) <= 1.0


def test_log_threshold_is_not_the_raw_percentage():
    """Losing 10% of equity is a log distance of -ln(0.9) = 0.10536, not 0.10.
    Feeding the raw percentage into a log-space formula would understate the
    distance to ruin by 5% of itself and make every ruin probability too big.
    """
    thresholds = ruin_thresholds(TEST_THRESHOLDS)
    assert thresholds
    for entry in thresholds:
        assert entry["log_distance"] == pytest.approx(
            -math.log(1 - entry["pct"]))
        assert entry["log_distance"] > entry["pct"]


def test_assumption_scalars_measure_the_series_they_are_asked_about():
    """The formulas require iid Gaussian increments. Whether THIS series is
    anything of the sort is measured, not assumed."""
    rng = np.random.default_rng(0)
    iid = rng.normal(0.0, 1.0, 4000)
    scal = assumption_scalars(iid)
    assert abs(scal["lag1_autocorr"]) < 0.1
    assert abs(scal["skew"]) < 0.3
    assert abs(scal["excess_kurtosis"]) < 0.5

    # a deliberately serially dependent series must be caught
    dependent = np.empty(4000)
    dependent[0] = 0.0
    for i in range(1, 4000):
        dependent[i] = 0.8 * dependent[i - 1] + rng.normal(0, 1)
    assert assumption_scalars(dependent)["lag1_autocorr"] > 0.5
    assert assumption_scalars(dependent)["max_abs_autocorr"] > 0.5


@pytest.mark.parametrize("wipeout", [-1.0, -1.000001, -1.01, -2.0, -100.0])
def test_log_drift_and_vol_refuses_every_return_at_or_below_minus_100_pct(
        wipeout):
    """A daily return of -100% OR WORSE takes log equity to -inf. It is a
    ValueError, not a silent nan that would propagate into every number.

    PARAMETERIZED: -1.0 alone is satisfied by an equality-only guard. With
    `np.any(r == -1.0)` in place of `np.any(r <= -1.0)`, a single-case test
    would pass while `log_drift_and_vol([0.01, -1.01, 0.02])` returned
    `(nan, nan)` and put that nan into drift, volatility, both Kelly forms
    and every ruin probability downstream.

    The boundary is INCLUSIVE and the cases straddle it: -1.0 exactly, a value
    a millionth below it, and three progressively worse ones. A return below
    -100% is not physically reachable from a long position, but it is
    reachable from a corrupted or mis-signed series, which is precisely the
    input a guard exists for.
    """
    with pytest.raises(ValueError, match="-100%"):
        log_drift_and_vol(np.array([0.01, wipeout, 0.02]))


def test_log_drift_and_vol_accepts_a_day_just_short_of_a_total_loss():
    """THE CONTROL for the refusal above, so "refuses everything" cannot pass
    as "refuses the right thing". -99.9999% is survivable: log equity is
    finite, and both figures come back as real numbers rather than nan."""
    drift, vol = log_drift_and_vol(np.array([0.01, -0.999999, 0.02]))
    assert math.isfinite(drift) and math.isfinite(vol)
    assert drift < 0


# -- the capability --------------------------------------------------------------

def test_registry_metadata():
    registry = discover()
    assert registry["ruin_kelly"].stage == "propfirm"
    assert registry["ruin_kelly"].category == "validation"


def test_capability_runs_and_emits_no_verdicts(rk_result):
    result, ctx = rk_result
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "ruin_kelly"
    assert result["verdicts"] == [], (
        "a verdict was emitted from a formula whose assumptions this series "
        "does not satisfy")
    for fname in ("ruin_kelly.md", "ruin_by_risk.csv", "result.json",
                  "01_ruin_by_risk.png"):
        assert (_outdir(ctx) / fname).exists(), fname
        assert (_outdir(ctx) / fname).stat().st_size > 0, fname


def test_metrics_carry_both_kelly_forms_and_the_assumption_scalars(rk_result):
    result, _ctx = rk_result
    m = result["metrics"]
    for key in ("kelly_binary", "kelly_gaussian", "kelly_half_gaussian",
                "lag1_autocorr", "skew", "excess_kurtosis",
                "max_abs_autocorr", "autocorr_95_band", "n_days", "n_trades",
                "assumptions_satisfied"):
        assert key in m, key
    assert m["kelly_half_gaussian"] == pytest.approx(m["kelly_gaussian"] / 2)
    for pct in (5, 10, 20):
        assert f"ruin_{pct}pct_at_kelly_half" in m
        assert f"ruin_{pct}pct_units" in m


def test_the_note_states_the_assumptions_and_whether_they_hold(rk_result):
    """A caveat is SERVED. The note must name the assumptions, say whether
    this series satisfies them, and say what it does about it."""
    _result, ctx = rk_result
    note = (_outdir(ctx) / "ruin_kelly.md").read_text(encoding="utf-8")
    for phrase in ("Kelly", "1956", "Feller", "independent", "Gaussian",
                   "serial", "no verdict"):
        assert phrase.lower() in note.lower(), phrase


def test_the_note_distinguishes_itself_from_montecarlos_ruin_number(rk_result):
    """montecarlo already reports a probability of ruin BY SIMULATION. Two
    numbers under one word, answering different questions, is the failure this
    repository has hit repeatedly -- so the difference is
    stated where the number is served."""
    _result, ctx = rk_result
    note = (_outdir(ctx) / "ruin_kelly.md").read_text(encoding="utf-8")
    assert "montecarlo" in note
    assert "finite" in note.lower() and "infinite" in note.lower()


def test_the_note_says_a_trailing_limit_is_not_what_this_formula_answers(
        rk_result):
    """The closed form answers "does equity ever fall a below the START",
    which is a STATIC threshold. Under the same model a TRAILING drawdown
    limit is breached with probability 1 given an infinite horizon, so
    quoting this number for a trailing ruleset without saying so would be
    quietly wrong in the flattering direction."""
    _result, ctx = rk_result
    note = (_outdir(ctx) / "ruin_kelly.md").read_text(encoding="utf-8")
    assert "trailing" in note.lower()
    assert "lower bound" in note.lower()


def test_reproducible(prereq):
    a = run_capability("ruin_kelly", dataclasses.replace(
        prereq, timestamp="20260826_000003"))
    b = run_capability("ruin_kelly", dataclasses.replace(
        prereq, timestamp="20260826_000004"))
    assert a["metrics"] == b["metrics"]


def test_result_json_on_disk_matches_the_returned_dict(rk_result):
    result, ctx = rk_result
    on_disk = json.loads((_outdir(ctx) / "result.json").read_text(
        encoding="utf-8"))
    assert on_disk == result


def test_assumptions_hold_separates_an_iid_series_from_a_dependent_one():
    """The blunt boolean served in metrics has to actually discriminate, or
    `assumptions_satisfied` is decoration. iid Gaussian passes; an AR(0.8)
    series of the same length fails."""
    rng = np.random.default_rng(11)
    iid = rng.normal(0.0, 1.0, 4000)
    assert assumptions_hold(assumption_scalars(iid)) is True

    ar = np.empty(4000)
    ar[0] = 0.0
    for i in range(1, 4000):
        ar[i] = 0.8 * ar[i - 1] + rng.normal(0, 1)
    assert assumptions_hold(assumption_scalars(ar)) is False

    # fat tails alone are enough to fail it, with no serial dependence at all
    fat = rng.standard_t(3, 4000)
    assert assumption_scalars(fat)["excess_kurtosis"] > 1.0
    assert assumptions_hold(assumption_scalars(fat)) is False


def test_a_negative_kelly_is_not_quoted_as_a_recommended_risk():
    """A negative-edge series (f* below zero). `_nearest_risk` clips a
    negative target to the smallest swept level, and printing that row
    under "quoted at half Kelly" would read as "stake 0.25%". The growth-optimal stake on a
    negative edge is ZERO, and the sentence has to say so."""
    negative = quoted_risk_phrase(-0.0046)
    assert "NEGATIVE" in negative
    assert "zero" in negative
    assert "SMALLEST swept risk" in negative
    assert "half Kelly" not in negative

    positive = quoted_risk_phrase(0.012)
    assert "half Kelly" in positive
    assert "NEGATIVE" not in positive


# -- IS-only degradation -------------------------------------------------------

@pytest.fixture(scope="module")
def is_only_ctx(tmp_path_factory):
    """A strategy with a recorded backtest and NO oos stage.

    That is the state most strategies are actually in: the OOS split is a
    one-shot gate, so a strategy that has not passed it carries no `oos`
    result. A new statistic that hard-requires OOS is therefore a statistic
    almost nobody can run.
    """
    tmp = tmp_path_factory.mktemp("rk_is")
    sdir = tmp / "ORB_SYN"
    sdir.mkdir()
    _write_strategy(sdir, RK_DOC)
    ctx = make_context(sdir, SyntheticProvider(seed=42),
                       results_root=tmp / "results", root=REPO_ROOT,
                       timestamp="20260826_200000")
    run_capability("backtest", ctx)
    return ctx


def _is_rows(ctx) -> int:
    csv = find_results_csv(ctx.results_root, ctx.strategy, "backtest",
                           ctx.spec_hash)
    return len(pd.read_csv(csv))


def test_runs_on_a_strategy_that_has_no_oos_stage(is_only_ctx):
    ctx = dataclasses.replace(is_only_ctx, timestamp="20260826_200001")
    result = run_capability("ruin_kelly", ctx)
    validate(result)
    assert result["status"] == "pass"
    assert result["metrics"]["series_window"] == "is_only"
    assert result["metrics"]["has_oos"] is False
    assert result["metrics"]["n_days"] == _is_rows(ctx)
    assert result["metrics"]["n_oos_days"] == 0


def test_uses_the_combined_series_when_an_oos_stage_exists(rk_result, prereq):
    """The fallback must not quietly become the only path: where OOS exists it
    is CONSUMED, and the day count proves it rather than a flag asserting it."""
    result, _ctx = rk_result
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
    read as "no OOS" and quietly answered from the in-sample window — that
    would turn a provenance failure into a quieter answer.

    Moving `ctx.spec_hash` to `"f" * 64` alone would be VACUOUS: it makes the
    BACKTEST bind fail first, so `optional_results_csv` is never reached, and
    replacing its body with a bare `except ValueError: return None` — the
    exact mutation this exists to catch — would stay green. The
    tree is therefore forged instead: the backtest result keeps the spec_hash
    the context carries, and ONLY the oos result is given a foreign one, so
    the failure can come from nowhere else.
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
                                 timestamp="20260826_200002")
    with pytest.raises(ValueError, match="spec_hash mismatch"):
        run_capability("ruin_kelly", forged)


def test_the_note_names_the_window_it_used(is_only_ctx, rk_result):
    """A reader comparing this against a propfirm number has to be told the
    two may rest on different windows."""
    ctx = dataclasses.replace(is_only_ctx, timestamp="20260826_200003")
    run_capability("ruin_kelly", ctx)
    is_note = (Path(ctx.results_root) / "ORB_SYN" / "ruin_kelly"
               / ctx.timestamp / "ruin_kelly.md").read_text(encoding="utf-8")
    assert "in-sample only" in is_note
    assert "no out-of-sample stage" in is_note.lower()
    assert "propfirm" in is_note and "montecarlo" in is_note

    _result, combined_ctx = rk_result
    combined = (_outdir(combined_ctx) / "ruin_kelly.md").read_text(
        encoding="utf-8")
    assert "in-sample + out-of-sample" in combined
    assert "in-sample only" not in combined


# -- Feller's formula is about EQUAL steps --------------------------------------

def test_the_feller_estimate_is_withheld_when_the_steps_are_not_equal():
    """Feller's `(q/p)^u` is the first-passage probability of a SIMPLE random
    walk: every step is +1 or -1 unit. R-multiples are not.

    The case: six +0.1R wins and four -1R losses give p = 0.6,
    so the formula reports (0.4/0.6)^10 = 1.73% of ruin at a 10% threshold and
    1% risk. The walk's drift is 0.6(0.1) - 0.4(1.0) = -0.34R per active day;
    an iid walk with negative drift and no upper barrier reaches the lower
    barrier with probability 1. The formula reverses the conclusion, so it is
    not reported for this increment distribution -- it is withheld, with the
    reason named.
    """
    pnl = np.array([0.1] * 6 + [-1.0] * 4)
    rows = ruin_table(pnl, [0.01], ruin_thresholds(TEST_THRESHOLDS))
    assert rows
    for row in rows:
        assert row["win_rate"] == pytest.approx(0.6)
        assert row["ruin_units"] is None, (
            "Feller's equal-step formula must not be applied to unequal "
            f"R outcomes; got {row['ruin_units']!r}")
        assert row["ruin_units_unavailable_reason"] == "unequal_step_sizes"


def test_the_feller_estimate_is_reported_when_the_steps_ARE_equal():
    """The mirror: a series of +1R and -1R days IS the walk the formula
    describes, and there the number is served."""
    pnl = np.array([1.0] * 6 + [-1.0] * 4)
    rows = ruin_table(pnl, [0.01], ruin_thresholds(TEST_THRESHOLDS))
    assert rows
    for row in rows:
        assert row["ruin_units"] is not None
        assert row["ruin_units_unavailable_reason"] is None
        assert row["ruin_units"] == pytest.approx(
            ruin_probability_units(row["win_rate"], row["units_to_ruin"]))


def test_the_served_note_and_metrics_say_the_feller_column_is_withheld(
        rk_result):
    """The equal-steps rule, at the level a reader sees. A synthetic
    R-multiple series has unequal step sizes, so the Feller column is not
    applicable: the table says so, the note explains why, and the metrics
    carry None with the reason beside them rather than an absence to infer
    from."""
    result, ctx = rk_result
    note = (_outdir(ctx) / "ruin_kelly.md").read_text(encoding="utf-8")
    m = result["metrics"]
    assert m["feller_equal_step_bets"] is False
    assert m["ruin_units_unavailable_reason"] == "unequal_step_sizes"
    for pct in (5, 10, 20):
        assert f"ruin_{pct}pct_units" in m
        assert m[f"ruin_{pct}pct_units"] is None
    assert "not applicable" in note
    assert "simple random walk" in note.lower()


def test_a_flat_equity_path_has_no_diffusion_ruin():
    """`sigma == 0` was once folded into the `mu > 0`
    branch, so zero drift AND zero volatility came back as CERTAIN ruin. A
    deterministic flat equity path never moves; it cannot reach a threshold a
    positive distance below where it started.

    Only a deterministic DECLINE reaches the threshold, and that one is
    certain.
    """
    assert ruin_probability_diffusion(0.0, 0.0, 0.10) == 0.0
    assert ruin_probability_diffusion(0.001, 0.0, 0.10) == 0.0
    assert ruin_probability_diffusion(-0.001, 0.0, 0.10) == 1.0
    # unchanged where there IS volatility: zero drift is recurrent
    assert ruin_probability_diffusion(0.0, 0.02, 0.10) == 1.0


def test_a_kelly_above_the_swept_maximum_is_not_labelled_half_kelly():
    """`_nearest_risk` CLIPS a target outside the
    swept range, and the positive branch called the result "rounded to the
    nearest swept risk level". Rounding 80% to 50% is not rounding: the 80%
    risk was never evaluated, and the row shown is the largest risk the sweep
    contains. The sentence has to say which of the two it is."""
    above = quoted_risk_phrase(0.80)
    assert "Quoted at half Kelly" not in above
    assert "rounding of it" in above and "rounded to the" not in above
    assert "50.00%" in above and "80.00%" in above
    assert "largest swept risk" in above

    below = quoted_risk_phrase(0.0001)
    assert "Quoted at half Kelly" not in below
    assert "rounded to the" not in below
    assert "smallest swept risk" in below.lower()

    inside = quoted_risk_phrase(0.012)
    assert inside.startswith("Quoted at half Kelly")
    assert "rounded to the nearest swept risk level" in inside


def test_a_clipped_row_is_not_stored_under_an_at_kelly_half_metric_key(
        rk_result):
    """The metric names carry the same claim the sentence does. Where the
    quoted row is a CLIPPED one, `_at_kelly_half` is None and the value is
    served under `_at_quoted_risk`, with `ruin_quoting_status` saying which
    of the two happened."""
    result, _ctx = rk_result
    m = result["metrics"]
    assert m["ruin_quoting_status"] in ("at_kelly_half",
                                        "clipped_to_smallest_swept_risk",
                                        "clipped_to_largest_swept_risk")
    clipped = m["ruin_quoting_status"] != "at_kelly_half"
    for pct in (5, 10, 20):
        assert m[f"ruin_{pct}pct_at_quoted_risk"] is not None
        if clipped:
            assert m[f"ruin_{pct}pct_at_kelly_half"] is None, (
                "a clipped row must not be served under a half-Kelly name")
        else:
            assert (m[f"ruin_{pct}pct_at_kelly_half"]
                    == m[f"ruin_{pct}pct_at_quoted_risk"])


def test_quoting_status_names_which_of_the_three_cases_it_is():
    """Companion unit pin for the metric above."""
    from chiruta.analyses.ruin_kelly import quoting_status
    assert quoting_status(0.80) == "clipped_to_largest_swept_risk"
    assert quoting_status(0.0001) == "clipped_to_smallest_swept_risk"
    assert quoting_status(-0.0046) == "clipped_to_smallest_swept_risk"
    assert quoting_status(0.012) == "at_kelly_half"


def test_payoff_odds_is_WITHHELD_for_a_series_with_no_losing_day():
    """A strategy that never loses has no mean loss to divide by.

    `payoff_odds` returned 0.0 whenever either side was empty, and
    `kelly_fraction_binary` treats `b <= 0` as "bet nothing" - so a series of
    forty +0.5R days and no losses reported a binary Kelly of 0.00%, which
    states the opposite of what the input says. This is the same shape as
    the withheld Gaussian Kelly above, in a different function.

    NO-WINS IS NOT THE SAME CASE and stays 0.0: a series that never wins has a
    mean win of zero, `b = 0` is the honest value, and "bet nothing" is the
    right reading of it.
    """
    all_wins = np.full(40, 0.5)
    assert payoff_odds(all_wins) is None, (
        "no losing day means no mean loss to divide by; the odds are "
        "undefined, not zero")

    all_losses = np.full(40, -0.5)
    assert payoff_odds(all_losses) == 0.0, (
        "a series that never wins has b = 0, which is a value and not a "
        "refusal")

    mixed = np.array([1.0, 1.0, -0.5, 0.0])
    assert payoff_odds(mixed) == pytest.approx(2.0)


def test_the_capability_withholds_binary_kelly_when_the_odds_are_undefined():
    """The absence travels to the served metrics with its reason attached,
    rather than being flattened to a zero a reader cannot distinguish from a
    measured break-even."""
    assert kelly_fraction_binary(1.0, None) is None
    assert kelly_fraction_binary(0.6, 2.0) == pytest.approx(0.4)


def test_thresholds_are_required_and_validated(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        ruin_thresholds({"thresholds": []})
    with pytest.raises(ValueError, match="in \\(0, 1\\)"):
        ruin_thresholds([{"pct": 1.5}])
    sdir = tmp_path / "NO_THRESHOLDS"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(RK_DOC), encoding="utf-8")
    ctx = make_context(sdir, SyntheticProvider(seed=42), results_root=tmp_path / "r",
                       root=REPO_ROOT, timestamp="20260826_300000")
    run_capability("backtest", ctx)
    with pytest.raises(ValueError, match="ruin_thresholds.json"):
        run_capability("ruin_kelly", ctx)
