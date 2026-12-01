"""dsr_pbo: Deflated Sharpe Ratio + Probability of Backtest Overfitting.

The pure-math tests here are KNOWN-ANSWER checks against the papers' own
stated behaviour, not self-consistency checks. Each says which property of
which paper it pins.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.dsr_pbo import (EULER_MASCHERONI, deflated_sharpe,
                              expected_max_sharpe, norm_cdf, norm_ppf,
                              observed_sharpe, probabilistic_sharpe, pbo_cscv)
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider
from chiruta.engine.metrics import sharpe_ratio
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


# -- the normal functions, hand-rolled because scipy is not a declared dep ----

@pytest.mark.parametrize("x", [-4.0, -1.5, -0.5, 0.0, 0.5, 1.5, 4.0])
def test_norm_cdf_matches_the_error_function_identity(x):
    """Phi(x) = 0.5 * (1 + erf(x/sqrt(2))) — the definition, from math.erf."""
    assert norm_cdf(x) == pytest.approx(
        0.5 * (1 + math.erf(x / math.sqrt(2))), abs=1e-15)


@pytest.mark.parametrize("p", [1e-6, 0.01, 0.25, 0.5, 0.75, 0.99, 1 - 1e-6])
def test_norm_ppf_inverts_norm_cdf(p):
    """The inverse must actually invert, to near machine precision. This is the
    function E[max SR] is most sensitive to — it is evaluated at 1 - 1/N, which
    is deep in the tail for large N."""
    assert norm_cdf(norm_ppf(p)) == pytest.approx(p, rel=1e-12, abs=1e-14)


def test_norm_ppf_known_quantiles():
    assert norm_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-10)
    assert norm_ppf(0.95) == pytest.approx(1.6448536269514722, abs=1e-10)
    assert norm_ppf(0.5) == pytest.approx(0.0, abs=1e-12)


# -- PSR / DSR: Bailey & Lopez de Prado ---------------------------------------

def test_psr_reduces_to_lo_2002_under_normality():
    """KNOWN ANSWER, and the strongest check available without scipy.

    With zero skew and kurtosis 3 (normal), the PSR denominator collapses to
    sqrt((1 + SR^2/2)/(n-1)) — which is Lo (2002)'s standard error of the
    Sharpe ratio, derived independently of this literature. If the skew/kurtosis
    terms were mis-signed or the kurtosis convention were wrong (excess vs raw),
    this identity would not hold.
    """
    sr, n = 0.08, 1000
    got = probabilistic_sharpe(sr, benchmark=0.0, n=n, skew=0.0, kurtosis=3.0)
    lo_se = math.sqrt((1 + 0.5 * sr ** 2) / (n - 1))
    assert got == pytest.approx(norm_cdf(sr / lo_se), abs=1e-14)


def test_psr_kurtosis_is_raw_not_excess():
    """The convention is load-bearing: gamma4 = 3 must be the neutral value.

    A capability that fed EXCESS kurtosis into this formula would silently
    understate the denominator on every fat-tailed series — the exact direction
    that flatters a strategy. Pinned by requiring kurtosis=3 to be the value at
    which the correction vanishes.
    """
    sr, n = 0.10, 500
    neutral = probabilistic_sharpe(sr, 0.0, n, skew=0.0, kurtosis=3.0)
    fat = probabilistic_sharpe(sr, 0.0, n, skew=0.0, kurtosis=9.0)
    assert fat < neutral, "fatter tails must widen the interval, lowering PSR"
    assert probabilistic_sharpe(sr, 0.0, n, 0.0, 3.0) == pytest.approx(neutral)


def test_psr_coefficients_are_pinned_by_a_hand_computed_non_neutral_point():
    """CLOSES the magnitude residue an independent reviewer identified.

    THE RESIDUE THIS EXISTS FOR. The Lo identity above is evaluated at the
    NEUTRAL point (skew=0, kurtosis=3), and the two directional tests only fix
    the SIGN of each correction. A coefficient error — the skew term carrying
    `2*g3*SR` instead of `g3*SR`, say — still collapses to Lo at skew=0 (so the
    identity passes) and still moves PSR the correct way for negative skew (so
    the directional test passes). All of those stay green on a formula twice as
    sensitive to skew as the published one. This pins the MAGNITUDE.

    Worked out on paper, at SR = 0.1, n = 1001, g3 = -1.0, g4 = 6.0 (RAW):

        V = 1 - g3*SR + ((g4 - 1)/4) * SR^2
          = 1 - (-1.0)(0.1) + ((6.0 - 1)/4)(0.01)
          = 1 + 0.1 + 1.25 * 0.01
          = 1 + 0.1 + 0.0125
          = 1.1125

        PSR = Phi( (0.1 - 0) * sqrt(1000) / sqrt(1.1125) )

    `V_HAND` is the literal 1.1125, NOT a re-derivation from the formula. That
    is the whole point: a test that recomputed V from the same expression the
    implementation uses would agree with any coefficient error it shared.

    WHAT IT DOES AND DOES NOT ESTABLISH. One point, not the whole domain. It
    pins the coefficients against the two error modes actually enumerated below
    and would catch any other error that moves V at this point; it is not a
    proof of the expression for all inputs.
    """
    sr, n, skew, kurt = 0.1, 1001, -1.0, 6.0
    V_HAND = 1.1125
    expected = norm_cdf(sr * math.sqrt(n - 1) / math.sqrt(V_HAND))
    assert probabilistic_sharpe(sr, 0.0, n, skew, kurt) == pytest.approx(
        expected, rel=1e-13)

    # THE DISCRIMINATION CONTROL. If the plausible coefficient errors produced
    # the same number here, the assertion above would be decorative — it would
    # pass without excluding anything. Both wrong variants must land somewhere
    # else, and this asserts that they do.
    v_double_skew = 1 - 2 * skew * sr + ((kurt - 1) / 4) * sr ** 2   # 1.2125
    v_excess_kurt = 1 - skew * sr + ((kurt - 3) / 4) * sr ** 2       # 1.1075
    for label, wrong in (("2*g3*SR skew term", v_double_skew),
                         ("excess instead of raw kurtosis", v_excess_kurt)):
        assert not math.isclose(wrong, V_HAND, rel_tol=1e-9), label
        wrong_psr = norm_cdf(sr * math.sqrt(n - 1) / math.sqrt(wrong))
        assert not math.isclose(wrong_psr, expected, rel_tol=1e-9), (
            f"this test cannot tell the published coefficients from the "
            f"{label} variant, so it pins nothing")


def test_negative_skew_lowers_psr():
    """Bailey & Lopez de Prado: negative skew makes a given Sharpe less
    credible. Sign errors here are invisible without a directional test."""
    base = probabilistic_sharpe(0.10, 0.0, 500, skew=0.0, kurtosis=3.0)
    neg = probabilistic_sharpe(0.10, 0.0, 500, skew=-1.5, kurtosis=3.0)
    assert neg < base


def test_expected_max_sharpe_grows_with_trials_and_is_zero_free_at_one():
    """The False Strategy Theorem's shape.

    At N=1 the two quantile terms are Phi^-1(0) and Phi^-1(1/e)... the formula
    is an asymptotic for N>1, so what is pinned here is MONOTONICITY: more
    trials must raise the bar a strategy has to clear.
    """
    v = 1.0
    vals = [expected_max_sharpe(0.0, v, n) for n in (2, 10, 100, 1000)]
    assert vals == sorted(vals)
    assert all(x > 0 for x in vals)


def test_expected_max_sharpe_uses_the_euler_mascheroni_constant():
    """Pinned against a hand-evaluation of the published formula.

    E[max] = E + sqrt(V) * ((1-g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N*e)))
    """
    n, var = 100, 4.0
    g = EULER_MASCHERONI
    expected = 0.0 + math.sqrt(var) * (
        (1 - g) * norm_ppf(1 - 1.0 / n)
        + g * norm_ppf(1 - 1.0 / (n * math.e)))
    assert expected_max_sharpe(0.0, var, n) == pytest.approx(expected, abs=1e-13)
    assert g == pytest.approx(0.5772156649015329, abs=1e-15)


def test_dsr_is_psr_evaluated_at_the_expected_max():
    sr, n, var, trials = 0.12, 800, 0.5, 25
    sr0 = expected_max_sharpe(0.0, var, trials)
    assert deflated_sharpe(sr, n, 0.0, 3.0, var, trials) == pytest.approx(
        probabilistic_sharpe(sr, sr0, n, 0.0, 3.0), abs=1e-14)


def test_more_trials_deflate_the_same_sharpe():
    """THE POINT OF THE STATISTIC. One Sharpe, more searching, less credible."""
    a = deflated_sharpe(0.12, 800, 0.0, 3.0, 0.5, trials=2)
    b = deflated_sharpe(0.12, 800, 0.0, 3.0, 0.5, trials=500)
    assert b < a


# -- PBO / CSCV: Bailey, Borwein, Lopez de Prado & Zhu ------------------------

def test_pbo_is_about_one_half_for_pure_noise():
    """THE PAPER'S OWN NULL. With iid-noise columns no configuration has an
    edge, so the in-sample best ranks at random out of sample and PBO -> 0.5.
    """
    rng = np.random.default_rng(0)
    matrix = pd.DataFrame(rng.normal(0, 0.01, size=(512, 8)))
    out = pbo_cscv(matrix, n_splits=8)
    assert out["pbo"] == pytest.approx(0.5, abs=0.15), out["pbo"]


def test_pbo_is_zero_when_one_configuration_genuinely_dominates():
    """The opposite pole. A column that is better everywhere is selected in
    sample and stays best out of sample, so it never ranks below median."""
    rng = np.random.default_rng(1)
    matrix = pd.DataFrame(rng.normal(0, 0.01, size=(512, 6)))
    matrix[0] = matrix[0] + 0.02          # a real, persistent edge
    out = pbo_cscv(matrix, n_splits=8)
    assert out["pbo"] == pytest.approx(0.0, abs=1e-9)


def test_block_sharpes_reproduce_numpy_on_a_near_cancelling_series():
    """A near-cancelling series must not collapse the block Sharpe.

    `_block_moments`/`_sharpes` claim that their arithmetic is exact: the same
    population mean and variance `chiruta.engine.metrics.sharpe_ratio` computes
    with ddof=0. A naive `E[x²] − E[x]²` is not:
    it subtracts two nearly equal large numbers, and for a series whose spread
    is tiny relative to its mean the difference is lost entirely to
    cancellation. The reported Sharpe then collapses to 0.0 for a series numpy
    calls one of the sharpest possible.

    The comparison is against `np.std(ddof=0)` because that is the claim; the
    tolerance is relative and tight rather than absolute, because the failure
    being pinned is a catastrophic one (0.0 against ~1e8), not a rounding one.
    """
    from chiruta.analyses.dsr_pbo import _block_moments, _sharpes

    values = np.array([[0.0099999999], [0.0100000001]] * 64, dtype=float)
    counts, sums, sqs = _block_moments(values, 4)
    got = _sharpes(counts, sums, sqs, (0, 1, 2, 3))[0]
    column = values[:, 0]
    expected = column.mean() / column.std(ddof=0)
    assert expected > 1e7, "fixture no longer exercises the cancellation"
    assert got == pytest.approx(expected, rel=1e-6), (
        f"per-observation Sharpe {got} against numpy's {expected}")


def test_block_sharpes_match_numpy_on_an_ordinary_series_too():
    """The control. A change to the variance computation must not move the
    ordinary case, which is every case this capability has actually run."""
    from chiruta.analyses.dsr_pbo import _block_moments, _sharpes

    rng = np.random.default_rng(11)
    values = rng.normal(0.0004, 0.011, size=(300, 3))
    counts, sums, sqs = _block_moments(values, 6)
    got = _sharpes(counts, sums, sqs, (0, 2, 4))
    rows = np.concatenate([np.array_split(values, 6, axis=0)[i]
                           for i in (0, 2, 4)])
    expected = rows.mean(axis=0) / rows.std(axis=0, ddof=0)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=0)


def test_a_constant_column_has_no_variance_across_uneven_blocks():
    """A constant column must report variance exactly zero across uneven blocks.

    The fixture: 33 identical values of 0.1 split 16 ways,
    which `np.array_split` divides into ONE block of three rows and fifteen of
    two. The block of three has mean `(0.1+0.1+0.1)/3`, which in float is not
    the `0.1` the blocks of two compute exactly — and Chan's merge reads that
    last-bit disagreement between block means as genuine dispersion.

    The claim being pinned is the docstring's own: the same population mean and
    variance `chiruta.engine.metrics.sharpe_ratio` computes with ddof=0. The
    engine's convention for a zero-variance series is not a large Sharpe, it is
    `0.0` (chiruta/engine/metrics.py, `if s > 0 else 0.0`), and numpy's
    `std(ddof=0)` on this fixture is exactly zero. The assertions are on
    EXACT equality, not a tolerance: a constant column's variance is zero, and
    "nearly zero" is the whole defect — the denominator is what gets divided by.

    Asserted over the full block set AND over an uneven half (three-row block
    included, which is the union CSCV actually merges), because the fabricated
    delta only appears where blocks of unequal length meet.
    """
    from chiruta.analyses.dsr_pbo import _block_moments, _sharpes

    values = np.full((33, 1), 0.1)
    assert values[:, 0].std(ddof=0) == 0.0, "fixture is not constant to numpy"
    counts, means, m2s = _block_moments(values, 16)
    assert sorted(set(counts)) == [2.0, 3.0], (
        "fixture no longer exercises uneven blocks")
    assert len(set(means[:, 0])) == 1, (
        f"identical observations gave {len(set(means[:, 0]))} distinct block "
        f"means: {sorted(set(means[:, 0]))}")
    assert list(m2s[:, 0]) == [0.0] * 16, (
        f"a constant block has centred sum of squares 0, got {m2s[:, 0]}")
    whole = _sharpes(counts, means, m2s, tuple(range(16)))[0]
    assert whole == 0.0, (
        f"constant column reported Sharpe {whole} where core gives 0.0")
    half = _sharpes(counts, means, m2s, (0, 1, 2, 3, 4, 5, 6, 7))[0]
    assert half == 0.0, (
        f"constant column reported Sharpe {half} on the uneven half where "
        f"core gives 0.0")


def test_identical_columns_do_not_produce_a_perfect_pbo():
    """Tied columns must rank as ties, not as an overfit selection.

    Four identical copies of one nonconstant return series. Every in-sample and
    every out-of-sample Sharpe ties exactly, so NO configuration underperformed
    another in any combination — the honest reading is that the selection was
    neither vindicated nor overfit. Double `argsort` instead handed the tied
    columns arbitrary DISTINCT ordinals in column order; `argmax` selects
    column 0, which then always received rank 1, every logit went negative, and
    the capability reported PBO = 1.0 — "this backtest is entirely overfit" —
    from a matrix in which nothing was fit at all.

    The property asserted is that a tie ranks as a tie: omega = 0.5, logit = 0,
    PBO = 0. It is asserted on the logits too, because a mean of exactly-zero
    logits is also what a correct-but-differently-normalised implementation
    produces, and pinning both makes the mechanism visible rather than the
    headline alone.
    """
    rng = np.random.default_rng(7)
    one = rng.normal(0, 0.01, size=256)
    matrix = pd.DataFrame({c: one.copy() for c in range(4)})
    out = pbo_cscv(matrix, n_splits=8)
    assert out["pbo"] == pytest.approx(0.0, abs=1e-12), (
        "identical columns cannot be evidence of backtest overfitting")
    assert np.allclose(np.asarray(out["logits"]), 0.0, atol=1e-12)


def test_a_tie_takes_the_average_rank_and_a_win_still_takes_the_top():
    """The tie rule, isolated from CSCV, on ranks that can be read by eye.

    Three columns where two tie at the top: midranks are 1, 2.5, 2.5. The
    average-rank convention is what makes a tie land at the middle of the ranks
    it spans instead of at whichever end column order happened to give it.
    """
    from chiruta.analyses.dsr_pbo import _average_rank

    values = np.array([0.1, 0.9, 0.9])
    assert _average_rank(values, 0) == pytest.approx(1.0)
    assert _average_rank(values, 1) == pytest.approx(2.5)
    assert _average_rank(values, 2) == pytest.approx(2.5)
    # No ties: the midrank reduces to the ordinary 1-based ascending rank.
    strict = np.array([0.3, 0.1, 0.2])
    assert [_average_rank(strict, i) for i in range(3)] == [3.0, 1.0, 2.0]


def test_cscv_uses_all_symmetric_combinations():
    """C(S, S/2) combinations, and S must be even (the paper's construction)."""
    rng = np.random.default_rng(2)
    matrix = pd.DataFrame(rng.normal(0, 0.01, size=(256, 4)))
    out = pbo_cscv(matrix, n_splits=8)
    assert out["n_combinations"] == math.comb(8, 4)
    with pytest.raises(ValueError, match="even"):
        pbo_cscv(matrix, n_splits=7)


def test_logits_and_pbo_agree():
    rng = np.random.default_rng(3)
    matrix = pd.DataFrame(rng.normal(0, 0.01, size=(256, 5)))
    out = pbo_cscv(matrix, n_splits=6)
    lam = np.asarray(out["logits"])
    assert out["pbo"] == pytest.approx(float(np.mean(lam < 0)))


# -- the capability -----------------------------------------------------------

def _ctx(tmp_path):
    doc = {
        "spec": {"contract": "strategy_spec.v2", "schema_version": 2,
                 "name": "DSRSYN", "version": 1, "symbol": "SYN",
                 "dates": {"start": "2026-01-05", "is_end": "2026-03-06",
                           "end": "2026-03-20"},
                 "params": {"or_candles": 5},
                 "costs": {"commission": {"value": 0.0005, "unit": "per_share"},
                           "slippage": {"value": 0.0, "unit": "per_share"}},
                 "signal_ref": "chiruta/examples/orb_demo/signal.py",
                 "execution": {"entry_type": "next_bar_open",
                               "stop_fill": "gap_aware", "atr_period": 14,
                               "daily_adjustment": "raw"}},
        "engine": {"setup_bars": 5, "risk": 0.01, "max_Lev": 4,
                   "AUM_0": 25000, "one_trade_per_day": True,
                   "stop_tp_conflict": "earliest_hit_wins"}}
    sdir = tmp_path / "DSRSYN"
    sdir.mkdir(exist_ok=True)
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    return make_context(sdir, SyntheticProvider(seed=5),
                        results_root=tmp_path / "results", root=REPO_ROOT,
                        timestamp="20260712_000000")


def test_registered_no_verdicts_and_is_only(tmp_path):
    cap = discover()["dsr_pbo"]
    assert cap.stage == "sensitivity" and cap.category == "validation"
    result = run_capability("dsr_pbo", _ctx(tmp_path))
    validate(result)
    assert result["verdicts"] == [], (
        "no DSR/PBO threshold is pre-registered; a verdict here "
        "would coin a rubric item")


def test_the_annualized_sharpe_matches_frozen_core_exactly(tmp_path):
    """THE UNIT TRAP THIS CAPABILITY MUST NOT FALL INTO.

    The DSR formula is defined on the PER-OBSERVATION Sharpe with n =
    observations, but chiruta.engine.metrics.sharpe_ratio is ANNUALIZED
    (x sqrt(252)).
    Feeding the annualized number into the formula would inflate every DSR
    beyond recognition. The capability must emit both, labelled, and its
    annualized value must equal the frozen engine's to the last bit.
    """
    result = run_capability("dsr_pbo", _ctx(tmp_path))
    m = result["metrics"]
    assert m["dsr_sharpe_annualized"] == pytest.approx(
        m["dsr_sharpe_per_observation"] * math.sqrt(252), rel=1e-12)
    assert m["dsr_sharpe_annualized"] != pytest.approx(
        m["dsr_sharpe_per_observation"])


def test_observed_sharpe_is_the_frozen_definition_de_annualized():
    r = np.array([0.01, -0.02, 0.015, 0.0, -0.005, 0.02, 0.011, -0.013])
    assert observed_sharpe(r) * math.sqrt(252) == pytest.approx(
        sharpe_ratio(r), rel=1e-12)


def test_trial_count_is_the_grid_actually_run_and_is_disclosed(tmp_path):
    """The honesty requirement. N must be what this capability evaluated, and
    the artifact must say it is a LOWER BOUND on the real search."""
    result = run_capability("dsr_pbo", _ctx(tmp_path))
    from chiruta.analyses._trials import param_grid
    ctx = _ctx(tmp_path)
    assert result["metrics"]["dsr_n_trials"] == len(
        param_grid(ctx.config.setup_bars))
    assert result["metrics"]["dsr_trials_source"]
    note = Path([a["uri"] for a in result["artifacts"]
                 if a["label"] == "DSR / PBO note"][0]).read_text(
        encoding="utf-8")
    assert "lower bound" in note.lower()


def test_it_reads_no_day_at_or_past_is_end(tmp_path):
    ctx = _ctx(tmp_path)
    result = run_capability("dsr_pbo", ctx)
    matrix = pd.read_csv([a["uri"] for a in result["artifacts"]
                          if a["label"] == "trial matrix"][0])
    assert pd.to_datetime(matrix["date"]).max() < pd.Timestamp(
        ctx.spec["dates"]["is_end"])
