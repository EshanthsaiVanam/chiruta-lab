"""permutation_test: what the shuffle preserves, what it destroys, and the
p-value convention.

TWO ASSERTIONS HERE ARE EASY TO WRITE VACUOUS AND BOTH CARRY A CONTROL:

* "the shuffle preserves the return distribution" would pass trivially if the
  shuffle did nothing at all. `test_a_with_replacement_resample_does_move_the
  _sharpe` is the discrimination control: the same assertion, applied to a
  bootstrap, must FAIL to hold — so the invariance claim is a property of
  permutation and not of the comparison being loose.
* "the empirical p-value includes the observed value" would pass under the
  naive `count / B` for many inputs. The hand-computed case below is chosen so
  the two conventions give DIFFERENT answers, and the naive one is asserted to
  be different rather than merely not asserted.
"""
import numpy as np
import pandas as pd
import pytest

from chiruta.analyses import discover, run_capability
from chiruta.analyses.drawdown import ulcer_index
from chiruta.analyses.permutation import (N_PERMUTATIONS, empirical_p_value,
                                  invariant_statistics, longest_underwater,
                                  null_distribution, path_statistics)
from chiruta.engine.metrics import max_drawdown, sharpe_ratio

from .test_capabilities import ctx  # noqa: F401  (module-scoped synthetic ctx)


def _series(n=600, seed=11):
    rng = np.random.default_rng(seed)
    # A trending, vol-clustered series: mild positive drift with a fat stretch
    # of losses in the middle, so the observed ORDERING is genuinely unusual.
    r = rng.normal(0.0006, 0.008, size=n)
    r[200:260] -= 0.006
    return r


# ------------------------------------------------- what the shuffle PRESERVES

def test_permutation_preserves_the_unconditional_distribution():
    """The multiset of daily outcomes is identical, so every statistic that is
    a symmetric function of it is identical too.

    Sharpe, total compounded return, mean, sd and skew are all such functions.
    A permutation CANNOT move them, and that is the whole reason this test is
    a test of ORDERING and not of edge.
    """
    r = _series()
    rng = np.random.default_rng(5)
    base = invariant_statistics(r)
    for _ in range(200):
        p = rng.permutation(r)
        moved = invariant_statistics(p)
        assert sorted(p) == pytest.approx(sorted(r), rel=0, abs=0)
        for key, value in base.items():
            assert moved[key] == pytest.approx(value, rel=1e-9, abs=1e-12), key


def test_a_with_replacement_resample_does_move_the_sharpe():
    """DISCRIMINATION CONTROL for the test above.

    If the invariance assertion were loose enough to pass on anything, it would
    also pass on a bootstrap. It does not: resampling WITH replacement changes
    the multiset and therefore the Sharpe, by far more than the 1e-9 the test
    above allows.
    """
    r = _series()
    rng = np.random.default_rng(5)
    base = sharpe_ratio(r)
    deviations = [abs(sharpe_ratio(rng.choice(r, size=len(r), replace=True))
                      - base) for _ in range(50)]
    assert max(deviations) > 1e-3


# --------------------------------------------------- what the shuffle DESTROYS

def test_permutation_moves_every_path_dependent_statistic():
    """Max drawdown, Ulcer Index and the longest underwater spell all depend on
    ORDER, so the null distribution of each must have real spread. A null with
    no spread would make every p-value meaningless."""
    r = _series()
    nulls, _inv = null_distribution(r, n_permutations=200, seed=3)
    for key, values in nulls.items():
        assert float(np.std(values)) > 0.0, key
        assert len(np.unique(values)) > 10, key


def test_longest_underwater_is_the_longest_run_below_the_running_peak():
    """Hand-checked. r = [+1%, -1%, -1%, +5%, -1%, -1%, -1%, +20%]:
    the peak is set at bar 0; bars 1-2 are below it (run of 2); bar 3 makes a
    new high; bars 4-6 are below it (run of 3); bar 7 makes a new high. The
    longest spell is therefore 3, not 5 and not 8."""
    r = np.array([0.01, -0.01, -0.01, 0.05, -0.01, -0.01, -0.01, 0.20])
    assert longest_underwater(r) == 3


def test_longest_underwater_of_a_monotone_riser_is_zero():
    assert longest_underwater(np.full(20, 0.01)) == 0


# -------------------------------------------------- the p-value convention

def test_empirical_p_value_includes_the_observed_value_in_the_null_count():
    """Hand-computed, both tails, on a null of [1, 2, 3] with observed 2.

    right: #{null >= 2} = 2, so p = (1 + 2) / (3 + 1) = 0.75
    left : #{null <= 2} = 2, so p = (1 + 2) / (3 + 1) = 0.75

    The `+1` on both numerator and denominator is the Davison & Hinkley (1997)
    / Phipson & Smyth (2010) convention: the observed value is itself one draw
    from the null under the exchangeability hypothesis, so counting it is not a
    conservatism bolted on, it is the correct count.
    """
    null = np.array([1.0, 2.0, 3.0])
    assert empirical_p_value(2.0, null, side="right") == pytest.approx(0.75)
    assert empirical_p_value(2.0, null, side="left") == pytest.approx(0.75)


def test_the_naive_convention_would_give_a_different_answer():
    """DISCRIMINATION CONTROL: `count / B` is 2/3 here, not 3/4. The test above
    therefore excludes the naive convention rather than merely passing."""
    null = np.array([1.0, 2.0, 3.0])
    assert 2.0 / 3.0 != pytest.approx(
        empirical_p_value(2.0, null, side="right"))


def test_an_empirical_p_value_is_never_zero():
    """Phipson & Smyth (2010), 'Permutation P-values Should Never Be Zero'. An
    observed value more extreme than every draw still gets 1 / (B + 1), because
    the experiment cannot distinguish 'impossible' from 'not seen in B draws'."""
    null = np.array([1.0, 2.0, 3.0])
    p = empirical_p_value(100.0, null, side="right")
    assert p == pytest.approx(0.25)
    assert p > 0.0


def test_empirical_p_value_rejects_an_unknown_side():
    with pytest.raises(ValueError, match="side"):
        empirical_p_value(1.0, np.array([1.0]), side="both")


def test_path_statistics_are_the_frozen_definitions():
    """Depth is `chiruta.engine.metrics.max_drawdown` and the Ulcer Index is
    `analyses.drawdown.ulcer_index` — imported, never re-derived, so this
    capability cannot publish a depth that disagrees with the one every other
    capability publishes."""
    r = _series()
    stats = path_statistics(r)
    assert stats["mdd"] == pytest.approx(max_drawdown(r), rel=0, abs=0)
    assert stats["ulcer"] == pytest.approx(ulcer_index(r), rel=0, abs=0)
    assert stats["underwater_days"] == longest_underwater(r)


def test_the_null_is_deterministic_in_its_seed():
    a, _ = null_distribution(_series(), n_permutations=50, seed=9)
    b, _ = null_distribution(_series(), n_permutations=50, seed=9)
    for key in a:
        assert np.array_equal(a[key], b[key])


# ------------------------------------------------------------- the capability

def test_registered_as_an_is_only_validation_capability():
    cap = discover()["permutation_test"]
    assert cap.category == "validation"
    assert cap.stage == "sensitivity"          # chiruta.engine.guards.IS_ONLY_STAGES
    assert "ordering" in cap.description.lower()


def test_capability_runs_on_synthetic_data(ctx):  # noqa: F811
    result = run_capability("permutation_test", ctx)
    assert result["status"] == "pass"
    assert result["verdicts"] == []            # no pre-registered p threshold
    m = result["metrics"]
    assert m["perm_n_permutations"] == N_PERMUTATIONS
    # The invariance control travels in the metrics: if a "permutation" ever
    # moved the Sharpe, this number would not be at machine noise.
    assert m["perm_sharpe_max_abs_deviation"] < 1e-9
    assert m["perm_total_return_max_abs_deviation"] < 1e-9
    # Both tails of all three statistics are emitted, and none is ever zero.
    for key in ("perm_mdd_p_at_least_as_deep", "perm_mdd_p_at_least_as_shallow",
                "perm_ulcer_p_at_least_as_high", "perm_ulcer_p_at_least_as_low",
                "perm_underwater_p_at_least_as_long",
                "perm_underwater_p_at_least_as_short"):
        assert 0.0 < m[key] <= 1.0, key
    # The hurdle rides along, reported and gating nothing.
    assert "hlz_t_statistic" in m and "hlz_hurdle" in m


def test_capability_is_in_sample_only(ctx):  # noqa: F811
    from pathlib import Path
    run_capability("permutation_test", ctx)
    out = (Path(ctx.results_root) / ctx.strategy / "permutation_test"
           / ctx.timestamp / "null_distribution.csv")
    assert out.exists()
    note = (out.parent / "permutation_test.md").read_text(encoding="utf-8")
    assert "IN-SAMPLE" in note
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    assert pd.Timestamp(note.split("Last in-sample day    : ")[1][:10]) < is_end


def test_the_note_names_what_the_shuffle_preserves_and_what_it_destroys(ctx):  # noqa: F811
    """THE LOAD-BEARING SERVED CAVEAT of this capability.

    A permutation test on daily returns tests a hypothesis about ORDERING. A
    reader who takes it for a test of edge has been misled by the artifact, so
    the artifact has to say so in words, not in a source comment.
    """
    from pathlib import Path
    run_capability("permutation_test", ctx)
    note = (Path(ctx.results_root) / ctx.strategy / "permutation_test"
            / ctx.timestamp / "permutation_test.md").read_text(encoding="utf-8")
    low = note.lower()
    # preserved
    assert "preserves" in low
    assert "unconditional" in low
    assert "multiset" in low
    assert "cannot move" in low or "cannot be moved" in low
    assert "sharpe" in low and "total compounded return" in low
    # destroyed
    assert "destroys" in low
    assert "serial dependence" in low
    assert "volatility clustering" in low
    assert "autocorrelation" in low
    assert "drawdown path" in low
    # and the conclusion a reader must not have to infer
    assert "ordering" in low
    assert "not a test of edge" in low
    assert "is not tested by it" in low
