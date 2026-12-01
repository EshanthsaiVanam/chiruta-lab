"""The Harvey-Liu-Zhu t>3 hurdle: read from a document, reported, never a gate.

The three
assertions that could most easily have been written vacuous — that the hurdle
is READ rather than returned as a constant, that the t-statistic is the
one-sample t and not something merely proportional to it, and that the served
caveat actually says what the capability claims it says — each carry a
discrimination control below, so that passing excludes something.
"""
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from chiruta.analyses import _hurdle
from chiruta.analyses._prereg import PreregError
from chiruta.engine.metrics import TRADING_DAYS, sharpe_ratio

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- the statistic

def test_t_statistic_is_the_one_sample_t_on_a_hand_computed_series():
    """A known answer, worked out on paper and hard-coded.

    This once asserted 1.5811388300841898, the value the POPULATION sd (`ddof=0`) gives. The
    one-sample t is defined on the ESTIMATED sample standard deviation, with
    an N-1 denominator ([NIST handbook, 1.3.5.2](
    https://www.itl.nist.gov/div898/handbook/prc/section2/prc22.htm)).

    r = [0.01, -0.01, 0.02, 0.00, 0.03]: mean 0.01, sample sd (ddof=1)
    sqrt(sum((r-0.01)^2)/(n-1)) = sqrt((0 + 4e-4 + 1e-4 + 1e-4 + 4e-4)/4)
    = sqrt(2.5e-4) = 0.015811388300841896, n = 5.
    t = 0.01 / (0.015811388300841896 / sqrt(5)) = 1.4142135623730951

    The expected value is written here rather than re-derived from the formula
    under test: a test that recomputes the answer with the implementation's own
    expression agrees with any error it shares.
    """
    r = np.array([0.01, -0.01, 0.02, 0.00, 0.03])
    assert _hurdle.t_statistic(r) == pytest.approx(1.4142135623730951, rel=1e-12)


def test_t_statistic_is_not_the_population_sd_variant():
    """DISCRIMINATION CONTROL for the test above, and it changed direction.

    `ddof=0` is the convention the frozen `chiruta/engine/metrics.py` uses for
    every Sharpe this repository publishes, and it was once the convention here
    too. It is not a one-sample t: it inflates the
    statistic by sqrt(n/(n-1)), which for small n is not a rounding. The two
    answers differ, so the known-answer test above excludes the ddof=0 reading
    rather than merely passing.

    The Sharpe is NOT changed to match. It stays the population-sd statistic
    the frozen engine defines, and the two are reconciled explicitly by
    `test_t_statistic_reconciles_with_the_frozen_annualized_sharpe` below --
    one relationship, written down, rather than two statistics quietly
    assumed to be the same one.
    """
    r = np.array([0.01, -0.01, 0.02, 0.00, 0.03])
    ddof0 = float(np.mean(r) / (np.std(r, ddof=0) / math.sqrt(len(r))))
    assert ddof0 == pytest.approx(1.5811388300841898, rel=1e-12)
    assert ddof0 != pytest.approx(_hurdle.t_statistic(r), rel=1e-9)


def test_the_two_observation_case_the_hurdle_could_have_been_crossed_on():
    """THE FAILING CASE that exposed the ddof=0 reading, pinned as a test.

    The API accepts two observations, and for `[0.07, 0.03]` the population-sd
    formula reported 3.5355 -- ABOVE the 3.0 hurdle. The one-sample t is 2.5
    and is below it. At n=2 the inflation factor sqrt(n/(n-1)) is sqrt(2), so
    this is not a marginal disagreement about a decimal place; it is the
    difference between reporting that a strategy cleared the Harvey-Liu-Zhu
    bar and reporting that it did not.

    mean 0.05; sample sd sqrt(((0.02)^2 + (0.02)^2)/1) = 0.0282842712474619;
    t = 0.05 / (0.0282842712474619 / sqrt(2)) = 2.5 exactly.
    """
    r = np.array([0.07, 0.03])
    assert _hurdle.t_statistic(r) == pytest.approx(2.5, rel=1e-12)
    report = _hurdle.hurdle_report(r)
    assert report["hlz_t_above_hurdle"] is False
    # and what the old formula said about the same series
    population = float(np.mean(r) / (np.std(r, ddof=0) / math.sqrt(len(r))))
    assert population == pytest.approx(3.5355339059327378, rel=1e-12)
    assert population > report["hlz_hurdle"]


def test_t_statistic_reconciles_with_the_frozen_annualized_sharpe():
    """t = SR_annualized * sqrt((n - 1) / 252), derived independently.

    This is the cross-check that catches a units error: the annualized Sharpe
    is what every other capability publishes, and if the t emitted here did not
    stand in this exact relation to it, one of the two would be describing a
    different series.

    The `n - 1` is where the two conventions meet, and it is the reconciliation
    between them. `chiruta.engine.metrics.sharpe_ratio` divides
    by the POPULATION sd; this t divides by the SAMPLE sd, which is larger by
    sqrt(n/(n-1)); so `t = mean*sqrt(n)/sd1 = mean*sqrt(n-1)/sd0`, and the
    annualization contributes the 252. Neither statistic is bent to match the
    other -- the exact relationship between them is written down instead.
    """
    rng = np.random.default_rng(7)
    r = rng.normal(0.0004, 0.01, size=900)
    expected = sharpe_ratio(r) * math.sqrt((len(r) - 1) / TRADING_DAYS)
    assert _hurdle.t_statistic(r) == pytest.approx(expected, rel=1e-12)


def test_the_sharpe_reconciliation_is_not_the_old_n_over_252_relation():
    """DISCRIMINATION CONTROL for the reconciliation above.

    `SR * sqrt(n/252)` was the relation that held while the t used the
    population sd. It no longer does, and asserting that it does not is what
    stops the reconciliation test from passing under either convention.
    """
    rng = np.random.default_rng(7)
    r = rng.normal(0.0004, 0.01, size=900)
    old = sharpe_ratio(r) * math.sqrt(len(r) / TRADING_DAYS)
    assert old != pytest.approx(_hurdle.t_statistic(r), rel=1e-9)


def test_t_statistic_of_a_flat_series_is_zero_not_an_exception():
    assert _hurdle.t_statistic(np.zeros(50)) == 0.0


def test_t_statistic_needs_two_observations():
    with pytest.raises(ValueError, match="at least 2"):
        _hurdle.t_statistic(np.array([0.01]))


# ------------------------------------------------------- the hurdle is READ

def test_committed_document_states_three():
    value, sha = _hurdle.load_hurdle()
    assert value == 3.0
    assert len(sha) == 64


def test_the_hurdle_is_read_from_the_document_not_returned_as_a_constant(tmp_path):
    """THE MUTATION-PROOF ASSERTION of this file.

    A reader that ignored its document and returned 3.0 would pass the test
    above. Point it at a document stating a different number and it must return
    that number; if it does not, the value is a literal in code wearing a
    document's name, which is the exact hard-coded-threshold failure that
    reading the value from a document exists to prevent.
    """
    doc = tmp_path / "hurdle.md"
    doc.write_text("### 1. Harvey-Liu-Zhu multiple-testing t-statistic "
                   "hurdle = 7.5\n", encoding="utf-8")
    value, sha = _hurdle.load_hurdle(doc)
    assert value == 7.5
    assert sha == _hurdle.document_sha256(doc)


def test_a_document_without_the_heading_refuses(tmp_path):
    doc = tmp_path / "hurdle.md"
    doc.write_text("# nothing pre-registered here\n", encoding="utf-8")
    with pytest.raises(PreregError):
        _hurdle.load_hurdle(doc)


def test_recorded_sha_is_the_whole_file_digest():
    expected = hashlib.sha256(_hurdle.HURDLE_DOC.read_bytes()).hexdigest()
    assert _hurdle.load_hurdle()[1] == expected


# ------------------------------------------------------------- the report dict

def _report(mean, sd, n, seed=3):
    rng = np.random.default_rng(seed)
    r = rng.normal(mean, sd, size=n)
    return r, _hurdle.hurdle_report(r)


def test_report_keys_and_scalar_types():
    _r, m = _report(0.0005, 0.01, 800)
    assert set(m) == {
        "hlz_t_statistic", "hlz_n_observations", "hlz_hurdle",
        "hlz_t_minus_hurdle", "hlz_t_above_hurdle", "hlz_hurdle_doc_sha256",
        "hlz_hurdle_doc",
    }
    for key, value in m.items():
        assert isinstance(value, (int, float, str, bool)) or value is None, key


def test_report_arithmetic_is_self_consistent():
    r, m = _report(0.0009, 0.01, 1500)
    assert m["hlz_t_statistic"] == pytest.approx(_hurdle.t_statistic(r))
    assert m["hlz_n_observations"] == len(r)
    assert m["hlz_t_minus_hurdle"] == pytest.approx(
        m["hlz_t_statistic"] - m["hlz_hurdle"])
    assert m["hlz_t_above_hurdle"] is (m["hlz_t_statistic"] > m["hlz_hurdle"])


def test_a_below_hurdle_series_reports_rather_than_refuses():
    """GATES NOTHING, at the only level this module can demonstrate it.

    A t far below the hurdle produces the same keys, no exception, and a plain
    `False`. Nothing about the return value differs in KIND from the
    above-hurdle case — no status, no verdict, no refusal — so no caller can
    branch on a shape this module only produces when the hurdle is missed.
    """
    _r_lo, low = _report(-0.001, 0.01, 900)
    _r_hi, high = _report(0.002, 0.005, 900)
    assert low["hlz_t_statistic"] < low["hlz_hurdle"]
    assert high["hlz_t_statistic"] > high["hlz_hurdle"]
    assert low["hlz_t_above_hurdle"] is False
    assert high["hlz_t_above_hurdle"] is True
    assert set(low) == set(high)


# ------------------------------------------------------ the caveat is SERVED

def test_the_served_note_names_all_three_transfer_failures():
    """Caveats are served, not hidden in a source comment.

    The three things the policy document says do not transfer must each be
    findable in the prose a reader of the artifact sees.
    """
    text = _hurdle.hurdle_note(_report(0.0005, 0.01, 800)[1]).lower()
    assert "extrapolation" in text                 # (1) someone else's multiplicity
    assert "cross-section of expected returns" in text
    assert "independent and identically distributed" in text   # (2) the iid t
    assert "deflated sharpe" in text               # (3) a hurdle is not a correction
    assert "gates nothing" in text
    assert "harvey" in text and "2016" in text


def test_the_served_note_quotes_the_numbers_it_was_given():
    m = _report(0.0005, 0.01, 800)[1]
    text = _hurdle.hurdle_note(m)
    assert f"{m['hlz_t_statistic']:.4f}" in text
    assert f"{m['hlz_hurdle']:.2f}" in text
    assert f"{m['hlz_n_observations']:,}" in text


