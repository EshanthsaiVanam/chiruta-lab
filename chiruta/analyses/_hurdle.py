"""The Harvey-Liu-Zhu multiple-testing t-hurdle, as a REPORTED number.

Underscore prefix: not auto-registered by `analyses.discover()`. This is a
shared helper, like `_trials.py` and `_prereg.py`, not a capability. It exists
so that the three capabilities that report the hurdle -- `cpcv` and
`permutation_test` (both `category="validation"`) and `intraday_momentum`
(`category="condition"`, where the Harvey-Liu-Zhu comparison is reported
against its net-of-cost strategy return) -- report the SAME number, read from
the SAME document, with the SAME caveat attached. Two copies of a threshold is
two thresholds.

The count is NAMED here and DERIVED in the test, not asserted in either: a
count written in prose goes stale silently, so the test reads it off the tree.

WHAT IT IS. Harvey, Liu & Zhu (2016), "…and the Cross-Section of Expected
Returns", *Review of Financial Studies* 29(1), 5-68, catalogue 316 factors
published in the top finance journals and ask what t-statistic a NEW factor
must clear once that whole search is accounted for. Under multiple-testing
adjustments controlling the family-wise error rate and the false-discovery rate
across the published literature, their answer is that the conventional 2.0 is
much too generous and a newly-proposed factor should clear roughly **t > 3.0**.

THE NUMBER IS NOT IN THIS FILE. It is read from
`chiruta/params/validation/harvey-liu-zhu-hurdle.v1.md` through
`chiruta/analyses/_prereg.py`'s `load_tolerance` — the package's existing
reader for a value stated in a document — and every caller records the
document's sha256 beside the value, so a result says WHICH VERSION of the
policy it was read against. A threshold spelled in a function is a threshold
nobody can audit, and `_prereg`'s refusal-in-both-directions (missing heading
and ambiguous heading both raise) is reused rather than re-implemented.

IT GATES NOTHING, AND THAT IS STRUCTURAL RATHER THAN INTENDED. Nothing in this
module raises, refuses, warns or returns a verdict on the comparison. The
below-hurdle return value differs from the above-hurdle one only in the value
of a boolean; it does not differ in KIND, so no caller can branch on a shape
this module produces only when the hurdle is missed. By design: the
capability informs, the researcher decides.

THE STATISTIC IS THE ORDINARY ONE-SAMPLE t on daily P&L,
`mean / (sd / sqrt(n))`, with `sd` the ESTIMATED SAMPLE standard deviation at
`ddof=1`. That is what a one-sample t is: the N-1 denominator is the
definition, not a convention to be traded away (NIST/SEMATECH e-Handbook
1.3.5.2).

WHY NOT `ddof=0`. The hash-frozen `chiruta/engine/metrics.py` computes every
Sharpe in this package against the POPULATION sd, and matching it would keep
the two numbers denominated in the same spread — but then the thing published
under the name "one-sample t" would not be one: `ddof=0` inflates it by
`sqrt(n/(n-1))`, which is 41% at n=2 and 2.5% at n=20. For the
two-observation series `[0.07, 0.03]` the `ddof=0` formula gives 3.5355, ABOVE
the t>3 hurdle; the one-sample t is 2.5 and is below it.

THE SHARPE IS NOT CHANGED TO MATCH — the engine is hash-frozen, and more to
the point the Sharpe is not a t. The two are reconciled EXPLICITLY instead:
`t == chiruta.engine.metrics.sharpe_ratio(r) * sqrt((n - 1) / 252)`, which is
exact because the sample sd is larger than the population sd by exactly
`sqrt(n/(n-1))`. A test pins that identity so the two can never drift, a
second pins that the `ddof=0` variant lands on a different number, and a third
pins that the population-sd `sqrt(n/252)` relation does not hold — so each excludes
something rather than merely passing.

WHAT DOES NOT TRANSFER — served, not hidden. `hurdle_note` below is the prose
every artifact carries, and it names three things:
  1. The 3.0 is calibrated to the multiplicity of somebody else's search — the
     published equity-factor literature — not to this research process's.
     `chiruta/analyses/dsr_pbo.py` bounds THIS process's trial count from
     below and says so. Importing 3.0 here is an EXTRAPOLATION, not an
     application.
  2. It is a different statistic on a different series: HLZ work with factor
     portfolio returns in the cross-section, typically monthly, typically with
     autocorrelation-robust standard errors. The t here assumes daily returns
     are independent and identically distributed. They are not — volatility
     clusters — so the reported t OVERSTATES precision by an unknown amount
     before the hurdle is even applied. (The permutation capability's null is
     the other side of this same coin: it destroys exactly the serial structure
     the iid t pretends is absent.)
  3. A hurdle is not a correction. Clearing 3.0 deflates nothing. The Deflated
     Sharpe Ratio is the capability that actually applies a multiple-testing
     correction, against a trial count it names.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ._prereg import document_sha256, load_tolerance

PARAMS = Path(__file__).resolve().parents[1] / "params"

#: The versioned policy document. Read, never inlined.
HURDLE_DOC = PARAMS / "validation" / "harvey-liu-zhu-hurdle.v1.md"

#: The heading label `_prereg.load_tolerance` selects on. It must be unique
#: within the document, and the reader refuses if it is not.
HURDLE_LABEL = "Harvey-Liu-Zhu multiple-testing t-statistic hurdle"

__all__ = ["HURDLE_DOC", "HURDLE_LABEL", "document_sha256", "hurdle_note",
           "hurdle_report", "load_hurdle", "t_statistic"]


def load_hurdle(path: Path | str | None = None) -> tuple[float, str]:
    """(hurdle value, sha256 of the whole document it was read from).

    `path` is a parameter and not a constant lookup so a test can prove the
    value is READ: point this at a document stating 7.5 and it returns 7.5. A
    reader that could not do that would be a literal wearing a document's name.
    """
    return load_tolerance(HURDLE_LABEL, HURDLE_DOC if path is None else path)


def t_statistic(returns) -> float:
    """The one-sample t of a daily return series: mean / (sd / sqrt(n)).

    `sd` is the ESTIMATED SAMPLE standard deviation (`ddof=1`), which is what
    the one-sample t is defined on. It is deliberately NOT the engine
    metrics' population sd; the exact relation to the Sharpe
    that uses it is `t == sharpe_ratio(r) * sqrt((n - 1) / 252)`, pinned by a
    test, so the two remain reconcilable without either pretending to be the
    other. See the module docstring for why this changed. NaNs are dropped
    first, as `chiruta.engine.metrics._clean` does.

    A series with zero dispersion returns 0.0 rather than raising or returning
    an infinity: that is the engine's own convention for a Sharpe on a flat
    series (its `sharpe_ratio` returns 0 when sd is 0), reproduced rather than
    improved on.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    n = len(r)
    if n < 2:
        raise ValueError(
            f"the one-sample t needs at least 2 observations, got {n}")
    sd = float(np.std(r, ddof=1))
    if sd <= 0:
        return 0.0
    return float(np.mean(r) / (sd / math.sqrt(n)))


def hurdle_report(returns, path: Path | str | None = None) -> dict:
    """Flat `hlz_*` metrics for a daily return series. Never raises on the
    comparison, never returns a verdict, never refuses.

    `hlz_t_above_hurdle` is a plain boolean fact, emitted so a reader does not
    have to do the subtraction. Nothing in this repository reads it.
    """
    hurdle, sha = load_hurdle(path)
    t = t_statistic(returns)
    r = np.asarray(returns, dtype=float)
    return {
        "hlz_t_statistic": t,
        "hlz_n_observations": int(len(r[~np.isnan(r)])),
        "hlz_hurdle": float(hurdle),
        "hlz_t_minus_hurdle": float(t - hurdle),
        "hlz_t_above_hurdle": bool(t > hurdle),
        "hlz_hurdle_doc": (HURDLE_DOC if path is None
                           else Path(path)).as_posix(),
        "hlz_hurdle_doc_sha256": sha,
    }


def hurdle_note(m: dict) -> str:
    """The served paragraph. Markdown, appended verbatim into every artifact
    that reports the hurdle, so the caveat travels with the number instead of
    living in a source comment nobody reading the output will open.
    """
    verdictless = ("above" if m["hlz_t_above_hurdle"] else "below")
    return (
        # The heading renders the OPERATIONAL hurdle, read from the policy
        # document, never the literal 3: a heading that spells the number
        # cannot follow the document the value below it was read from, and
        # would sit directly above a "Hurdle" line contradicting it.
        f"## The Harvey-Liu-Zhu t > {m['hlz_hurdle']:g} hurdle — "
        "REPORTED, GATES NOTHING\n\n"
        f"t-statistic (daily P&L)  : {m['hlz_t_statistic']:.4f}\n"
        f"Observations (n)         : {m['hlz_n_observations']:,}\n"
        f"Hurdle                   : {m['hlz_hurdle']:.2f}\n"
        f"t - hurdle               : {m['hlz_t_minus_hurdle']:.4f} "
        f"({verdictless} the hurdle)\n"
        f"Policy document          : `{m['hlz_hurdle_doc']}`\n"
        f"Document sha256          : `{m['hlz_hurdle_doc_sha256']}`\n\n"
        "**This capability emits no verdict on the line above and nothing in "
        "this repository refuses, fails or warns on it.** The number informs; "
        "the researcher decides. A figure that both appears in an artifact and "
        "can refuse an action is a gate whether or not it is called one, so "
        "the rule is structural: nothing reads these `hlz_*` metrics except a "
        "human.\n\n"
        "Campbell R. Harvey, Yan Liu & Heqing Zhu (2016), *…and the "
        "Cross-Section of Expected Returns*, Review of Financial Studies "
        "29(1), 5-68, catalogue 316 factors published in the top finance "
        "journals and ask what t a NEW factor must clear once that whole "
        "search is accounted for. Their answer, under multiple-testing "
        "adjustments across that literature, is that the conventional 2.0 is "
        "far too generous and roughly **t > 3.0** is the appropriate bar.\n\n"
        "### Three ways that context does not transfer to this number\n\n"
        "1. **It is calibrated to somebody else's multiplicity.** The 3.0 "
        "comes from how many factors the published equity-factor literature "
        "tried. The multiplicity that threatens a strategy here is how many "
        "configurations, filters, windows and ideas THIS research process "
        "tried — a different and unobserved number, which "
        "`chiruta/analyses/dsr_pbo.py` bounds from below with an enumerated "
        "grid and says so. Applying 3.0 here is an **extrapolation**, not an "
        "application of the published result.\n"
        "2. **It is a different statistic on a different series.** Harvey, "
        "Liu & Zhu work with t-statistics on factor portfolio returns in the "
        "cross-section of equity returns, typically monthly and typically "
        "with autocorrelation-robust standard errors. The t above is the "
        "ordinary one-sample t on DAILY strategy P&L, which assumes those "
        "daily returns are **independent and identically distributed**. They "
        "are not: volatility clusters and losing days follow losing days, so "
        "the iid t overstates precision and the number above is optimistic "
        "by an unknown amount before the hurdle is applied at all.\n"
        "3. **A hurdle is not a correction.** Clearing 3.0 deflates nothing. "
        "The **Deflated Sharpe Ratio** (`chiruta/analyses/dsr_pbo.py`) is the "
        "capability that applies an actual multiple-testing correction, "
        "against a trial count it names as a lower bound. This line is a "
        "comparison reported beside it, not a substitute for it.\n")
