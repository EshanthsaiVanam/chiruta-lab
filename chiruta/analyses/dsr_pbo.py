"""dsr_pbo capability: Deflated Sharpe Ratio + Probability of Backtest Overfitting.

THE GAP THIS CLOSES. `sharpe_ci.py` is an iid bootstrap CI only, not a
multiple-testing correction. That is the whole motivation: `sharpe_ci` puts an interval
around ONE Sharpe as though it were the only one ever computed. It is not. Every
Sharpe this product reports is, at minimum, the survivor of a parameter grid,
and the maximum of N noise draws has a strictly positive expected value even
when no edge exists at all.

SOURCES. Formulas were taken from the published papers and cross-checked
between two independent presentations that turn out to be algebraically
identical, and against a third result derived outside this literature:

  * Bailey, D. H. & Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio:
    Correcting for Selection Bias, Backtest Overfitting and Non-Normality",
    Journal of Portfolio Management 40(5). SSRN 2460551.
    https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551
  * Bailey, D. H. & Lopez de Prado, M. (2012), "The Sharpe Ratio Efficient
    Frontier", Journal of Risk 15(2) — the Probabilistic Sharpe Ratio the DSR
    deflates.
  * Bailey, Borwein, Lopez de Prado & Zhu (2017), "The Probability of Backtest
    Overfitting", Journal of Computational Finance 20(4). SSRN 2326253.
    The CSCV procedure implemented in `pbo_cscv` below.
  * CROSS-CHECK, and the one that actually catches a sign or convention error:
    with zero skew and kurtosis 3, the PSR denominator must collapse to
    sqrt((1 + SR^2/2)/(n-1)) — Lo, A. (2002), "The Statistics of Sharpe
    Ratios", Financial Analysts Journal 58(4), derived independently of this
    literature. `tests/analyses/test_dsr_pbo.py` pins that identity.

    Two presentations of the PSR denominator circulate — `1 - g3*SR +
    ((g4-1)/4)*SR^2` and `1 + SR^2/2 - g3*SR + ((g4-3)/4)*SR^2`. They are the
    SAME expression: substituting g4_raw = g4_excess + 3 turns one into the
    other. Both use RAW kurtosis, so 3 is the neutral value, and a capability
    that fed EXCESS kurtosis in would understate the denominator on every
    fat-tailed series — the direction that flatters a strategy. A test pins the
    convention rather than the comment.

NO SCIPY. `scipy` is a pinned dependency, but the two functions needed here
are small enough to implement and pin directly, so the exact numerics are
visible in this module. The normal CDF comes from `math.erf` (exact to machine precision)
and its inverse from Acklam's rational approximation refined by one Halley step
against `erf`, which brings it to ~1e-15. Both are pinned by tests against known
quantiles and by a round-trip identity.

NO VERDICT. `verdicts` is `[]`. Neither paper's thresholds are
pre-registered, and "DSR below 0.95 fails" would be a rubric item nobody
approved. The papers' own readings are reproduced in the artifact AS THEIRS
and gate nothing — the precedent `chiruta/analyses/sharpe_ci.py` sets.
"""
from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine.metrics import TRADING_DAYS, sharpe_ratio
from chiruta.engine.plots import histogram, scatter_ols

from . import Context, register
from ._conditions import build_condition_result, condition_out_dir, now_iso
from ._trials import SUPPORTED_ENTRY_TYPE, param_grid, trial_matrix

#: Euler-Mascheroni. Spelled to full double precision because it multiplies a
#: tail quantile that grows with the trial count.
EULER_MASCHERONI = 0.57721566490153286060651209008240243

#: CSCV partitions. Must be EVEN (the construction splits into S/2 + S/2).
#: 16 gives C(16,8) = 12,870 combinations, the paper's own worked size.
N_SPLITS = 16

#: What `dsr_n_trials` is derived from, emitted so a reader of a bare
#: result.json knows the number's provenance without opening the docs.
TRIALS_SOURCE = "chiruta/analyses/_trials.py:param_grid — the setup_bars grid this run actually evaluated"


# ---------------------------------------------------------------------------
# Normal distribution, hand-rolled (no scipy — see the module docstring)
# ---------------------------------------------------------------------------

def norm_cdf(x: float) -> float:
    """Phi(x). The definition, via math.erf — exact to machine precision."""
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


# Acklam's rational approximation coefficients (|error| < 1.15e-9), refined
# below by one Halley step so the returned value is accurate to ~1e-15.
_A = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00)
_P_LOW = 0.02425


def norm_ppf(p: float) -> float:
    """Phi^-1(p), Acklam's approximation plus one Halley refinement.

    This is the function E[max SR] is most sensitive to: it is evaluated at
    1 - 1/N, which for a large trial count sits far into the tail where a
    low-order approximation degrades. The refinement step is what makes it safe
    to use there, and a round-trip test pins it.
    """
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ValueError(f"norm_ppf needs 0 < p < 1, got {p}")
    if p < _P_LOW:
        q = math.sqrt(-2 * math.log(p))
        x = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q
             + _C[5]) / ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1)
    elif p <= 1 - _P_LOW:
        q = p - 0.5
        r = q * q
        x = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r
             + _A[5]) * q / (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3])
                              * r + _B[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q
              + _C[5]) / ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1)
    # Halley refinement against the exact CDF.
    e = norm_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


# ---------------------------------------------------------------------------
# PSR / DSR (Bailey & Lopez de Prado)
# ---------------------------------------------------------------------------

def observed_sharpe(returns: np.ndarray) -> float:
    """The PER-OBSERVATION Sharpe: mean / population sd, NOT annualized.

    THE UNIT TRAP, stated where it is used. `chiruta.engine.metrics.sharpe_ratio` returns
    an ANNUALIZED figure (x sqrt(252)); every formula below is defined on the
    per-observation ratio with `n` = number of observations. Feeding the
    annualized number in would inflate the DSR beyond recognition, and it would
    look plausible. This function is the de-annualized twin, and a test asserts
    `observed_sharpe(r) * sqrt(252) == chiruta.engine.metrics.sharpe_ratio(r)` so the two
    can never drift.

    `ddof=0` matches the frozen engine exactly (`chiruta/engine/metrics.py`).
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    s = np.std(r, ddof=0)
    return float(np.mean(r) / s) if s > 0 else 0.0


def probabilistic_sharpe(sharpe: float, benchmark: float, n: int,
                         skew: float, kurtosis: float) -> float:
    """PSR(SR*) — Bailey & Lopez de Prado (2012).

        PSR = Phi[ (SR - SR*) * sqrt(n - 1)
                   / sqrt(1 - g3*SR + ((g4 - 1)/4) * SR^2) ]

    `kurtosis` is RAW (3 for a normal), not excess. `sharpe` is per-observation.
    """
    if n < 2:
        raise ValueError(f"PSR needs n >= 2 observations, got {n}")
    var = 1.0 - skew * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe ** 2
    if var <= 0:
        raise ValueError(
            f"PSR variance term is non-positive ({var:.6g}) for sharpe="
            f"{sharpe:.6g}, skew={skew:.6g}, kurtosis={kurtosis:.6g}. The "
            "moment estimates are mutually inconsistent; refusing rather than "
            "returning a probability derived from a negative variance.")
    return norm_cdf((sharpe - benchmark) * math.sqrt(n - 1) / math.sqrt(var))


def expected_max_sharpe(mean_sharpe: float, var_sharpe: float,
                        trials: int) -> float:
    """E[max SR] over `trials` independent trials — the False Strategy Theorem.

        E[max] ~= E[SR] + sqrt(V[SR]) * ( (1-g) * Phi^-1(1 - 1/N)
                                          + g * Phi^-1(1 - 1/(N*e)) )

    with g the Euler-Mascheroni constant. This is the bar an unskilled strategy
    is expected to clear by search alone; it is what DSR deflates by.
    """
    if trials < 2:
        raise ValueError(
            f"expected_max_sharpe is an asymptotic in the number of trials and "
            f"needs N >= 2, got {trials}")
    if var_sharpe < 0:
        raise ValueError(f"var_sharpe must be >= 0, got {var_sharpe}")
    g = EULER_MASCHERONI
    return float(mean_sharpe + math.sqrt(var_sharpe) * (
        (1 - g) * norm_ppf(1 - 1.0 / trials)
        + g * norm_ppf(1 - 1.0 / (trials * math.e))))


def deflated_sharpe(sharpe: float, n: int, skew: float, kurtosis: float,
                    var_sharpe: float, trials: int) -> float:
    """DSR = PSR evaluated at E[max SR] under the null that true SR is zero.

    Read it as: the probability that this Sharpe reflects skill, GIVEN that it
    is the best of `trials` attempts on a series with these higher moments.
    """
    sr0 = expected_max_sharpe(0.0, var_sharpe, trials)
    return probabilistic_sharpe(sharpe, sr0, n, skew, kurtosis)


# ---------------------------------------------------------------------------
# PBO via CSCV (Bailey, Borwein, Lopez de Prado & Zhu)
# ---------------------------------------------------------------------------

def _block_moments(matrix: np.ndarray, n_splits: int):
    """Per-block count / mean / CENTERED sum of squares (M2), per column.

    CSCV evaluates C(S, S/2) combinations — 12,870 at S=16 — and a naive
    implementation re-slices the whole matrix for each. Because the Sharpe of a
    union of blocks depends only on the union's count, mean and centered sum of
    squares, those three per block are sufficient and each combination becomes
    O(S*N) instead of O(T*N).

    CENTERED, NOT RAW, AND THAT IS THE WHOLE POINT. Carrying the sum and the
    sum of squares and recovering the variance as `E[x²] − E[x]²` is exact in
    real arithmetic and catastrophic in floating point: the two terms are
    nearly equal whenever the spread is small relative to the mean, and the
    subtraction cancels away the significant digits of the answer. On returns
    alternating 0.0099999999 and 0.0100000001 that raw form gives a
    per-observation Sharpe of 85,899,345.92 where numpy's `std(ddof=0)` gives
    100,000,000.40: a 14% error on a quantity that feeds the selected
    configuration and therefore PBO itself.

    With M2 held per block and merged by Chan's parallel-variance formula
    (`_sharpes`), no cancellation of that kind can occur, and the claim that
    this reproduces the population mean and variance
    `chiruta.engine.metrics.sharpe_ratio` computes with ddof=0 is one the tests
    check on both an ordinary series and a near-cancelling one.

    EACH BLOCK'S MEAN IS ANCHORED ON ITS OWN FIRST OBSERVATION, and that is not
    cosmetic. `b.mean(axis=0)` divides a sum by the block length, so blocks of
    UNEQUAL length reach different last bits from IDENTICAL observations:
    thirty-three copies of 0.1 split 16 ways gives one block of three whose mean
    rounds to 0.10000000000000002 and fifteen blocks of two whose mean is 0.1
    exactly. Chan's merge cannot tell that disagreement from real dispersion —
    it is `delta` — so a column with no variance at all reported sd 1.2951e-17
    and a per-observation Sharpe of 7.72e15 where numpy's `std(ddof=0)` is
    exactly 0.0 and the engine's convention is therefore Sharpe 0.0. Anchored, a constant
    block computes `anchor + mean(b - anchor)` = `anchor + 0.0` = the
    observation itself, bit-for-bit, in every block regardless of length; every
    `delta` is then exactly zero and M2 stays exactly zero through the whole
    merge. For a non-constant block the anchor is an actual observation and so
    lies inside the block's range, which is the numerically better centre than
    zero anyway; the centred M2 of the paragraph above is unchanged.
    """
    blocks = np.array_split(matrix, n_splits, axis=0)
    counts = np.array([len(b) for b in blocks], dtype=float)
    means = np.array([b[0] + (b - b[0]).mean(axis=0) for b in blocks])
    m2s = np.array([((b - m) ** 2).sum(axis=0)
                    for b, m in zip(blocks, means)])
    return counts, means, m2s


def _sharpes(counts, means, m2s, idx) -> np.ndarray:
    """Per-column per-observation Sharpe over the union of blocks `idx`.

    The blocks are merged pairwise with Chan, Golub & LeVeque's
    parallel-variance formula (1979/1983), the standard stable merge:

        delta = mean_B − mean_A
        n     = n_A + n_B
        mean  = mean_A + delta * n_B / n
        M2    = M2_A + M2_B + delta² * n_A * n_B / n

    Every term is a difference of quantities of comparable size, so the
    significant digits of the variance survive; the merge is associative in
    exact arithmetic, and the block order here is fixed and ascending, so the
    result is deterministic.
    """
    order = list(idx)
    n = counts[order[0]]
    mean = np.array(means[order[0]], dtype=float, copy=True)
    m2 = np.array(m2s[order[0]], dtype=float, copy=True)
    for b in order[1:]:
        n_b = counts[b]
        total = n + n_b
        delta = means[b] - mean
        mean = mean + delta * (n_b / total)
        m2 = m2 + m2s[b] + delta ** 2 * (n * n_b / total)
        n = total
    var = np.maximum(m2 / n, 0.0)
    sd = np.sqrt(var)
    return np.where(sd > 0, mean / np.where(sd > 0, sd, 1.0), 0.0)


def _average_rank(values: np.ndarray, target: int) -> float:
    """1-based ascending rank of `values[target]`, ties sharing their midrank.

    WHY NOT `argsort(argsort(x))`. That composition returns an ORDINAL rank: it
    breaks ties by position in the array, so tied configurations receive
    distinct ranks decided by column order and nothing else. In CSCV the
    selected column is `argmax(is_sr)`, which for a tie is the LOWEST-indexed
    column — the very column double-argsort then ranks WORST among its equals.
    A matrix of identical columns therefore reported PBO = 1.0, "entirely
    overfit", when nothing had been fit at all.

    The midrank (the ranking convention of Kendall's tau-b and of
    `scipy.stats.rankdata(method='average')`, which is not a dependency here) is
    `#{v < x} + (#{v == x} + 1) / 2`. It is the only tie rule that leaves a
    fully tied set at the CENTRE of the ranks it spans: with every column tied,
    the rank is (N+1)/2, so omega = 0.5, the logit is exactly 0, and the
    combination counts as neither overfit nor vindicated — which is what a tie
    means. With no ties it reduces exactly to the ordinal rank, so no
    tie-free result changes.
    """
    x = values[target]
    less = int(np.sum(values < x))
    equal = int(np.sum(values == x))
    return less + (equal + 1) / 2.0


def pbo_cscv(matrix: pd.DataFrame, n_splits: int = N_SPLITS) -> dict:
    """Combinatorially Symmetric Cross-Validation -> PBO.

    Procedure, per the 2017 paper:
      1. Split the (T x N) performance matrix into S disjoint row blocks.
      2. For every one of the C(S, S/2) ways to choose S/2 blocks as IN-SAMPLE,
         the complement is OUT-OF-SAMPLE. This is what makes it *symmetric*:
         every block serves in both roles equally often.
      3. Pick n* = the column with the highest in-sample Sharpe.
      4. Find n*'s RELATIVE RANK among the out-of-sample Sharpes,
         omega = rank / (N + 1), rank 1-based ascending so omega -> 1 is best.
         Ties take the AVERAGE rank (`_average_rank`): relative rank is a
         statement about relative PERFORMANCE, and configurations that
         performed identically have not out- or under-performed each other.
      5. lambda = logit(omega) = ln(omega / (1 - omega)); lambda < 0 exactly
         when the in-sample winner landed in the bottom half out of sample.
      6. PBO = P(lambda < 0).

    TWO IMPLEMENTATION CHOICES, both stated because both are defensible and a
    reader should not have to guess which was taken:

    * The rank normalisation is `rank / (N + 1)`. Some implementations use
      `(rank - 0.5) / N`. Both map ranks into (0, 1) with the median at 0.5, so
      **PBO itself is unaffected** — it counts omega < 0.5 — and only the shape
      of the lambda distribution shifts slightly.
    * PBO is the EMPIRICAL FRACTION of negative logits, not a kernel-density
      integral over them. Some implementations smooth with a Gaussian KDE and
      integrate below zero; that introduces a bandwidth parameter which changes
      the headline number and which nothing here would pre-register. The
      unsmoothed frequency is the estimator with no free parameter.
    """
    if n_splits % 2 != 0:
        raise ValueError(
            f"CSCV needs an even number of splits (it forms S/2 + S/2), "
            f"got {n_splits}")
    values = np.asarray(matrix, dtype=float)
    t, n_cols = values.shape
    if n_cols < 2:
        raise ValueError(
            f"CSCV needs at least 2 configurations to rank, got {n_cols}")
    if t < n_splits * 2:
        raise ValueError(
            f"CSCV needs at least {n_splits * 2} rows for {n_splits} splits, "
            f"got {t}")
    counts, sums, sqs = _block_moments(values, n_splits)
    all_blocks = range(n_splits)
    logits, pairs = [], []
    for is_idx in combinations(all_blocks, n_splits // 2):
        oos_idx = tuple(b for b in all_blocks if b not in is_idx)
        is_sr = _sharpes(counts, sums, sqs, is_idx)
        oos_sr = _sharpes(counts, sums, sqs, oos_idx)
        best = int(np.argmax(is_sr))
        # 1-based ascending rank: rank n_cols == best out of sample. TIES TAKE
        # THE MIDRANK (`_average_rank`), so a tie is scored as a tie rather
        # than by column order; a fully tied set lands at omega = 0.5 exactly.
        rank = _average_rank(oos_sr, best)
        omega = rank / (n_cols + 1.0)
        logits.append(math.log(omega / (1.0 - omega)))
        pairs.append((float(is_sr[best]), float(oos_sr[best])))
    lam = np.asarray(logits)
    is_sel = np.array([p[0] for p in pairs])
    oos_sel = np.array([p[1] for p in pairs])
    return {
        "pbo": float(np.mean(lam < 0)),
        "logits": lam.tolist(),
        "is_selected": is_sel.tolist(),
        "oos_selected": oos_sel.tolist(),
        "n_combinations": len(logits),
        "n_splits": n_splits,
        # The paper's companion statistic: how often the configuration chosen
        # in sample actually loses money out of sample.
        "prob_oos_loss": float(np.mean(oos_sel <= 0)),
    }


# ---------------------------------------------------------------------------
# The capability
# ---------------------------------------------------------------------------

def _note(out_dir: Path, ctx: Context, m: dict, grid: list[int]) -> dict:
    path = Path(out_dir) / "dsr_pbo.md"
    path.write_text(
        f"# {ctx.strategy} — Deflated Sharpe Ratio & PBO (in-sample)\n\n"
        "## Deflated Sharpe Ratio\n\n"
        f"Sharpe (annualized)      : {m['dsr_sharpe_annualized']:.6f}\n"
        f"Sharpe (per observation) : {m['dsr_sharpe_per_observation']:.8f}\n"
        f"Observations (n)         : {m['dsr_n_observations']:,}\n"
        f"Skewness (g3)            : {m['dsr_skew']:.6f}\n"
        f"Kurtosis (g4, RAW)       : {m['dsr_kurtosis']:.6f}\n"
        f"Trials (N)               : {m['dsr_n_trials']}\n"
        f"Variance of trial Sharpes: {m['dsr_var_trial_sharpe']:.8f}\n"
        f"E[max Sharpe] under null : {m['dsr_expected_max_sharpe']:.8f}\n"
        f"PSR vs 0                 : {m['dsr_psr_vs_zero']:.6f}\n"
        f"**Deflated Sharpe Ratio**: {m['dsr']:.6f}\n\n"
        "## Probability of Backtest Overfitting\n\n"
        f"PBO                      : {m['pbo']:.6f}\n"
        f"P(OOS Sharpe <= 0)       : {m['pbo_prob_oos_loss']:.6f}\n"
        f"CSCV splits (S)          : {m['pbo_n_splits']}\n"
        f"Combinations C(S, S/2)   : {m['pbo_n_combinations']:,}\n"
        f"Configurations ranked    : {m['dsr_n_trials']}\n\n"
        "## THE TRIAL COUNT IS A LOWER BOUND — read this before reading the DSR\n\n"
        f"N = {m['dsr_n_trials']} is the number of configurations THIS "
        f"capability evaluated: the setup_bars grid "
        f"{min(grid)}..{max(grid)}, from `{m['dsr_trials_source']}`.\n\n"
        "It is a **lower bound on the number of trials that actually produced "
        "this strategy**, and there is no way for any capability to observe "
        "the true figure. The real count includes every parameter, every "
        "filter, every window, every instrument and every idea considered and "
        "discarded before this spec existed — by the researcher, across "
        "sessions, mostly unrecorded. The Deflated Sharpe Ratio is monotone "
        "decreasing in N, so **the number above is the most flattering DSR "
        "consistent with this grid**, and the true DSR is lower by an unknown "
        "amount. Nothing here should be read as a corrected p-value for the "
        "research process; it is a correction for one enumerated grid.\n\n"
        "This is also why the capability emits no verdict.\n\n"
        "## Method\n\n"
        "DSR: Bailey & Lopez de Prado (2014), *The Deflated Sharpe Ratio*, "
        "J. Portfolio Management 40(5), SSRN 2460551, built on the "
        "Probabilistic Sharpe Ratio of Bailey & Lopez de Prado (2012), "
        "*The Sharpe Ratio Efficient Frontier*, J. Risk 15(2). "
        "PBO: Bailey, Borwein, Lopez de Prado & Zhu (2017), *The Probability "
        "of Backtest Overfitting*, J. Computational Finance 20(4), "
        "SSRN 2326253, via Combinatorially Symmetric Cross-Validation.\n\n"
        "The authors' own readings, reproduced as theirs and gating nothing "
        "here: a DSR below 0.95 is conventionally read as failing to reject "
        "the hypothesis that the result came from selection among trials, and "
        "a PBO above 0.5 as indicating the in-sample winner is more likely "
        "than not to underperform out of sample. No threshold in this "
        "repository is pre-registered for either, so this capability emits no "
        "verdict.\n\n"
        "## The degradation slope is CONFOUNDED — read PBO instead\n\n"
        f"`02_degradation.png` fits out-of-sample Sharpe against in-sample "
        f"Sharpe across the {m['pbo_n_combinations']:,} partitions and reports "
        f"slope {m['pbo_degradation_slope']} (r^2 "
        f"{m['pbo_degradation_r2']}). **A steeply negative slope here is NOT "
        "by itself evidence of overfitting.** In CSCV the in-sample and "
        "out-of-sample sets are COMPLEMENTARY halves of one fixed sample: if "
        "the whole-sample Sharpe were exactly constant, a partition whose IS "
        "half came out high would force its OOS half low, giving a slope of "
        "**exactly -1 with no overfitting whatever**. If the slope observed "
        "here is close to that mechanical value, most of it is the partition "
        "arithmetic and an unknown remainder is degradation. The two cannot be "
        "separated by this plot.\n\n"
        "**PBO does not share that confound**, which is why it is the headline "
        "number: it compares the selected configuration's RANK against the "
        "other configurations WITHIN the same out-of-sample half, so the "
        "level of that half cancels. The slope is emitted as a metric and "
        "drawn because the shape is informative, not because it is a clean "
        "measure of anything.\n\n"
        "The visible banding in that scatter is also expected rather than a "
        f"defect: only {m['dsr_n_trials']} configurations exist, so the "
        "selected one takes few distinct values across the partitions and the "
        "points fall on a small number of curves.\n\n"
        "## WHAT THE NON-NORMAL CORRECTIONS ARE VERIFIED TO\n\n"
        "The skew and kurtosis terms in the PSR denominator are pinned in "
        "**sign**, in **collapse**, and in **magnitude at one non-neutral "
        "point**:\n\n"
        "- COLLAPSE — with `skew=0` and `kurtosis=3` the denominator reduces "
        "to Lo (2002)'s standard error of the Sharpe ratio, derived outside "
        "this literature. That is what catches an excess-vs-raw kurtosis "
        "convention error.\n"
        "- SIGN — negative skew and fatter tails each move PSR in the "
        "published direction.\n"
        "- MAGNITUDE — a hand-computed known answer at `SR=0.1, n=1001, "
        "g3=-1.0, g4=6.0`, where `V = 1.1125` was worked out on paper and is "
        "hard-coded rather than re-derived from the formula under test. It "
        "carries a discrimination control asserting that a `2*g3*SR` skew term "
        "and an excess-kurtosis variant both land on a DIFFERENT number, so "
        "the check excludes something rather than merely passing.\n\n"
        "That last one was added because collapse and sign together do NOT "
        "constrain coefficient size: a term twice as sensitive to skew as the "
        "published one still collapses to Lo at zero skew and still moves the "
        "right way for negative skew.\n\n"
        "**The honest limit that remains: one point is not the whole domain.** "
        "The magnitude check pins the expression against the two enumerated "
        "error modes and against anything else that moves `V` at that point; "
        "it is not a proof of the formula for all inputs. This matters most "
        "where the corrections bite hardest, i.e. where skew and raw kurtosis "
        "sit well away from normal (0 and 3); this run has skew "
        f"{m['dsr_skew']:.4f}, raw kurtosis {m['dsr_kurtosis']:.4f} — "
        "compare before treating the limit as hypothetical.\n\n"
        "Kurtosis is RAW (3 = normal), matching the published denominator "
        "`1 - g3*SR + ((g4-1)/4)*SR^2`. Sharpe figures inside the formulas are "
        "PER-OBSERVATION; the annualized value is shown for comparability with "
        "every other capability and equals `chiruta.engine.metrics.sharpe_ratio` "
        "exactly.\n\n"
        "All windows are IN-SAMPLE. Nothing here reads a bar at or past "
        "`is_end`.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "DSR / PBO note"}


@register("dsr_pbo", category="validation", stage="sensitivity",
          description="Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) "
                      "and Probability of Backtest Overfitting via CSCV "
                      "(Bailey, Borwein, Lopez de Prado & Zhu 2017) over the "
                      "in-sample parameter grid, with the trial count "
                      "disclosed as a lower bound. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    if ctx.config.entry_type != SUPPORTED_ENTRY_TYPE:
        raise ValueError(
            f"dsr_pbo supports entry_type={SUPPORTED_ENTRY_TYPE!r} only; this "
            f"spec is {ctx.config.entry_type!r}. It deflates by the size of the "
            "setup_bars grid, and that grid is undefined for stop_trigger "
            "(chiruta/analyses/_trials.py:SUPPORTED_ENTRY_TYPE) — deflating by a trial "
            "count of 1 would emit a 'multiple-testing correction' that "
            "corrected for nothing.")
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]      # IS-only; stage says so
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy} before is_end "
            f"{is_end.date()}")

    grid = param_grid(ctx.config.setup_bars)
    matrix = trial_matrix(frame, ctx.config, ctx.params, ctx.generate, grid)

    base = matrix[ctx.config.setup_bars] if ctx.config.setup_bars in matrix \
        else matrix.iloc[:, 0]
    r = base.to_numpy(dtype=float)
    n = int(len(r))
    sr_obs = observed_sharpe(r)
    mean, sd = float(np.mean(r)), float(np.std(r, ddof=0))
    skew = float(np.mean(((r - mean) / sd) ** 3)) if sd > 0 else 0.0
    kurt = float(np.mean(((r - mean) / sd) ** 4)) if sd > 0 else 3.0

    trial_sharpes = np.array([observed_sharpe(matrix[c].to_numpy(dtype=float))
                              for c in matrix.columns])
    var_trials = float(np.var(trial_sharpes, ddof=1)) if len(
        trial_sharpes) > 1 else 0.0
    sr0 = expected_max_sharpe(0.0, var_trials, len(grid))
    dsr = deflated_sharpe(sr_obs, n, skew, kurt, var_trials, len(grid))
    psr0 = probabilistic_sharpe(sr_obs, 0.0, n, skew, kurt)

    cscv = pbo_cscv(matrix, N_SPLITS)

    out_dir = condition_out_dir(ctx, "dsr_pbo")
    matrix_csv = out_dir / "trial_matrix.csv"
    matrix.rename_axis("date").to_csv(matrix_csv, float_format="%.17g")
    logits_csv = out_dir / "cscv_logits.csv"
    pd.DataFrame({"logit": cscv["logits"],
                  "is_sharpe_selected": cscv["is_selected"],
                  "oos_sharpe_selected": cscv["oos_selected"]}).to_csv(
        logits_csv, index=False, float_format="%.17g")

    metrics = {
        "dsr": float(dsr),
        "dsr_psr_vs_zero": float(psr0),
        "dsr_sharpe_annualized": float(sharpe_ratio(r)),
        "dsr_sharpe_per_observation": float(sr_obs),
        "dsr_n_observations": n,
        "dsr_skew": skew,
        "dsr_kurtosis": kurt,
        "dsr_n_trials": len(grid),
        "dsr_trials_source": TRIALS_SOURCE,
        "dsr_var_trial_sharpe": var_trials,
        "dsr_expected_max_sharpe": float(sr0),
        "pbo": cscv["pbo"],
        "pbo_prob_oos_loss": cscv["prob_oos_loss"],
        "pbo_n_splits": cscv["n_splits"],
        "pbo_n_combinations": cscv["n_combinations"],
    }

    hist = histogram(
        pd.Series(cscv["logits"]),
        f"CSCV logits — {ctx.strategy} (PBO = {cscv['pbo']:.3f}, "
        f"{cscv['n_combinations']:,} splits)",
        "logit(relative OOS rank of the in-sample best)",
        out_dir / "01_cscv_logits.png")
    fit = scatter_ols(
        cscv["is_selected"], cscv["oos_selected"],
        f"Performance degradation — {ctx.strategy} (IS only)",
        "in-sample Sharpe of the selected configuration",
        "out-of-sample Sharpe of that configuration",
        out_dir / "02_degradation.png")
    metrics["pbo_degradation_slope"] = (None if fit.degenerate
                                        else float(fit.slope))
    metrics["pbo_degradation_r2"] = None if fit.degenerate else float(fit.r2)

    artifacts = [
        {"type": "csv", "uri": matrix_csv.as_posix(), "label": "trial matrix"},
        {"type": "csv", "uri": logits_csv.as_posix(), "label": "CSCV logits"},
        _note(out_dir, ctx, metrics, grid),
        {"type": "plot", "uri": Path(hist).as_posix(),
         "label": "CSCV logit distribution"},
        {"type": "plot",
         "uri": (out_dir / "02_degradation.png").as_posix(),
         "label": "IS vs OOS Sharpe of the selected configuration"},
    ]
    return build_condition_result(ctx, "dsr_pbo", out_dir, metrics, artifacts,
                                  started_at, status="pass",
                                  category="validation")
