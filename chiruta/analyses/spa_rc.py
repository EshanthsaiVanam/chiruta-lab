"""spa_rc capability: Hansen (2005) SPA and White (2000) Reality Check over
param_sweep's declared-parameter trial set, benchmark = FLAT (zero return),
via a native stationary bootstrap.

REQUIRES param_sweep. This capability computes NO trial set of its own:
`trial_matrix_for_ctx` below calls
`chiruta.analyses.param_sweep.declared_parameters` and
`chiruta.analyses._trials.signal_param_grid` — param_sweep's own producer
functions — to re-derive the IDENTICAL grid `chiruta/analyses/param_sweep.py`
reports for this `ctx`, then re-runs the frozen engine over it to get the
daily return series each trial needs (param_sweep itself only persists
summary stats — Sharpe/CAGR/MDD —
not the raw daily series a bootstrap needs). This is a live import
dependency, not a file-on-disk dependency: `spa_rc.py` cannot be imported,
let alone run, without `param_sweep.py` existing.

ELIGIBILITY IS SHARED, NOT RE-DERIVED. A spec for which `param_sweep` would
decline makes `spa_rc` decline too, for the IDENTICAL reason — spa_rc with no
param_sweep trial set is the canonical decline. Checking only for an EMPTY
declared set is not enough: a spec declaring a parameter its signal ignores
makes `param_sweep` decline (on inertness), and a `spa_rc` that did not check
whether each declared parameter is actually CONSUMED would run and test
duplicate columns as independent trials. `run()` therefore calls
`param_sweep.eligible_trial_set` — the same function `param_sweep.run`
calls — and declines with `param_sweep._decline_inert(..., capability=
"spa_rc")` whenever it returns no consumed parameter, so the two
capabilities are guaranteed to agree by construction, not by two
implementations that happen to match today.

BENCHMARK = FLAT, SO THE PERFORMANCE DIFFERENTIAL IS THE TRIAL'S OWN RETURN.
White (2000) and Hansen (2005) both test `f_{k,t} = L(benchmark_t) -
L(model_k,t)` for some loss `L`; a flat (always-zero-return) benchmark with
`L` the identity makes `f_{k,t} = 0 - (-r_{k,t})`... more directly: with
return as the performance measure (higher is better, so `L = -return`),
`f_{k,t} = (-0) - (-r_{k,t}) = r_{k,t}`. The benchmark contributes nothing
but a fixed reference point; every trial's `f` series is simply its own
daily return, and `trial_matrix_for_ctx`'s output IS `f` directly, no
subtraction performed or needed.

WHY FLAT AND NOT, SAY, THE STRATEGY'S BASE CONFIGURATION. A benchmark of
"the base parameter value" would make this capability grade the sweep
against ONE arbitrarily-privileged trial rather than against having no edge
at all, which is a different and narrower question — and privileging the
base value is exactly the kind of implicit "best" this capability must never
promote. Flat/zero is the one benchmark every trial is compared
against on equal footing.

METHOD SOURCES (every DOI/journal page and every PDF URL below was fetched
and checked).
  * Peter Reinhard Hansen (2005), "A Test for Superior Predictive Ability",
    Journal of Business & Economic Statistics 23(4), 365-380.
    DOI 10.1198/073500105000000063.
  * Halbert White (2000), "A Reality Check for Data Snooping", Econometrica
    68(5), 1097-1126. DOI 10.1111/1468-0262.00152.
  * Dimitris N. Politis & Joseph P. Romano (1994), "The Stationary
    Bootstrap", Journal of the American Statistical Association 89(428),
    1303-1313. DOI 10.1080/01621459.1994.10476870.
  * Dimitris N. Politis & Halbert White (2004), "Automatic Block-Length
    Selection for the Dependent Bootstrap", Econometric Reviews 23(1),
    53-70. DOI 10.1081/ETC-120028836.
  * Andrew J. Patton, Dimitris N. Politis & Halbert White (2009),
    "Correction to 'Automatic Block-Length Selection for the Dependent
    Bootstrap' by D. Politis and H. White", Econometric Reviews 28(4),
    372-375. DOI 10.1080/07474930802459016.
  See `chiruta/analyses/_bootstrap.py` for the block-length/resampling
  implementation notes and provenance.

THE TWO TEST STATISTICS, AS IMPLEMENTED (both pure functions below, each
independently testable against hand-computed numbers with no bootstrap RNG
involved — `tests/analyses/test_spa_rc.py`):

  RC (White 2000): `V_RC = sqrt(n) * max_k(f_bar_k)`. Bootstrap null:
  resample `f` with the shared stationary bootstrap, recentre each trial's
  bootstrap mean at its OWN sample mean (`rc_bootstrap_stats`), and take the
  max across trials of each replication — the same construction the primary
  source describes. p-value: the Davison & Hinkley (1997, sec. 4.2.2) / Phipson
  & Smyth (2010) "+1" convention `(1 + #{as extreme}) / (B + 1)`, the same
  convention `chiruta/analyses/permutation.py` already uses — a
  p-value here is never reported as exactly zero, because the observed
  statistic is itself one legitimate draw under the null.

  SPA (Hansen 2005), STUDENTIZED, CONSISTENT RECENTERING ONLY. Only the
  "consistent" (`g^c`) variant of Hansen's three recentering rules
  (lower/consistent/upper) is implemented — the one every common
  implementation treats as the default p-value. `omega_hat_k` is the
  bootstrap standard deviation of trial k's centred, studentizing statistic
  (`spa_omega`); the recentering is Hansen's indicator exactly as written,
  `mu-c_k = d_bar_k * 1{n^(1/2) d_bar_k / omega_k <= -sqrt(2 log log n)}`
  (`spa_recentering`) — a trial keeps its own mean ONLY when it is clearly
  WORSE than the benchmark, and every other trial is shrunk to zero, so
  obviously-bad alternatives do not drag the null distribution down. (Note
  the direction: "clears `-sqrt(2*log(log(n)))`" would read as "is above"
  and is the complement of the indicator.)
  `T^SPA = max_k max(0, sqrt(n)*f_bar_k/omega_hat_k)`, over the trials the
  statistic is defined for — a zero-dispersion trial is outside its domain
  and is excluded and counted, never scored as an infinite win.

BENCHMARK/P-VALUE ARE REPORTED, NEVER A GATE. `verdicts` is always `[]`. No
significance level for either p-value is pre-registered, and this capability
must not invent one — the number informs, nothing here refuses on it.

BLOCK LENGTH: computed per trial column by
`chiruta.analyses._bootstrap.politis_white_block_length` and the MAX taken
across the panel, a documented conservative choice (see
`chiruta/analyses/_bootstrap.py`)
because the published rule is defined for one series and SPA/RC need every
trial resampled at the SAME time indices in a given bootstrap draw.

DETERMINISTIC. Fixed `SEED`, the same convention
`chiruta/analyses/montecarlo.py` and `chiruta/analyses/permutation.py` use,
recorded in
`spa_rc_seed` so a rerun on the same data reproduces the same p-values.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine.metrics import price2return
from chiruta.engine.plots import histogram

from . import Context, register
from ._bootstrap import (politis_white_block_length,
                         stationary_bootstrap_matrix)
from ._conditions import build_condition_result, condition_out_dir, now_iso
from ._trials import run_config, signal_param_grid
from . import param_sweep as PS
from .param_sweep import declared_parameters

#: Bootstrap replications: 999 puts the p-value resolution at 1/1000, the
#: same order `chiruta/analyses/permutation.py`'s 2,000 gives (this capability's
#: bootstrap panel resample is more expensive per draw than a permutation's
#: shuffle, hence the smaller B).
N_BOOTSTRAP = 999

#: Fixed so the artifact is reproducible — the convention
#: `chiruta/analyses/montecarlo.py` and `chiruta/analyses/permutation.py` use.
SEED = 42

#: Passed to politis_white_block_length; see chiruta/analyses/_bootstrap.py.
MAX_BLOCK_FRAC = 0.5


def trial_matrix_for_ctx(frame: pd.DataFrame, config, base_params: dict,
                         generate, declared: dict) -> pd.DataFrame:
    """(T days x K trials) daily-return matrix — param_sweep's exact trial
    set, re-derived through its own producer functions (`declared_parameters`,
    `chiruta.analyses._trials.signal_param_grid`), never a second definition.
    Columns are labelled `key=value`; benchmark is flat/zero so this matrix
    IS `f`, with no subtraction needed (see module docstring).
    """
    series = {}
    for key, base in declared.items():
        for value in signal_param_grid(base):
            params = {**base_params, key: value}
            results = run_config(frame, config, params, generate)
            r = price2return(results["AUM"].values)
            idx = pd.to_datetime(results["Date"])
            series[f"{key}={value:g}"] = pd.Series(r, index=idx).dropna()
    matrix = pd.DataFrame(series).dropna(how="any")
    if matrix.empty:
        raise ValueError(
            "trial matrix is empty: no day survived the inner join across "
            f"{len(series)} declared-parameter trials")
    return matrix


# ---------------------------------------------------------------------------
# Pure statistics (no RNG) — every one independently testable by hand.
# ---------------------------------------------------------------------------

def rc_statistic(f_bar: np.ndarray, n: int) -> float:
    """V_RC = sqrt(n) * max_k(f_bar_k) (White 2000)."""
    return float(np.sqrt(n) * np.max(f_bar))


def rc_bootstrap_stats(f_bar: np.ndarray, n: int,
                       boot_means: np.ndarray) -> np.ndarray:
    """Per-replication V*_RC,b = max_k[ sqrt(n)*(f*_bar_k,b - f_bar_k) ] —
    recentred at each trial's OWN sample mean, then maxed across trials."""
    centered = np.sqrt(n) * (boot_means - f_bar[None, :])
    return centered.max(axis=1)


def rc_pvalue(v_rc: float, v_star: np.ndarray) -> float:
    """(1 + #{v_star >= v_rc}) / (B + 1) — Davison & Hinkley (1997) sec.
    4.2.2 / Phipson & Smyth (2010); never exactly zero."""
    b = len(v_star)
    return float((1 + int(np.sum(v_star >= v_rc))) / (b + 1))


def spa_omega(f_bar: np.ndarray, n: int,
              boot_means: np.ndarray) -> np.ndarray:
    """omega_hat_k: the bootstrap sample std (ddof=1) of trial k's centred,
    studentizing statistic sqrt(n)*(f*_bar_k,b - f_bar_k)."""
    centered = np.sqrt(n) * (boot_means - f_bar[None, :])
    return np.std(centered, axis=0, ddof=1)


def spa_statistic(f_bar: np.ndarray, n: int, omega: np.ndarray) -> float:
    """T^SPA = max_k max(0, sqrt(n)*f_bar_k/omega_hat_k), over the trials the
    statistic is DEFINED for.

    A trial with `omega_hat_k == 0` — a degenerate, zero-dispersion bootstrap
    distribution, which a trial returning the same value every day produces —
    is OUTSIDE this statistic's domain: Hansen (2005) assumes
    `var(d_k,t) > 0 for all k`. Such a trial is EXCLUDED from the max and
    reported separately by the caller.

    SCORING IT `+inf` WHEN ITS MEAN IS POSITIVE would not be a conservative
    guard, it would be the strongest possible claim: an infinite statistic
    wins the max outright, drives the p-value to its floor against 999 finite
    bootstrap replications, and then serialises into `result.json` as the literal `Infinity`, which RFC 8259
    §6 does not admit as JSON at all.

    Raises ValueError when EVERY trial is degenerate: there is then no
    statistic to report, and returning a number would be inventing one.
    """
    well_defined = omega > 0
    if not np.any(well_defined):
        raise ValueError(
            "every trial has a zero-dispersion bootstrap distribution "
            "(omega_hat == 0), so T^SPA is undefined for all of them; "
            "Hansen (2005) assumes var(d_k,t) > 0 for every trial")
    z = np.sqrt(n) * f_bar[well_defined] / omega[well_defined]
    return float(np.max(np.maximum(z, 0.0)))


def spa_recentering(f_bar: np.ndarray, n: int,
                    omega: np.ndarray) -> np.ndarray:
    """Hansen (2005)'s CONSISTENT recentering, exactly as the paper writes it:

        mu-c_k = d_bar_k * 1{ n^(1/2) * d_bar_k / omega_k <= -sqrt(2 log log n) }

    A trial keeps its own sample mean ONLY when its studentized statistic sits
    at or below the NEGATIVE threshold — that is, only when it is clearly
    WORSE than the benchmark. Everything else is shrunk to 0.

    THE COMPLEMENT IS A TEMPTING MISTAKE: `z > threshold` would keep the
    profitable and near-zero trials and zero the clearly-losing ones, which
    shifts the bootstrap null in the opposite direction from the estimator
    being cited. The point of shrinking
    is to stop obviously-bad alternatives from dragging the null down; keeping
    them and discarding the good ones does the reverse.
    """
    threshold = -np.sqrt(2.0 * np.log(np.log(n)))
    z = np.where(omega > 0, np.sqrt(n) * f_bar / omega, 0.0)
    return np.where(z <= threshold, f_bar, 0.0)


def spa_bootstrap_stats(f_bar: np.ndarray, n: int, omega: np.ndarray,
                        g: np.ndarray, boot_means: np.ndarray) -> np.ndarray:
    """Per-replication T*_SPA,b = max_k max(0, [sqrt(n)*(f*_bar_k,b -
    f_bar_k + g_k)] / omega_hat_k)."""
    centered = np.sqrt(n) * (boot_means - f_bar[None, :] + g[None, :])
    safe_omega = np.where(omega > 0, omega, 1.0)
    z = np.where(omega[None, :] > 0, centered / safe_omega[None, :], 0.0)
    return np.max(np.maximum(z, 0.0), axis=1)


def spa_pvalue(t_spa: float, t_star: np.ndarray) -> float:
    """Same +1 convention as `rc_pvalue`."""
    b = len(t_star)
    return float((1 + int(np.sum(t_star >= t_spa))) / (b + 1))


# ---------------------------------------------------------------------------
# The capability
# ---------------------------------------------------------------------------

def _decline_degenerate(k: int) -> dict:
    """Every trial zero-dispersion: no T^SPA is defined."""
    return {
        "reason": (
            f"all {k} trials returned a constant series, so every trial's "
            "bootstrap distribution has zero dispersion (omega_hat == 0) and "
            "Hansen's T^SPA is undefined for all of them — the statistic "
            "assumes var(d_k,t) > 0 for every trial. spa_rc declines rather "
            "than report a statistic its own method does not define."),
        "requested_capability": "spa_rc",
    }


def _decline(spec_params) -> dict:
    from .param_sweep import _decline as param_sweep_decline
    base = param_sweep_decline(spec_params)["reason"]
    return {
        # the decline shape chiruta/analyses/_conditions.py documents
        "requested_capability": "spa_rc",
        "reason": (
            "spa_rc requires param_sweep's trial set and there is "
            "none: " + base + " param_sweep would decline for this "
            "same spec, so spa_rc declines rather than testing an "
            "empty set of trials."),
    }


def _note(out_dir: Path, ctx: Context, matrix: pd.DataFrame, f_bar: np.ndarray,
         n: int, block_len: float, v_rc: float, p_rc: float, t_spa: float,
         p_spa: float, best_label: str) -> dict:
    path = Path(out_dir) / "spa_rc.md"
    rows = "\n".join(f"| `{label}` | {mean:+.6f} |"
                     for label, mean in zip(matrix.columns, f_bar))
    path.write_text(
        f"# {ctx.strategy} — SPA / Reality Check over param_sweep's trial "
        "set (in-sample)\n\n"
        f"Trials tested (param_sweep's declared-parameter grid): "
        f"{matrix.shape[1]}\n"
        f"Days (n)                : {n:,}\n"
        f"Benchmark                : FLAT (zero return)\n"
        f"Shared block length      : {block_len:.3f} "
        "(stationary bootstrap, max across the trial panel)\n"
        f"Bootstrap replications   : {N_BOOTSTRAP:,} (seed {SEED})\n\n"
        "## REPORTED, NEVER A GATE\n\n"
        "Both p-values below are served as plain facts about this trial "
        "set against a flat benchmark. Nothing in this repository grades "
        "them: `verdicts` is `[]`, no significance level for either test "
        "is pre-registered anywhere, and neither p-value "
        "refuses, warns, or blocks anything.\n\n"
        "## White (2000) Reality Check\n\n"
        f"V_RC (statistic)         : {v_rc:.6f}\n"
        f"p-value                  : {p_rc:.4f}\n\n"
        "## Hansen (2005) SPA (studentized, consistent recentering)\n\n"
        f"T^SPA (statistic)        : {t_spa:.6f}\n"
        f"p-value                  : {p_spa:.4f}\n\n"
        "SPA studentizes each trial by its own bootstrap variance and "
        "keeps a clearly-losing trial's own mean in the recentering — "
        "shrinking every OTHER trial to zero instead — so an obviously-bad "
        "alternative does not drag the null distribution down while a "
        "near-tied or winning trial's mean is not left to inflate it "
        "either; the reason SPA and RC can disagree even though both are "
        "tested over the identical trial set and the identical bootstrap "
        "draws.\n\n"
        "## Every trial's mean daily return (benchmark = 0)\n\n"
        "Identifying which trial attains the max is intrinsic to the "
        "definition of both test statistics — it is not a recommendation, "
        "and no configuration is promoted by this capability.\n\n"
        "| trial | mean daily return |\n|---|---|\n" + rows + "\n\n"
        f"Highest mean-return trial in this run: `{best_label}`.\n\n"
        "## Method\n\n"
        "Hansen (2005), *A Test for Superior Predictive Ability*, JBES "
        "23(4); White (2000), *A Reality Check for Data Snooping*, "
        "Econometrica 68(5). Stationary bootstrap: Politis & Romano "
        "(1994), JASA 89(428). Automatic block length: Politis & White "
        "(2004), Econometric Reviews 23(1), corrected by Patton, Politis "
        "& White (2009), Econometric Reviews 28(4). p-value convention: "
        "Davison & Hinkley (1997) sec. 4.2.2 / Phipson & Smyth (2010) — "
        "`(1 + #{as extreme}) / (B + 1)`, never exactly zero.\n\n"
        "All windows are IN-SAMPLE. Nothing here reads a bar at or past "
        "`is_end`.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "SPA/RC note"}


@register("spa_rc", category="validation", stage="sensitivity",
          description="Hansen (2005) SPA and White (2000) Reality Check "
                      "over param_sweep's declared-parameter trial "
                      "set, benchmark = flat (zero return), via a native "
                      "stationary bootstrap (Politis & Romano 1994) with "
                      "the Politis & White (2004)/Patton-Politis-White "
                      "(2009) automatic block-length rule. Declines when "
                      "param_sweep has no trial set. Reports both p-values; emits "
                      "no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    out_dir = condition_out_dir(ctx, "spa_rc")
    spec_params = ctx.spec.get("params")
    declared = declared_parameters(spec_params)

    if not declared:
        metrics = {"spa_rc_n_trials": 0}
        return build_condition_result(
            ctx, "spa_rc", out_dir, metrics, [], started_at,
            status="declined", category="validation", verdicts=[],
            decline=_decline(spec_params))

    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]  # IS-only, like param_sweep
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy} before is_end "
            f"{is_end.date()}")

    # SHARES param_sweep's eligibility decision, rather than the narrower "declared is non-empty" test above: a spec
    # can declare a parameter its signal never reads, in which case
    # param_sweep declines on inertness and spa_rc must decline for the
    # identical reason, not test duplicate columns as independent trials.
    _sweeps, consumed, inert, undetermined = PS.eligible_trial_set(
        frame, ctx.config, ctx.params, ctx.generate, declared)
    if not consumed:
        metrics = {"spa_rc_n_trials": 0}
        return build_condition_result(
            ctx, "spa_rc", out_dir, metrics, [], started_at,
            status="declined", category="validation", verdicts=[],
            decline=PS._decline_inert(sorted(declared), inert, undetermined,
                                      capability="spa_rc"))

    matrix = trial_matrix_for_ctx(frame, ctx.config, ctx.params,
                                  ctx.generate, declared)
    f = matrix.to_numpy(dtype=float)
    n, k = f.shape
    f_bar = f.mean(axis=0)

    block_len = max(politis_white_block_length(f[:, j],
                                               max_block_frac=MAX_BLOCK_FRAC)
                    for j in range(k))
    rng = np.random.default_rng(SEED)
    boot_idx = stationary_bootstrap_matrix(n, block_len, N_BOOTSTRAP, rng)
    boot_means = np.array([f[row].mean(axis=0) for row in boot_idx])

    v_rc = rc_statistic(f_bar, n)
    v_star = rc_bootstrap_stats(f_bar, n, boot_means)
    p_rc = rc_pvalue(v_rc, v_star)

    omega = spa_omega(f_bar, n, boot_means)
    degenerate = ~(omega > 0)
    n_degenerate = int(degenerate.sum())
    if n_degenerate == k:
        # Every trial is zero-dispersion, so T^SPA is defined for none of
        # them. Decline by name rather than emit a
        # statistic the paper's assumptions do not support.
        return build_condition_result(
            ctx, "spa_rc", out_dir, {"spa_rc_n_trials": int(k),
                                     "spa_rc_n_degenerate_trials": n_degenerate},
            [], started_at, status="declined", category="validation",
            verdicts=[], decline=_decline_degenerate(k))
    t_spa = spa_statistic(f_bar, n, omega)
    g = spa_recentering(f_bar, n, omega)
    t_star = spa_bootstrap_stats(f_bar, n, omega, g, boot_means)
    p_spa = spa_pvalue(t_spa, t_star)

    best_idx = int(np.argmax(f_bar))
    best_label = str(matrix.columns[best_idx])

    metrics = {
        "spa_rc_n_trials": int(k),
        "spa_rc_n_days": int(n),
        "spa_rc_benchmark": "flat",
        "spa_rc_block_length": float(block_len),
        "spa_rc_n_bootstrap": int(N_BOOTSTRAP),
        "spa_rc_seed": int(SEED),
        "spa_rc_rc_statistic": float(v_rc),
        "spa_rc_rc_pvalue": float(p_rc),
        "spa_rc_spa_statistic": float(t_spa),
        "spa_rc_spa_pvalue": float(p_spa),
        "spa_rc_n_degenerate_trials": n_degenerate,
        "spa_rc_degenerate_trials_caveat": (
            f"{n_degenerate} of {k} trials had a zero-dispersion bootstrap "
            "distribution (omega_hat == 0) and are EXCLUDED from T^SPA: "
            "Hansen (2005) assumes var(d_k,t) > 0 for every trial, so the "
            "statistic is undefined for them. They are excluded, never "
            "scored as an infinite win."),
        "spa_rc_best_trial_label": best_label,
        "spa_rc_best_trial_mean_return": float(f_bar[best_idx]),
        "spa_rc_promotes_best": False,
    }
    for label, mean in zip(matrix.columns, f_bar):
        metrics[f"spa_rc_trial_{label}_mean_return"] = float(mean)

    trials_csv = out_dir / "trials.csv"
    pd.DataFrame({"trial": matrix.columns, "mean_return": f_bar}).to_csv(
        trials_csv, index=False, float_format="%.17g")
    boot_csv = out_dir / "bootstrap_stats.csv"
    pd.DataFrame({"rc_star": v_star, "spa_star": t_star}).to_csv(
        boot_csv, index=False, float_format="%.17g")

    hist_path = histogram(
        pd.Series(v_star),
        f"RC bootstrap null — {ctx.strategy} (V_RC={v_rc:.3f}, "
        f"p={p_rc:.3f}, REPORTED not gated)",
        "V*_RC per bootstrap replication", out_dir / "01_rc_bootstrap.png")

    artifacts = [
        {"type": "csv", "uri": trials_csv.as_posix(),
         "label": "per-trial mean daily return"},
        {"type": "csv", "uri": boot_csv.as_posix(),
         "label": "bootstrap RC/SPA statistics"},
        {"type": "plot", "uri": Path(hist_path).as_posix(),
         "label": "RC bootstrap null distribution"},
        _note(out_dir, ctx, matrix, f_bar, n, block_len, v_rc, p_rc, t_spa,
             p_spa, best_label),
    ]
    return build_condition_result(ctx, "spa_rc", out_dir, metrics, artifacts,
                                  started_at, status="pass",
                                  category="validation", verdicts=[])
