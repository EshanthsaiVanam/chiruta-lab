"""permutation_test capability: an exact-multiset null for the ORDER of the
daily P&L, and an empirical p-value against it.

WHAT IT ACTUALLY TESTS, SAID FIRST BECAUSE IT IS THE ONLY THING THAT MATTERS.
Shuffling a series of daily returns re-uses every single daily outcome exactly
once. The multiset of outcomes is therefore identical in every draw, and so is
every statistic that is a symmetric function of that multiset: the mean, the
standard deviation, the skew, the kurtosis, the total compounded return, and —
because it is mean over standard deviation — THE SHARPE RATIO. A permutation
cannot move any of them. Not approximately: at all.

So this capability CANNOT test whether the strategy has an edge. What it tests
is whether the ORDER in which those outcomes arrived is unusual — whether the
observed drawdown, the observed time underwater and the observed Ulcer Index
are what you would expect if the same set of daily results had landed in a
random sequence. A strategy whose claim rests on the return DISTRIBUTION rather
than on SEQUENCING is not tested by this capability at all, and the artifact
says so in those words.

That asymmetry is emitted as data, not only as prose: `perm_sharpe_max_abs_
deviation` is the largest absolute change in the annualized Sharpe across every
permutation drawn. It is machine noise by construction, and if it ever were
not, the shuffle would not be a shuffle.

WHAT THE SHUFFLE DESTROYS. Serial dependence, autocorrelation, volatility
clustering, and the drawdown path structure that all three produce. López de
Prado (2018, ch. 7) states the premise this rests on: §7.3 — financial
observations "cannot be assumed to be drawn from an IID process", and the
chapter's Exercise 1 asks directly why shuffling defeats the purpose of k-fold
CV in financial datasets. There, shuffling is a MISTAKE that hides the serial
structure. Here it is the instrument: the structure is destroyed ON PURPOSE, so
that what remains is a null in which only the ordering has been randomized.

METHOD SOURCES.
  * The permutation (randomization) test itself — R. A. Fisher, *The Design of
    Experiments* (Oliver & Boyd, 1935), ch. III; and E. J. G. Pitman (1937),
    "Significance Tests Which May be Applied to Samples from any Population",
    Supplement to the JRSS 4(1).
  * The p-value convention, `(1 + #{as extreme}) / (B + 1)` — A. C. Davison &
    D. V. Hinkley, *Bootstrap Methods and their Application* (CUP, 1997),
    §4.2.2; and B. Phipson & G. K. Smyth (2010), "Permutation P-values Should
    Never Be Zero: Calculating Exact P-values When Permutations Are Randomly
    Drawn", Statistical Applications in Genetics and Molecular Biology 9(1).
    The observed value is itself one draw from the null under the
    exchangeability hypothesis, so counting it is the CORRECT count, not a
    conservatism bolted on afterwards; and it is why a p-value here can never
    be reported as zero.
  * The non-IID premise: §7.3 and Exercise 1 of Marcos López de Prado, *Advances in Financial Machine Learning* (Wiley,
    2018), ch. 7.

DEFINITIONS ARE IMPORTED, NEVER RE-DERIVED. Depth is
`chiruta.engine.metrics.max_drawdown`; the Ulcer Index is
`chiruta.analyses.drawdown.ulcer_index` and the underwater curve
`chiruta.analyses.drawdown.underwater`. A capability that published a drawdown
depth disagreeing with the frozen scalar would be a second authority, a
failure that recurs whenever two definitions coexist.

BOTH TAILS, ALWAYS, AND NO PRIMARY. Every statistic here is a badness measure,
and which tail is interesting depends on the question being asked — "is my
sequencing unusually punishing?" and "is my sequencing unusually kind?" are
both legitimate and they are opposite tails. Naming one of them "the" p-value
would be choosing the reader's question for them, so both are emitted under
names that say which is which, and the artifact says what each means.

NO VERDICT. `verdicts` is `[]`. No significance level is pre-registered, and
"p below 0.05 fails" would be a rubric item nobody pre-registered — the
`chiruta/analyses/drawdown.py` and `chiruta/analyses/dsr_pbo.py` precedent. The
Harvey-Liu-Zhu t-hurdle rides along in the metrics for the same reason and
under the same rule: reported, never a gate (`chiruta/analyses/_hurdle.py`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine.engine import run_backtest
from chiruta.engine.metrics import max_drawdown, price2return, sharpe_ratio
from chiruta.engine.plots import mc_histogram

from . import Context, register
from ._conditions import build_condition_result, condition_out_dir, now_iso
from ._hurdle import hurdle_note, hurdle_report
from .drawdown import ulcer_index, underwater

#: Draws from the permutation null. 2,000 puts the resolution of an empirical
#: p-value at 1/(B+1) ~= 5e-4, which is finer than any question this artifact
#: is used to answer, and keeps a run inside a few seconds on a few thousand days.
N_PERMUTATIONS = 2000

#: Fixed so the artifact is reproducible; the same convention and the same
#: value `chiruta/analyses/montecarlo.py` uses.
SEED = 42

#: The three ORDER-DEPENDENT statistics. Each is a function of the equity PATH
#: rather than of the multiset of daily outcomes, which is exactly why a
#: permutation can move them.
PATH_STATISTICS = ("mdd", "ulcer", "underwater_days")

#: The statistics a permutation provably CANNOT move, carried as a control.
INVARIANT_STATISTICS = ("sharpe", "total_return", "mean", "sd", "skew")


def longest_underwater(returns) -> int:
    """Longest run of consecutive observations strictly below the running peak.

    Counted in OBSERVATIONS (trading days), never calendar days, for the reason
    `chiruta/analyses/drawdown.py` gives: the series is a trading-day series and a
    calendar count would imply a precision the data does not carry over
    weekends and holidays.

    It inherits `chiruta.analyses.drawdown.underwater`'s one surprising
    semantic unchanged: the running peak starts at the FIRST observation, so a
    series that opens by falling is never below its own peak. That is the
    frozen engine's construction (`chiruta/engine/metrics.py`), reproduced
    rather than improved on.
    """
    uw = underwater(returns)
    if len(uw) == 0:
        return 0
    below = (uw < 0).astype(np.int8)
    if not below.any():
        return 0
    edges = np.diff(np.concatenate(([0], below, [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int((ends - starts).max())


def path_statistics(returns) -> dict:
    """The three order-dependent statistics, from their existing definitions."""
    r = np.asarray(returns, dtype=float)
    return {
        "mdd": float(max_drawdown(r)),
        "ulcer": float(ulcer_index(r)),
        "underwater_days": int(longest_underwater(r)),
    }


def invariant_statistics(returns) -> dict:
    """The statistics a permutation cannot move. Computed every draw ANYWAY.

    This is the capability's own falsification control. If any of these ever
    moved by more than floating-point summation noise, the "shuffle" would be
    doing something other than reordering, and every p-value below it would be
    measuring something nobody described. The maximum deviation across all
    draws is emitted as a metric so a reader can check the claim rather than
    take it.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    mean = float(np.mean(r)) if len(r) else 0.0
    sd = float(np.std(r, ddof=0)) if len(r) else 0.0
    return {
        "sharpe": float(sharpe_ratio(r)),
        "total_return": float(np.prod(1.0 + r) - 1.0) if len(r) else 0.0,
        "mean": mean,
        "sd": sd,
        "skew": float(np.mean(((r - mean) / sd) ** 3)) if sd > 0 else 0.0,
    }


def empirical_p_value(observed: float, null, side: str) -> float:
    """`(1 + #{null at least as extreme}) / (B + 1)`.

    `side="right"` counts draws >= observed; `side="left"` counts draws
    <= observed. Both are ONE-SIDED and both are emitted by this capability —
    see the module docstring on why neither is privileged.

    THE `+1` IS ON BOTH SIDES AND IT IS NOT A FUDGE. Under the exchangeability
    hypothesis the observed ordering is itself one of the orderings the null
    admits, so it belongs in the count (Davison & Hinkley 1997 §4.2.2). The
    consequence Phipson & Smyth (2010) name in their title is the practical
    one: this can never return 0, because B draws cannot distinguish
    "impossible" from "not seen in B draws". The smallest value it can return
    is 1 / (B + 1).
    """
    values = np.asarray(null, dtype=float)
    if side == "right":
        count = int(np.sum(values >= observed))
    elif side == "left":
        count = int(np.sum(values <= observed))
    else:
        raise ValueError(
            f"unknown side {side!r}: expected 'left' or 'right'. A two-sided "
            "p-value is deliberately not offered — these statistics are "
            "one-directional badness measures and both tails are emitted "
            "separately, each under a name that says what it means.")
    return float((1 + count) / (len(values) + 1))


def null_distribution(returns, n_permutations: int = N_PERMUTATIONS,
                      seed: int = SEED) -> tuple[dict, dict]:
    """Draw the null: `(path statistics, invariant statistics)`, each a dict of
    name -> array of length `n_permutations`.

    Deterministic in `seed` (`np.random.default_rng`), so an artifact is
    reproducible. Every draw is a full reordering of the SAME observations —
    `rng.permutation`, never `rng.choice`: sampling with replacement would
    change the multiset and destroy the invariance this capability's whole
    reading rests on.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) < 2:
        raise ValueError(
            f"a permutation null needs at least 2 daily returns, got {len(r)}")
    rng = np.random.default_rng(seed)
    paths = {key: np.empty(n_permutations, dtype=float)
             for key in PATH_STATISTICS}
    invariants = {key: np.empty(n_permutations, dtype=float)
                  for key in INVARIANT_STATISTICS}
    for i in range(n_permutations):
        shuffled = rng.permutation(r)
        for key, value in path_statistics(shuffled).items():
            paths[key][i] = value
        for key, value in invariant_statistics(shuffled).items():
            invariants[key][i] = value
    return paths, invariants


def _percentile_of(observed: float, null: np.ndarray) -> float:
    """Where the observed value sits inside the null, in percent, ties at the
    midpoint. Reported beside the p-values because a percentile answers "how
    unusual" without committing to a tail."""
    values = np.asarray(null, dtype=float)
    less = float(np.sum(values < observed))
    equal = float(np.sum(values == observed))
    return float(100.0 * (less + equal / 2.0) / len(values))


def _charts(out_dir: Path, strategy: str, observed: dict,
            nulls: dict) -> list[dict]:
    """One null histogram per statistic, with the observed value marked.

    `chiruta.engine.plots.mc_histogram` is the existing primitive for exactly
    this shape (a simulated distribution with the observed value drawn on it),
    used here rather than adding one: a new primitive would change the frozen
    engine.
    """
    specs = [
        ("mdd", "01_null_max_drawdown.png", "max drawdown (fraction)",
         "Permutation null — max drawdown"),
        ("ulcer", "02_null_ulcer.png", "Ulcer Index",
         "Permutation null — Ulcer Index"),
        ("underwater_days", "03_null_underwater.png",
         "longest underwater spell (trading days)",
         "Permutation null — longest underwater spell"),
    ]
    artifacts = []
    for key, filename, xlabel, title in specs:
        path = mc_histogram(
            nulls[key], float(observed[key]),
            f"{title} — {strategy} (IS, {len(nulls[key]):,} permutations)",
            xlabel, out_dir / filename)
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})
    return artifacts


def _note(out_dir: Path, ctx: Context, m: dict, last_day: pd.Timestamp) -> dict:
    path = Path(out_dir) / "permutation_test.md"
    path.write_text(
        f"# {ctx.strategy} — permutation test on the ORDER of daily P&L "
        f"(in-sample)\n\n"
        f"Permutations (B)      : {m['perm_n_permutations']:,}\n"
        f"Seed                  : {m['perm_seed']}\n"
        f"Daily returns (n)     : {m['perm_n_days']:,}\n"
        f"Last in-sample day    : {last_day.date()}\n\n"
        "## READ THIS BEFORE READING ANY NUMBER BELOW\n\n"
        "Shuffling a series of daily returns re-uses **every single daily "
        "outcome exactly once**. The shuffle therefore **preserves** the "
        "unconditional return distribution — the exact **multiset** of daily "
        "outcomes, and with it the mean, the standard deviation, the skew, "
        "the kurtosis, the **total compounded return** and the **Sharpe "
        "ratio**. Those statistics **cannot move** under a permutation. Not "
        "approximately: at all. This capability measures that rather than "
        "asserting it — across all "
        f"{m['perm_n_permutations']:,} draws the largest absolute change in "
        f"the annualized Sharpe was "
        f"**{m['perm_sharpe_max_abs_deviation']:.3e}** and in the total "
        f"compounded return **{m['perm_total_return_max_abs_deviation']:.3e}**,"
        " which is floating-point summation noise.\n\n"
        "What the shuffle **destroys** is **serial dependence**: "
        "**autocorrelation**, **volatility clustering**, momentum and "
        "mean-reversion between one day and the next, and the **drawdown path "
        "structure** that all of them produce.\n\n"
        "**Therefore this is a test of ORDERING, and it is not a test of "
        "edge.** It asks whether the sequence in which these particular daily "
        "results arrived is unusual, given that they arrived at all. A "
        "strategy whose claim rests on the return distribution — on the mean, "
        "the Sharpe, the win rate, the shape of the daily outcomes — **is not "
        "tested by it**, and a small p-value below is not evidence that such a "
        "strategy works, nor a large one evidence that it does not.\n\n"
        "## The statistics that CAN move, and both tails of each\n\n"
        "| statistic | observed | null mean | null p5 | null p95 | percentile "
        "of observed | p (at least as bad) | p (at least as good) |\n"
        "|---|---|---|---|---|---|---|---|\n"
        f"| max drawdown | {m['perm_mdd_observed']:.6f} | "
        f"{m['perm_mdd_null_mean']:.6f} | {m['perm_mdd_null_p5']:.6f} | "
        f"{m['perm_mdd_null_p95']:.6f} | "
        f"{m['perm_mdd_observed_percentile']:.2f}% | "
        f"{m['perm_mdd_p_at_least_as_deep']:.4f} | "
        f"{m['perm_mdd_p_at_least_as_shallow']:.4f} |\n"
        f"| Ulcer Index | {m['perm_ulcer_observed']:.6f} | "
        f"{m['perm_ulcer_null_mean']:.6f} | {m['perm_ulcer_null_p5']:.6f} | "
        f"{m['perm_ulcer_null_p95']:.6f} | "
        f"{m['perm_ulcer_observed_percentile']:.2f}% | "
        f"{m['perm_ulcer_p_at_least_as_high']:.4f} | "
        f"{m['perm_ulcer_p_at_least_as_low']:.4f} |\n"
        f"| longest underwater spell (days) | "
        f"{m['perm_underwater_observed']:.0f} | "
        f"{m['perm_underwater_null_mean']:.2f} | "
        f"{m['perm_underwater_null_p5']:.0f} | "
        f"{m['perm_underwater_null_p95']:.0f} | "
        f"{m['perm_underwater_observed_percentile']:.2f}% | "
        f"{m['perm_underwater_p_at_least_as_long']:.4f} | "
        f"{m['perm_underwater_p_at_least_as_short']:.4f} |\n\n"
        "Max drawdown is a NEGATIVE fraction, so \"at least as bad\" means "
        "**at least as deep** — the left tail. The Ulcer Index and the "
        "underwater spell are positive badness measures, so for them \"at "
        "least as bad\" is the right tail. Neither tail is privileged and "
        "neither is \"the\" p-value: which one is interesting depends on "
        "whether you are asking if the sequencing was unusually punishing or "
        "unusually kind, and those are opposite questions.\n\n"
        "## The p-value convention\n\n"
        "`p = (1 + #{draws at least as extreme}) / (B + 1)`. The observed "
        "ordering is itself one of the orderings the null admits, so it "
        "belongs in the count — Davison & Hinkley, *Bootstrap Methods and "
        "their Application* (CUP, 1997) §4.2.2. The consequence is the one "
        "Phipson & Smyth name in their title (*Permutation P-values Should "
        "Never Be Zero*, Stat. Appl. Genet. Mol. Biol. 9(1), 2010): no "
        "p-value here can be 0, because B draws cannot tell \"impossible\" "
        f"from \"not seen in {m['perm_n_permutations']:,} draws\". The "
        f"smallest value reportable is 1/(B+1) = "
        f"{1.0 / (m['perm_n_permutations'] + 1):.6f}.\n\n"
        "## Method and sources\n\n"
        "The randomization test: R. A. Fisher, *The Design of Experiments* "
        "(Oliver & Boyd, 1935) ch. III; E. J. G. Pitman (1937), *Significance "
        "Tests Which May be Applied to Samples from any Population*, Suppl. "
        "JRSS 4(1).\n\n"
        "The premise that a financial return series is not IID — which is why "
        "shuffling changes anything at all — is stated in López de Prado's "
        "chapter 7: "
        "§7.3 "
        "(\"observations cannot be assumed to be drawn from an IID process\") "
        "and that chapter's Exercise 1, which asks why shuffling defeats the "
        "purpose of k-fold CV on financial data. Marcos López de Prado, "
        "*Advances in Financial Machine Learning* (Wiley, 2018), ch. 7. "
        "There, shuffling is the MISTAKE. Here it is the instrument: the "
        "serial structure is destroyed deliberately, so that what is left is "
        "a null in which only the ordering was randomized.\n\n"
        "Depth is `chiruta.engine.metrics.max_drawdown` and the Ulcer Index is "
        "`chiruta.analyses.drawdown.ulcer_index`, both imported rather than "
        "re-derived, so nothing here can publish a drawdown that disagrees "
        "with the one the rest of the pipeline publishes.\n\n"
        "## No verdict\n\n"
        "`verdicts` is `[]`. No significance level is pre-registered "
        "anywhere, and \"p below 0.05 fails\" would be a rubric item "
        "nobody pre-registered. The numbers above are reported; the "
        "reading is yours.\n\n"
        + hurdle_note(m) +
        "\nAll windows are IN-SAMPLE. Nothing here reads a bar at or past "
        "`is_end`.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "permutation test note"}


@register("permutation_test", category="validation", stage="sensitivity",
          description="Permutation null for the ORDERING of in-sample daily "
                      "P&L: max drawdown, Ulcer Index and longest underwater "
                      "spell against a null that reuses every daily outcome "
                      "exactly once. Empirical p-values in both tails, "
                      "(1+k)/(B+1) so none can be zero. The shuffle preserves "
                      "the return distribution — Sharpe and total return "
                      "cannot move — so this tests ordering, not edge. Reports "
                      "the Harvey-Liu-Zhu t hurdle; gates nothing; emits no "
                      "verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]      # IS-only; stage says so
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy} before is_end "
            f"{is_end.date()}")

    results, _diag = run_backtest(frame, ctx.config, ctx.params, ctx.generate)
    r_full = price2return(results["AUM"].values)
    keep = ~np.isnan(r_full)
    r = r_full[keep]
    dates = pd.to_datetime(results["Date"]).values[keep]
    if len(r) < 2:
        raise ValueError(
            f"permutation_test needs at least 2 daily returns for "
            f"{ctx.strategy}; the in-sample backtest produced {len(r)}")

    observed = path_statistics(r)
    observed_invariants = invariant_statistics(r)
    nulls, invariants = null_distribution(r, N_PERMUTATIONS, SEED)

    metrics = {
        "perm_n_permutations": N_PERMUTATIONS,
        "perm_seed": SEED,
        "perm_n_days": int(len(r)),
        # The invariance control. Machine noise by construction; a number that
        # is not machine noise means the shuffle was not a shuffle.
        "perm_sharpe_max_abs_deviation": float(np.max(np.abs(
            invariants["sharpe"] - observed_invariants["sharpe"]))),
        "perm_total_return_max_abs_deviation": float(np.max(np.abs(
            invariants["total_return"] - observed_invariants["total_return"]))),
        "perm_mean_max_abs_deviation": float(np.max(np.abs(
            invariants["mean"] - observed_invariants["mean"]))),
        "perm_sd_max_abs_deviation": float(np.max(np.abs(
            invariants["sd"] - observed_invariants["sd"]))),
        "perm_sharpe_annualized": observed_invariants["sharpe"],
        "perm_total_return": observed_invariants["total_return"],
    }
    for key, prefix, bad_side in (("mdd", "perm_mdd", "left"),
                                  ("ulcer", "perm_ulcer", "right"),
                                  ("underwater_days", "perm_underwater",
                                   "right")):
        null = nulls[key]
        obs = float(observed[key])
        metrics[f"{prefix}_observed"] = obs
        metrics[f"{prefix}_null_mean"] = float(np.mean(null))
        metrics[f"{prefix}_null_sd"] = float(np.std(null, ddof=0))
        metrics[f"{prefix}_null_p5"] = float(np.percentile(null, 5))
        metrics[f"{prefix}_null_p50"] = float(np.percentile(null, 50))
        metrics[f"{prefix}_null_p95"] = float(np.percentile(null, 95))
        metrics[f"{prefix}_observed_percentile"] = _percentile_of(obs, null)
        good_side = "right" if bad_side == "left" else "left"
        bad_name, good_name = {
            "perm_mdd": ("p_at_least_as_deep", "p_at_least_as_shallow"),
            "perm_ulcer": ("p_at_least_as_high", "p_at_least_as_low"),
            "perm_underwater": ("p_at_least_as_long", "p_at_least_as_short"),
        }[prefix]
        metrics[f"{prefix}_{bad_name}"] = empirical_p_value(obs, null, bad_side)
        metrics[f"{prefix}_{good_name}"] = empirical_p_value(obs, null,
                                                             good_side)
    metrics.update(hurdle_report(r))

    out_dir = condition_out_dir(ctx, "permutation_test")
    null_csv = out_dir / "null_distribution.csv"
    pd.DataFrame({
        "draw": np.arange(1, N_PERMUTATIONS + 1),
        "max_drawdown": nulls["mdd"],
        "ulcer_index": nulls["ulcer"],
        "longest_underwater_days": nulls["underwater_days"],
        # Carried into the CSV on purpose: a reader can verify the invariance
        # claim from the artifact instead of taking the metric's word for it.
        "sharpe_annualized": invariants["sharpe"],
        "total_return": invariants["total_return"],
    }).to_csv(null_csv, index=False, float_format="%.17g")

    last_day = pd.Timestamp(dates[-1])
    artifacts = [
        {"type": "csv", "uri": null_csv.as_posix(),
         "label": "permutation null distribution"},
        _note(out_dir, ctx, metrics, last_day),
        *_charts(out_dir, ctx.strategy, observed, nulls),
    ]
    return build_condition_result(ctx, "permutation_test", out_dir, metrics,
                                  artifacts, started_at, status="pass",
                                  category="validation")
