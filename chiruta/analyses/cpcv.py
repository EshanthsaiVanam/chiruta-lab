"""cpcv capability: Combinatorial Purged Cross-Validation, ADAPTED to
rule-based daily-P&L parameter selection.

THE ADAPTATION IS THE POINT OF THIS DOCSTRING, AND IT IS NOT GLOSSED. The
method comes from Marcos López de Prado, *Advances in Financial Machine
Learning* (Wiley, 2018), chapters 7 and 12:

  * chapter 7 — §7.4.1 purging, §7.4.2 embargo, §7.4.3 the PurgedKFold class.
  * chapter 12 — §12.4.1 combinatorial splits, §12.4.2 the CPCV backtesting
    algorithm, §12.4.3 the (N, k) choices.

**THIS IS NOT THE SETTING THE BOOK DESCRIBES.** The book's subject is a fitted
ML CLASSIFIER trained on labelled features, where each observation carries a
LABEL formed over an interval `[t_{i,0}, t_{i,1}]` — a triple-barrier label,
say — and two observations leak into one another when those intervals overlap
(§7.4.1's three sufficient conditions). Purging removes training observations
whose label windows overlap the test window; the embargo removes training
observations that immediately follow it, because features exhibit serial
correlation (§7.4.2).

Here there is no classifier, no label and no fitted model. There is a
rule-based strategy with a parameter, and one daily P&L observation per trading
day. Five things therefore have to be re-stated rather than assumed, and all
five are also written into the served artifact:

1. WHAT PLAYS THE ROLE OF THE LABEL WINDOW. Each observation is one day's P&L,
   and it is a function of an INFORMATION WINDOW that runs BACKWARD from that
   day: the engine sizes every stop from an ATR computed over `atr_period`
   prior daily bars and shifted one day, and `prev_close` / `prev_day_ret` are
   `shift(1)` on the daily grid. So the analogue of `[t_{i,0}, t_{i,1}]` is
   `[t − L, t]` with `L = atr_period + 1`.

   THE DIRECTION IS REVERSED, and that changes the purge. The book's label
   window runs FORWARD from the feature, so overlap there is mostly a forward
   phenomenon. A backward window makes overlap SYMMETRIC — two days overlap
   whenever `|i − j| <= L` — so purging here removes training days on BOTH
   sides of the test set. That is a derivation, not the chapter's rule
   transcribed, and stating it as if it were the chapter's would be the exact
   failure this repository cares most about.

2. WHAT "LEAKAGE" MEANS WITH NO FITTED MODEL. The thing being fitted is the
   PARAMETER SELECTION: `setup_bars` is chosen by maximising Sharpe over the
   training days, and that single choice is then evaluated on the test days.
   If training days overlap the test days' information windows — the ATR
   warm-up and the prior-day features spanning the fold boundary — the
   selection was made partly on the test window's own information, so the test
   Sharpe is optimistic. That is a narrower leakage channel than the book's (a
   one-dimensional argmax over nine values has far less capacity to absorb
   leaked information than a fitted classifier), and it is narrower in a
   direction that matters: the numbers here measure SELECTION INSTABILITY, not
   model generalization.

3. WHY AN EMBARGO IS STILL NEEDED even though nothing is fitted. Purging only
   removes overlap of the information window. It does not remove the fact that
   returns are serially dependent: VOLATILITY CLUSTERING and regime persistence
   mean a training day sitting immediately after a test block carries
   information about the test block's regime even when no window overlaps.
   That is the same justification §7.4.2 gives — there it is serial correlation
   in the FEATURES; here it is serial dependence in the P&L series itself. The
   embargo is applied AFTER each contiguous test block only, which is the
   chapter's own direction and its own reason: training observations that
   PREDATE a test set contain only information already available when the test
   began.

4. WHERE THE ANALOGY IS IMPERFECT — three residuals, named.
   (a) THE PURGE HORIZON IS A LOWER BOUND. `atr_period + 1` covers the engine's
       ATR and the shifted prior-day columns. It does NOT cover a
       `daily_features` hook's own lookback — a 50-day SMA has an information
       window far wider — and nothing in this repository can introspect a hook
       to discover that. Where the purge is too short, some overlapping
       training days survive and the path Sharpes are optimistic by an unknown
       amount.
   (b) THE ENGINE IS NOT RE-RUN PER FOLD. Each configuration's daily P&L is
       computed ONCE over the whole in-sample window (`_trials.trial_matrix`)
       and then SLICED by fold. It has to be: a CPCV training set is
       NON-CONTIGUOUS by construction, and a frozen-engine run over a
       fragmented day list would have a wrong warm-up at every fragment
       boundary. A walk-forward analysis CAN re-run per window because its
       windows are contiguous; this one cannot.

       THE RESIDUAL HAS TWO SOURCES, AND THE ALWAYS-ON ONE IS THE SURPRISE.
       The engine (`chiruta/engine/engine.py`) sizes every position as

           shares = math.floor(min(prev_aum * risk / (entry * stop),
                                   max_Lev * prev_aum / entry))

       and `math.floor` wraps the `min` of BOTH terms. So the share count is
       rounded down on EVERY TRADING DAY, whether or not leverage ever binds,
       and the sliced daily return therefore depends on the AUM trajectory it
       was computed along — which a fold-only run would not have reproduced,
       because it compounds over a path's surviving days only. This source is
       ALWAYS ON. It is not confined to drawdowns, and attributing the whole
       approximation to `max_Lev` would understate how broadly slicing is
       approximate.

       Its size is `O(1/shares)` and is MEASURED per run rather than asserted:
       `cpcv_shares_median`, `cpcv_one_share_pct_median`,
       `cpcv_shares_min` and `cpcv_shares_max` are emitted in the metrics and
       quoted in the note. `max_Lev` is the SECOND source — larger where it
       applies, but conditional — and `cpcv_maxlev_binding_days` counts
       the days it COULD have bound, an upper bound whose derivation and whose
       limit are both stated in `sizing_measurements` and in the served note.

       What it costs: flooring moves every traded day's return a little, and
       its effect on the whole-window Sharpe shrinks as the share counts grow
       (one share is a smaller fraction of a larger position). The
       approximation is real and always on; the run's own one-share
       percentage is served so its size is measured, not assumed.
   (c) THERE IS ONE PARAMETER. `_trials.py` records why the trial space in this
       repository is one-dimensional (`setup_bars` is the only `EngineConfig`
       knob that changes the SIGNAL rather than the costs). CPCV's power grows
       with the size of the thing being selected; over nine values it is a
       modest test.

5. WHAT THE NUMBERS THEREFORE DO AND DO NOT LICENSE. They license: "across φ
   distinct combinatorial paths, with training observations overlapping each
   test window removed, the parameter chosen on training data produced this
   distribution of Sharpe ratios". They do NOT license "this is an
   out-of-sample result" — every day used here is INSIDE the strategy's own
   in-sample window, and this repository has exactly one out-of-sample result,
   spent once, under `chiruta/analyses/oos.py`. Nor do they license the book's own
   claim about false-discovery rates, which is derived for a fitted classifier
   over a large hypothesis space.

PARAMETERS LIVE IN `chiruta/params/`. N, k, the embargo fraction and the
purge horizon's extra day are read from
`chiruta/params/validation/cpcv-parameters.v1.md` through
`_prereg.load_tolerance`, and the document's sha256 is emitted in the metrics.

NO VERDICT. `verdicts` is `[]`. No CPCV threshold is pre-registered anywhere in
the parameter documents — the `walk_forward` / `dsr_pbo` precedent. The
Harvey-Liu-Zhu t-hurdle is reported in the metrics and gates nothing
(`chiruta/analyses/_hurdle.py`).

THE HURDLE IS REPORTED ON THE BASELINE SERIES, NOT ON THE STACKED PATHS. The
phi paths TILE the same sample — each covers every in-sample day exactly once
— so concatenating them gives phi*T rows carrying T days of information, and a
one-sample t divides by sqrt(n). The stacked t can therefore land above the
hurdle where the honest t on the actual days is below it, from arithmetic alone.
The CPCV-specific figures are the PER-PATH t-statistics, each on one path's
own observations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from chiruta.engine.metrics import sharpe_ratio  # noqa: E402
from chiruta.engine.plots import mc_histogram  # noqa: E402

from . import Context, register  # noqa: E402
from ._conditions import (build_condition_result, condition_out_dir,  # noqa: E402
                          now_iso)
from ._multitrade import refuse_if_multi_trade  # noqa: E402
from ._hurdle import (hurdle_note, hurdle_report,  # noqa: E402
                      t_statistic)
from ._prereg import load_tolerance  # noqa: E402
from ._trials import (SUPPORTED_ENTRY_TYPE, config_for,  # noqa: E402
                      param_grid, run_config, trial_matrix)

PARAMS = Path(__file__).resolve().parents[1] / "params"

#: The versioned parameter document. Read, never inlined.
PARAMS_DOC = PARAMS / "validation" / "cpcv-parameters.v1.md"

#: Heading labels `_prereg.load_tolerance` selects on. Each must match exactly
#: one heading in the document, and the reader refuses if it does not.
GROUPS_LABEL = "CPCV groups N"
K_LABEL = "CPCV test groups per split k"
EMBARGO_LABEL = "CPCV embargo fraction of the in-sample window"
PURGE_EXTRA_LABEL = "CPCV purge horizon beyond the ATR window, in trading days"

#: The role each observation plays in one split. Ordered so the split diagram's
#: colour bar reads train -> test -> purged -> embargoed.
ROLE_TRAIN, ROLE_TEST, ROLE_PURGED, ROLE_EMBARGOED = 0, 1, 2, 3


@dataclass(frozen=True)
class CpcvParameters:
    """Every free choice this capability makes, and where they were read."""
    n_groups: int
    k: int
    embargo_fraction: float
    purge_extra_days: int
    doc: str
    doc_sha256: str


@dataclass(frozen=True)
class Split:
    """One train/test split, with the two removed sets kept SEPARATE.

    Purged and embargoed are not merged into one "excluded" list on purpose:
    they are removed for different reasons and a reader auditing the adaptation
    needs to see which mechanism removed what. The four index arrays partition
    the sample exactly.
    """
    test_groups: tuple[int, ...]
    train: np.ndarray
    test: np.ndarray
    purged: np.ndarray
    embargoed: np.ndarray


def load_parameters(path: Path | str | None = None) -> CpcvParameters:
    """Read N, k, the embargo fraction and the purge extra from the document.

    `path` is a parameter so a test can prove the values are READ: point this
    at a document stating other numbers and it returns those. A reader that
    could not do that would be four literals wearing a document's name.
    """
    doc = PARAMS_DOC if path is None else Path(path)
    n_groups, sha = load_tolerance(GROUPS_LABEL, doc)
    k, _ = load_tolerance(K_LABEL, doc)
    embargo, _ = load_tolerance(EMBARGO_LABEL, doc)
    purge_extra, _ = load_tolerance(PURGE_EXTRA_LABEL, doc)
    return CpcvParameters(n_groups=int(n_groups), k=int(k),
                          embargo_fraction=float(embargo),
                          purge_extra_days=int(purge_extra),
                          doc=doc.as_posix(), doc_sha256=sha)


def group_bounds(n_obs: int, n_groups: int) -> list[tuple[int, int]]:
    """Contiguous, UNSHUFFLED groups, sized as ch. 12 §12.4.2 specifies:
    groups 1..N-1 of size floor(T/N) and the Nth of size T - floor(T/N)(N-1).

    NOT `np.array_split`, which distributes the remainder to the FIRST groups
    instead: at T=20, N=6 the chapter gives [3,3,3,3,3,5] and array_split gives
    [4,4,3,3,3,3]. Citing the chapter and then using array_split would be
    presenting one construction under another's name, and a test pins the
    difference.
    """
    if n_groups < 2:
        raise ValueError(f"CPCV needs at least 2 groups, got {n_groups}")
    if n_obs < n_groups:
        raise ValueError(
            f"CPCV needs at least as many observations as groups: {n_obs} "
            f"observations for {n_groups} groups")
    size = n_obs // n_groups
    bounds = [(i * size, (i + 1) * size) for i in range(n_groups - 1)]
    bounds.append(((n_groups - 1) * size, n_obs))
    return bounds


def splits(n_groups: int, k: int) -> list[tuple[int, ...]]:
    """Every way to choose k of N groups as the test set — ch. 12 §12.4.1's
    C(N, k) combinations, in ascending lexicographic order."""
    if not 1 <= k < n_groups:
        raise ValueError(
            f"CPCV needs 1 <= k < N; got k={k}, N={n_groups}")
    return list(combinations(range(n_groups), k))


def n_paths(n_groups: int, k: int) -> int:
    """φ[N, k] = k·C(N, k)/N — ch. 12 §12.4.1. Every group is tested in the
    same number of splits, so this is an integer."""
    return k * math.comb(n_groups, k) // n_groups


def assign_paths(n_groups: int, k: int,
                 all_splits: list[tuple[int, ...]]) -> list[dict[int, int]]:
    """φ backtest paths, each a mapping group -> index of the split that
    supplies that group's test forecast (ch. 12 §12.4.1, Figure 12.2).

    Each group is tested in exactly C(N-1, k-1) = φ splits. Path p takes, for
    every group, the p-th split (in ascending split order) in which that group
    is tested. Together the φ paths use every (group, split) test assignment
    exactly once, which is the property that makes them paths rather than
    arbitrary re-samplings — and a test asserts it.
    """
    tested_in: dict[int, list[int]] = {g: [] for g in range(n_groups)}
    for index, groups in enumerate(all_splits):
        for g in groups:
            tested_in[g].append(index)
    phi = n_paths(n_groups, k)
    return [{g: tested_in[g][p] for g in range(n_groups)} for p in range(phi)]


def _blocks(indices: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of consecutive positions in a sorted index array, as
    (start, end) inclusive. Two ADJACENT test groups form ONE block, so the
    embargo runs once from the end of the pair rather than once per group."""
    if len(indices) == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [len(indices) - 1]))
    return [(int(indices[s]), int(indices[e])) for s, e in zip(starts, ends)]


def purge_and_embargo(n_obs: int, bounds: list[tuple[int, int]],
                      test_groups, purge_horizon: int,
                      embargo: int) -> Split:
    """The adaptation, in code. Returns the four disjoint index sets.

    PURGE is SYMMETRIC: a training day within `purge_horizon` of ANY test day
    is removed, on either side. Here an observation's information window runs
    BACKWARD from it (`[t − L, t]`), so two observations share information
    whenever `|i − j| <= L` — see the module docstring, item 1. The book's
    forward label windows make its purge look one-sided in the common case;
    transcribing that shape here would leave overlapping days in the training
    set on the left of every test block.

    EMBARGO is ONE-SIDED, applied only after each contiguous test block, which
    is ch. 7 §7.4.2's own rule and its own reason: training observations that
    predate a test set carry only information that was already available when
    the test began.

    An observation removed by both mechanisms is counted as PURGED, so the four
    sets partition the sample and no observation is double-counted in the
    artifact's tallies. That ordering is stated rather than incidental: purging
    is the stronger claim (the windows genuinely overlap), and reporting such a
    day as "embargoed" would understate how much overlap the purge found.
    """
    test = np.concatenate([np.arange(bounds[g][0], bounds[g][1])
                           for g in sorted(test_groups)]).astype(int)
    test_set = set(test.tolist())

    purged: set[int] = set()
    if purge_horizon > 0:
        for j in test:
            lo = max(0, j - purge_horizon)
            hi = min(n_obs - 1, j + purge_horizon)
            purged.update(i for i in range(lo, hi + 1) if i not in test_set)

    embargoed: set[int] = set()
    if embargo > 0:
        for _start, end in _blocks(np.sort(test)):
            for i in range(end + 1, min(n_obs, end + 1 + embargo)):
                if i not in test_set and i not in purged:
                    embargoed.add(i)

    train = np.array(sorted(set(range(n_obs)) - test_set - purged - embargoed),
                     dtype=int)
    if len(train) == 0:
        raise ValueError(
            f"CPCV split on groups {tuple(sorted(test_groups))} left an EMPTY "
            f"training set: {len(test_set)} test observations, {len(purged)} "
            f"purged at horizon {purge_horizon}, {len(embargoed)} embargoed at "
            f"{embargo}, out of {n_obs}. A parameter cannot be selected on "
            "nothing. Either the window is too short for this partition or the "
            "purge horizon is too wide for these group sizes — both are "
            "refusals, not defaults.")
    return Split(test_groups=tuple(sorted(test_groups)), train=train, test=test,
                 purged=np.array(sorted(purged), dtype=int),
                 embargoed=np.array(sorted(embargoed), dtype=int))


def select(matrix: np.ndarray, columns: list[int],
           train: np.ndarray) -> tuple[int, float]:
    """Choose the configuration with the highest TRAIN Sharpe.

    Selection is by `chiruta.engine.metrics.sharpe_ratio`, the same statistic
    a walk-forward selection uses and the same one the rest of the repository
    reports — so the criterion is not a private one. Ties break
    to the SMALLEST `setup_bars` (strict `>` over an ascending grid), stated
    rather than left to whatever order a container happened to have.
    """
    best_col, best_sr = columns[0], -np.inf
    for position, value in enumerate(columns):
        sr = float(sharpe_ratio(matrix[train, position]))
        if sr > best_sr:
            best_col, best_sr = value, sr
    return best_col, float(best_sr)


def leverage_capacity(results) -> pd.Series:
    """The UNROUNDED `max_Lev` share capacity of each traded day, exactly.

    The engine records
    `margin_pct = shares * entry / (prev_aum * max_Lev) * 100`, and the
    capacity the engine took the `min` over is `max_Lev * prev_aum / entry`.
    Multiply the two and everything but `shares * 100` cancels, so the
    capacity is `100 * shares / margin_pct`: prev_aum, entry and max_Lev all
    drop out and nothing has to be re-derived or guessed.
    """
    traded = results[results["in_trade"] == 1]
    return (100.0 * traded["shares"].astype(float)
            / traded["margin_pct"].astype(float)).rename("leverage_capacity")


def sizing_measurements(results) -> dict:
    """Per-run evidence for residual (b), measured rather than asserted.

    The engine floors the share count on EVERY trading day, so
    the relative sizing error is `O(1/shares)` and its size depends on this
    strategy's own share counts — not on a figure measured for some other
    strategy. Quoting a reference number in another run's artifact would be a
    number describing a run that did not happen.

    `cpcv_maxlev_binding_days` IS AN UPPER BOUND AND IS SERVED AS ONE. The
    engine computes `shares = floor(min(risk_capacity, leverage_capacity))`, so
    the question "which term bound?" is about the two capacities BEFORE the
    floor, and post-floor margin utilisation cannot answer it. The leverage
    capacity is recoverable exactly (`leverage_capacity` above). The RISK
    capacity, `prev_aum * risk / (entry * stop)`, is NOT: the engine's result
    frame carries neither the entry price nor the stop distance, and the
    engine is frozen, so it cannot be made to. One direction is therefore
    decidable and one is not — when `floor(leverage_capacity) > shares` the
    leverage term CANNOT have been the minimum, and when
    `floor(leverage_capacity) == shares` it may have been and may not. The
    count is the second set: every day on which `max_Lev` could have bound,
    which is an upper bound on the days it did.

    `cpcv_one_share_pct_*` IS THE SIZING RESOLUTION, NOT THE ROUNDING LOSS, and
    is deliberately not named `cpcv_share_rounding_pct_*`, which would say
    otherwise. `100 / shares` is what ONE WHOLE SHARE is worth as a
    percentage of the position. The loss actually taken to `floor` is
    `100 * (ideal - floor(ideal)) / ideal`, which needs each day's PRE-FLOOR
    ideal count, and that is `min(risk_capacity, leverage_capacity)`: the
    leverage term is recoverable exactly (above), the RISK term is not, for the
    same reason given below — the result frame carries neither the entry price
    nor the stop distance and the engine is frozen. So the loss cannot be measured
    here and the number is named for what it is.

    IT IS A STRICT UPPER BOUND on that loss, which is why it is still worth
    serving: flooring discards strictly less than one whole share. The two are
    not near each other. For an ideal position of exactly 1,000 shares the loss
    is 0.000% and this number is 0.100%; for 1,000.01 ideal shares the loss is
    0.001%, a hundred times smaller than the bound.

    A `margin_pct >= 99.99` test would not even be a lower bound. With
    previous AUM 100, `max_Lev` 1, an entry of 30 and a risk-based capacity of
    10 shares, the leverage capacity of 3.333 shares IS the minimum and
    therefore binds; flooring gives 3 shares and a `margin_pct` of 90%, which
    that test would count as no binding day at all.
    """
    traded = results[results["in_trade"] == 1]
    shares = traded["shares"].astype(float)
    margin = traded["margin_pct"].astype(float)
    if len(shares) == 0:
        return {"cpcv_traded_days": 0, "cpcv_shares_min": 0.0,
                "cpcv_shares_median": 0.0, "cpcv_shares_max": 0.0,
                "cpcv_one_share_pct_median": 0.0,
                "cpcv_one_share_pct_worst": 0.0,
                "cpcv_maxlev_binding_days": 0}
    return {
        "cpcv_traded_days": int(len(shares)),
        "cpcv_shares_min": float(shares.min()),
        "cpcv_shares_median": float(shares.median()),
        "cpcv_shares_max": float(shares.max()),
        "cpcv_one_share_pct_median": float(100.0 / shares.median()),
        # WORST is the SMALLEST position, because the error is 1/shares.
        "cpcv_one_share_pct_worst": float(100.0 / shares.min()),
        # `<=` rather than `==`: the capacity is never below the share count
        # it was floored into, so the only way floor(capacity) can land under
        # `shares` is the last bit of a float division.
        "cpcv_maxlev_binding_days": int(
            (np.floor(100.0 * shares / margin) <= shares).sum()),
    }


def _split_diagram(out_dir: Path, strategy: str, n_obs: int,
                   split_list: list[Split], dates: pd.DatetimeIndex) -> str:
    """Figure 12.1's analogue, with the two removed sets drawn.

    The chapter's figure marks tested groups with a cross and leaves the rest
    unmarked. That is not enough here: the whole adaptation lives in WHICH
    observations purging and the embargo take out, and a diagram that showed
    only train/test would hide it. Drawn with matplotlib directly —
    `chiruta.engine.plots` has no categorical-raster primitive, and adding one
    would change the frozen engine.
    """
    grid = np.full((len(split_list), n_obs), ROLE_TRAIN, dtype=np.int8)
    for row, split in enumerate(split_list):
        grid[row, split.test] = ROLE_TEST
        grid[row, split.purged] = ROLE_PURGED
        grid[row, split.embargoed] = ROLE_EMBARGOED
    colours = ["#d5dbdb", "#2980b9", "#c0392b", "#e67e22"]
    fig, ax = plt.subplots(figsize=(12, 0.36 * len(split_list) + 2.2))
    ax.imshow(grid, aspect="auto", interpolation="nearest",
              cmap=ListedColormap(colours), vmin=0, vmax=3)
    ax.set_yticks(range(len(split_list)))
    ax.set_yticklabels([f"S{i + 1} {s.test_groups}"
                        for i, s in enumerate(split_list)], fontsize=7)
    ticks = np.linspace(0, n_obs - 1, min(8, n_obs)).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([pd.Timestamp(dates[t]).strftime("%Y-%m-%d")
                        for t in ticks], rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("in-sample trading day")
    ax.set_ylabel("split (test groups)")
    ax.set_title(f"CPCV splits — {strategy}: what purging and the embargo "
                 f"remove (IS only)", fontsize=10)
    ax.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(
        colours, ("train", "test", "purged", "embargoed"))],
        ncol=4, fontsize=8, loc="upper center",
        bbox_to_anchor=(0.5, -0.30))
    fig.tight_layout()
    path = Path(out_dir) / "01_splits.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path.as_posix()


def _note(out_dir: Path, ctx: Context, m: dict, grid: list[int],
          params: CpcvParameters, last_day: pd.Timestamp) -> dict:
    path = Path(out_dir) / "cpcv.md"
    path.write_text(
        f"# {ctx.strategy} — Combinatorial Purged Cross-Validation "
        f"(ADAPTED, in-sample)\n\n"
        f"Groups (N)               : {m['cpcv_n_groups']}\n"
        f"Test groups per split (k): {m['cpcv_k']}\n"
        f"Splits C(N, k)           : {m['cpcv_n_splits']}\n"
        f"Backtest paths phi[N,k]  : {m['cpcv_n_paths']}\n"
        f"In-sample observations   : {m['cpcv_n_days']:,}\n"
        f"Last in-sample day       : {last_day.date()}\n"
        f"Purge horizon            : {m['cpcv_purge_horizon_days']} trading "
        f"days (atr_period {ctx.config.atr_period} + "
        f"{params.purge_extra_days})\n"
        f"Embargo                  : {m['cpcv_embargo_days']} trading days "
        f"({params.embargo_fraction:g} x T, ch.7 §7.4.2)\n"
        f"Configurations selected over: setup_bars {min(grid)}..{max(grid)} "
        f"({len(grid)} values)\n"
        f"Parameter document       : `{params.doc}`\n"
        f"Document sha256          : `{params.doc_sha256}`\n\n"
        "## Path Sharpe distribution\n\n"
        f"mean   : {m['cpcv_path_sharpe_mean']:.6f}\n"
        f"sd     : {m['cpcv_path_sharpe_sd']:.6f}\n"
        f"min    : {m['cpcv_path_sharpe_min']:.6f}\n"
        f"median : {m['cpcv_path_sharpe_median']:.6f}\n"
        f"max    : {m['cpcv_path_sharpe_max']:.6f}\n"
        f"paths with Sharpe <= 0 : "
        f"{m['cpcv_paths_non_positive']}/{m['cpcv_n_paths']}\n\n"
        f"For comparison, the whole in-sample window run once at the spec's "
        f"own setup_bars = {ctx.config.setup_bars} gives Sharpe "
        f"{m['cpcv_baseline_sharpe']:.6f}. That number is NOT one of the paths "
        "and is not comparable to them as a like-for-like: it uses every day "
        "and selects nothing.\n\n"
        "## Purging and the embargo, per split\n\n"
        f"purged, total across splits    : {m['cpcv_total_purged']:,}\n"
        f"embargoed, total across splits : {m['cpcv_total_embargoed']:,}\n"
        f"mean training days per split   : {m['cpcv_mean_train_days']:.1f}\n"
        f"smallest training set          : {m['cpcv_min_train_days']:,} days\n\n"
        "An observation removed by BOTH mechanisms is counted as purged, so "
        "the tallies do not double-count. `01_splits.png` draws every split "
        "with train, test, purged and embargoed observations coloured "
        "separately — the chapter's Figure 12.1 marks only the tested groups, "
        "which would hide the entire adaptation.\n\n"
        "## THE ADAPTATION — stated, not glossed\n\n"
        "Method from Marcos López de Prado, *Advances in Financial Machine "
        "Learning* (Wiley, 2018), chapter 7 (§7.4.1 "
        "purging, §7.4.2 embargo) and chapter 12 (§12.4.1 "
        "combinatorial splits, §12.4.2 the algorithm, §12.4.3 the (N, k) "
        "choice).\n\n"
        "**This is not the setting the book describes.** The book's subject is "
        "a fitted ML **classifier** trained on labelled features, where each "
        "observation carries a **label** formed over an interval "
        "`[t_i0, t_i1]` and two observations leak into one another when those "
        "intervals overlap (§7.4.1's three sufficient conditions). Here there "
        "is no classifier, no label and **no fitted model** — only a "
        "rule-based strategy with one parameter and one daily P&L observation "
        "per trading day. Five things therefore change:\n\n"
        "**1. What plays the role of the label window.** Each observation is "
        "one day's P&L, a function of an **information window** running "
        "**backward** from that day: the engine sizes every stop from an ATR "
        "over `atr_period` prior daily bars shifted one day, and `prev_close` "
        "/ `prev_day_ret` are `shift(1)` on the daily grid. The analogue of "
        "`[t_i0, t_i1]` is `[t − L, t]` with `L = atr_period + 1` = "
        f"{m['cpcv_purge_horizon_days']} days. **The direction is reversed**: "
        "the book's label window runs **forward** from the feature, so its "
        "overlap is largely a forward phenomenon, while a backward window "
        "makes overlap **symmetric** — two days overlap whenever "
        "`|i − j| <= L`. Purging here therefore removes training days on "
        "**both** sides of the test set. That is derived here, not "
        "transcribed from the chapter.\n\n"
        "**2. What leakage means with no fitted model.** The thing being fit "
        "is the **parameter selection**: `setup_bars` is chosen by maximising "
        "Sharpe on the training days and that one choice is evaluated on the "
        "test days. If training days overlap the test days' information "
        "windows — the ATR **warm-up** and the prior-day **lookback** spanning "
        "a fold boundary — the selection was made partly on the test window's "
        "own information and the test Sharpe is **optimistic**. This channel "
        "is narrower than the book's: a one-dimensional argmax over "
        f"{len(grid)} values absorbs far less leaked information than a fitted "
        "classifier. The consequence is that these numbers measure **selection "
        "instability**, not model generalization.\n\n"
        "**3. Why an embargo is still needed.** Purging removes overlap of the "
        "information window; it does not remove **serial dependence**. "
        "**Volatility clustering** and regime persistence mean a training day "
        "sitting immediately after a test block carries information about that "
        "block's regime even when no window overlaps. That is §7.4.2's own "
        "justification with the noun changed — there it is serial correlation "
        "in the FEATURES, here it is serial dependence in the P&L series "
        "itself. It is applied **after** each contiguous test block only, "
        "which is the chapter's direction and its reason: training "
        "observations that predate a test set carry only information already "
        "available when the test began.\n\n"
        "**4. Where the analogy is imperfect — three residuals, named.**\n\n"
        "  (a) **The purge horizon is a LOWER BOUND.** `atr_period + 1` covers "
        "the engine's ATR and the shifted prior-day columns. It does not cover "
        "a `daily_features` hook's own lookback — a 50-day SMA has a far wider "
        "information window — and nothing here can introspect a hook to "
        "discover that. Where the purge is too short, overlapping training "
        "days survive and the path Sharpes are **optimistic** by an unknown "
        "amount.\n\n"
        "  (b) **The engine is not re-run per fold.** Each configuration's "
        "daily P&L is computed once over the whole in-sample window and then "
        "**sliced** by fold. It has to be: a CPCV training set is "
        "**non-contiguous** by construction, and a frozen-engine run over a "
        "fragmented day list would carry a wrong warm-up at every fragment "
        "boundary. (A walk-forward analysis can re-run per window because its "
        "windows are contiguous; this cannot.)\n\n"
        "  **The residual has TWO sources, and the always-on one is the "
        "surprise.** `chiruta/engine/engine.py` sizes every position as "
        "`shares = math.floor(min(prev_aum * risk / (entry * stop), max_Lev * "
        "prev_aum / entry))`, and **`math.floor` wraps the `min` of BOTH "
        "terms**. So the share count is rounded down on **every trading day**, "
        "whether or not leverage ever binds, and a sliced daily return "
        "therefore depends on the AUM trajectory it was computed along — which "
        "a fold-only run would not have reproduced, since that compounds over "
        "a path's surviving days only. **This source is always on. It is not "
        "confined to drawdowns**, so attributing the whole approximation to "
        "`max_Lev` would understate how broadly slicing is approximate.\n\n"
        # The two "one share, % of ..." labels below, and the paragraph that
        # explains them, name the sizing RESOLUTION, not a rounding loss — do
        # not relabel them as a "rounding error".
        "  Its size is `O(1/shares)`, and it is **measured on this run** "
        "rather than asserted or borrowed from another strategy:\n\n"
        f"    traded days                    : {m['cpcv_traded_days']:,}\n"
        f"    share count (min/median/max)   : {m['cpcv_shares_min']:,.0f} / "
        f"{m['cpcv_shares_median']:,.0f} / {m['cpcv_shares_max']:,.0f}\n"
        f"    one share, % of median day     : "
        f"{m['cpcv_one_share_pct_median']:.3f}% (upper bound)\n"
        f"    one share, % of smallest day   : "
        f"{m['cpcv_one_share_pct_worst']:.3f}% (upper bound)\n"
        f"    days max_Lev COULD have bound  : "
        f"{m['cpcv_maxlev_binding_days']:,} (upper bound)\n\n"
        "  **Those two share lines are the sizing RESOLUTION, and each is an "
        "upper bound on the flooring loss rather than a measurement of it.** "
        "They say what one whole share is worth as a percentage of the "
        "position. The loss actually taken is "
        "`100 * (ideal - floor(ideal)) / ideal`, which needs the PRE-FLOOR "
        "ideal share count; flooring discards strictly less than one share, so "
        "the loss is strictly below the figure above, and it can be far below: "
        "for an ideal position of exactly 1,000 shares the loss is 0.000% "
        "where this bound is 0.100%, and for 1,000.01 ideal shares the loss is "
        "0.001%. The ideal count is not recoverable here for the same reason "
        "the `max_Lev` count below is only an upper bound — the result frame "
        "records neither the entry price nor the stop distance, and the engine "
        "is frozen — so the bound is served under its own name instead "
        "of a measurement being implied.\n\n"
        "  **`max_Lev` is the second source** — larger where it applies, but "
        "conditional. The line above is an **upper bound** and is served as "
        "one: `shares = floor(min(risk_capacity, leverage_capacity))`, so "
        "which term bound is a question about the two capacities BEFORE the "
        "floor, and post-floor margin utilisation cannot answer it. The "
        "leverage capacity is reconstructed exactly from the engine's own "
        "`shares` and `margin_pct` (`100 * shares / margin_pct`); the risk "
        "capacity, `prev_aum * risk / (entry * stop)`, is not recoverable "
        "because the result frame records neither the entry price nor the "
        "stop distance and the engine is frozen. So the count is every day on "
        "which `max_Lev` COULD have been the binding term — days where "
        "`floor(leverage_capacity) > shares` are excluded, because there the "
        "leverage term certainly was not the minimum.\n\n"
        "  **What this costs.** Flooring moves **every traded day's** return "
        "a little; its effect on the whole-window Sharpe shrinks as the share "
        "counts grow, because one share is a smaller fraction of a larger "
        "position. The approximation is real and always on, and its size on "
        "this run is stated above so a reader does not have to guess whether "
        "it might threaten a conclusion.\n\n"
        "  (c) **There is one parameter.** `chiruta/analyses/_trials.py` records why "
        "the trial space here is one-dimensional: `setup_bars` is the only "
        "`EngineConfig` knob that changes the SIGNAL rather than the costs. "
        "CPCV's power grows with the size of the thing being selected; over "
        f"{len(grid)} values it is a modest test.\n\n"
        "**5. What these numbers do and do not license.** They license: "
        f"\"across {m['cpcv_n_paths']} distinct combinatorial paths, with "
        "training observations overlapping each test window removed, the "
        "parameter chosen on training data produced this distribution of "
        "Sharpe ratios\". **They do not license** \"this is an out-of-sample "
        "result\": every day used here is INSIDE the strategy's own in-sample "
        "window, and this repository has exactly one out-of-sample result, "
        "spent once, under `chiruta/analyses/oos.py`. Nor do they license the book's "
        "own claim about false-discovery rates, which is derived for a fitted "
        "classifier over a large hypothesis space.\n\n"
        "## No verdict\n\n"
        "`verdicts` is `[]`. No CPCV threshold is pre-registered anywhere in "
        "the parameter documents, and inventing one would coin a rubric item "
        "nobody pre-registered — the `walk_forward` and `dsr_pbo` "
        "precedent.\n\n"
        + hurdle_note(m) +
        "\n### The hurdle is reported on the BASELINE series, not on the "
        "concatenated paths\n\n"
        f"The t above is computed on the whole in-sample series at the spec's "
        f"own setup_bars — {m['hlz_n_observations']:,} daily returns, the same "
        "population every other capability reports a t on.\n\n"
        "**It is deliberately NOT computed on the concatenation of the "
        f"{m['cpcv_n_paths']} paths.** The paths TILE the same sample: each covers every "
        "in-sample day exactly once, and together they reuse each day "
        f"{m['cpcv_n_paths']} times, differing only in which configuration "
        "produced each group. A one-sample t divides by `sqrt(n)`, so feeding "
        f"it {m['cpcv_n_paths']} x T rows inflates the t by roughly "
        f"sqrt({m['cpcv_n_paths']}) while adding no information whatever. "
        "That can put the t **above the hurdle instead of below "
        "it**, purely as an arithmetic artefact.\n\n"
        "The CPCV-specific figures are the PER-PATH t-statistics, each on one "
        "path's own observations:\n\n"
        f"  min {m['cpcv_path_t_min']:.4f} | mean {m['cpcv_path_t_mean']:.4f} "
        f"| max {m['cpcv_path_t_max']:.4f} | above the hurdle: "
        f"{m['cpcv_paths_above_hurdle']}/{m['cpcv_n_paths']}\n\n"
        "Those still gate nothing.\n"
        "\nAll windows are IN-SAMPLE. Nothing here reads a bar at or past "
        "`is_end`.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "CPCV note"}


@register("cpcv", category="validation", stage="sensitivity",
          description="Combinatorial Purged Cross-Validation (Lopez de Prado "
                      "2018 ch.12) with purging and embargo (ch.7 §7.4), "
                      "ADAPTED to rule-based daily-P&L parameter selection: "
                      "the label window is replaced by a BACKWARD information "
                      "window so purging is symmetric, and the artifact states "
                      "the adaptation and its three residuals rather than "
                      "presenting it as the published method. Reports the "
                      "Harvey-Liu-Zhu t hurdle; gates nothing; emits no "
                      "verdicts.")
def run(ctx: Context) -> dict:
    refuse_if_multi_trade(
        ctx.config, "cpcv",
        'it selects its sizing population with '
        '`results["in_trade"] == 1` and measures `cpcv_traded_days`, '
        '`cpcv_shares_*` and `cpcv_maxlev_binding_days` over those '
        "rows -- one row per day, carrying only the day's FIRST "
        "trade's `shares` and the day's MAXIMUM `margin_pct`")
    started_at = now_iso()
    if ctx.config.entry_type != SUPPORTED_ENTRY_TYPE:
        raise ValueError(
            f"cpcv supports entry_type={SUPPORTED_ENTRY_TYPE!r} only; this "
            f"spec is {ctx.config.entry_type!r}. It cross-validates a "
            "PARAMETER SELECTION over the setup_bars grid, and that grid is "
            "undefined for stop_trigger "
            "(chiruta/analyses/_trials.py:SUPPORTED_ENTRY_TYPE) — selecting over a "
            "grid of one would emit a 'cross-validated selection' that "
            "selected nothing.")
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]      # IS-only; stage says so
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy} before is_end "
            f"{is_end.date()}")

    params = load_parameters()
    grid = param_grid(ctx.config.setup_bars)
    matrix_df = trial_matrix(frame, ctx.config, ctx.params, ctx.generate, grid)
    columns = list(matrix_df.columns)
    matrix = matrix_df.to_numpy(dtype=float)
    dates = pd.DatetimeIndex(matrix_df.index)
    n_obs = len(matrix)

    bounds = group_bounds(n_obs, params.n_groups)
    purge_horizon = int(ctx.config.atr_period) + params.purge_extra_days
    embargo = int(math.ceil(params.embargo_fraction * n_obs))

    split_list, rows = [], []
    for index, test_groups in enumerate(splits(params.n_groups, params.k)):
        split = purge_and_embargo(n_obs, bounds, test_groups, purge_horizon,
                                  embargo)
        chosen, train_sr = select(matrix, columns, split.train)
        position = columns.index(chosen)
        test_returns = matrix[split.test, position]
        split_list.append(split)
        rows.append({
            "split": index + 1,
            "test_groups": " ".join(str(g) for g in split.test_groups),
            "test_start": dates[split.test.min()].date(),
            "test_end": dates[split.test.max()].date(),
            "chosen_setup_bars": chosen,
            "train_sharpe": train_sr,
            "test_sharpe": float(sharpe_ratio(test_returns)),
            "n_train": int(len(split.train)),
            "n_test": int(len(split.test)),
            "n_purged": int(len(split.purged)),
            "n_embargoed": int(len(split.embargoed)),
        })

    path_maps = assign_paths(params.n_groups, params.k,
                             splits(params.n_groups, params.k))
    path_returns, path_sharpes = [], []
    for p, mapping in enumerate(path_maps):
        pieces = []
        for g in range(params.n_groups):
            split = split_list[mapping[g]]
            position = columns.index(rows[mapping[g]]["chosen_setup_bars"])
            start, stop = bounds[g]
            pieces.append(matrix[start:stop, position])
        series = np.concatenate(pieces)
        path_returns.append(series)
        path_sharpes.append(float(sharpe_ratio(series)))
    path_sharpes_arr = np.asarray(path_sharpes, dtype=float)

    base_position = (columns.index(ctx.config.setup_bars)
                     if ctx.config.setup_bars in columns else 0)
    baseline = float(sharpe_ratio(matrix[:, base_position]))

    metrics = {
        "cpcv_n_groups": params.n_groups,
        "cpcv_k": params.k,
        "cpcv_n_splits": len(split_list),
        "cpcv_n_paths": len(path_maps),
        "cpcv_n_days": int(n_obs),
        "cpcv_n_configurations": len(grid),
        "cpcv_purge_horizon_days": int(purge_horizon),
        "cpcv_embargo_days": int(embargo),
        "cpcv_embargo_fraction": params.embargo_fraction,
        "cpcv_params_doc": params.doc,
        "cpcv_params_doc_sha256": params.doc_sha256,
        "cpcv_path_sharpe_mean": float(np.mean(path_sharpes_arr)),
        "cpcv_path_sharpe_sd": float(np.std(path_sharpes_arr, ddof=0)),
        "cpcv_path_sharpe_min": float(np.min(path_sharpes_arr)),
        "cpcv_path_sharpe_median": float(np.median(path_sharpes_arr)),
        "cpcv_path_sharpe_max": float(np.max(path_sharpes_arr)),
        "cpcv_paths_non_positive": int(np.sum(path_sharpes_arr <= 0)),
        "cpcv_baseline_sharpe": baseline,
        "cpcv_total_purged": int(sum(r["n_purged"] for r in rows)),
        "cpcv_total_embargoed": int(sum(r["n_embargoed"] for r in rows)),
        "cpcv_mean_train_days": float(np.mean([r["n_train"] for r in rows])),
        "cpcv_min_train_days": int(min(r["n_train"] for r in rows)),
        "cpcv_n_distinct_selections": len(
            {r["chosen_setup_bars"] for r in rows}),
    }
    # Residual (b)'s evidence. ONE extra frozen-engine run at the spec's own
    # setup_bars, because `_trials.trial_matrix` keeps only the return columns
    # and discards the results frame that carries `shares` and `margin_pct`.
    # Widening `trial_matrix` was the alternative and was refused: it is shared
    # with `dsr_pbo` and `walk_forward`, and changing a shared producer to
    # serve one consumer's caveat is how a helper acquires a second purpose.
    metrics.update(sizing_measurements(
        run_config(frame, config_for(ctx.config, ctx.config.setup_bars),
                   ctx.params, ctx.generate)))

    # THE HURDLE IS REPORTED ON THE BASELINE SERIES, NOT ON THE CONCATENATED
    # PATHS. Concatenating the phi paths reuses EVERY in-sample day exactly phi
    # times — the paths tile the same sample, differing only in which
    # configuration produced each group — so the concatenation has phi*T rows
    # and T days of information. An ordinary one-sample t divides by sqrt(n),
    # so feeding it phi*T inflates the t by roughly sqrt(phi), which on real
    # data can put it above the hurdle instead of below it from an arithmetic
    # artefact alone.
    #
    # The per-path t-statistics below are the CPCV-specific figures, each
    # computed on ONE path's own T observations, so none of them borrows
    # information from another path.
    metrics.update(hurdle_report(matrix[:, base_position]))
    path_ts = [t_statistic(series) for series in path_returns]
    metrics["cpcv_path_t_min"] = float(np.min(path_ts))
    metrics["cpcv_path_t_mean"] = float(np.mean(path_ts))
    metrics["cpcv_path_t_max"] = float(np.max(path_ts))
    metrics["cpcv_paths_above_hurdle"] = int(
        np.sum(np.asarray(path_ts) > metrics["hlz_hurdle"]))

    out_dir = condition_out_dir(ctx, "cpcv")
    splits_csv = out_dir / "splits.csv"
    pd.DataFrame(rows).to_csv(splits_csv, index=False, float_format="%.17g")
    paths_csv = out_dir / "paths.csv"
    pd.DataFrame({"path": np.arange(1, len(path_maps) + 1),
                  "sharpe_annualized": path_sharpes,
                  "n_days": [len(s) for s in path_returns]}).to_csv(
        paths_csv, index=False, float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": splits_csv.as_posix(),
         "label": "per-split record"},
        {"type": "csv", "uri": paths_csv.as_posix(), "label": "path Sharpes"},
        _note(out_dir, ctx, metrics, grid, params, pd.Timestamp(dates[-1])),
        {"type": "plot",
         "uri": _split_diagram(out_dir, ctx.strategy, n_obs, split_list, dates),
         "label": "CPCV splits with purged and embargoed observations"},
        {"type": "plot",
         "uri": Path(mc_histogram(
             path_sharpes_arr, baseline,
             f"CPCV path Sharpe distribution — {ctx.strategy} "
             f"({len(path_maps)} paths, IS; red = whole-window baseline)",
             "annualized Sharpe of one CPCV path",
             out_dir / "02_path_sharpes.png")).as_posix(),
         "label": "CPCV path Sharpe distribution"},
    ]
    return build_condition_result(ctx, "cpcv", out_dir, metrics, artifacts,
                                  started_at, status="pass",
                                  category="validation")
