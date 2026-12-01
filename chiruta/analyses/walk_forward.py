"""walk_forward capability: rolling and anchored walk-forward, IS-only.

THE GAP THIS CLOSES. Without it there is no rolling/anchored re-optimization
loop: `sensitivity.py` sweeps params once on one IS window. That is the
difference this capability exists for: `sensitivity.py` asks
whether the edge is flat in parameter space TODAY, having already seen the whole
in-sample window. It cannot ask whether a researcher standing in 2018, with
only the data available then, would have picked the same parameter — and
whether that pick would have worked in 2019.

METHOD AND ITS SOURCE. Robert Pardo, *The Evaluation and Optimization of
Trading Strategies*, 2nd ed. (Wiley, 2008), ch. 11 — walk-forward analysis and
the **Walk-Forward Efficiency** ratio. The procedure: partition the sample into
successive train/test pairs; optimize the parameter on each TRAIN window only;
evaluate that single choice on the immediately following TEST window, which the
optimization never saw; concatenate the test windows into one out-of-fold
record. Both of Pardo's schemes are implemented — ANCHORED (train start fixed,
train window grows) and ROLLING (train window of fixed width slides forward).

THE OOS WINDOW IS NEVER TOUCHED. Everything here happens strictly inside
`frame[frame["day"] < is_end]`. The "out-of-fold" windows are out of sample
with respect to each fold's own optimization, and IN sample with respect to the
strategy's IS/OOS split. That distinction is stated in the artifact in those
words, because conflating them would be the single most damaging thing this
capability could do: it would read as a second OOS result, and this product has
exactly one, spent once, under `chiruta/analyses/oos.py`.

NO VERDICT. `verdicts` is `[]`. There is no pre-registered threshold for
walk-forward efficiency, and inventing one — "WFE below 0.5 fails" — would be
coining a rubric item nobody approved. Pardo's own interpretive guidance is
reproduced in the artifact AS PARDO'S and gates nothing, which is the
precedent `chiruta/analyses/sharpe_ci.py` sets for the original's sub-1.0
note.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine import guards
from chiruta.engine.metrics import cagr, max_drawdown, sharpe_ratio
from chiruta.engine.plots import bar_chart, equity_curve

from . import Context, register
from ._conditions import build_condition_result, condition_out_dir, now_iso
from ._trials import (SUPPORTED_ENTRY_TYPE, config_for, daily_returns,
                      param_grid, run_config, slice_days)

#: Number of train/test pairs. Six gives a readable per-fold table and leaves
#: each test window large enough to carry trades on e.g. a seven-year
#: in-sample window (~1,760 trading days => ~250 days per test window).
N_FOLDS = 6

#: Both of Pardo's schemes, run in the same capability so they can be compared
#: on one page. Neither is "the" answer: anchored uses all history and is
#: slower to adapt; rolling adapts and forgets.
SCHEMES = ("anchored", "rolling")


@dataclass(frozen=True)
class Fold:
    """One train/test pair. Dates are inclusive on both ends."""
    index: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def build_folds(days: pd.DatetimeIndex, n_folds: int = N_FOLDS,
                scheme: str = "anchored") -> list[Fold]:
    """Partition `days` into `n_folds` train/test pairs.

    The day list is split into `n_folds + 1` contiguous blocks. Fold i tests on
    block i+1 and trains on blocks 0..i (anchored) or on block i alone
    (rolling). Test blocks therefore tile the sample after the first block,
    never overlap, and every test day is strictly later than every day used to
    choose the parameter applied to it — which is the whole property.

    Blocks are formed over the DAY LIST, not over calendar dates, so a market
    holiday shortens a block by one session rather than shifting a boundary.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if len(days) < (n_folds + 1) * 2:
        raise ValueError(
            f"need at least {(n_folds + 1) * 2} days for {n_folds} folds, "
            f"got {len(days)} — every block must hold at least two sessions. "
            "The engine's day loop never evaluates a slice's first day "
            "(chiruta/engine/engine.py); every window but the first now takes a "
            "warm-up day from the day before it (`_run_window`), and BLOCK 0 "
            "is the one window with no predecessor to borrow, so a one-session "
            "block 0 would train on nothing at all")
    blocks = np.array_split(np.asarray(days), n_folds + 1)
    folds = []
    for i in range(n_folds):
        train_blocks = (np.concatenate(blocks[:i + 1]) if scheme == "anchored"
                        else blocks[i])
        test_block = blocks[i + 1]
        folds.append(Fold(
            index=i,
            train_start=pd.Timestamp(train_blocks[0]),
            train_end=pd.Timestamp(train_blocks[-1]),
            test_start=pd.Timestamp(test_block[0]),
            test_end=pd.Timestamp(test_block[-1])))
    return folds


def walk_forward_efficiency(oos_annual: float,
                            is_annual: float) -> float | None:
    """Pardo's Walk-Forward Efficiency: annualized out-of-fold return divided by
    annualized in-fold (optimized) return.

    Returns None — never a number — when the denominator is not positive. A
    negative in-sample annualized return makes the ratio change sign for reasons
    that have nothing to do with robustness (a less-negative out-of-fold result
    would produce a positive-looking WFE), and a zero denominator is undefined.
    Emitting None and saying so is the honest output; `run_result.v1` metrics
    permit null.
    """
    if is_annual is None or not np.isfinite(is_annual) or is_annual <= 0:
        return None
    return float(oos_annual / is_annual)


def _warm_up_day(days: pd.DatetimeIndex, start: pd.Timestamp) -> pd.Timestamp:
    """The source day immediately before `start`, or `start` when there is none.

    Only the very first day of the in-sample frame has no predecessor. There the
    window is genuinely one day short and says so by returning fewer rows than
    it declares, rather than borrowing a day from outside the sample.
    """
    pos = int(days.searchsorted(start))
    return pd.Timestamp(days[pos - 1]) if pos > 0 else pd.Timestamp(start)


def _run_window(frame: pd.DataFrame, ctx: Context, setup_bars: int,
                start: pd.Timestamp, end: pd.Timestamp,
                days: pd.DatetimeIndex) -> tuple[pd.DataFrame, np.ndarray,
                                                 pd.DatetimeIndex]:
    """Run the frozen engine over [start, end] WITH one warm-up day prepended.

    THE ENGINE NEVER EVALUATES A SLICE'S FIRST DAY. `chiruta/engine/engine.py` loops
    `for t in range(1, len(days))`: row 0 is seeded with `AUM_0` and receives no
    signal, no trade and no return. A fold slice run from its own declared
    `start` therefore reported nothing for `start` itself, and every fold's
    first day was silently an AUM seed rather than a test day — the per-fold
    table declared a block one day longer than the block it evaluated.

    The remedy is a WARM-UP, not a widened fold: the engine is handed the day
    before `start` so that `start` is a `t >= 1` day like any other, and then
    only the rows whose dates fall inside the DECLARED interval are returned.
    Nothing outside [start, end] reaches a metric, a chart or the stitched CSV,
    so fold boundaries are unchanged and the test windows still tile exactly.
    """
    window = slice_days(frame, _warm_up_day(days, start), end)
    results = run_config(window, config_for(ctx.config, setup_bars),
                         ctx.params, ctx.generate)
    r = daily_returns(results)
    dates = pd.DatetimeIndex(pd.to_datetime(results["Date"]).values[-len(r):]
                             if len(r) else [])
    keep = (dates >= start) & (dates <= end)
    return results, r[keep], dates[keep]


def _select(frame: pd.DataFrame, ctx: Context, fold: Fold,
            grid: list[int], days: pd.DatetimeIndex) -> tuple[int, float,
                                                              float]:
    """Optimize on the fold's TRAIN window only.

    Returns (chosen_setup_bars, train_sharpe, train_annual_return). Selection is
    by Sharpe on the train window, computed with the frozen
    `chiruta.engine.metrics.sharpe_ratio` so the selection criterion is the same statistic
    the rest of the repo reports.

    Ties break to the SMALLEST setup_bars via `max`'s first-wins behaviour over
    an ascending grid — deterministic, and the tie-break is stated rather than
    left to whatever order a dict happened to have.

    The train window takes the same warm-up as the test window (`_run_window`).
    It matters most for ROLLING, whose block i>0 starts mid-sample and was
    losing its first day to the engine's seed row; anchored trains start at the
    first day of the sample, where there is no predecessor to borrow.
    """
    best = None
    for value in grid:
        _results, r, _dates = _run_window(frame, ctx, value, fold.train_start,
                                          fold.train_end, days)
        sharpe = sharpe_ratio(r) if len(r) else 0.0
        if best is None or sharpe > best[1]:
            best = (value, float(sharpe), float(cagr(r) if len(r) else 0.0))
    return best


def run_scheme(frame: pd.DataFrame, ctx: Context, grid: list[int],
               scheme: str, days: pd.DatetimeIndex) -> dict:
    """One complete walk-forward pass. Returns rows + the stitched series."""
    folds = build_folds(days, N_FOLDS, scheme)
    rows, stitched = [], []
    for fold in folds:
        chosen, train_sharpe, train_annual = _select(frame, ctx, fold, grid,
                                                     days)
        results, r, dates = _run_window(frame, ctx, chosen, fold.test_start,
                                        fold.test_end, days)
        # Trades are counted inside the DECLARED interval only, for the same
        # reason the returns are: the warm-up day is not part of the fold.
        in_fold = ((pd.to_datetime(results["Date"]) >= fold.test_start)
                   & (pd.to_datetime(results["Date"]) <= fold.test_end))
        for date, value in zip(dates, r):
            stitched.append({"fold": fold.index, "date": pd.Timestamp(date),
                             "ret": float(value), "scheme": scheme,
                             "setup_bars": chosen})
        rows.append({
            "fold": fold.index, "scheme": scheme,
            "train_start": fold.train_start.date(),
            "train_end": fold.train_end.date(),
            "test_start": fold.test_start.date(),
            "test_end": fold.test_end.date(),
            "chosen_setup_bars": chosen,
            "train_sharpe": train_sharpe,
            "train_annual_return": train_annual,
            "test_sharpe": float(sharpe_ratio(r)) if len(r) else 0.0,
            "test_annual_return": float(cagr(r)) if len(r) else 0.0,
            "test_n_trades": int(results.loc[in_fold, "in_trade"].sum()),
            "test_n_days": int(len(r)),
        })
    return {"rows": rows, "stitched": stitched, "folds": folds}


def _summarize(rows: list[dict], stitched: list[dict], scheme: str) -> dict:
    """Scheme-level metrics. The stitched series is the headline object."""
    r = np.array([s["ret"] for s in stitched if s["scheme"] == scheme])
    mine = [row for row in rows if row["scheme"] == scheme]
    oos_annual = float(cagr(r)) if len(r) else 0.0
    # The in-fold reference is the MEAN of the chosen configs' own train
    # returns — the performance the optimization actually saw and selected on.
    is_annual = float(np.mean([row["train_annual_return"] for row in mine]))
    chosen = [row["chosen_setup_bars"] for row in mine]
    return {
        f"wf_{scheme}_sharpe": float(sharpe_ratio(r)) if len(r) else 0.0,
        f"wf_{scheme}_annual_return": oos_annual,
        f"wf_{scheme}_mdd": float(max_drawdown(r)) if len(r) else 0.0,
        f"wf_{scheme}_efficiency": walk_forward_efficiency(oos_annual,
                                                           is_annual),
        f"wf_{scheme}_in_fold_annual_return": is_annual,
        f"wf_{scheme}_n_days": int(len(r)),
        f"wf_{scheme}_n_trades": int(sum(row["test_n_trades"] for row in mine)),
        f"wf_{scheme}_folds_profitable": int(
            sum(1 for row in mine if row["test_annual_return"] > 0)),
        # Parameter stability: how often the optimizer changed its mind. A
        # strategy whose best parameter is different in every fold has not
        # found a parameter, it has found noise.
        f"wf_{scheme}_n_distinct_params": int(len(set(chosen))),
        f"wf_{scheme}_modal_param": int(max(set(chosen), key=chosen.count)),
    }


def _charts(out_dir: Path, rows: list[dict], stitched: list[dict],
            ctx: Context) -> list[dict]:
    arts = []
    for scheme in SCHEMES:
        series = [s for s in stitched if s["scheme"] == scheme]
        if series:
            # INDEX BASED AT 100, not an account balance. Each fold's engine run
            # restarts at AUM_0, so the stitched series is a return series and
            # NOT a path any account followed; rendering it at AUM_0 would look
            # like a balance and be untrue. The axis is formatted as currency by
            # the frozen `chiruta.engine.plots.equity_curve` (a `$` tick
            # formatter this module cannot change without an engine edit), so the
            # base is put in the TITLE and the walk_forward.md note repeats it:
            # read "$300" as "index 300".
            nav = 100.0 * np.cumprod(1 + np.array([s["ret"] for s in series]))
            curve = pd.DataFrame({"Date": [s["date"] for s in series],
                                  "AUM": nav})
            path = equity_curve(
                curve,
                f"{ctx.strategy} walk-forward ({scheme}, out-of-fold, "
                f"index=100 not $)",
                ctx.spec["symbol"],
                out_dir / f"0{SCHEMES.index(scheme) + 1}_{scheme}_equity.png")
            arts.append({"type": "plot", "uri": Path(path).as_posix(),
                         "label": f"{scheme} out-of-fold equity"})
        mine = [r for r in rows if r["scheme"] == scheme]
        agg = pd.DataFrame({
            "bucket": [f"F{r['fold']}" for r in mine],
            "mean_y": [r["test_sharpe"] for r in mine],
            "count": [r["test_n_trades"] for r in mine]})
        path = bar_chart(
            agg, "bucket", "mean_y", "count",
            f"Out-of-fold Sharpe by fold — {ctx.strategy} ({scheme}, IS only)",
            "fold", "Out-of-fold Sharpe",
            out_dir / f"0{SCHEMES.index(scheme) + 3}_{scheme}_fold_sharpe.png")
        arts.append({"type": "plot", "uri": Path(path).as_posix(),
                     "label": f"{scheme} per-fold out-of-fold Sharpe"})
        agg_p = pd.DataFrame({
            "bucket": [f"F{r['fold']}" for r in mine],
            "mean_y": [r["chosen_setup_bars"] for r in mine],
            "count": [r["test_n_days"] for r in mine]})
        path = bar_chart(
            agg_p, "bucket", "mean_y", "count",
            f"Parameter chosen by fold — {ctx.strategy} ({scheme})",
            "fold", "chosen setup_bars",
            out_dir / f"0{SCHEMES.index(scheme) + 5}_{scheme}_params.png")
        arts.append({"type": "plot", "uri": Path(path).as_posix(),
                     "label": f"{scheme} chosen parameter by fold"})
    return arts


def _note(out_dir: Path, ctx: Context, metrics: dict, grid: list[int]) -> dict:
    path = Path(out_dir) / "walk_forward.md"
    lines = [f"# {ctx.strategy} — walk-forward analysis (in-sample only)\n",
             "Method: Robert Pardo, *The Evaluation and Optimization of "
             "Trading Strategies*, 2nd ed. (Wiley, 2008), ch. 11 — "
             "walk-forward analysis and the Walk-Forward Efficiency ratio.\n",
             f"Grid: setup_bars {min(grid)}..{max(grid)} "
             f"({len(grid)} configurations), folds: {N_FOLDS} per scheme.\n"]
    for scheme in SCHEMES:
        wfe = metrics[f"wf_{scheme}_efficiency"]
        lines.append(
            f"\n## {scheme}\n\n"
            f"Out-of-fold Sharpe        : "
            f"{metrics[f'wf_{scheme}_sharpe']:.4f}\n"
            f"Out-of-fold annual return : "
            f"{metrics[f'wf_{scheme}_annual_return'] * 100:.2f}%\n"
            f"Out-of-fold max drawdown  : "
            f"{metrics[f'wf_{scheme}_mdd'] * 100:.2f}%\n"
            f"In-fold annual return     : "
            f"{metrics[f'wf_{scheme}_in_fold_annual_return'] * 100:.2f}%\n"
            f"Walk-forward efficiency   : "
            + ("undefined (in-fold annual return is not positive, so the "
               "ratio is meaningless)" if wfe is None else f"{wfe:.4f}") + "\n"
            f"Days / trades             : "
            f"{metrics[f'wf_{scheme}_n_days']:,} / "
            f"{metrics[f'wf_{scheme}_n_trades']:,}\n"
            f"Folds profitable          : "
            f"{metrics[f'wf_{scheme}_folds_profitable']} of {N_FOLDS}\n"
            f"Distinct parameters chosen: "
            f"{metrics[f'wf_{scheme}_n_distinct_params']} "
            f"(modal {metrics[f'wf_{scheme}_modal_param']})\n")
    lines.append(
        "\n## Reading the equity charts\n\n"
        "The two out-of-fold equity PNGs are an **INDEX BASED AT 100**, not an "
        "account balance. Each fold's engine run restarts at `AUM_0`, so the "
        "stitched series is a return series and not a path any account "
        "followed; drawing it from `AUM_0` would look like a balance and be "
        "untrue. The y-axis is formatted with a `$` by the frozen "
        "`chiruta.engine.plots.equity_curve`, which this capability cannot change "
        "without editing the frozen engine — **read `$300` as `index "
        "300`**. The base is stated in each chart's title for the same reason.\n"
        "\n## What 'out-of-fold' means here, and what it does not\n\n"
        "Every window above is INSIDE this strategy's in-sample period. A test "
        "window is out of sample with respect to its own fold's parameter "
        "selection, and IN sample with respect to the strategy's IS/OOS split. "
        "**This is not a second out-of-sample result.** This product has "
        "exactly one, it is spent once, and it lives in `chiruta/analyses/oos.py` "
        "behind the one-shot lock.\n\n"
        "Pardo's own reading of the efficiency ratio, reproduced as his and "
        "gating nothing here: a walk-forward efficiency near or above 1.0 "
        "suggests the parameter carries forward, and a low ratio suggests the "
        "in-sample result came from fitting the optimization window. No "
        "threshold in this repository is pre-registered for it, so this "
        "capability emits no verdict.\n\n"
        "The trial space is ONE-DIMENSIONAL — `setup_bars` only — because it "
        "is the only `EngineConfig` knob that changes the signal rather than "
        "the costs (`chiruta/analyses/sensitivity.py` records that the spec's own "
        "`params.or_candles` is inert). A walk-forward over a richer parameter "
        "space would be a different, larger claim than this one.\n")
    path.write_text("".join(lines), encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "walk-forward note"}


@register("walk_forward", category="validation", stage="sensitivity",
          description="Rolling and anchored walk-forward analysis inside the "
                      "in-sample window: the parameter is re-optimized on each "
                      "train fold and evaluated on the next, untouched fold; "
                      "emits the stitched out-of-fold curve, per-fold "
                      "parameter stability and Pardo's walk-forward "
                      "efficiency. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    if ctx.config.entry_type != SUPPORTED_ENTRY_TYPE:
        raise ValueError(
            f"walk_forward supports entry_type={SUPPORTED_ENTRY_TYPE!r} only; "
            f"this spec is {ctx.config.entry_type!r}. There is no setup_bars "
            "analog to optimize for stop_trigger "
            "(chiruta/analyses/sensitivity.py): setup_bars there selects which "
            "bar's open the signal may read, so sweeping it changes "
            "the signal contract rather than tuning a parameter. Refusing "
            "beats reporting a sweep of a knob that does not mean what it "
            "means for next_bar_open.")

    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]      # IS-only; stage says so
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy} before is_end "
            f"{is_end.date()}")
    days = pd.DatetimeIndex(sorted(frame["day"].unique()))

    # ------------------------------------------------------------------
    # check_stage_dates, wired HERE and nowhere else among these capabilities.
    #
    # READ THIS BEFORE COPYING IT. `end_date` is an unresolved parameter:
    # nothing in the repo defines what it should denote, that the only end date a caller holds is
    # spec["dates"]["end"] (the FULL window), and that passing that would refuse
    # every conditions and sensitivity run on every strategy. THIS CALL DOES NOT
    # RESOLVE THAT QUESTION AND MAKES NO CLAIM ABOUT IT. It defines `end_date`
    # for THIS CALLER ONLY, as: the last date this capability's fold arithmetic
    # actually reaches.
    #
    # It is worth making here and not elsewhere because here the value is
    # COMPUTED — np.array_split over the day list, six folds, two schemes — and
    # arithmetic that reached past is_end would be a real defect this guard
    # catches. In every other capability of this kind the equivalent value is
    # the maximum of a frame already sliced `day < is_end`, where the assertion
    # cannot fail and a green check would read as evidence of something nobody
    # checked. The guard stays unwired there deliberately.
    #
    # Honest limit, stated so it is not overread: the day list is derived from
    # the sliced frame, so this fires only if the BLOCK arithmetic or the slice
    # source regresses — not if `is_end` itself is wrong.
    # ------------------------------------------------------------------
    last_test_day = max(
        build_folds(days, N_FOLDS, scheme)[-1].test_end for scheme in SCHEMES)
    guards.check_stage_dates("sensitivity", str(last_test_day.date()),
                             ctx.spec["dates"]["is_end"])

    grid = param_grid(ctx.config.setup_bars)
    rows, stitched = [], []
    for scheme in SCHEMES:
        out = run_scheme(frame, ctx, grid, scheme, days)
        rows += out["rows"]
        stitched += out["stitched"]

    out_dir = condition_out_dir(ctx, "walk_forward")
    folds_csv = out_dir / "folds.csv"
    pd.DataFrame(rows).to_csv(folds_csv, index=False)
    stitched_csv = out_dir / "out_of_fold_returns.csv"
    # FULL PRECISION, deliberately. pandas' default float formatting loses the
    # last couple of digits, and a reader who re-derives these returns from the
    # frozen engine gets a mismatch at ~1e-14 that looks like a discrepancy and
    # is only formatting. This series is the capability's primary evidence and
    # is meant to be compared numerically against an independent re-run, so it
    # round-trips exactly. %.17g is the shortest format that always does for
    # float64.
    pd.DataFrame(stitched).to_csv(stitched_csv, index=False,
                                  float_format="%.17g")

    metrics: dict = {"wf_n_configs": len(grid), "wf_n_folds": N_FOLDS,
                     "wf_grid_min": min(grid), "wf_grid_max": max(grid),
                     "wf_base_setup_bars": int(ctx.config.setup_bars),
                     "wf_last_test_day": str(last_test_day.date())}
    for scheme in SCHEMES:
        metrics.update(_summarize(rows, stitched, scheme))

    artifacts = [
        {"type": "csv", "uri": folds_csv.as_posix(), "label": "folds"},
        {"type": "csv", "uri": stitched_csv.as_posix(),
         "label": "out-of-fold returns"},
        _note(out_dir, ctx, metrics, grid),
    ] + _charts(out_dir, rows, stitched, ctx)
    return build_condition_result(ctx, "walk_forward", out_dir, metrics,
                                  artifacts, started_at, status="pass",
                                  category="validation")
