"""Shared helpers for condition-stage capabilities (underscore prefix: not
auto-registered by analyses.discover()). build_condition_result and
condition_out_dir are also the shared RunResult/output plumbing for
validation-stage capabilities (chiruta/analyses/sensitivity.py).

LOOKAHEAD RULE: any condition column binned on must use only information
available BEFORE trade entry. This module never computes a condition column
itself — each capability passes a column that is already pre-trade/shifted.
prev_close, prev_day_ret and ATR arrive pre-shifted from the frozen data
layer (chiruta/engine/data.py): ATR is shift(1), prev_close is dClose.shift(1),
prev_day_ret is dClose.pct_change(1).shift(1).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from chiruta.engine.engine import run_backtest
from chiruta.engine.plots import bar_chart, quantile_bins

from . import Context
from ._multitrade import refuse_if_multi_trade

#: Daily features merged onto trades by run_backtest_trades. All are already
#: shifted by the frozen data layer — safe to bin on (see module docstring).
DAILY_FEATURE_COLS = ("prev_close", "prev_day_ret", "ATR")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def count_phrase(n: int) -> str:
    """The canonical sample-size fragment carried by a verdict detail (the
    trade-count disclosure rule's prose venue): `n=1,234`.

    ONE producer, ONE format. The verdict producers in sensitivity.py, oos.py
    and propfirm emit it, and a reviewer check can recompute it from the same
    stage's own metrics to verify the rendered sentence. A second copy of this
    formatting inside the check would drift from this one and the check would
    then be verifying its own copy: derive from the producer, never from a
    description of it.

    Lives here rather than in any one producer because the check needs it
    without importing propfirm, which pulls in matplotlib at import time.
    """
    return f"n={int(n):,}"


def combined_n_trades(is_csv: Path | str, oos_csv: Path | str, *,
                      config) -> int:
    """Trade count of the combined IS+OOS series (the trade-count disclosure rule), read from the
    same two results.csv files the calling stage consumed.

    `in_trade` is the engine's own trade flag, written in the same block that
    writes `side` (chiruta/engine/engine.py) and reachable only through a
    resolver that refuses side==0 — so this returns the identical count that
    backtest reports as n_trades and oos as oos_n_trades. It is one
    definition read from a second place, not a second definition.

    Deliberately derived from the stage's OWN inputs rather than summed at
    the report layer from other stages' metrics: a stage must state the count
    of the data it actually used, not a number assembled from its neighbours
    (derive from the producer, never from a description of it).

    REFUSES A MULTI-TRADE-DAY SPEC: `in_trade` is a per-day flag, so summing
    it under-counts trades when a day may hold more than one.
    `config` is the EngineConfig the caller already holds, taken
    keyword-only so no positional call can pass it by accident; the
    guard is one line and can move to the calling capabilities unchanged.
    """
    refuse_if_multi_trade(
        config, "analyses._conditions.combined_n_trades",
        'it sums `in_trade` over the IS and OOS results.csv files to '
        'produce the combined trade count the trade-count disclosure rule '
        'quotes')
    return sum(int(pd.read_csv(path)["in_trade"].sum())
               for path in (is_csv, oos_csv))


def condition_out_dir(ctx: Context, capability: str) -> Path:
    """Create and return the standard output dir for a capability run."""
    outdir = Path(ctx.results_root) / ctx.strategy / capability / ctx.timestamp
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def run_backtest_trades(ctx: Context) -> pd.DataFrame:
    """IS-window backtest → active-trade rows (side != 0) with the shifted
    daily features (DAILY_FEATURE_COLS) merged on by day.

    The features are MERGED from ctx.frame (produced by the frozen
    chiruta.engine.data.prepare_data), never computed here. ATR is NaN during its
    warm-up window by design; the merge preserves that.
    """
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]  # conditions are IS-only
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy} before is_end {is_end.date()}")

    results, _diag = run_backtest(frame, ctx.config, ctx.params, ctx.generate)

    trades = results[results["side"] != 0].copy()
    trades["Date"] = pd.to_datetime(trades["Date"])

    # drop_duplicates, not groupby().first(): first() skips NaN and would
    # silently replace ATR warm-up NaN with a later day's value.
    daily = frame.drop_duplicates(subset="day")[["day", *DAILY_FEATURE_COLS]]
    return (trades.merge(daily, left_on="Date", right_on="day", how="left")
            .drop(columns="day"))


def bin_and_plot(trades: pd.DataFrame, condition_col: str, out_dir: Path | str,
                 label: str, n_bins: int = 4,
                 filename: str | None = None,
                 title: str | None = None) -> tuple[pd.DataFrame, str]:
    """qcut trades[condition_col] into n_bins quantiles (4/5/10 = quartiles/
    quintiles/deciles) and draw the standard mean-pnl_R quantile bar chart.

    LOOKAHEAD RULE: condition_col must use only information available before
    trade entry (pre-trade/shifted). This helper bins whatever it is given —
    the caller owns that guarantee.

    Rows where condition_col or pnl_R is NaN are dropped (quantile_bins'
    behavior; ATR is NaN during warm-up by design). Returns (agg, plot_path)
    where agg has columns bucket / mean_y / count.

    filename/title override the derived defaults (used by capabilities that
    preserve originally numbered filenames and titles).
    """
    if trades.empty:
        raise ValueError("no trades to bin")
    work = trades.dropna(subset=[condition_col, "pnl_R"])
    if len(work) < n_bins:
        raise ValueError(
            f"only {len(work)} non-NaN rows for {condition_col!r}, "
            f"need >= {n_bins}")
    try:
        agg = quantile_bins(work, condition_col, "pnl_R", n_bins)
    except ValueError as err:
        raise ValueError(
            f"cannot qcut {condition_col!r} into {n_bins} bins: {err}") from err
    path = bar_chart(agg, "bucket", "mean_y", "count",
                     title or f"Mean pnl_R by {label} ({n_bins} bins)",
                     label, "Mean pnl_R",
                     Path(out_dir) / (filename or
                                      f"{condition_col}_{n_bins}bins.png"))
    return agg, path


def cut_and_plot(trades: pd.DataFrame, condition_col: str,
                 bins: list, labels: list[str], out_dir: Path | str,
                 xlabel: str, filename: str, title: str
                 ) -> tuple[pd.DataFrame, str]:
    """pd.cut trades[condition_col] into FIXED bins and draw the standard
    mean-pnl_R bar chart (the fixed-threshold sibling of bin_and_plot).

    LOOKAHEAD RULE: as bin_and_plot — condition_col must use only information
    available before trade entry; the caller owns that guarantee.

    Rows where condition_col or pnl_R is NaN are dropped. groupby with
    observed=True drops EMPTY buckets: agg contains only populated bins, so
    callers' metrics follow suit. Returns (agg, plot_path) where agg has
    columns bucket / mean_y / count.
    """
    if trades.empty:
        raise ValueError("no trades to bin")
    work = trades.dropna(subset=[condition_col, "pnl_R"]).copy()
    if work.empty:
        raise ValueError(f"no non-NaN rows for {condition_col!r}")
    work["bucket"] = pd.cut(work[condition_col], bins=bins, labels=labels)
    agg = (work.groupby("bucket", observed=True)["pnl_R"]
           .agg(mean_y="mean", count="count")
           .reset_index())
    path = bar_chart(agg, "bucket", "mean_y", "count",
                     title, xlabel, "Mean pnl_R", Path(out_dir) / filename)
    return agg, path


def category_and_plot(trades: pd.DataFrame, label_col: str, categories: list,
                      out_dir: Path | str, xlabel: str, filename: str,
                      title: str) -> tuple[pd.DataFrame, str]:
    """Group trades by a precomputed CATEGORICAL label column (calendar bins
    etc.) in the explicit `categories` order and draw the standard
    mean-pnl_R bar chart (the categorical sibling of cut_and_plot).

    LOOKAHEAD is the caller's concern: calendar labels (day-of-week, month,
    OpEx week) are lookahead-safe by nature — the date a trade occurs on is
    deterministic and known before entry. Other categorical
    labels must satisfy the usual pre-entry rule.

    groupby with observed=True drops EMPTY categories: agg contains only
    populated ones (callers' metrics follow suit). Returns (agg, plot_path)
    where agg has columns bucket / mean_y / count, ordered by `categories`.
    """
    if trades.empty:
        raise ValueError("no trades to bin")
    work = trades.dropna(subset=[label_col, "pnl_R"]).copy()
    if work.empty:
        raise ValueError(f"no non-NaN rows for {label_col!r}")
    work["bucket"] = pd.Categorical(work[label_col], categories=categories,
                                    ordered=True)
    agg = (work.groupby("bucket", observed=True)["pnl_R"]
           .agg(mean_y="mean", count="count")
           .reset_index())
    path = bar_chart(agg, "bucket", "mean_y", "count",
                     title, xlabel, "Mean pnl_R", Path(out_dir) / filename)
    return agg, path


def bin_metrics(agg: pd.DataFrame, prefix: str = "") -> dict:
    """Flatten a bin_and_plot agg into run_result.v1 metrics scalars.

    Bucket labels lose their annotation suffix ("Q1\\n(low)" -> q1, "D10" ->
    d10). A prefix lets a capability that bins several conditions merge the
    dicts into one flat metrics map without key collisions.
    """
    out: dict = {}
    # zip, not itertuples: a column named "count" collides with the
    # namedtuple method of the same name.
    for bucket, mean_y, count in zip(agg["bucket"], agg["mean_y"], agg["count"]):
        key = str(bucket).split("\n")[0].lower()
        out[f"{prefix}{key}_mean_pnl_r"] = float(mean_y)
        out[f"{prefix}{key}_count"] = int(count)
    return out


def _result_dict(*, capability: str, category: str, subject: str,
                 out_dir: Path | str, metrics: dict, artifacts: list[dict],
                 started_at: str, status: str, verdicts: list[dict] | None,
                 engine_sha: str, spec_hash: str, data_hash: str,
                 coverage: dict, subject_kind: str | None,
                 decline: dict | None = None) -> dict:
    """THE producer of a run_result.v1 envelope — for strategies and
    explorations both. Writes result.json to out_dir and returns the dict.

    Extracted rather than copied: the alternative is two producers of one
    shape with nothing binding them, and hand-rolling a record shape in a
    second place lets the two copies drift apart silently.
    `build_condition_result` below is a thin wrapper whose output is
    byte-identical to what it produced before the extraction, and a test
    asserts exactly that.

    Keyword-only, and it takes VALUES rather than a context: the two callers
    hold different types (Context, ExplorationContext) whose subject field is
    named differently on purpose, and a helper that duck-typed across them
    would re-introduce the confusion a separate sibling dataclass exists to
    prevent.

    `subject_kind` is omitted from the envelope entirely when None. That is the
    contract's own semantics — run_result.v1 says ABSENT MEANS strategy — so a
    strategy result is byte-identical to one written before the field existed,
    and no committed result moves.

    `decline` follows the identical precedent, added for
    `spread_tod`'s decline-by-name path (run_result.v1 requires it present iff
    status=='declined'): omitted from the envelope entirely when None, so
    every non-declining capability's result stays byte-identical to what it
    produced before this parameter existed.
    """
    metrics = {**metrics, **dict(coverage)}
    result_path = Path(out_dir) / "result.json"
    artifacts = list(artifacts) + [{"type": "json",
                                    "uri": result_path.as_posix(),
                                    "label": "RunResult"}]
    result = {
        "contract": "run_result.v1",
        "schema_version": 1,
        "capability": capability,
        "category": category,
        "strategy": subject,
        "status": status,
        "metrics": metrics,
        "verdicts": list(verdicts or []),
        "artifacts": artifacts,
        "engine_sha": engine_sha,
        "spec_hash": spec_hash,
        "data_hash": data_hash,
        "timestamps": {"started_at": started_at, "finished_at": now_iso()},
    }
    if subject_kind is not None:
        result["subject_kind"] = subject_kind
    if decline is not None:
        result["decline"] = decline
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def build_condition_result(ctx: Context, capability: str, out_dir: Path | str,
                           metrics: dict, artifacts: list[dict],
                           started_at: str, status: str = "pass",
                           category: str = "condition",
                           verdicts: list[dict] | None = None,
                           decline: dict | None = None) -> dict:
    """Assemble the shared RunResult, write result.json to out_dir, return
    the dict. Defaults fit condition capabilities (category='condition',
    no verdicts); validation capabilities override category and pass their
    rubric verdicts (item/verdict/source[/detail] dicts per run_result.v1).

    Provenance hashes are copied from ctx — never recomputed here, and
    ctx.data_coverage is merged into metrics LAST so provenance always wins a
    key collision: a metrics table that contradicts what the data actually
    looked like would be an untrue envelope.

    Emits NO `subject_kind`: absent means strategy, per run_result.v1, and
    every result this function has ever written is a strategy's.

    `decline` is None for every caller that does not decline, and the key is
    then omitted from the envelope entirely — the same additive shape as
    `subject_kind`, so a capability that passes no `decline` writes exactly
    the bytes it wrote before this parameter existed. It is passed through
    untouched: the caller is responsible for also setting
    `status="declined"` (run_result.v1 does not derive one from the other)
    and for the `{"reason": ..., "requested_capability": ...}` shape.

    No caller census is named because a hand-kept list of callers is the kind
    of claim that drifts silently.
    """
    return _result_dict(
        capability=capability, category=category, subject=ctx.strategy,
        out_dir=out_dir, metrics=metrics, artifacts=artifacts,
        started_at=started_at, status=status, verdicts=verdicts,
        engine_sha=ctx.engine_sha, spec_hash=ctx.spec_hash,
        data_hash=ctx.data_hash, coverage=ctx.data_coverage,
        subject_kind=None, decline=decline)


def exploration_out_dir(ectx, capability: str) -> Path:
    """`condition_out_dir`'s sibling, keyed on the exploration's name.

    A sibling rather than a branch for the same reason the context itself is
    a separate type: an ExplorationContext has no `strategy` attribute, on
    purpose, so a shared function would have to guess which field it is
    looking at.
    """
    outdir = (Path(ectx.results_root) / ectx.exploration / capability
              / ectx.timestamp)
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def build_exploration_result(ectx, capability: str, out_dir: Path | str,
                             metrics: dict, artifacts: list[dict],
                             started_at: str, status: str = "pass",
                             category: str = "exploration",
                             verdicts: list[dict] | None = None) -> dict:
    """The exploration envelope: `build_condition_result` with the subject read
    from `ectx.exploration` and `subject_kind` set.

    This is the producer `subject_kind` is owed: a field in the contract with
    nothing emitting it is dead schema. The value comes from
    `analyses.SUBJECT_KIND_EXPLORATION` and is never spelled here, so the
    capability cannot coin a synonym; the constant should in turn be one of
    the values the contract declares.

    All four provenance fields are honest for an exploration and are copied
    from the context exactly as the strategy path copies them: the frozen engine
    really ran under the pin, the cache sweep is the same sweep, spec_hash is
    a real document's, and the name matches the same pattern.
    """
    from . import SUBJECT_KIND_EXPLORATION

    return _result_dict(
        capability=capability, category=category, subject=ectx.exploration,
        out_dir=out_dir, metrics=metrics, artifacts=artifacts,
        started_at=started_at, status=status, verdicts=verdicts,
        engine_sha=ectx.engine_sha, spec_hash=ectx.spec_hash,
        data_hash=ectx.data_hash, coverage=ectx.data_coverage,
        subject_kind=SUBJECT_KIND_EXPLORATION)


def find_results_csv(results_root: Path | str, strategy: str, capability: str,
                     spec_hash: str) -> Path:
    """Newest results.csv under results/{strategy}/{capability}/, verified
    (via its sibling result.json) to belong to spec_hash. Raises ValueError
    on a missing/corrupt result.json, a spec_hash mismatch, or a missing
    results.csv — a downstream capability (montecarlo, propfirm) must never
    consume another spec's data (the lightweight half of the oos
    provenance bind). Shared by capabilities that read upstream CSVs."""
    stage_dir = Path(results_root, strategy, capability)
    candidates = sorted(stage_dir.glob("*/result.json"))
    if not candidates:
        raise ValueError(
            f"no {capability} result found under {stage_dir.as_posix()} — "
            f"run the {capability} stage first")
    newest = candidates[-1]
    try:
        result = json.loads(newest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise ValueError(
            f"{capability} result {newest.as_posix()} is unreadable "
            f"({err}) — cannot verify its provenance") from err
    if result.get("spec_hash") != spec_hash:
        raise ValueError(
            f"newest {capability} result {newest.as_posix()} belongs to a "
            f"different spec (spec_hash mismatch) — re-run {capability} for "
            f"this strategy first")
    csv_path = newest.parent / "results.csv"
    if not csv_path.exists():
        raise ValueError(
            f"{capability} result folder {newest.parent.as_posix()} has no "
            "results.csv")
    return csv_path
