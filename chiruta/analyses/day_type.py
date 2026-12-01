"""day_type capability: TREND/RANGE/REVERSAL session labels from the
Kaufman efficiency ratio, close-location-in-range and range-to-move, ranked
on expanding windows and combined by a priority-ordered decision rule, plus
label frequencies, conditional pnl_R by the shifted `day_type_prev` column,
and the Lo-MacKinlay (1988) variance-ratio companion measure. Emits no
verdict.

THE THREE INPUTS, PER SESSION t.
  * `er_t` — the Kaufman EFFICIENCY RATIO of session t's OWN minute price
    path: net move over gross travel WITHIN the session. Computed by
    REUSING `chiruta/analyses/_regime.py:efficiency_ratio` (never reimplemented) —
    called with `window=len(path)-1` on the session's own price path
    (`chiruta/analyses/_realized.py:session_paths`), which makes the rolling window
    exactly as long as the session itself, so the one non-NaN value it
    produces is the whole session's net/gross ratio. `vol_regime.py` calls
    the SAME function on a multi-day window of daily closes; this is the
    single-session analogue, on the finer minute grid.
  * `clr_t` — CLOSE-LOCATION-IN-RANGE: `(close_t - low_t) / (high_t -
    low_t)`, from `chiruta/analyses/_realized.py:session_ohlc`. 1.0 is a close at
    the session high, 0.0 at the session low, 0.5 is mid-range. A
    zero-range session (`high_t == low_t`) makes this NaN, not 1.0 or 0.0 —
    a session that did not move has nothing to say about where its close
    sat inside a range it never made.
  * `rtm_t` — RANGE-TO-MOVE: `(high_t - low_t) / |close_t - open_t|`, the
    session's own range against its own net progress. Low (near 1) means
    the range was almost entirely consumed by net movement; high means the
    session travelled far relative to how much of that travel survived to
    the close. A session whose close exactly equals its open
    (`close_t == open_t`) makes this NaN, not infinity — an
    infinite/undefined ratio is not a value the expanding rank below should
    see, and NaN is this repository's convention for "undefined", not
    "unbounded" (contrast `chiruta/analyses/gap_class.py`'s `range_prev.where(...)`).

EACH INPUT IS RANKED ON AN EXPANDING WINDOW, THE SAME CONVENTION
`chiruta/analyses/vol_regime.py` AND `chiruta/analyses/gap_class.py` USE AND FOR THE SAME
REASON: a condition may use only information available up to and including
the session it describes, never the whole sample. `MIN_HISTORY` (252
sessions) and the `WARMUP` label are the same convention for the same
reason: expanding ranks are unstable early, and "not enough history to say"
is a different claim from "range day". Reproduced locally rather than
imported from `_regime.classify_regimes`, which crosses a DIFFERENT pair of
dimensions (volatility x trend) — this module's three-way TREND/RANGE/
REVERSAL taxonomy is a different classification, and calling into that
function would coin a label for something it does not classify.

THE DECISION RULE IS THIS REPOSITORY'S OWN OPERATIONALIZATION, STATED
PLAINLY BECAUSE IT IS A CHOICE. Kaufman's trend/range/reversal day
taxonomy is a conceptual trading framework (`Trading Systems and Methods`),
not a closed-form published formula with fixed thresholds — there is no
citable equation to transcribe. The three tercile buckets above are
combined by a PRIORITY-ORDERED rule, first match wins:

  1. TREND  — `er_bucket == HIGH` and `extremity_bucket == HIGH`: the
     session moved efficiently (little wasted travel) AND closed near an
     extreme (net progress persisted all the way to the close).
  2. REVERSAL — `rtm_bucket == HIGH` and `extremity_bucket == LOW`: the
     session covered a lot of range relative to its own net move (it went
     somewhere) AND closed away from an extreme, back near the middle — the
     signature of a session that probed a direction and gave most of it
     back.
  3. RANGE — everything else. This is the RESIDUAL category: a session that
     closed near an extreme without moving efficiently to get there, or
     that closed mid-range without the wide excursion rule 2 requires,
     lands here. It is not a third independent pattern so much as "neither
     of the other two", and is named RANGE because the modal case inside it
     is a session that did not travel far in either sense.

The weak-source flag below is served VERBATIM as a metric
(`daytype_weak_source_flag`) so a surface rendering only the metrics table
still carries the caveat that this taxonomy is operationalized here, not
quoted from a formula:

    TREND/RANGE/REVERSAL is THIS REPOSITORY'S OWN operationalization of
    Kaufman's day-type concept (Trading Systems and Methods) -- a
    conceptual trading framework, not a closed-form published formula. The
    expanding-tercile thresholds and the priority-ordered decision rule
    below are this capability's own choice, stated so nobody mistakes them
    for a transcription.

WHY THE TABLE CARRIES A SHIFTED `day_type_prev` COLUMN, UNLIKE
`chiruta/analyses/gap_class.py`'s SAME-DAY BUCKETS. `day_type_t` needs the WHOLE of
session t — its close-location and its range-to-move are only known at
session t's own close — so, unlike `gap_class`'s gap (realized entirely at
the open, before entry), `day_type_t` CANNOT condition session t's own
trade without lookahead. `day_type_prev` is `day_type` shifted one session,
the same `regime_prev` convention `chiruta/analyses/vol_regime.py` publishes for
the identical reason, and it is the column trades are conditioned on below.

THE VARIANCE-RATIO COMPANION MEASURE (Lo & MacKinlay 1988 RFS) IS REPORTED
ALONGSIDE, NOT INSIDE, THE PER-DAY LABEL. `chiruta/analyses/_regime.py:
variance_ratio` is REUSED (never reimplemented) at the same horizons
`vol_regime.py` reports (q = 2, 4, 8, 16), on daily close-to-close log
returns over the WHOLE in-sample window — a property of the INSTRUMENT, not
conditioned on day-type, for the same reason `vol_regime.py` keeps it
unconditioned: a variance ratio computed inside one day-type's sessions
would be computed on a non-contiguous subsample, where the q-period returns
span the gaps between the selected days.

SESSION DEFINITION AND THE CFD CAVEAT. Every input here is built on
`chiruta/analyses/_realized.py`'s session machinery, which depends on the RTH
session `chiruta/engine/data.py` defines (09:30-15:59 ET, 1Min bars only). For a
broker-quoted CFD source (near-24h quoting), "open" and "close" are this
SESSION's, not the calendar day's.

METHOD SOURCES.
  * Perry J. Kaufman, *Trading Systems and Methods*, 6th ed. (Wiley, 2019) —
    the efficiency ratio and the trend/range/reversal day-type concept.
    Fetched https://books.google.com/books?id=iHSwJxo39aEC&printsec=frontcover
    on 2026-09-01.
  * Andrew W. Lo & A. Craig MacKinlay, "Stock Market Prices Do Not Follow
    Random Walks: Evidence from a Simple Specification Test", Review of
    Financial Studies 1(1), 1988, 41-66. Fetched
    https://academic.oup.com/rfs/article-lookup/doi/10.1093/rfs/1.1.41
    (via https://doi.org/10.1093/rfs/1.1.41) on 2026-09-01.
  * Realized session machinery — see `chiruta/analyses/_realized.py`'s own method
    sources (ABDL 2001, 2003), reused rather than re-derived.

NO VERDICT. `verdicts` is `[]`. No day-type frequency and no bucket has a
pre-registered threshold, and the weak-source flag
above is exactly why one should not be invented here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine.plots import histogram

from . import Context, register
from . import _realized as R
from . import _regime as G
from ._conditions import (bin_metrics, build_condition_result,
                          category_and_plot, condition_out_dir, now_iso,
                          run_backtest_trades)
from .realized_vol import in_sample_frame

#: Same convention as chiruta/analyses/_regime.py and chiruta/analyses/gap_class.py: one
#: trading year before a label is anything but WARMUP.
MIN_HISTORY = 252
WARMUP = "WARMUP"
DAY_TYPES = ("TREND", "RANGE", "REVERSAL")
_TERCILES = ("LOW", "MID", "HIGH")
_CUTS = (1.0 / 3.0, 2.0 / 3.0)
#: Variance-ratio horizons, in trading days — the same doubling sequence
#: vol_regime.py reports, Lo & MacKinlay's own.
VR_HORIZONS = (2, 4, 8, 16)

WEAK_SOURCE_FLAG = (
    "TREND/RANGE/REVERSAL is THIS REPOSITORY'S OWN operationalization of "
    "Kaufman's day-type concept (Trading Systems and Methods) -- a "
    "conceptual trading framework, not a closed-form published formula. The "
    "expanding-tercile thresholds and the priority-ordered decision rule "
    "below are this capability's own choice, stated so nobody mistakes them "
    "for a transcription.")

SESSION_CAVEAT = (
    "er, clr and rtm are all built on the RTH session `chiruta/engine/data.py` "
    "defines (09:30-15:59 ET, 1Min bars only). For a broker-quoted CFD "
    "source (near-24h quoting), \"open\" and \"close\" are this SESSION's, "
    "not the calendar day's.")


def _expanding_bucket(series: pd.Series) -> pd.Series:
    """`series` ranked into expanding-window terciles, `WARMUP` for the
    first `MIN_HISTORY` sessions or wherever the input is NaN -- the same
    idiom `chiruta/analyses/gap_class.py:_expanding_bucket` reproduces from
    `chiruta/analyses/_regime.py:_expanding_rank` (see module docstring for why
    this module does not import `classify_regimes`)."""
    rank = series.expanding().rank(pct=True)
    low, high = _CUTS
    bucket = np.where(rank <= low, _TERCILES[0],
                      np.where(rank <= high, _TERCILES[1], _TERCILES[2]))
    warm = np.arange(len(series)) < MIN_HISTORY
    unknown = warm | rank.isna().to_numpy()
    return pd.Series(np.where(unknown, WARMUP, bucket), index=series.index)


def _session_efficiency_ratios(frame: pd.DataFrame) -> pd.Series:
    """`er_t` for every session -- REUSES `_regime.efficiency_ratio` on each
    session's own minute price path (see module docstring). One call per
    session because `efficiency_ratio`'s rolling window is a single fixed
    length; a session-length window varies session to session, so it cannot
    be vectorized across the whole panel through one call the way
    `vol_regime.py`'s multi-day window is."""
    out = {}
    for day, path in R.session_paths(frame).items():
        if len(path) < 2:
            out[day] = float("nan")
            continue
        er = G.efficiency_ratio(pd.Series(path), window=len(path) - 1)
        out[day] = float(er.iloc[-1])
    return pd.Series(out).sort_index()


def _label(er_b: str, extremity_b: str, rtm_b: str) -> str:
    """The priority-ordered decision rule (module docstring). WARMUP
    propagates: any input still in warm-up makes the day-type WARMUP too,
    since a label built partly from an unstable rank is not a stable
    label."""
    if WARMUP in (er_b, extremity_b, rtm_b):
        return WARMUP
    if er_b == "HIGH" and extremity_b == "HIGH":
        return "TREND"
    if rtm_b == "HIGH" and extremity_b == "LOW":
        return "REVERSAL"
    return "RANGE"


def classify_day_types(frame: pd.DataFrame) -> pd.DataFrame:
    """[er, clr, rtm, er_bucket, extremity_bucket, rtm_bucket, day_type,
    day_type_prev], indexed by day.

    A pure function of `frame` -- no `Context`, no I/O -- so
    tests/analyses/test_day_type.py can pin prefix invariance and the
    shifted column directly on it without running the whole capability
    twice.
    """
    ohlc = R.session_ohlc(frame)
    er = _session_efficiency_ratios(frame).reindex(ohlc.index)
    rng = ohlc["high"] - ohlc["low"]
    clr = (ohlc["close"] - ohlc["low"]) / rng.where(rng > 0)
    net_move = (ohlc["close"] - ohlc["open"]).abs()
    rtm = rng / net_move.where(net_move > 0)
    extremity = (clr - 0.5).abs() * 2.0

    out = pd.DataFrame({"er": er, "clr": clr, "rtm": rtm}, index=ohlc.index)
    out["er_bucket"] = _expanding_bucket(er)
    out["extremity_bucket"] = _expanding_bucket(extremity)
    out["rtm_bucket"] = _expanding_bucket(rtm)
    out["day_type"] = [
        _label(a, b, c) for a, b, c in
        zip(out["er_bucket"], out["extremity_bucket"], out["rtm_bucket"])]
    out["day_type_prev"] = out["day_type"].shift(1)
    return out


def _variance_ratio_chart(rows: list[dict], path: Path, strategy: str) -> str:
    """The same chart `chiruta/analyses/vol_regime.py:_variance_ratio_chart` draws,
    reproduced here since it is a private helper of that module and not
    shared infrastructure -- the underlying computation (`G.variance_ratio`)
    IS shared."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    qs = [str(r["q"]) for r in rows]
    vrs = [r["vr"] for r in rows]
    colors = ["#2471a3" if v >= 1 else "#c0392b" for v in vrs]
    bars = ax.bar(qs, vrs, color=colors, edgecolor="black", linewidth=0.5)
    for rect, r in zip(bars, rows):
        ax.annotate(f"z*={r['z_star']:+.2f}",
                    xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=8)
    ax.axhline(1.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_title(f"Variance ratio by horizon — {strategy} (daily log returns, "
                 f"IS)\nabove 1 = trending; below 1 = mean-reverting; "
                 f"|z*| > 1.96 rejects the random walk at 5%")
    ax.set_ylabel("VR(q)")
    ax.set_xlabel("q (trading days)")
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _note(out_dir: Path, ctx: Context, m: dict, vr_rows: list[dict],
          counts: pd.Series) -> dict:
    path = Path(out_dir) / "day_type.md"
    counts_table = "\n".join(
        f"| {name} | {int(counts.get(name, 0)):,} | "
        + (f"{m['daytype_' + name.lower() + '_mean_pnl_r']:+.4f} | "
           f"{m['daytype_' + name.lower() + '_count']:,} |"
           if f"daytype_{name.lower()}_mean_pnl_r" in m else "n/a | 0 |")
        for name in list(DAY_TYPES) + [WARMUP])
    vr_table = "\n".join(
        f"| {r['q']} | {r['vr']:.4f} | {r['z_star']:+.3f} | "
        f"{'rejects' if abs(r['z_star']) > 1.96 else 'does not reject'} |"
        for r in vr_rows)
    path.write_text(
        f"# {ctx.strategy} — day-type classification (in-sample)\n\n"
        f"Sessions classified   : {m['daytype_n_classified']:,} of "
        f"{m['daytype_n_days']:,} "
        f"({m['daytype_n_warmup']:,} labelled WARMUP: in the "
        f"{MIN_HISTORY}-session warm-up, OR a later session whose "
        f"efficiency ratio, close-location or range-to-move is an "
        f"undefined input)\n\n"
        "## Sessions and per-trade edge by day type (previous session)\n\n"
        "| day type | sessions | mean pnl_R | trades |\n|---|---|---|---|\n"
        + counts_table + "\n\n"
        f"## {WEAK_SOURCE_FLAG}\n\n"
        f"## {SESSION_CAVEAT}\n\n"
        "## Why the table carries `day_type_prev`\n\n"
        "`day_type_t` needs the WHOLE of session t (its close-location and "
        "its range-to-move are only known at t's own close), so it cannot "
        "condition session t's own trade. `day_type_prev` is `day_type` "
        "shifted one session, the same convention "
        "`analyses/vol_regime.py` publishes as `regime_prev` for the "
        "identical reason, and it is the column trades are conditioned on "
        "above.\n\n"
        "## Variance ratio (Lo & MacKinlay 1988), unconditioned\n\n"
        "| q | VR(q) | z* | random walk at 5% |\n|---|---|---|---|\n"
        + vr_table + "\n\n"
        "Computed on the whole in-sample window's daily close-to-close log "
        "returns, not conditioned on day-type: a variance ratio computed "
        "inside one day-type's sessions would span the gaps between the "
        "selected days, which is a non-contiguous subsample the q-period "
        "sums were not designed for.\n\n"
        "## Nothing here may see the future\n\n"
        "Every bucket rank is an EXPANDING percentile, ranked against every "
        "session up to and including it. The first "
        f"{MIN_HISTORY} sessions are labelled `WARMUP` rather than absorbed "
        "into a bucket.\n\n"
        "## No verdict\n\n"
        "`verdicts` is `[]`. No day-type frequency and no bucket has a "
        "pre-registered threshold.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "day-type note"}


@register("day_type", category="condition", stage="conditions",
          description="in-sample TREND/RANGE/REVERSAL day-type classifier: "
                      "the Kaufman efficiency ratio (reused from "
                      "analyses._regime, computed on each session's own "
                      "minute price path), close-location-in-range and "
                      "range-to-move, expanding-window terciles, combined "
                      "by a priority-ordered decision rule that is THIS "
                      "REPOSITORY'S OWN operationalization of Kaufman's "
                      "day-type concept -- not a published formula. "
                      "Publishes a shifted day_type_prev column (the same "
                      "regime_prev convention vol_regime.py uses) and "
                      "reports label frequencies, mean pnl_R by "
                      "day_type_prev, and the Lo-MacKinlay (1988) "
                      "variance-ratio companion measure at q=2,4,8,16, "
                      "reused from analyses._regime and unconditioned. "
                      "Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    labels = classify_day_types(frame)

    ohlc = R.session_ohlc(frame)
    daily_log_ret = np.diff(np.log(ohlc["close"].to_numpy(dtype=float)))
    vr_rows = [G.variance_ratio(daily_log_ret, q) for q in VR_HORIZONS]

    condition = pd.DataFrame({"day": labels.index,
                              "day_type_prev": labels["day_type_prev"]
                              .to_numpy()})
    trades = run_backtest_trades(ctx)
    trades["Date"] = pd.to_datetime(trades["Date"])
    trades = (trades.merge(condition, left_on="Date", right_on="day",
                           how="left").drop(columns="day"))

    counts = labels["day_type"].value_counts()
    out_dir = condition_out_dir(ctx, "day_type")
    metrics: dict = {
        "daytype_n_days": int(len(labels)),
        "daytype_n_warmup": int((labels["day_type"] == WARMUP).sum()),
        "daytype_n_classified": int((labels["day_type"] != WARMUP).sum()),
        "daytype_min_history": MIN_HISTORY,
        "daytype_n_trades": int(len(trades)),
        "daytype_weak_source_flag": WEAK_SOURCE_FLAG,
        "daytype_session_caveat": SESSION_CAVEAT,
    }
    for name in list(DAY_TYPES) + [WARMUP]:
        metrics[f"daytype_{name.lower()}_n_days"] = int(counts.get(name, 0))
    for row in vr_rows:
        metrics[f"daytype_vr_q{row['q']}"] = float(row["vr"])
        metrics[f"daytype_vr_q{row['q']}_z"] = float(row["z_star"])

    title = "Mean pnl_R by day type (previous session)"
    agg, bin_path = category_and_plot(
        trades, "day_type_prev", list(DAY_TYPES) + [WARMUP], out_dir,
        "day type (previous session)", "01_daytype_pnl.png",
        f"{title} — {ctx.strategy}")
    metrics.update(bin_metrics(agg, prefix="daytype_"))

    day_types_csv = out_dir / "day_types.csv"
    labels.to_csv(day_types_csv, index_label="day", float_format="%.17g")
    vr_csv = out_dir / "variance_ratio.csv"
    pd.DataFrame(vr_rows).to_csv(vr_csv, index=False, float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": day_types_csv.as_posix(),
         "label": "per-session day-type table (join on day_type_prev)"},
        {"type": "csv", "uri": vr_csv.as_posix(), "label": "variance ratios"},
        {"type": "plot", "uri": Path(bin_path).as_posix(), "label": title},
        {"type": "plot",
         "uri": _variance_ratio_chart(vr_rows, out_dir / "02_variance_ratio.png",
                                      ctx.strategy),
         "label": "variance ratio by horizon"},
        {"type": "plot",
         "uri": Path(histogram(
             labels["er"].dropna(),
             f"Kaufman efficiency ratio — {ctx.strategy} "
             f"(single-session, IS)",
             "efficiency ratio (0 = round trip, 1 = straight line)",
             out_dir / "03_efficiency_ratio.png",
             color="#1a7f4b")).as_posix(),
         "label": "efficiency ratio distribution"},
        _note(out_dir, ctx, metrics, vr_rows, counts),
    ]
    return build_condition_result(ctx, "day_type", out_dir, metrics,
                                  artifacts, started_at)
