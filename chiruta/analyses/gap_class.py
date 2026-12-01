"""gap_class capability: overnight gap sized in units of (a) the prior
session's own range and (b) the prior day's realized variance, bucketed on
expanding terciles, plus continuation-vs-fade frequencies and conditional
pnl_R. Emits no verdict.

WHAT IT MEASURES. `gap_t = log(open_t / close_{t-1})`
(`_realized.overnight_log_return`, reused rather than
recomputed). Two SIZES of the same gap:

  * `gap_range_units_t = gap_t / range_{t-1}`, where
    `range_{t-1} = (high_{t-1} - low_{t-1}) / close_{t-1}` — the gap
    expressed as a fraction of how far the prior session itself travelled.
  * `gap_rv_units_t = gap_t / sqrt(rv_{t-1})`, where `rv_{t-1}` is the
    prior day's 5-minute realized variance (`_realized.realized_variance`)
    — the gap expressed in prior-day realized-volatility
    units, a standardized surprise rather than a raw fraction.

Both denominators are properties of session t-1, fully known by the time
gap_t is observed at t's open. `|gap_range_units_t|` and
`|gap_rv_units_t|` are then ranked into EXPANDING terciles — vol_regime's
pattern (`chiruta/analyses/_regime.py`), reproduced here rather than imported: this
module's buckets are not volatility/trend regimes and calling into
`_regime.classify_regimes` would coin a label for something it does not
classify. `min_history` (252 sessions, one trading year) and the `WARMUP`
label are the same convention for the same reason: expanding ranks are
unstable early, and "not enough history to say" is a different claim from
"small gap".

WHY THIS CONDITION NEEDS NO `regime_prev` SHIFT, UNLIKE vol_regime's LABEL.
vol_regime's regime describes day t and must be SHIFTED one day before it
can condition day t's own trade, because using day t's own realized
variance to classify the trade day t takes would be classifying a session
by information the session had not finished producing when the trade was
entered. A gap is different: `gap_t` is realized entirely AT THE OPEN,
before any next-bar-open or stop-trigger entry can fire — it is the
SAME-DAY-PRE-ENTRY leg of the condition taxonomy
`chiruta/analyses/seasonality.py` names (calendar / same-day-pre-entry /
prior-day-mandatory), the
same leg `signal_size` and `range` already occupy, not the prior-day-
mandatory leg `regime_prev` exists for. `gap_range_bucket` and
`gap_rv_bucket` bin the trade THAT SAME DAY directly; there is no shifted
sibling column to join on.

CONTINUATION VS FADE. `intraday_ret_t = log(close_t / open_t)` — the
session's OWN return, entirely separate from the gap. `outcome_t` is
`CONTINUATION` when `intraday_ret_t` has the SAME sign as `gap_t` (the gap
kept going) and `FADE` when it has the opposite sign; a session with a
zero gap or a zero intraday return classifies as neither and is excluded
from the outcome tally (recorded, not silently dropped:
`gap_n_flat_excluded`).

THE WEAK-SOURCE FLAG IS SERVED, NOT COMMENTED. Overnight-gap continuation/
fade is practitioner folklore more than it is a settled academic finding;
the closest primary-source anchor this repository has is Lou, Polk &
Skouras (2019), which documents systematic overnight-vs-intraday return
patterns without specifically studying gap SIZE-conditioned continuation
the way this capability slices it. The served flag says exactly this,
verbatim, as the metric `gap_weak_source_flag`:

    Primary-source support is thin (practitioner literature; anchored on
    Lou, Polk & Skouras 2019 overnight-return work).

LOOKAHEAD. Every input (`gap_t`, `range_{t-1}`, `rv_{t-1}`, `intraday_ret_t`)
is available no later than session t's own close, and the expanding rank at
t uses only sessions up to and including t. Nothing here reads a later
session.

SESSION DEFINITION AND THE CFD CAVEAT. `range_{t-1}` and `rv_{t-1}` are
built on `chiruta/analyses/_realized.py`'s session machinery, which depends
on the RTH session `chiruta/engine/data.py` defines (09:30-15:59 ET, 1Min
bars only).
For a broker-quoted CFD source (near-24h quoting), "open" and "close" are
this SESSION's, not the calendar day's — the overnight gap this capability
measures is the gap across the SESSION boundary, not necessarily across a
true market closure.

METHOD SOURCES.
  * Dong Lou, Christopher Polk & Spyros Skouras, "A Tug of War: Overnight
    versus Intraday Expected Returns", Journal of Financial Economics
    134(1), 2019, 192-213. Fetched
    https://researchonline.lse.ac.uk/id/eprint/87481/ (via
    https://doi.org/10.1016/j.jfineco.2019.03.011) on 2026-09-01.
  * Realized variance and the session/range machinery — see
    `chiruta/analyses/_realized.py`'s own method sources (ABDL 2001, 2003), reused
    rather than re-derived.

NO VERDICT. `verdicts` is `[]`. No continuation/fade frequency and no
gap-size bucket has a pre-registered threshold, and the weak-source flag above is exactly why one should not be invented
here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import Context, register
from . import _realized as R
from ._conditions import (bin_metrics, build_condition_result,
                          category_and_plot, condition_out_dir, now_iso,
                          run_backtest_trades)
from .realized_vol import in_sample_frame

#: Same convention as chiruta/analyses/_regime.py: one trading year before a label
#: is anything but WARMUP.
MIN_HISTORY = 252
WARMUP = "WARMUP"
GAP_BUCKETS = ("SMALL_GAP", "MID_GAP", "LARGE_GAP")
_CUTS = (1.0 / 3.0, 2.0 / 3.0)

GAP_WEAK_SOURCE_FLAG = (
    "Primary-source support is thin (practitioner literature; anchored on "
    "Lou, Polk & Skouras 2019 overnight-return work).")


def _expanding_bucket(abs_series: pd.Series) -> pd.Series:
    """`abs_series` ranked into expanding-window terciles, `WARMUP` for the
    first `MIN_HISTORY` sessions or wherever the input itself is NaN — the
    same idiom `_regime._expanding_rank` uses, reproduced here
    (see module docstring for why this module does not import that one)."""
    rank = abs_series.expanding().rank(pct=True)
    low, high = _CUTS
    bucket = np.where(rank <= low, GAP_BUCKETS[0],
                      np.where(rank <= high, GAP_BUCKETS[1], GAP_BUCKETS[2]))
    warm = np.arange(len(abs_series)) < MIN_HISTORY
    unknown = warm | rank.isna().to_numpy()
    return pd.Series(np.where(unknown, WARMUP, bucket), index=abs_series.index)


def classify_gaps(frame: pd.DataFrame) -> pd.DataFrame:
    """[gap, range_prev, rv_prev, gap_range_units, gap_rv_units,
    gap_range_bucket, gap_rv_bucket, intraday_ret, outcome], indexed by day.

    A pure function of `frame` — no `Context`, no I/O — so
    tests/analyses/test_gap_class.py can pin prefix invariance directly on
    it without running the whole capability twice.
    """
    ohlc = R.session_ohlc(frame)
    rv = R.realized_variance(frame, R.DEFAULT_SAMPLING_MINUTES)
    gap = R.overnight_log_return(ohlc)
    range_prev = ((ohlc["high"] - ohlc["low"]) / ohlc["close"]).shift(1)
    rv_prev = rv.reindex(ohlc.index).shift(1)
    intraday_ret = np.log(ohlc["close"] / ohlc["open"])

    gap_range_units = gap / range_prev.where(range_prev > 0)
    gap_rv_units = gap / np.sqrt(rv_prev.where(rv_prev > 0))

    out = pd.DataFrame({
        "gap": gap, "range_prev": range_prev, "rv_prev": rv_prev,
        "gap_range_units": gap_range_units, "gap_rv_units": gap_rv_units,
        "intraday_ret": intraday_ret,
    }, index=ohlc.index)
    out["gap_range_bucket"] = _expanding_bucket(out["gap_range_units"].abs())
    out["gap_rv_bucket"] = _expanding_bucket(out["gap_rv_units"].abs())

    # UNDEFINED FIRST, and it must be, because every comparison against NaN
    # is False: `same_sign` and `flat` are both False for a missing value, so
    # the nested np.where would fall through to "FADE". The first session
    # NECESSARILY has no prior close and therefore no gap, so every run would
    # open with a fabricated fade.
    undefined = ~np.isfinite(out["gap"]) | ~np.isfinite(out["intraday_ret"])
    same_sign = np.sign(out["gap"]) == np.sign(out["intraday_ret"])
    flat = (out["gap"] == 0) | (out["intraday_ret"] == 0)
    out["outcome"] = np.where(
        undefined, None,
        np.where(flat, "FLAT",
                 np.where(same_sign, "CONTINUATION", "FADE")))
    # THE COLUMN A TRADE MAY BE CONDITIONED ON.
    # `outcome` uses THIS session's CLOSE, which does not exist when the
    # trade is entered — conditioning day t's pnl_R on it groups the trade by
    # information the session had not finished producing. `outcome_prev` is
    # the same label shifted one session, exactly the `regime_prev` idiom
    # `chiruta/analyses/vol_regime.py` publishes, and it is what the conditional
    # charts bin on. `outcome` itself is kept for the EX-POST frequencies,
    # which are a statement about the instrument rather than about a trade.
    out["outcome_prev"] = out["outcome"].shift(1)
    return out


def outcome_tally(outcomes: pd.Series) -> dict:
    """Counts of each outcome label, with UNDEFINED counted rather than
    absorbed into one of the others.

    An undefined outcome is not a fade, not a continuation and not a flat
    day: it is a session for which the question has no answer, and it is
    reported as its own number so a reader can see how many there were.
    """
    return {
        "n_continuation": int((outcomes == "CONTINUATION").sum()),
        "n_fade": int((outcomes == "FADE").sum()),
        "n_flat": int((outcomes == "FLAT").sum()),
        "n_undefined": int(outcomes.isna().sum()),
    }


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "gap_class.md"
    path.write_text(
        f"# {ctx.strategy} — gap classification (in-sample)\n\n"
        f"Sessions measured    : {m['gap_n_days']:,} "
        f"({m['gap_n_warmup']:,} in the {MIN_HISTORY}-session warm-up)\n"
        f"Flat (excluded from continuation/fade): {m['gap_n_flat_excluded']:,}\n"
        f"Undefined (no gap or no intraday return; excluded): "
        f"{m['gap_n_undefined_excluded']:,}\n\n"
        "## Continuation vs fade — EX-POST FREQUENCIES\n\n"
        f"Continuation : {m['gap_continuation_pct']:.2f}% "
        f"({m['gap_n_continuation']:,} sessions)\n"
        f"Fade         : {m['gap_fade_pct']:.2f}% "
        f"({m['gap_n_fade']:,} sessions)\n\n"
        "Continuation is the intraday return sharing the gap's sign; fade "
        "is the opposite sign. Neither is graded — see 'No verdict' below.\n\n"
        "**These two percentages are EX-POST.** The outcome is computed "
        "from the session's own CLOSE, so it does not exist at the moment "
        "a trade in that session is entered. They describe what the "
        "instrument did, not a condition anything could have traded on.\n\n"
        "**The conditional chart therefore bins on `outcome_prev`** — the "
        "same label shifted one session, the `regime_prev` idiom "
        "`chiruta/analyses/vol_regime.py` publishes — so a trade on day t is "
        "grouped by what was known at the close of t-1. Binning day t's "
        "pnl_R on day t's own outcome would classify the trade by "
        "information the session had not finished producing when the trade "
        "was entered.\n\n"
        f"## {GAP_WEAK_SOURCE_FLAG}\n\n"
        "## Nothing here may see the future\n\n"
        "Every bucket rank is an EXPANDING percentile of the ABSOLUTE gap "
        "size, ranked against every session up to and including it. The "
        f"first {MIN_HISTORY} sessions are labelled `WARMUP` rather than "
        "absorbed into the middle bucket, the same convention "
        "`chiruta/analyses/vol_regime.py` uses and for the same reason: unstable "
        "early ranks are a different claim from a small gap.\n\n"
        "## No verdict\n\n"
        "`verdicts` is `[]`. No continuation/fade frequency and no gap-size "
        "bucket has a pre-registered threshold anywhere.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "gap-class note"}


@register("gap_class", category="condition", stage="conditions",
          description="in-sample overnight-gap classifier: the gap sized "
                      "in units of the prior session's own range and in "
                      "units of the prior day's realized variance "
                      "(expanding-window terciles, WARMUP-labelled early), "
                      "plus continuation-vs-fade frequencies (does the "
                      "session's own return share the gap's sign?) and "
                      "mean pnl_R conditioned on each. The GAP-SIZE buckets "
                      "are same-day-pre-entry (known at the open); "
                      "the continuation/fade outcome is NOT -- it uses the "
                      "session's own close -- so trades are conditioned on "
                      "outcome_prev, the label shifted one session, and the "
                      "unshifted frequencies are reported as EX-POST only. "
                      "Weak-"
                      "source flag: primary-source support is thin "
                      "(practitioner literature; anchored on Lou, Polk & "
                      "Skouras 2019 overnight-return work). No verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    labels = classify_gaps(frame)

    trades = run_backtest_trades(ctx)
    trades["Date"] = pd.to_datetime(trades["Date"])
    joined = labels.reset_index().rename(columns={"index": "day"})
    trades = trades.merge(joined, left_on="Date", right_on="day", how="left")

    out_dir = condition_out_dir(ctx, "gap_class")
    n_days = int(len(labels))
    n_warmup = int((labels["gap_range_bucket"] == WARMUP).sum())
    tally = outcome_tally(labels["outcome"])
    n_cont = tally["n_continuation"]
    n_fade = tally["n_fade"]
    n_flat = tally["n_flat"]
    n_undefined = tally["n_undefined"]
    # THE SHIFTED MECHANISM, NAMED CORRECTLY. A
    # session's OWN undefined outcome excludes it from the FREQUENCY tally
    # (n_undefined above). It does NOT necessarily exclude its own
    # conditional bin, which uses outcome_prev — the PRIOR session's
    # outcome, which can be defined. What an undefined outcome excludes
    # from the CONDITIONAL bins is the FOLLOWING session's observation,
    # because that is the session whose outcome_prev reads this one.
    n_undefined_prev_excluded = int(labels["outcome_prev"].isna().sum())
    denom = n_cont + n_fade

    metrics: dict = {
        "gap_n_days": n_days,
        "gap_n_warmup": n_warmup,
        "gap_n_flat_excluded": n_flat,
        "gap_n_undefined_excluded": n_undefined,
        "gap_n_undefined_prev_excluded": n_undefined_prev_excluded,
        "gap_undefined_caveat": (
            f"{n_undefined} session(s) have no defined outcome — the gap or "
            "the intraday return is missing, which is always true of the "
            "first session in the window because it has no prior close. "
            "They are excluded from the continuation/fade FREQUENCY tally "
            "above. Separately, an undefined outcome excludes the "
            "FOLLOWING session's conditional observation (the conditional "
            "chart bins on outcome_prev, the shifted label): "
            f"{n_undefined_prev_excluded} session(s) have an undefined "
            "outcome_prev and are excluded from the conditional bins, "
            "which is not the same set as the sessions above -- an "
            "undefined session's OWN conditional bin uses the PRIOR "
            "session's outcome, which can be defined."),
        "gap_n_continuation": n_cont,
        "gap_n_fade": n_fade,
        "gap_continuation_pct": (100.0 * n_cont / denom) if denom else 0.0,
        "gap_fade_pct": (100.0 * n_fade / denom) if denom else 0.0,
        "gap_mean_abs_gap_range_units": float(
            labels["gap_range_units"].abs().mean()),
        "gap_mean_abs_gap_rv_units": float(labels["gap_rv_units"].abs().mean()),
        "gap_weak_source_flag": GAP_WEAK_SOURCE_FLAG,
    }

    artifacts = []
    for i, (col, label) in enumerate(
            (("gap_range_bucket", "gap size (prior-session range units)"),
             ("gap_rv_bucket", "gap size (prior-day realized-vol units)"),
             ("outcome_prev",
              "continuation vs fade (PRIOR session)")), start=1):
        cats = (list(GAP_BUCKETS) + [WARMUP] if "bucket" in col
               else ["CONTINUATION", "FADE", "FLAT"])
        title = f"Mean pnl_R by {label} — {ctx.strategy}"
        agg, path = category_and_plot(trades, col, cats, out_dir, label,
                                      f"0{i}_{col}.png", title)
        metrics.update(bin_metrics(agg, prefix=f"gap_{col}_"))
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})

    gap_csv = out_dir / "gap_class.csv"
    labels.to_csv(gap_csv, index_label="day", float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": gap_csv.as_posix(),
         "label": "per-session gap classification"},
        *artifacts,
        _note(out_dir, ctx, metrics),
    ]
    return build_condition_result(ctx, "gap_class", out_dir, metrics,
                                  artifacts, started_at)
