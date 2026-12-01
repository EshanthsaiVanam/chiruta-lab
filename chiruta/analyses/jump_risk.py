"""jump_risk capability: how much of this instrument's variance arrives in
discontinuities, and when.

THE GAP THIS CLOSES. Tail-risk and regime analysis are otherwise partial:
nothing else in this repository distinguishes a day whose volatility was DIFFUSIVE from a
day whose volatility was one discontinuity, and the distinction is the whole
difference between a stop that gets hit and a stop that gets gapped through.

WHAT IT COMPUTES.
  * BIPOWER VARIATION beside realized variance, and the truncated jump
    component RV - BV. Bipower variation is robust to jumps because it
    multiplies ADJACENT absolute returns: a single large return enters only two
    products and its contribution vanishes in the limit, where in RV it is
    squared.
  * THE LEE-MYKLAND TEST, SEASONALLY ADJUSTED, which dates individual jumps
    rather than attributing a share of a day's variance to them.

METHOD SOURCES.
  * Ole E. Barndorff-Nielsen & Neil Shephard, "Power and Bipower Variation with
    Stochastic Volatility and Jumps", Journal of Financial Econometrics 2(1),
    2004, 1-37; and "Econometrics of Testing for Jumps in Financial Economics
    Using Bipower Variation", JFE 4(1), 2006, 1-30.
  * Suzanne S. Lee & Per A. Mykland, "Jumps in Financial Markets: A New
    Nonparametric Test and Jump Dynamics", Review of Financial Studies 21(6),
    2008, 2535-2563. The local window is their Table 1 value for the sampling
    frequency in use.
  * Torben G. Andersen & Tim Bollerslev, Journal of Empirical Finance 4(2-3),
    1997, 115-158, for the intraday periodicity the test must be adjusted for;
    Kris Boudt, Christophe Croux & Sebastien Laurent, Journal of Empirical
    Finance 18(2), 2011, 353-367, for why that adjustment uses a MEDIAN.

THE SEASONALITY ADJUSTMENT IS REQUIRED, AND ITS CAVEAT IS SERVED. The US
session's first minutes are several times louder than midday. The Lee-Mykland
statistic divides a return by a local volatility estimated from the preceding
K returns — which, for a return near the open, are mostly the PREVIOUS
session's quiet close. Unadjusted, the opening bins are flagged as jumps
because they are opening bins. This capability runs the test BOTH ways and
serves both counts, so the adjustment's effect on the data in hand is a number
in the output rather than a claim in a docstring.

TWO CAVEATS THAT ARE PART OF THE RESULT, not commentary on it.
  (1) THE PERIODICITY FACTOR IS ESTIMATED IN-SAMPLE, over the same sessions the
      test is then applied to. A day that contributed to the factor is being
      judged partly against itself. This is standard practice in the cited
      literature and it is still a real limitation. The median-based estimator
      (Boudt, Croux & Laurent 2011) reduces but does not remove the
      contamination: a factor estimated with a non-robust scale would be
      inflated by the very jumps the test is looking for.
  (2) A JUMP DETECTED AT THIS SAMPLING FREQUENCY IS A MOVE THAT WAS LARGE
      RELATIVE TO LOCAL VOLATILITY WITHIN ONE SAMPLING INTERVAL. It is not
      necessarily a discontinuity in the underlying price process, and this
      data cannot tell the two apart: the finest grid available is one minute.
      The count is a count of detections, named as such.
  (3) THE LOCAL-WINDOW LENGTH K IS AN UNVERIFIED CONSTANT. `_realized.
      LM_WINDOW` carries K = 156 for 5-minute sampling, transcribed as Lee and
      Mykland's Table 1 recommendation, and THIS REPOSITORY HAS NOT CHECKED
      THAT VALUE AGAINST THE PRIMARY SOURCE. An unverifiable published
      constant presented as verified is exactly the claim this repository
      does not make -- so it is disclosed by name, and the cost of
      the uncertainty is MEASURED rather than argued: `run` sweeps K over
      `_realized.LM_WINDOW_SWEEP` and serves the detection count at each, so a
      reader can see how much a different K would actually move the answer.

NO VERDICT. `verdicts` is `[]`. No jump-frequency or jump-share threshold is
pre-registered.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chiruta.engine.metrics import TRADING_DAYS  # noqa: E402
from chiruta.engine.plots import histogram  # noqa: E402

from . import Context, register  # noqa: E402
from . import _realized as R  # noqa: E402
from ._conditions import (build_condition_result, condition_out_dir,  # noqa: E402
                          now_iso)
from .realized_vol import in_sample_frame  # noqa: E402

#: Lee-Mykland test level. 0.01 is their own illustration level; the test
#: controls the probability of ANY spurious detection across the tested
#: window, not a per-observation rate, which is why 1% is not loose.
ALPHA = 0.01
#: Bin width, in minutes, for the "when do detections land" chart. 30 divides
#: the 390-minute session exactly.
PROFILE_MINUTES = 30


def _detection_profile(flags: pd.DataFrame, minutes: int) -> pd.Series:
    """Detections per intraday half-hour bin, indexed by bin start time."""
    per_bin = int(PROFILE_MINUTES / minutes)
    hit = flags[flags["is_jump"]].copy()
    bins = (hit["position"] // per_bin).astype(int)
    counts = bins.value_counts().sort_index()
    n_bins = int(np.ceil(R.SESSION_MINUTES / PROFILE_MINUTES))
    counts = counts.reindex(range(n_bins), fill_value=0)
    start = pd.Timestamp("1900-01-01 09:30")
    counts.index = [(start + pd.Timedelta(minutes=int(b) * PROFILE_MINUTES))
                    .strftime("%H:%M") for b in counts.index]
    return counts


def _adjustment_chart(adjusted: pd.Series, raw: pd.Series, path: Path,
                      strategy: str) -> str:
    """Detections by time of day, seasonally adjusted against unadjusted.

    THIS CHART IS THE EVIDENCE FOR THE ADJUSTMENT. If the two series were the
    same shape the adjustment would be decoration; where they differ, the
    difference is expected to concentrate where the intraday U-shape is
    steepest, and the chart shows whether it does. Drawn directly — no `chiruta.engine.plots` primitive draws two
    grouped series, and adding one would be a change to the frozen engine.
    """
    idx = np.arange(len(adjusted))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(idx - 0.2, raw.to_numpy(), width=0.4, color="#c0392b",
           edgecolor="black", linewidth=0.4,
           label="unadjusted (NOT the reported result)")
    ax.bar(idx + 0.2, adjusted.to_numpy(), width=0.4, color="#2471a3",
           edgecolor="black", linewidth=0.4,
           label="seasonally adjusted (reported)")
    ax.set_xticks(idx)
    ax.set_xticklabels(list(adjusted.index), rotation=45, ha="right",
                       fontsize=8)
    ax.set_title(f"Lee-Mykland detections by time of day — {strategy} "
                 f"(alpha={ALPHA}, IS)\nthe gap between the bars IS the "
                 f"seasonality adjustment")
    ax.set_ylabel("detections")
    ax.set_xlabel(f"{PROFILE_MINUTES}-minute bin (session start)")
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _yearly_chart(jump_days: pd.Series, all_days: pd.Series, path: Path,
                  strategy: str) -> str:
    year = pd.Series(all_days.index.year, index=all_days.index)
    total = all_days.groupby(year).size()
    hits = jump_days.groupby(pd.Series(jump_days.index.year,
                                       index=jump_days.index)).sum()
    hits = hits.reindex(total.index, fill_value=0)
    pct = hits / total * 100.0
    fig, ax = plt.subplots(figsize=(10, 4.4))
    bars = ax.bar(total.index.astype(str), pct, color="#8e44ad",
                  edgecolor="black", linewidth=0.4)
    for rect, h, t in zip(bars, hits, total):
        ax.annotate(f"{int(h)}/{int(t)}",
                    xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=8)
    ax.set_title(f"Sessions with at least one detected jump — {strategy} "
                 f"(seasonally adjusted, alpha={ALPHA}, IS)")
    ax.set_ylabel("% of sessions")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _note(out_dir: Path, ctx: Context, m: dict,
          sweep: pd.DataFrame) -> dict:
    path = Path(out_dir) / "jump_risk.md"
    path.write_text(
        f"# {ctx.strategy} — jump risk (in-sample)\n\n"
        f"Sampling interval           : {m['jump_sampling_minutes']} minutes\n"
        f"Sessions                    : {m['jump_n_days']:,}\n"
        f"Mean jump share of variance : "
        f"{m['jump_mean_share_pct']:.2f}% (truncated RV-BV over RV)\n"
        f"Sessions where RV exceeds BV: {m['jump_days_rv_gt_bv_pct']:.2f}%\n"
        f"Lee-Mykland detections      : {m['jump_lm_detections']:,} "
        f"on {m['jump_lm_days']:,} sessions "
        f"({m['jump_lm_days_pct']:.2f}% of sessions, "
        f"{m['jump_lm_days_per_year']:.1f} sessions per year)\n"
        f"  ... unadjusted, for contrast : {m['jump_lm_detections_raw']:,} "
        f"detections on {m['jump_lm_days_raw']:,} sessions\n"
        f"  ... of which in the first half hour: "
        f"{m['jump_lm_first_bin_pct']:.1f}% adjusted vs "
        f"{m['jump_lm_first_bin_pct_raw']:.1f}% unadjusted\n"
        f"Test constants              : window {m['jump_lm_window']}, "
        f"alpha {ALPHA}, critical xi {m['jump_lm_beta_star']:.4f}\n\n"
        "## The seasonality adjustment, and why the unadjusted count is "
        "printed beside it\n\n"
        "The Lee-Mykland statistic divides a return by a local volatility "
        "estimated from the preceding K returns. For a return near the open "
        "those preceding returns are mostly the **previous session's quiet "
        "close**, and the US session's first minutes are several times louder "
        "than midday (Andersen & Bollerslev 1997). Unadjusted, the opening "
        "bins get flagged as jumps *because they are opening bins*.\n\n"
        "So the returns are divided by a time-of-day volatility factor before "
        "the test. The factor is the **median** absolute return per intraday "
        "position, normalised so its mean square is 1 — a median rather than a "
        "mean on Boudt, Croux & Laurent's (2011) argument that a non-robust "
        "scale estimate is inflated by the very jumps the test is looking "
        "for.\n\n"
        "Chart 3 draws both counts side by side. **The gap between the bars is "
        "the adjustment**, and it is printed rather than asserted so a reader "
        "can see how much work it is doing on this instrument.\n\n"
        "## Two limits that are part of the result\n\n"
        "1. **The periodicity factor is estimated in-sample**, over the same "
        "sessions the test is then applied to, so a session that contributed "
        "to the factor is judged partly against itself. This is standard "
        "practice in the cited literature and it is still a real limitation. "
        "The median estimator reduces the contamination; it does not remove "
        "it.\n"
        "2. **A detection is a move that was large relative to local "
        "volatility within one sampling interval.** It is not necessarily a "
        "discontinuity in the underlying price process, and one-minute data cannot "
        "tell the two apart — the finest grid available is one minute. The "
        "counts above are counts of detections and are named as such.\n\n"
        "## The local window K is an UNVERIFIED constant, and here is "
        "what it costs\n\n"
        f"K = {m['jump_lm_window']} is transcribed as Lee and Mykland's Table 1 "
        "recommendation for this sampling frequency. **This repository "
        "has not checked that value against the primary source.** An "
        "unverifiable published constant presented as verified is "
        "exactly the claim this repository does not "
        "make, so it is named here rather than left to be discovered — "
        "and the value is left alone rather than adjusted, because "
        "replacing an unverified published number with an invented one "
        "is strictly worse.\n\n"
        "What stands in for the check is a measurement. The test was "
        "re-run at every K below, everything else identical:\n\n"
        "| K | sessions with a detection | detections | in use |\n"
        "|---|---|---|---|\n"
        + "\n".join(
            f"| {int(r['window_k'])} | {int(r['sessions']):,} | "
            f"{int(r['detections']):,} | "
            f"{'**yes**' if r['in_use'] else ''} |"
            for _i, r in sweep.iterrows())
        + "\n\n"
        f"Across that range the session count moves by a factor of "
        f"{m['jump_lm_sweep_spread_ratio']:.2f} "
        f"({m['jump_lm_sweep_sessions_min']:,} to "
        f"{m['jump_lm_sweep_sessions_max']:,}). Read the headline count with "
        "that spread in mind: it is the width of the uncertainty the "
        "unverified constant contributes.\n\n"
        "A third, smaller one: the **jump share** is `max(RV - BV, 0) / RV`. "
        "Bipower variation is a noisy estimator of the continuous variation, "
        "so `RV - BV` is negative on plenty of jump-free sessions and the "
        "published measure truncates. A truncated mean is biased upward and "
        "**cannot be read as an unbiased proportion**; the share of sessions "
        "where the truncation did not bind is reported above beside it.\n\n"
        "The local window crosses session boundaries: the return series is "
        "intraday returns concatenated in time order with the overnight gap "
        "removed. Restarting the estimator each morning would leave the first "
        "K returns of every session untested, which is where the jumps are.\n\n"
        "All windows are IN-SAMPLE. This capability emits **no verdict**: no "
        "jump-frequency or jump-share threshold is pre-registered.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "jump risk note"}


@register("jump_risk", category="condition", stage="conditions",
          description="in-sample jump analysis: bipower variation beside "
                      "realized variance with the truncated jump component, "
                      "and the Lee-Mykland (2008) test run BOTH seasonally "
                      "adjusted (the reported result) and unadjusted (served "
                      "beside it as the evidence that the adjustment "
                      "matters). A detection is a move large relative to "
                      "local volatility within one sampling interval, not a "
                      "proven discontinuity. The local-window constant K is "
                      "UNVERIFIED against the primary source and the run "
                      "serves a sweep over K so the cost of that is a "
                      "measured number. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    minutes = R.DEFAULT_SAMPLING_MINUTES

    rv = R.realized_variance(frame, minutes)
    bv = R.bipower_variation(frame, minutes)
    jumps = R.jump_component(rv, bv)

    adjusted = R.lee_mykland(frame, minutes, alpha=ALPHA, deseasonalize=True)
    raw = R.lee_mykland(frame, minutes, alpha=ALPHA, deseasonalize=False)

    # THE UNVERIFIED CONSTANT, PRICED. K comes from `_realized.LM_WINDOW`,
    # which this repository has not checked against the primary source. Rather
    # than argue about it, run the test at every K in the sweep and serve what
    # each one finds: a reader can then see whether the detection count is
    # robust to the choice or hostage to it.
    sweep_rows = []
    for k in R.LM_WINDOW_SWEEP:
        flags = (adjusted if k == adjusted.attrs["window"]
                 else R.lee_mykland(frame, minutes, window=k, alpha=ALPHA,
                                    deseasonalize=True))
        hits = flags[flags["is_jump"]]
        sweep_rows.append({
            "window_k": int(k),
            "in_use": bool(k == adjusted.attrs["window"]),
            "detections": int(flags["is_jump"].sum()),
            "sessions": int(hits["day"].nunique()),
            "n_tested": int(flags.attrs["n_tested"]),
        })
    sweep = pd.DataFrame(sweep_rows)
    in_use = sweep[sweep["in_use"]].iloc[0]
    sweep["sessions_vs_in_use"] = (sweep["sessions"]
                                   / max(int(in_use["sessions"]), 1))

    hit_days = adjusted[adjusted["is_jump"]].groupby("day").size()
    day_flag = pd.Series(False, index=rv.index)
    day_flag.loc[hit_days.index] = True
    prof_adj = _detection_profile(adjusted, minutes)
    prof_raw = _detection_profile(raw, minutes)

    n_days = int(len(rv))
    metrics = {
        "jump_sampling_minutes": int(minutes),
        "jump_n_days": n_days,
        "jump_mean_share_pct": float(jumps["jump_share"].mean() * 100.0),
        "jump_median_share_pct": float(jumps["jump_share"].median() * 100.0),
        "jump_days_rv_gt_bv_pct": float((jumps["jump_raw"] > 0).mean() * 100.0),
        "jump_mean_bv": float(bv.mean()),
        "jump_mean_rv": float(rv.mean()),
        "jump_lm_window": int(adjusted.attrs["window"]),
        "jump_lm_alpha": float(ALPHA),
        "jump_lm_beta_star": float(adjusted.attrs["beta_star"]),
        "jump_lm_n_tested": int(adjusted.attrs["n_tested"]),
        "jump_lm_detections": int(adjusted["is_jump"].sum()),
        "jump_lm_days": int(len(hit_days)),
        "jump_lm_days_pct": float(len(hit_days) / n_days * 100.0),
        "jump_lm_days_per_year": float(len(hit_days) / n_days * TRADING_DAYS),
        "jump_lm_detections_raw": int(raw["is_jump"].sum()),
        "jump_lm_days_raw": int(raw[raw["is_jump"]]["day"].nunique()),
        "jump_lm_first_bin_pct": float(
            prof_adj.iloc[0] / max(int(prof_adj.sum()), 1) * 100.0),
        "jump_lm_first_bin_pct_raw": float(
            prof_raw.iloc[0] / max(int(prof_raw.sum()), 1) * 100.0),
        # The unverified constant's cost, as numbers: the widest and narrowest
        # session counts the swept K values produce, against the one in use.
        "jump_lm_window_verified": False,
        "jump_lm_sweep_sessions_min": int(sweep["sessions"].min()),
        "jump_lm_sweep_sessions_max": int(sweep["sessions"].max()),
        # 1.0 when no K found anything: identical counts are a spread of one,
        # not of zero, and "moves by a factor of 0.00" would read as collapse.
        "jump_lm_sweep_spread_ratio": (
            1.0 if int(sweep["sessions"].max()) == 0 else
            float(sweep["sessions"].max()
                  / max(int(sweep["sessions"].min()), 1))),
    }

    out_dir = condition_out_dir(ctx, "jump_risk")
    daily_csv = out_dir / "daily_jump.csv"
    jumps.assign(has_detected_jump=day_flag).to_csv(
        daily_csv, index_label="day", float_format="%.17g")
    hits_csv = out_dir / "detections.csv"
    adjusted[adjusted["is_jump"]][
        ["day", "position", "ret", "sigma", "statistic", "xi"]].to_csv(
        hits_csv, index=False, float_format="%.17g")
    sweep_csv = out_dir / "window_sensitivity.csv"
    sweep.to_csv(sweep_csv, index=False, float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": daily_csv.as_posix(),
         "label": "per-session realized/bipower/jump"},
        {"type": "csv", "uri": hits_csv.as_posix(),
         "label": "Lee-Mykland detections (seasonally adjusted)"},
        {"type": "csv", "uri": sweep_csv.as_posix(),
         "label": "detection count by local-window K "
                  "(the unverified constant, priced)"},
        _note(out_dir, ctx, metrics, sweep),
        {"type": "plot",
         "uri": Path(histogram(
             jumps["jump_share"].dropna() * 100.0,
             f"Jump share of realized variance — {ctx.strategy} "
             f"(truncated RV-BV over RV, {minutes}-minute sampling, IS)",
             "jump share (%)", out_dir / "01_jump_share.png",
             color="#8e44ad")).as_posix(),
         "label": "jump share of realized variance"},
        {"type": "plot",
         "uri": _yearly_chart(day_flag, rv, out_dir / "02_jump_days.png",
                              ctx.strategy),
         "label": "sessions with a detected jump, by year"},
        {"type": "plot",
         "uri": _adjustment_chart(prof_adj, prof_raw,
                                  out_dir / "03_seasonal_adjustment.png",
                                  ctx.strategy),
         "label": "detections by time of day: adjusted vs unadjusted"},
    ]
    return build_condition_result(ctx, "jump_risk", out_dir, metrics,
                                  artifacts, started_at)
