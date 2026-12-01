"""range_vol capability: the four classical range estimators, measured against
the intraday realized variance they are a substitute for.

THE GAP THIS CLOSES. The frozen data layer computes exactly one range
statistic, the ATR, and `chiruta/analyses/volatility.py` bins trades on it. This adds the four estimators the ATR is the
folk version of, and — the part that makes it worth having — measures each one
against the 78-return realized variance of the SAME sessions, so the cost of
using four numbers instead of 390 is a number rather than a belief.

IT EXTENDS `chiruta/analyses/volatility.py` RATHER THAN REPLACING IT. That capability's
pattern is: derive a pre-entry per-day volatility column, bin trades on its
quintiles, plot mean pnl_R. This capability keeps that pattern (chart 4 is the
Yang-Zhang quintile chart, built with the same `_conditions.bin_and_plot`
helper and the same lookahead rule) and adds the estimator comparison the
pattern had no place for.

METHOD SOURCES.
  * Michael Parkinson, Journal of Business 53(1), 1980, 61-65.
  * Mark B. Garman & Michael J. Klass, Journal of Business 53(1), 1980, 67-78.
  * L.C.G. Rogers & S.E. Satchell, Annals of Applied Probability 1(4), 1991,
    504-512.
  * Dennis Yang & Qiang Zhang, "Drift-Independent Volatility Estimation Based
    on High, Low, Open, and Close Prices", Journal of Business 73(3), 2000,
    477-491.
  Formulas and their per-estimator caveats are in `chiruta/analyses/_rangevol.py`.

THE CAVEAT THAT IS SERVED, NOT COMMENTED. All four estimators are derived for
a CONTINUOUSLY observed price path. A session observed as 390 one-minute bars
has a high never above and a low never below the true extremes, so every
estimator here is biased DOWNWARD — and the comparison against realized
variance therefore measures that bias PLUS whatever the estimator gives up in
efficiency, with no way to separate the two from this data. The served note
says so in those words. Anyone reading the Parkinson/RV ratio as a pure
efficiency result would be reading it wrong.

WHICH ESTIMATOR SEES WHAT. Parkinson, Garman-Klass and Rogers-Satchell are
WITHIN-SESSION statistics and are blind to the overnight gap; Yang-Zhang is the
only one of the four that measures it, which is why it is the one binned on and
why its total is not comparable with the other three's.
`chiruta/analyses/realized_vol.py` reports the overnight share separately, and on a US equity
instrument it is not small.

NO VERDICT. `verdicts` is `[]`. No estimator-agreement threshold is
pre-registered.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chiruta.engine.plots import scatter_ols  # noqa: E402

from . import Context, register  # noqa: E402
from . import _rangevol as RANGE  # noqa: E402
from . import _realized as R  # noqa: E402
from ._conditions import (bin_and_plot, bin_metrics,  # noqa: E402
                          build_condition_result, condition_out_dir, now_iso,
                          run_backtest_trades)
from .realized_vol import in_sample_frame  # noqa: E402

#: Yang-Zhang's rolling window, in trading days (one month).
YZ_WINDOW = 20
#: Quantile count for the pre-entry condition chart — quintiles, matching
#: `chiruta/analyses/volatility.py` chart 1 rather than inventing a third convention.
N_BINS = 5


def _comparison_chart(summary: pd.DataFrame, path: Path, strategy: str) -> str:
    """Mean annualized volatility by estimator, against the RV benchmark.

    Drawn directly: `chiruta.engine.plots.bar_chart` labels every bar with an `n=` count
    from a count column, which is the condition-analysis idiom and would be a
    false annotation here (each bar is one estimator over the same sessions,
    not a bin with its own sample size). Adding a primitive to
    `chiruta/engine/plots.py` would change the frozen engine.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#2471a3" if name != "realized_variance" else "#c0392b"
              for name in summary["estimator"]]
    bars = ax.bar(summary["estimator"], summary["mean_ann_vol_pct"],
                  color=colors, edgecolor="black", linewidth=0.5)
    for rect, ratio in zip(bars, summary["ratio_to_rv"]):
        ax.annotate(f"{ratio:.3f}x RV",
                    xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set_title(f"Range estimators vs realized variance — {strategy} "
                 f"(mean annualized vol %, IS)")
    ax.set_ylabel("annualized volatility (%)")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _note(out_dir: Path, ctx: Context, m: dict, summary: pd.DataFrame) -> dict:
    path = Path(out_dir) / "range_vol.md"
    rows = "\n".join(
        f"| {r['estimator']} | {r['mean_variance']:.3e} | "
        f"{r['mean_ann_vol_pct']:.3f} | {r['ratio_to_rv']:.4f} | "
        + (f"{r['corr_with_rv']:.4f} |" if not np.isnan(r["corr_with_rv"])
           else "n/a |")
        for _i, r in summary.iterrows())
    path.write_text(
        f"# {ctx.strategy} — range volatility estimators (in-sample)\n\n"
        f"Sessions            : {m['range_n_days']:,}\n"
        f"Benchmark           : {R.DEFAULT_SAMPLING_MINUTES}-minute realized "
        f"variance over the same sessions\n"
        f"Yang-Zhang window   : {YZ_WINDOW} trading days\n\n"
        "| estimator | mean variance | mean ann. vol % | vs RV | corr with RV "
        "|\n|---|---|---|---|---|\n" + rows + "\n\n"
        "## How to read the ratio column, and how not to\n\n"
        "Every estimator here is derived for a **continuously observed** price "
        "path. A session observed as 390 one-minute bars has a high never "
        "above and a low never below the true extremes, so all four are "
        "biased **downward** by an amount this data cannot measure. The ratio "
        "column therefore mixes that discretisation bias with whatever the "
        "estimator gives up in efficiency, and the two cannot be separated "
        "here. It is a *comparison*, not an efficiency result.\n\n"
        "**Parkinson and Garman-Klass additionally assume zero drift** and "
        "attribute a trending session's whole move to diffusion. "
        "Rogers-Satchell is the one written to fix that — a session that "
        "opens at its low and closes at its high has a Rogers-Satchell "
        "variance of exactly zero — which is why it reads lower than the "
        "other two on a trending instrument rather than because it is less "
        "accurate.\n\n"
        "**Only Yang-Zhang sees the overnight gap.** The other three are "
        "within-session statistics, so their totals are not comparable with "
        "its total and none of them is comparable with a close-to-close "
        "variance. `realized_vol` reports the overnight share on its own.\n\n"
        "## The condition chart\n\n"
        f"Chart 4 bins trades on the **prior day's** Yang-Zhang volatility "
        f"({YZ_WINDOW}-day window), shifted one session so a trade on day t "
        "is binned on a window that closed at t-1 — the `_conditions` "
        "lookahead rule. It is the same chart shape "
        "`chiruta/analyses/volatility.py` draws for the ATR and the 5-day "
        "close-to-close volatility, with a fourth estimator behind it.\n\n"
        f"Mean pnl_R spread across the quintiles: "
        f"{m['range_yz_spread_pnl_r']:+.4f} R "
        f"(top quintile minus bottom).\n\n"
        "All windows are IN-SAMPLE. This capability emits **no verdict**: no "
        "estimator-agreement or volatility-quintile threshold is "
        "pre-registered, and the spread above is reported "
        "rather than graded.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "range volatility note"}


@register("range_vol", category="condition", stage="conditions",
          description="in-sample Parkinson / Garman-Klass / Rogers-Satchell / "
                      "Yang-Zhang range volatility, each measured against the "
                      "5-minute realized variance of the same sessions, plus "
                      "mean pnl_R by prior-day Yang-Zhang volatility "
                      "quintile. All four are biased downward by the "
                      "one-minute observation grid and the served note says "
                      "so. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    ohlc = R.session_ohlc(frame)
    rv = R.realized_variance(frame, R.DEFAULT_SAMPLING_MINUTES)

    per_day = pd.DataFrame({name: fn(ohlc) for name, fn in RANGE.ESTIMATORS})
    per_day["realized_variance"] = rv
    yz = RANGE.yang_zhang(ohlc, YZ_WINDOW)
    parts = RANGE.yang_zhang_parts(ohlc, YZ_WINDOW)

    rows = []
    for name in ("parkinson", "garman_klass", "rogers_satchell"):
        col = per_day[name]
        rows.append({"estimator": name, "mean_variance": float(col.mean()),
                     "mean_ann_vol_pct": float(
                         R.annualized_vol_pct(col.mean())),
                     "ratio_to_rv": float(col.mean() / rv.mean()),
                     "corr_with_rv": float(col.corr(rv))})
    rows.append({"estimator": f"yang_zhang_{YZ_WINDOW}d",
                 "mean_variance": float(yz.mean()),
                 "mean_ann_vol_pct": float(R.annualized_vol_pct(yz.mean())),
                 "ratio_to_rv": float(yz.mean() / rv.mean()),
                 "corr_with_rv": float(
                     yz.corr(rv.rolling(YZ_WINDOW,
                                        min_periods=YZ_WINDOW).mean()))})
    rows.append({"estimator": "realized_variance",
                 "mean_variance": float(rv.mean()),
                 "mean_ann_vol_pct": float(R.annualized_vol_pct(rv.mean())),
                 "ratio_to_rv": 1.0, "corr_with_rv": float("nan")})
    summary = pd.DataFrame(rows)

    # The condition column: yesterday's Yang-Zhang window. shift(1) is what
    # makes it pre-entry — the window itself ends on the day it is dated.
    condition = pd.DataFrame({"day": yz.index, "yz_vol_prev": yz.shift(1).values})
    trades = run_backtest_trades(ctx)
    trades = (trades.merge(condition, left_on="Date", right_on="day",
                           how="left").drop(columns="day"))

    out_dir = condition_out_dir(ctx, "range_vol")
    metrics = {
        "range_n_days": int(len(ohlc)),
        "range_n_trades": int(len(trades)),
        "range_yz_window": YZ_WINDOW,
        "range_rv_mean_ann_vol_pct": float(R.annualized_vol_pct(rv.mean())),
        "range_yz_overnight_share_pct": float(
            RANGE.yang_zhang_overnight_share(parts, YZ_WINDOW).mean() * 100.0),
    }
    for _i, r in summary.iterrows():
        key = r["estimator"]
        metrics[f"range_{key}_mean_variance"] = float(r["mean_variance"])
        metrics[f"range_{key}_ann_vol_pct"] = float(r["mean_ann_vol_pct"])
        metrics[f"range_{key}_ratio_to_rv"] = float(r["ratio_to_rv"])
        if not np.isnan(r["corr_with_rv"]):
            metrics[f"range_{key}_corr_with_rv"] = float(r["corr_with_rv"])

    title4 = "Yang-Zhang Volatility Quintiles (prev day) — Mean pnl_R"
    agg, bin_path = bin_and_plot(trades, "yz_vol_prev", out_dir,
                                 "Yang-Zhang Vol Quintile (prev day)", N_BINS,
                                 filename="04_yz_vol_quintiles.png",
                                 title=title4)
    metrics.update(bin_metrics(agg, prefix="range_yz_"))
    metrics["range_yz_spread_pnl_r"] = float(agg["mean_y"].iloc[-1]
                                             - agg["mean_y"].iloc[0])

    daily_csv = out_dir / "range_estimators.csv"
    per_day.assign(**{f"yang_zhang_{YZ_WINDOW}d": yz}).to_csv(
        daily_csv, index_label="day", float_format="%.17g")
    summary_csv = out_dir / "estimator_summary.csv"
    summary.to_csv(summary_csv, index=False, float_format="%.17g")

    fit_park = scatter_ols(
        per_day["parkinson"], rv,
        f"Parkinson vs realized variance — {ctx.strategy} (per session, IS)",
        "Parkinson daily variance", "5-minute realized variance",
        out_dir / "02_parkinson_vs_rv.png")
    rv_roll = rv.rolling(YZ_WINDOW, min_periods=YZ_WINDOW).mean()
    fit_yz = scatter_ols(
        yz, rv_roll,
        f"Yang-Zhang vs realized variance — {ctx.strategy} "
        f"({YZ_WINDOW}-day windows, IS)",
        f"Yang-Zhang {YZ_WINDOW}-day variance",
        f"mean {YZ_WINDOW}-day realized variance",
        out_dir / "03_yang_zhang_vs_rv.png")
    for label, fit in (("parkinson", fit_park), ("yang_zhang", fit_yz)):
        if fit.slope is not None:
            metrics[f"range_{label}_vs_rv_slope"] = float(fit.slope)
        if fit.r2 is not None:
            metrics[f"range_{label}_vs_rv_r2"] = float(fit.r2)

    artifacts = [
        {"type": "csv", "uri": daily_csv.as_posix(),
         "label": "per-session range estimators"},
        {"type": "csv", "uri": summary_csv.as_posix(),
         "label": "estimator summary"},
        _note(out_dir, ctx, metrics, summary),
        {"type": "plot",
         "uri": _comparison_chart(summary, out_dir / "01_estimators.png",
                                  ctx.strategy),
         "label": "range estimators vs realized variance"},
        {"type": "plot", "uri": Path(fit_park.path).as_posix(),
         "label": "Parkinson vs realized variance"},
        {"type": "plot", "uri": Path(fit_yz.path).as_posix(),
         "label": "Yang-Zhang vs realized variance"},
        {"type": "plot", "uri": Path(bin_path).as_posix(), "label": title4},
    ]
    return build_condition_result(ctx, "range_vol", out_dir, metrics,
                                  artifacts, started_at)
