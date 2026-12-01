"""long_short capability: performance split by trade direction.

Ported from an earlier standalone implementation ("the original" below):
per-side summary stats (outputs 1-2, printed in the original -> result.json
metrics here)
and the two Long-vs-Short comparison bar charts (03_mean_pnlR_long_short /
04_win_rate_long_short — original filenames kept). PLUS one AUTHORED
addition (not original math): chart 05,
per-side cumulative-pnl_R equity curves.

LOOKAHEAD (always-knowable): side is the trade's own
direction, decided AT ENTRY — a property of the trade itself, known the
moment it fires. Zero lookahead risk: no shift, no tamper test (their
absence is correct, not a gap).

Charts are hand-rolled matplotlib: the original used plotnine (not a pinned
dependency) and the frozen chiruta/engine/plots.py has no two-category
fixed-color primitive;
visuals reproduced (colors, labels, hlines, ylim). The authored equity curve
is also hand-rolled — chiruta.engine.plots.equity_curve is AUM/log-scale specific and
unusable for a sign-crossing R cumsum.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import Context, register  # noqa: E402
from ._conditions import (build_condition_result, condition_out_dir,  # noqa: E402
                          now_iso, run_backtest_trades)

LONG_COLOR = "#2980b9"
SHORT_COLOR = "#e74c3c"
SIDE_COLORS = {"Long": LONG_COLOR, "Short": SHORT_COLOR}
STAT_KEYS = ("n", "win_rate", "mean_pnl_r", "median_pnl_r", "std_pnl_r",
             "sharpe_r", "min_pnl_r", "max_pnl_r")


def _none_if_nan(value: float) -> float | None:
    return None if pd.isna(value) else float(value)


def side_summary(trades_side: pd.DataFrame) -> dict:
    """Per-side stats — math verbatim from the original's
    summary_statistics; NaN -> None so the
    metrics stay JSON-safe (empty side: n=0, everything else None).
    Sharpe is the original's inline mean/std(ddof=1)*sqrt(252) on pnl_R —
    NOT chiruta.engine.metrics (a side subset has no AUM series)."""
    r = trades_side["pnl_R"]
    n = len(r)
    win_rt = (r > 0).sum() / n if n > 0 else float("nan")
    std_r = r.std()
    sharpe = (r.mean() / std_r * math.sqrt(252)
              if pd.notna(std_r) and std_r > 0 else float("nan"))
    return {
        "n": n,
        "win_rate": _none_if_nan(win_rt),
        "mean_pnl_r": _none_if_nan(r.mean()),
        "median_pnl_r": _none_if_nan(r.median()),
        "std_pnl_r": _none_if_nan(std_r),
        "sharpe_r": _none_if_nan(sharpe),
        "min_pnl_r": _none_if_nan(r.min()),
        "max_pnl_r": _none_if_nan(r.max()),
    }


def _two_bar_chart(chart_df: pd.DataFrame, y: str, value_labels: list[str],
                   hline: float, ylim: tuple | None, title: str,
                   ylabel: str, path: Path | str) -> str:
    """Two-category Long/Short bar chart — matplotlib port of the
    original's plotnine visuals: fixed colors, width 0.5, value
    labels above, grey n= labels below, dashed reference hline."""
    fig, ax = plt.subplots(figsize=(6, 5))
    values = chart_df[y].values
    colors = [SIDE_COLORS[d] for d in chart_df["direction"]]
    ax.bar(range(len(chart_df)), values, width=0.5, color=colors,
           edgecolor="black", linewidth=0.5)
    nudge = max(abs(v) for v in values if pd.notna(v)) * 0.03 or 0.01
    for i, (v, label, n_label) in enumerate(
            zip(values, value_labels, chart_df["n_label"])):
        if pd.notna(v):
            ax.text(i, v + nudge, label, ha="center", va="bottom", fontsize=9)
            ax.text(i, v - nudge, n_label, ha="center", va="top", fontsize=8,
                    color="#555555")
    ax.axhline(hline, color="black", linewidth=0.6, linestyle="--")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xticks(range(len(chart_df)))
    ax.set_xticklabels(chart_df["direction"], fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def _cum_pnl_chart(longs: pd.DataFrame, shorts: pd.DataFrame,
                   strategy: str, path: Path | str) -> str:
    """AUTHORED addition (not original math): cumulative pnl_R per side,
    one chart, two lines, Date-sorted cumsum."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for side_df, label, color in ((longs, "Long", LONG_COLOR),
                                  (shorts, "Short", SHORT_COLOR)):
        if len(side_df):
            s = side_df.sort_values("Date")
            ax.plot(s["Date"], s["pnl_R"].cumsum(), color=color,
                    linewidth=1.5, label=label)
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax.set_title(f"Cumulative pnl_R -- Long vs Short ({strategy})",
                 fontsize=11)
    ax.set_ylabel("Cumulative pnl_R", fontsize=10)
    ax.grid(linestyle=":", alpha=0.5)
    ax.legend(fontsize=9)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


@register("long_short", category="condition", stage="conditions",
          description="performance split by trade direction: per-side "
                      "stats, Long-vs-Short mean pnl_R and win-rate charts, "
                      "and per-side cumulative pnl_R — side is decided at "
                      "entry (always-knowable, zero lookahead).")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    trades = run_backtest_trades(ctx)
    # side is decided AT ENTRY (the trade's own direction) —
    # always-knowable: no shift needed.
    longs = trades[trades["side"] == 1]
    shorts = trades[trades["side"] == -1]

    stats_long = side_summary(longs)
    stats_short = side_summary(shorts)
    metrics: dict = {"n_trades": int(len(trades)),
                     "n_long": int(len(longs)),
                     "n_short": int(len(shorts))}
    for prefix, stats in (("long_", stats_long), ("short_", stats_short)):
        for key in STAT_KEYS:
            metrics[f"{prefix}{key}"] = stats[key]

    outdir = condition_out_dir(ctx, "long_short")
    artifacts = []

    # chart_df exactly as the original builds it; only sides
    # with trades are drawn (an empty side has NaN stats).
    chart_df = pd.DataFrame(
        [{"direction": d, "n": s["n"], "mean_pnl_R": s["mean_pnl_r"],
          "win_rate": s["win_rate"]}
         for d, s in (("Long", stats_long), ("Short", stats_short))
         if s["n"] > 0])
    chart_df["n_label"] = "n=" + chart_df["n"].astype(str)

    t3 = f"Mean pnl_R -- Long vs Short ({ctx.strategy})"
    path3 = _two_bar_chart(
        chart_df, "mean_pnl_R",
        [str(round(v, 4)) for v in chart_df["mean_pnl_R"]],
        hline=0.0, ylim=None, title=t3, ylabel="Mean pnl_R",
        path=outdir / "03_mean_pnlR_long_short.png")
    artifacts.append({"type": "plot", "uri": Path(path3).as_posix(),
                      "label": t3})

    t4 = f"Win Rate -- Long vs Short ({ctx.strategy})"
    path4 = _two_bar_chart(
        chart_df, "win_rate",
        [f"{round(v * 100, 1)}%" for v in chart_df["win_rate"]],
        hline=0.5, ylim=(0, 1), title=t4, ylabel="Win Rate",
        path=outdir / "04_win_rate_long_short.png")
    artifacts.append({"type": "plot", "uri": Path(path4).as_posix(),
                      "label": t4})

    t5 = f"Cumulative pnl_R -- Long vs Short ({ctx.strategy})"
    path5 = _cum_pnl_chart(longs, shorts, ctx.strategy,
                           outdir / "05_cum_pnlR_long_short.png")
    artifacts.append({"type": "plot", "uri": Path(path5).as_posix(),
                      "label": t5})

    return build_condition_result(ctx, "long_short", outdir, metrics,
                                  artifacts, started_at)
