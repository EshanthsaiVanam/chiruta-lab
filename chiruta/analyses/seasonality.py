"""seasonality capability: calendar conditions vs mean pnl_R (+ annual Sharpe).

Ported from an earlier standalone implementation: same seven charts, same
filenames (01_day_of_week .. 07_opex_week), same titles, same category
definitions and math.

LOOKAHEAD DOCTRINE: calendar conditions are lookahead-safe BY
NATURE — the date a trade occurs on is deterministic and known before entry
(day-of-week, month, and even the OpEx week are knowable arbitrarily far in
advance). Zero lookahead risk: no shift is needed and no tamper test applies.
This is the third leg of the condition-lookahead taxonomy: prior-day-
mandatory (volume), same-day-pre-entry (signal_size OR range), and
always-knowable (calendar).
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from chiruta.engine.plots import bar_chart

from . import Context, register
from ._conditions import (bin_metrics, build_condition_result,
                          category_and_plot, condition_out_dir, now_iso,
                          run_backtest_trades)

DOW_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri"]
DAY_NAMES = dict(enumerate(DOW_ORDER))
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_NAMES = dict(enumerate(MONTH_ORDER, start=1))
WOM_ORDER = ["W1 (1-5)", "W2 (6-10)", "W3 (11-15)", "W4 (16-20)", "W5 (21+)"]
WOM_KEYS = {"W1 (1-5)": "w1", "W2 (6-10)": "w2", "W3 (11-15)": "w3",
            "W4 (16-20)": "w4", "W5 (21+)": "w5"}
OPEX_ORDER = ["OpEx Week", "Non-OpEx"]
OPEX_KEYS = {"OpEx Week": "opex_week", "Non-OpEx": "non_opex"}

# (label_col, categories, xlabel, filename, title, prefix, key_map) — charts
# 1-5 and 7; strings verbatim from the original. key_map=None ->
# bin_metrics flattens the labels directly; otherwise inline mapping (vix
# THRESHOLD_KEYS precedent, for labels with spaces/parens).
CHARTS = (
    ("dow", DOW_ORDER, "Day", "01_day_of_week.png",
     "Day of Week — Mean pnl_R", "dow_", None),
    ("dom", list(range(1, 32)), "Calendar Day", "02_day_of_month.png",
     "Day of Month — Mean pnl_R", "dom_", None),
    ("wom", WOM_ORDER, "Week", "03_week_of_month.png",
     "Week of Month — Mean pnl_R", "wom_", WOM_KEYS),
    ("month", MONTH_ORDER, "Month", "04_month_of_year.png",
     "Month of Year — Mean pnl_R", "month_", None),
    ("quarter", ["Q1", "Q2", "Q3", "Q4"], "Quarter", "05_quarter.png",
     "Quarter — Mean pnl_R", "quarter_", None),
    ("opex", OPEX_ORDER, "Period", "07_opex_week.png",
     "OpEx Week vs Non-OpEx — Mean pnl_R", "opex_", OPEX_KEYS),
)


def week_of_month(day: int) -> str:
    """Verbatim fixed day-of-month thresholds (NOT (day-1)//7)."""
    if day <= 5:
        return "W1 (1-5)"
    if day <= 10:
        return "W2 (6-10)"
    if day <= 15:
        return "W3 (11-15)"
    if day <= 20:
        return "W4 (16-20)"
    return "W5 (21+)"


def is_opex_week(dates: pd.Series) -> pd.Series:
    """Return boolean Series: True if date is within the OpEx week
    (third Friday of month and the 4 calendar days before it).
    Ported verbatim from the original."""
    result = pd.Series(False, index=dates.index)
    for idx, d in zip(dates.index, dates):
        first_day = d.replace(day=1)
        fridays = []
        for day_offset in range(31):
            candidate = first_day + pd.Timedelta(days=day_offset)
            if candidate.month != first_day.month:
                break
            if candidate.weekday() == 4:  # Friday
                fridays.append(candidate)
        if len(fridays) >= 3:
            third_friday = fridays[2]
            opex_start = third_friday - pd.Timedelta(days=4)
            result[idx] = opex_start <= d <= third_friday
    return result


def calendar_labels(dates: pd.Series) -> pd.DataFrame:
    """Calendar category labels per trade date.

    Every column derives from the trade DATE alone — deterministic and
    known before entry, so these conditions are lookahead-safe by nature
    (contrast full-day volume, which accumulates over the day and so must
    be shifted to the prior day).
    """
    out = pd.DataFrame(index=dates.index)
    out["dow"] = dates.dt.dayofweek.map(DAY_NAMES)
    out["dom"] = dates.dt.day
    out["wom"] = out["dom"].apply(week_of_month)
    out["month"] = dates.dt.month.map(MONTH_NAMES)
    out["quarter"] = "Q" + dates.dt.quarter.astype(str)
    out["year"] = dates.dt.year
    out["opex"] = is_opex_week(dates).map(
        {True: "OpEx Week", False: "Non-OpEx"})
    return out


def _annual_sharpe(pnl_r: pd.Series) -> float:
    """Verbatim: mean/std(ddof=0)*sqrt(252), 0 when std <= 0."""
    std = pnl_r.std(ddof=0)
    return float(pnl_r.mean() / std * math.sqrt(252)) if std > 0 else 0.0


@register("seasonality", category="condition", stage="conditions",
          description="calendar conditions vs mean pnl_R: day-of-week, "
                      "day-of-month, week-of-month, month, quarter, annual "
                      "Sharpe, OpEx week — calendar features are "
                      "lookahead-safe by nature (dates are known in "
                      "advance).")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    trades = run_backtest_trades(ctx)
    trades = pd.concat([trades, calendar_labels(trades["Date"])], axis=1)

    outdir = condition_out_dir(ctx, "seasonality")
    metrics: dict = {"n_trades": int(len(trades))}
    artifacts = []
    for col, cats, xlabel, filename, title, prefix, key_map in CHARTS:
        agg, path = category_and_plot(trades, col, cats, outdir, xlabel,
                                      filename, title)
        if key_map is None:
            metrics.update(bin_metrics(agg, prefix=prefix))
        else:
            for bucket, mean_y, count in zip(agg["bucket"], agg["mean_y"],
                                             agg["count"]):
                key = key_map[str(bucket)]
                metrics[f"{prefix}{key}_mean_pnl_r"] = float(mean_y)
                metrics[f"{prefix}{key}_count"] = int(count)
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})

    # Chart 6 — annual Sharpe (a dedicated chart):
    # per-year Sharpe of trade pnl_R, drawn via the frozen bar_chart (same
    # colors/hatch/0-line); title parameterized to the strategy.
    t6 = f"Annual Sharpe — {ctx.strategy}"
    agg6 = (trades.groupby("year")["pnl_R"]
            .agg(sharpe=_annual_sharpe, count="count")
            .reset_index())
    path6 = bar_chart(agg6, "year", "sharpe", "count", t6, "Year",
                      "Annualized Sharpe", outdir / "06_annual_sharpe.png")
    for year, sharpe, count in zip(agg6["year"], agg6["sharpe"],
                                   agg6["count"]):
        metrics[f"year_{int(year)}_sharpe"] = float(sharpe)
        metrics[f"year_{int(year)}_count"] = int(count)
    artifacts.append({"type": "plot", "uri": Path(path6).as_posix(),
                      "label": t6})

    return build_condition_result(ctx, "seasonality", outdir, metrics,
                                  artifacts, started_at)
