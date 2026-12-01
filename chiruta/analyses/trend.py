"""trend capability: pre-entry trend conditions vs mean pnl_R.

Ported from an earlier standalone implementation: same four charts, same
filenames (01_prior_day_ret_quintiles / 02_prior_day_ret_deciles /
03_cum_ret_5d_quintiles / 04_dist_20d_high_quintiles), same titles, same
condition math. Every condition column is shifted — it uses only information
available before entry (the _conditions lookahead rule). IS-only
(conditions stage). Deviations from the original are flagged in the
comments below.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import Context, register
from ._conditions import (bin_and_plot, bin_metrics, build_condition_result,
                          condition_out_dir, now_iso, run_backtest_trades)

# (condition_col, xlabel, n_bins, filename, title, metrics prefix) — strings
# verbatim from the original's charts 1-4. prev_day_ret appears twice
# (quintiles + deciles); its metric keys cannot collide (q1..q5 vs d1..d10).
CHARTS = (
    ("prev_day_ret", "Prior Day Return Quintile", 5,
     "01_prior_day_ret_quintiles.png",
     "Prior Day Return Quintiles — Mean pnl_R", "prev_day_ret_"),
    ("prev_day_ret", "Prior Day Return Decile", 10,
     "02_prior_day_ret_deciles.png",
     "Prior Day Return Deciles — Mean pnl_R", "prev_day_ret_"),
    ("cum_ret_5d", "5-Day Cum Return Quintile", 5,
     "03_cum_ret_5d_quintiles.png",
     "5-Day Cumulative Return Quintiles — Mean pnl_R", "cum_ret_5d_"),
    ("dist_20d_high", "Dist from 20D High Quintile (Q1=near, Q5=far)", 5,
     "04_dist_20d_high_quintiles.png",
     "Distance from 20-Day High Quintiles — Mean pnl_R", "dist_20d_high_"),
)


def trend_conditions(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-day pre-entry trend features: [day, cum_ret_5d, dist_20d_high].

    frame is a prepared intraday frame (chiruta.engine.data.prepare_data). Both columns
    use only data through day t-1 — original math verbatim (see the per-line
    comments for exactly which prior data each uses).
    """
    daily = (frame.drop_duplicates(subset="day")[["day", "prev_close"]]
             .sort_values("day").reset_index(drop=True))
    # Daily high reconstructed as the per-day max of raw intraday highs
    # (deviation from the original's daily-bar dHigh, which the frozen frame
    # does not carry).
    day_high = (frame.groupby("day", as_index=False)["high"].max()
                .rename(columns={"high": "day_high"}))
    daily = daily.merge(day_high, on="day", how="left")

    # cum_ret_5d(t) = dClose(t-1)/dClose(t-6) - 1 — uses closes of days
    # t-1..t-6 ONLY. prev_close is dClose.shift(1) from the frozen data
    # layer, so pct_change(5) on it equals the original's
    # dClose.pct_change(5).shift(1) exactly.
    daily["cum_ret_5d"] = daily["prev_close"].pct_change(5)

    # rolling_20d_high(t) = max(daily highs of days t-20..t-1) — the
    # original's rolling(20).max().shift(1); the shift excludes day t.
    roll_high = daily["day_high"].rolling(20).max().shift(1)
    # dist_20d_high(t) = (rolling_20d_high - dClose(t-1)) / dClose(t-1) —
    # uses highs of t-20..t-1 and the close of t-1 ONLY (prev_close IS
    # dClose(t-1)).
    daily["dist_20d_high"] = ((roll_high - daily["prev_close"])
                              / daily["prev_close"])

    return daily[["day", "cum_ret_5d", "dist_20d_high"]]


@register("trend", category="condition", stage="conditions",
          description="trend conditions vs mean pnl_R: prior-day return "
                      "(quintiles + deciles), 5-day cumulative return, and "
                      "distance from 20-day high — all pre-entry/shifted.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    # trades carry prev_day_ret from the frozen data layer:
    # dClose.pct_change(1).shift(1) — uses closes of days t-1 and t-2 ONLY.
    trades = run_backtest_trades(ctx)

    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]  # same IS slice as helper
    trades = (trades.merge(trend_conditions(frame),
                           left_on="Date", right_on="day", how="left")
              .drop(columns="day"))

    outdir = condition_out_dir(ctx, "trend")
    metrics: dict = {"n_trades": int(len(trades))}
    artifacts = []
    for col, xlabel, n_bins, filename, title, prefix in CHARTS:
        agg, path = bin_and_plot(trades, col, outdir, xlabel, n_bins,
                                 filename=filename, title=title)
        metrics.update(bin_metrics(agg, prefix=prefix))
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})

    return build_condition_result(ctx, "trend", outdir, metrics, artifacts,
                                  started_at)
