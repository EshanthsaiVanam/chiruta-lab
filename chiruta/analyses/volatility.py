"""volatility capability: pre-entry volatility conditions vs mean pnl_R.

Ported from an earlier standalone implementation: same three charts,
same filenames (01_atr_quintiles / 02_atr_deciles /
03_realized_vol_quintiles), same titles, same condition math — including the
identical bucket labels (no label deviation). The binned ATR is the
split-adjusted prior ATR (ATR x split_adj), exactly the value the engine
hands signals. IS-only (conditions stage). One deviation from the original
is worth flagging: the frozen data layer's ATR warm-up uses
min_periods=period, where the original used min_periods=1.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import Context, register
from ._conditions import (bin_and_plot, bin_metrics, build_condition_result,
                          condition_out_dir, now_iso, run_backtest_trades)

# (condition_col, xlabel, n_bins, filename, title, metrics prefix) — strings
# identical to the original's charts 1-3. ATR_prev appears twice
# (quintiles + deciles); its metric keys cannot collide (q1..q5 vs d1..d10).
CHARTS = (
    ("ATR_prev", "ATR Quintile", 5, "01_atr_quintiles.png",
     "ATR Quintiles — Mean pnl_R", "atr_"),
    ("ATR_prev", "ATR Decile", 10, "02_atr_deciles.png",
     "ATR Deciles — Mean pnl_R", "atr_"),
    ("realized_vol", "Realized Vol Quintile", 5,
     "03_realized_vol_quintiles.png",
     "Realized Vol Quintiles (5-day rolling std) — Mean pnl_R",
     "realized_vol_"),
)


def volatility_conditions(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-day pre-entry volatility features: [day, ATR_prev, realized_vol].

    frame is a prepared intraday frame (chiruta.engine.data.prepare_data). See the
    per-line comments for exactly which prior data each column uses.
    """
    daily = (frame.drop_duplicates(subset="day")
             [["day", "prev_close", "ATR", "dOpen"]]
             .sort_values("day").reset_index(drop=True))
    # Each day's FIRST intraday bar open (explicit caldt sort: firstness is
    # load-bearing).
    first_open = (frame.sort_values("caldt").groupby("day", as_index=False)
                  ["open"].first().rename(columns={"open": "first_open"}))
    daily = daily.merge(first_open, on="day", how="left")

    # ATR_prev(t) = ATR x split_adj, identical to the original. The ATR window ends at t-1 (shifted by the frozen data
    # layer). split_adj = day t's 9:30 open / dOpen — SAME-DAY but
    # PRE-ENTRY: the opening print is known before any fill in both entry
    # modes, and the engine applies the identical adjustment to the ATR it
    # hands signals (chiruta/engine/engine.py).
    daily["ATR_prev"] = daily["ATR"] * (daily["first_open"] / daily["dOpen"])

    # realized_vol(t) = std(dReturn(t-5..t-1), ddof=1) — uses closes of days
    # t-6..t-1 ONLY. prev_close is dClose.shift(1) from the frozen data
    # layer, so pct_change().rolling(5).std() on it equals the original's
    # dClose.pct_change().rolling(5).std().shift(1) exactly.
    daily["realized_vol"] = daily["prev_close"].pct_change().rolling(5).std()

    return daily[["day", "ATR_prev", "realized_vol"]]


@register("volatility", category="condition", stage="conditions",
          description="pre-entry volatility conditions vs mean pnl_R: "
                      "split-adjusted prior ATR (quintiles + deciles) and "
                      "5-day realized vol — all trailing windows ending "
                      "before entry.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    trades = run_backtest_trades(ctx)

    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]  # same IS slice as helper
    trades = (trades.merge(volatility_conditions(frame),
                           left_on="Date", right_on="day", how="left")
              .drop(columns="day"))

    outdir = condition_out_dir(ctx, "volatility")
    metrics: dict = {"n_trades": int(len(trades))}
    artifacts = []
    for col, xlabel, n_bins, filename, title, prefix in CHARTS:
        agg, path = bin_and_plot(trades, col, outdir, xlabel, n_bins,
                                 filename=filename, title=title)
        metrics.update(bin_metrics(agg, prefix=prefix))
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})

    return build_condition_result(ctx, "volatility", outdir, metrics,
                                  artifacts, started_at)
