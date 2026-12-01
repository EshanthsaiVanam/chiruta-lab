"""volume capability: prior-day volume conditions vs mean pnl_R.

Ported from an earlier standalone implementation: same four charts,
same filenames (01_volume_quintiles / 02_volume_deciles / 03_rvol_quintiles /
04_rvol_deciles), same "Prior-Day" titles, same condition math, with one
lookahead guard: full-day volume does NOT exist at entry time (a trade fires
early in the session), so both dVolume and rvol are shifted to prior-day
values. Binning same-day volume would be lookahead; the regression test
test_volume_condition_is_prior_day_not_current_day guards it. IS-only
(conditions stage).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import Context, register
from ._conditions import (bin_and_plot, bin_metrics, build_condition_result,
                          condition_out_dir, now_iso, run_backtest_trades)

# (condition_col, xlabel, n_bins, filename, title, metrics prefix) — strings
# exactly as in the original's charts 1-4. Each column appears twice
# (quintiles + deciles); metric keys cannot collide (q1..q5 vs d1..d10).
CHARTS = (
    ("dVolume", "Volume Quintile", 5, "01_volume_quintiles.png",
     "Prior-Day Volume Quintiles — Mean pnl_R", "volume_"),
    ("dVolume", "Volume Decile", 10, "02_volume_deciles.png",
     "Prior-Day Volume Deciles — Mean pnl_R", "volume_"),
    ("rvol", "RVOL Quintile (vs 20-day avg)", 5, "03_rvol_quintiles.png",
     "Prior-Day Relative Volume Quintiles — Mean pnl_R", "rvol_"),
    ("rvol", "RVOL Decile (vs 20-day avg)", 10, "04_rvol_deciles.png",
     "Prior-Day Relative Volume Deciles — Mean pnl_R", "rvol_"),
)


def volume_conditions(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-day prior-day volume features: [day, dVolume, rvol].

    frame is a prepared intraday frame (chiruta.engine.data.prepare_data).
    Daily volume is reconstructed as the per-day SUM of intraday minute
    volumes (the frame carries no daily volume column; a deviation from the
    original, which read the provider's daily bar).
    """
    daily = (frame.groupby("day", as_index=False)["volume"].sum()
             .rename(columns={"volume": "day_volume"}))  # groupby sorts day
    v = daily["day_volume"].astype(float)

    # Original math unchanged, line order load-bearing.
    # rvol(t) = v(t-1) / mean(v[t-21..t-2]) — the PRIOR day's volume over a
    # 20-day mean ending two days back; every input is a completed prior
    # day. Full-day volume is NOT known at entry time (a trade fires early
    # in the session), so binning same-day volume would be lookahead;
    # these shifts prevent it.
    daily["rvol"] = (v / v.rolling(20).mean().shift(1)).shift(1)
    # dVolume(t) = v(t-1) — the PRIOR day's full-day volume ONLY.
    daily["dVolume"] = v.shift(1)

    return daily[["day", "dVolume", "rvol"]]


@register("volume", category="condition", stage="conditions",
          description="prior-day volume conditions vs mean pnl_R: volume "
                      "quintiles/deciles and relative volume (vs 20-day "
                      "avg) quintiles/deciles — full-day volume is unknown "
                      "at entry, so all values are prior-day.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    trades = run_backtest_trades(ctx)

    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]  # same IS slice as helper
    trades = (trades.merge(volume_conditions(frame),
                           left_on="Date", right_on="day", how="left")
              .drop(columns="day"))

    outdir = condition_out_dir(ctx, "volume")
    metrics: dict = {"n_trades": int(len(trades))}
    artifacts = []
    for col, xlabel, n_bins, filename, title, prefix in CHARTS:
        agg, path = bin_and_plot(trades, col, outdir, xlabel, n_bins,
                                 filename=filename, title=title)
        metrics.update(bin_metrics(agg, prefix=prefix))
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})

    return build_condition_result(ctx, "volume", outdir, metrics, artifacts,
                                  started_at)
