"""vix capability: prior-day VIX conditions vs mean pnl_R.

Ported from an earlier standalone implementation: same four charts, same
filenames (01_vix_quintiles / 02_vix_deciles / 03_vix_thresholds /
04_vix_delta_quintiles), same titles, same condition math. VIX_prev and
vix_delta_prev are both shifted — day t sees only the VIX closes of t-1 and
t-2 (the _conditions lookahead rule). Transport is the CBOE history CSV
(chiruta/data/vix.py) instead of the original's yfinance, so the aux data
is cached and covered by the data hash.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import Context, register
from ._conditions import (bin_and_plot, bin_metrics, build_condition_result,
                          condition_out_dir, cut_and_plot, now_iso,
                          run_backtest_trades)

# Chart-3 fixed thresholds — verbatim from the original (en-dash labels).
CUT_BINS = [0, 15, 20, 25, 30, float("inf")]
CUT_LABELS = ["< 15", "15–20", "20–25", "25–30", "> 30"]
# Metrics keys need sanitizing ('< 15' is a legal but unusable key);
# bin_metrics can't do this, so chart 3 maps labels explicitly.
THRESHOLD_KEYS = {"< 15": "lt15", "15–20": "b15_20", "20–25": "b20_25",
                  "25–30": "b25_30", "> 30": "gt30"}


def vix_conditions(vix_daily: pd.DataFrame) -> pd.DataFrame:
    """Per-day prior-day VIX features: [day, VIX_prev, vix_delta_prev].

    vix_daily is a 1D bar frame (engine BAR_COLUMNS); close is the VIX level.
    Original math verbatim (the original's fetch_vix) — see the per-line
    comments for exactly which prior data each column uses.
    """
    daily = vix_daily.sort_values("caldt").reset_index(drop=True)
    vix = daily["close"]
    out = pd.DataFrame({"day": pd.to_datetime(daily["caldt"]).dt.normalize()})
    # VIX_prev(t) = VIX(t-1) — uses the close of day t-1 ONLY
    # (original: vix['VIX_prev'] = vix['VIX'].shift(1)  # mandatory).
    out["VIX_prev"] = vix.shift(1)
    # vix_delta(t) = VIX(t) - VIX(t-1), then shifted AGAIN:
    # vix_delta_prev(t) = VIX(t-1) - VIX(t-2) — uses closes of t-1/t-2 ONLY
    # (original: vix['vix_delta_prev'] = vix['vix_delta'].shift(1)).
    vix_delta = vix - vix.shift(1)
    out["vix_delta_prev"] = vix_delta.shift(1)
    return out


@register("vix", category="condition", stage="conditions",
          description="prior-day VIX conditions vs mean pnl_R: level "
                      "quintiles/deciles/fixed thresholds and daily-change "
                      "quintiles — all using VIX of t-1/t-2 only.",
          requires=("VIX",))
def run(ctx: Context) -> dict:
    started_at = now_iso()
    if "VIX" not in ctx.aux:
        raise ValueError(
            "vix capability requires ctx.aux['VIX'] (1D VIX bars) — build "
            "the context with aux_symbols=('VIX',); the CLI wires this from "
            "Capability.requires")

    trades = run_backtest_trades(ctx)
    # Original merge: by calendar date onto active trades — trades['Date']
    # is already the normalized trade day.
    trades = (trades.merge(vix_conditions(ctx.aux["VIX"]),
                           left_on="Date", right_on="day", how="left")
              .drop(columns="day"))

    outdir = condition_out_dir(ctx, "vix")
    metrics: dict = {"n_trades": int(len(trades))}
    artifacts: list[dict] = []

    def _record(title: str, agg_path: tuple[pd.DataFrame, str]) -> pd.DataFrame:
        agg, path = agg_path
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})
        return agg

    # Chart 1 — quantile_bins' Q1\n(low)..Q5\n(high) labels ARE the
    # original's chart-1 labels (verbatim match).
    t1 = "VIX Quintiles — Mean pnl_R"
    agg1 = _record(t1, bin_and_plot(trades, "VIX_prev", outdir,
                                    "VIX Quintile (prev day)", 5,
                                    filename="01_vix_quintiles.png",
                                    title=t1))
    metrics.update(bin_metrics(agg1, prefix="vix_"))         # vix_q1..q5

    # Chart 2 — D1..D10 labels, also a verbatim match.
    t2 = "VIX Deciles — Mean pnl_R"
    agg2 = _record(t2, bin_and_plot(trades, "VIX_prev", outdir,
                                    "VIX Decile (prev day)", 10,
                                    filename="02_vix_deciles.png",
                                    title=t2))
    metrics.update(bin_metrics(agg2, prefix="vix_"))         # vix_d1..d10

    # Chart 3 — fixed thresholds via pd.cut; observed buckets only.
    t3 = "VIX Fixed Thresholds — Mean pnl_R"
    agg3 = _record(t3, cut_and_plot(trades, "VIX_prev", CUT_BINS, CUT_LABELS,
                                    outdir, "VIX Level (prev day)",
                                    "03_vix_thresholds.png", t3))
    for bucket, mean_y, count in zip(agg3["bucket"], agg3["mean_y"],
                                     agg3["count"]):
        key = THRESHOLD_KEYS[str(bucket)]
        metrics[f"vix_{key}_mean_pnl_r"] = float(mean_y)
        metrics[f"vix_{key}_count"] = int(count)

    # Chart 4 — generic Q1(low)..Q5(high) labels replace the original's
    # (most neg)/(most pos): a deliberate deviation (the trend capability
    # does the same). Title/xlabel/filename verbatim.
    t4 = "VIX Daily Change Quintiles — Mean pnl_R"
    agg4 = _record(t4, bin_and_plot(trades, "vix_delta_prev", outdir,
                                    "VIX Delta Quintile (prev day change)", 5,
                                    filename="04_vix_delta_quintiles.png",
                                    title=t4))
    metrics.update(bin_metrics(agg4, prefix="vix_delta_"))   # vix_delta_q1..q5

    return build_condition_result(ctx, "vix", outdir, metrics, artifacts,
                                  started_at)
