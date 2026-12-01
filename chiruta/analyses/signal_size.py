"""signal_size capability: opening-range width vs mean pnl_R and win rate.

Ported from an earlier standalone implementation: same three charts,
same filenames (01_signal_size_quintiles / 02_signal_size_deciles_pnl /
03_signal_size_deciles_winrate), same titles, same math:

    signal_size = (OR_high - OR_low) / (prev_close x split_adj)

LOOKAHEAD DOCTRINE (the reverse of the volume case): the OR range is SAME-DAY data but LEGITIMATELY known at entry —
it forms during the setup window (the first setup_bars bars), which
completes BEFORE the trade fires (the engine hands generate() exactly
day_data.iloc[:setup_bars] and enters at bar setup_bars's open). Volume, by
contrast, accumulates all day and is same-day-forbidden. Same-day is allowed
here precisely because it is pre-entry.

Opening-range-breakout only: this is the next_bar_open archetype's
definition; the original header prescribes different formulas per archetype
(a stop-entry breakout uses k*ATR/entry), so run() declines other entry
types.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine.plots import bar_chart, quantile_bins

from . import Context, register
from ._conditions import (bin_and_plot, bin_metrics, build_condition_result,
                          condition_out_dir, now_iso, run_backtest_trades)

# (condition_col, xlabel, n_bins, filename, title, metrics prefix) — charts
# 1-2, strings verbatim from the original.
CHARTS = (
    ("signal_size", "OR Range Quintile (% of prev close)", 5,
     "01_signal_size_quintiles.png",
     "OR Range Quintiles — Mean pnl_R", "signal_size_"),
    ("signal_size", "OR Range Decile (% of prev close)", 10,
     "02_signal_size_deciles_pnl.png",
     "OR Range Deciles — Mean pnl_R", "signal_size_"),
)


def signal_size_conditions(frame: pd.DataFrame,
                           setup_bars: int) -> pd.DataFrame:
    """Per-day signal size: [day, signal_size].

    The setup window per day is the first setup_bars bars sorted by caldt —
    the SAME slice the engine hands generate(). It completes BEFORE entry
    (entry is at bar setup_bars's open), so this same-day data is
    legitimately pre-entry — the reverse of the volume case: volume accumulates all day; the OR range is complete at
    entry.
    """
    setup = frame.sort_values("caldt").groupby("day").head(setup_bars)
    # OR_high / OR_low = max high / min low of bars 0..setup_bars-1 (raw
    # intraday); first_open = the 9:30 open (original OHLC[0,0]).
    daily = setup.groupby("day", as_index=False).agg(
        or_high=("high", "max"), or_low=("low", "min"),
        first_open=("open", "first"))
    daily = daily.merge(
        frame.drop_duplicates(subset="day")[["day", "dOpen", "prev_close"]],
        on="day", how="left")

    # signal_size = (OR_high - OR_low) / (prev_close x split_adj), original
    # verbatim. prev_close is PRIOR-DAY (dClose.shift(1), frozen data
    # layer); split_adj = first_open / dOpen rescales it into raw intraday
    # space — the engine-identical raw/adjusted bridge (same-day 9:30 open,
    # pre-entry).
    denom = daily["prev_close"] * (daily["first_open"] / daily["dOpen"])
    daily["signal_size"] = (daily["or_high"] - daily["or_low"]) / denom
    # NaN when prev_close is NaN or <= 0 (as in the original).
    daily.loc[~(daily["prev_close"] > 0), "signal_size"] = np.nan
    # Days with <= setup_bars bars get a shorter-window value here, but the
    # engine skips those days entirely (no trade rows), so nothing binds.
    return daily[["day", "signal_size"]]


@register("signal_size", category="condition", stage="conditions",
          description="opening-range width (OR_high - OR_low as % of prev "
                      "close) vs mean pnl_R and win rate — same-day but "
                      "pre-entry: the setup window completes before the "
                      "trade fires. next_bar_open strategies only.")
def run(ctx: Context) -> dict:
    if ctx.config.entry_type != "next_bar_open":
        raise ValueError(
            "signal_size implements the opening-range-breakout "
            "(next_bar_open) opening-range "
            f"definition only; entry_type is {ctx.config.entry_type!r}. "
            "Other archetypes need their own formula (e.g. a stop-entry "
            "breakout uses k*ATR/entry) — a separate capability.")

    started_at = now_iso()
    trades = run_backtest_trades(ctx)

    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]  # same IS slice as helper
    trades = (trades.merge(
        signal_size_conditions(frame, ctx.config.setup_bars),
        left_on="Date", right_on="day", how="left").drop(columns="day"))

    outdir = condition_out_dir(ctx, "signal_size")
    metrics: dict = {"n_trades": int(len(trades))}
    artifacts = []
    for col, xlabel, n_bins, filename, title, prefix in CHARTS:
        agg, path = bin_and_plot(trades, col, outdir, xlabel, n_bins,
                                 filename=filename, title=title)
        metrics.update(bin_metrics(agg, prefix=prefix))
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})

    # Chart 3 — deciles vs WIN RATE: win = pnl_R > 0,
    # per-decile mean x 100. Same qcut as chart 2 (identical buckets), y is
    # win_pct — built on frozen quantile_bins/bar_chart directly because
    # bin_and_plot hardcodes pnl_R. Counts identical to chart 2's, so only
    # win-rate metrics are emitted.
    t3 = "OR Range Deciles — Win Rate"
    work = trades.dropna(subset=["signal_size", "pnl_R"]).copy()
    work["win_pct"] = (work["pnl_R"] > 0).astype(float) * 100.0
    agg3 = quantile_bins(work, "signal_size", "win_pct", 10)
    path3 = bar_chart(agg3, "bucket", "mean_y", "count", t3,
                      "OR Range Decile (% of prev close)", "Win Rate (%)",
                      outdir / "03_signal_size_deciles_winrate.png")
    for bucket, mean_y in zip(agg3["bucket"], agg3["mean_y"]):
        key = str(bucket).split("\n")[0].lower()
        metrics[f"signal_size_{key}_win_rate_pct"] = float(mean_y)
    artifacts.append({"type": "plot", "uri": Path(path3).as_posix(),
                      "label": t3})

    return build_condition_result(ctx, "signal_size", outdir, metrics,
                                  artifacts, started_at)
