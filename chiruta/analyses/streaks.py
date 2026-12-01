"""streaks capability: win/loss streak structure + prior-streak condition.

Ported from an earlier standalone implementation: the four original outputs
unchanged — win/loss streak-length histograms (01/02) and top-10 longest
win/loss streak tables (03/04). PLUS one AUTHORED addition (not original
math): chart 05, mean pnl_R by PRIOR streak state.

LOOKAHEAD: the descriptive outputs report historical structure,
not a per-trade predictor — no tamper test applies to them. The prior-streak
condition is LEG 1 (prior-trade-mandatory): its counter counts ONLY trades
that CLOSED BEFORE the current trade opened — a streak including the current
trade's own outcome would use today's result to characterize today's trade.
The shift(1) in prior_streak() is that exclusion.

streak_histogram lives here rather than in chiruta/engine/plots.py (the engine
is frozen, and the original function is copied unchanged, not improved).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import Context, register
from ._conditions import (build_condition_result, category_and_plot,
                          condition_out_dir, now_iso, run_backtest_trades)

PRIOR_STREAK_ORDER = ["<=-3", "-2", "-1", "0", "+1", "+2", ">=+3"]
PRIOR_STREAK_KEYS = {"<=-3": "loss3plus", "-2": "loss2", "-1": "loss1",
                     "0": "none", "+1": "win1", "+2": "win2",
                     ">=+3": "win3plus"}


def compute_streaks(trades: pd.DataFrame, outcome_col: str) -> pd.DataFrame:
    """Return df of streaks: length, start_date, end_date.
    Ported unchanged from the original. Zero-pnl trades are
    neither wins nor losses (is_win/is_loss both False) — they break both
    streak types and belong to neither."""
    df = trades.sort_values("Date").reset_index(drop=True)
    flag = df[outcome_col]
    change = flag != flag.shift()
    streak_id = change.cumsum()
    streaks = (df[flag]
               .groupby(streak_id[flag])
               .agg(length=(outcome_col, "count"),
                    start=("Date", "first"),
                    end=("Date", "last"))
               .reset_index(drop=True))
    return streaks


def prior_streak(pnl_r: pd.Series) -> pd.Series:
    """Signed streak of consecutive wins/losses among trades that CLOSED
    BEFORE the current trade (AUTHORED, leg 1): +k = the k prior
    trades were consecutive wins, -k = consecutive losses, 0 = first trade
    or the immediately-prior trade scratched (pnl_R == 0 breaks streaks,
    original semantics).

    The current trade's own outcome is NEVER counted — the .shift(1) below
    is the lookahead exclusion. Input must be in Date order.
    """
    sign = np.sign(pnl_r)
    run_id = (sign != sign.shift()).cumsum()
    # signed run length ENDING at each trade (includes that trade)...
    signed_run = sign * (sign.groupby(run_id).cumcount() + 1)
    # ...then shifted one trade: the streak as it stood BEFORE this trade
    # opened. This shift is what makes the condition leg-1 compliant.
    return signed_run.shift(1).fillna(0).astype(int)


def prior_streak_bucket(v: int) -> str:
    if v <= -3:
        return "<=-3"
    if v >= 3:
        return ">=+3"
    if v > 0:
        return f"+{v}"
    return str(v)  # 0, -1, -2


def streak_histogram(streaks: pd.DataFrame, title: str, path: Path | str,
                     color: str) -> str:
    """Discrete streak-length histogram — ported unchanged from the
    original (path param replaces the OUT_DIR global)."""
    lengths = streaks["length"]
    max_len = int(lengths.max()) if len(lengths) > 0 else 1
    bins = range(1, max_len + 2)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(lengths, bins=bins, align="left", color=color,
            edgecolor="black", linewidth=0.4, alpha=0.85)
    ax.axvline(lengths.mean(), color="#e74c3c", linewidth=1.2,
               linestyle="--", label=f"Mean: {lengths.mean():.2f}")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Streak Length (trades)", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.set_xticks(range(1, max_len + 1))
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=9)
    stats_text = (f"n={len(lengths):,}  mean={lengths.mean():.2f}  "
                  f"median={lengths.median():.1f}  max={lengths.max()}")
    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            fontsize=8, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


@register("streaks", category="condition", stage="conditions",
          description="win/loss streak structure (length histograms, top-10 "
                      "tables) plus mean pnl_R by PRIOR streak state — the "
                      "streak counter excludes the current trade's own "
                      "outcome (counts only trades closed before entry).")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    trades = (run_backtest_trades(ctx)
              .sort_values("Date").reset_index(drop=True))
    trades["is_win"] = trades["pnl_R"] > 0
    trades["is_loss"] = trades["pnl_R"] < 0

    win_streaks = compute_streaks(trades, "is_win")
    loss_streaks = compute_streaks(trades, "is_loss")

    outdir = condition_out_dir(ctx, "streaks")
    artifacts = []

    # Charts 1-2: streak-length histograms (original unchanged).
    for streaks_df, fname, color, kind in (
            (win_streaks, "01_win_streak_hist.png", "#27ae60", "Win"),
            (loss_streaks, "02_loss_streak_hist.png", "#c0392b", "Loss")):
        title = f"{kind} Streak Length Distribution ({ctx.strategy})"
        path = streak_histogram(streaks_df, title, outdir / fname, color)
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})

    # Tables 3-4: top-10 longest streaks (original unchanged; fewer than 10
    # streaks -> shorter table). distribution.py CSV precedent: 1-based idx.
    for streaks_df, fname, label in (
            (win_streaks, "03_top10_win_streaks.csv", "top10 win streaks"),
            (loss_streaks, "04_top10_loss_streaks.csv",
             "top10 loss streaks")):
        table = (streaks_df.nlargest(10, "length")
                 [["length", "start", "end"]].reset_index(drop=True))
        table.index += 1
        table["start"] = table["start"].dt.strftime("%Y-%m-%d")
        table["end"] = table["end"].dt.strftime("%Y-%m-%d")
        table.to_csv(outdir / fname)
        artifacts.append({"type": "csv", "uri": (outdir / fname).as_posix(),
                          "label": label})

    # Chart 5 (AUTHORED, leg 1): mean pnl_R by prior streak state.
    trades["prior_streak"] = prior_streak(trades["pnl_R"])
    trades["prior_streak_bucket"] = trades["prior_streak"].map(
        prior_streak_bucket)
    t5 = "Prior Streak State — Mean pnl_R"
    agg5, path5 = category_and_plot(trades, "prior_streak_bucket",
                                    PRIOR_STREAK_ORDER, outdir,
                                    "Prior Streak (signed, trades)",
                                    "05_prior_streak_pnl.png", t5)
    artifacts.append({"type": "plot", "uri": Path(path5).as_posix(),
                      "label": t5})

    metrics: dict = {
        "n_trades": int(len(trades)),
        "n_win_streaks": int(len(win_streaks)),
        "n_loss_streaks": int(len(loss_streaks)),
        "max_win_streak": (int(win_streaks["length"].max())
                           if len(win_streaks) else None),
        "max_loss_streak": (int(loss_streaks["length"].max())
                            if len(loss_streaks) else None),
        "mean_win_streak": (float(win_streaks["length"].mean())
                            if len(win_streaks) else None),
        "mean_loss_streak": (float(loss_streaks["length"].mean())
                             if len(loss_streaks) else None),
        "median_win_streak": (float(win_streaks["length"].median())
                              if len(win_streaks) else None),
        "median_loss_streak": (float(loss_streaks["length"].median())
                               if len(loss_streaks) else None),
    }
    for bucket, mean_y, count in zip(agg5["bucket"], agg5["mean_y"],
                                     agg5["count"]):
        key = PRIOR_STREAK_KEYS[str(bucket)]
        metrics[f"prior_streak_{key}_mean_pnl_r"] = float(mean_y)
        metrics[f"prior_streak_{key}_count"] = int(count)

    return build_condition_result(ctx, "streaks", outdir, metrics, artifacts,
                                  started_at)
