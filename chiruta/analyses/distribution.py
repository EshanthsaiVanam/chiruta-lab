"""distribution capability: pnl_R histograms + best/worst-20 tables.

Ported from an earlier standalone implementation: same filenames
(01_hist_all / 02_hist_wins / 03_hist_losses / 04_best20 / 05_worst20),
colors, table columns (Date, pnl_R, dow, month) and 1-based index.
IS-only (conditions stage): the frame is sliced to [start, is_end).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from chiruta.engine.engine import run_backtest
from chiruta.engine.plots import histogram

from . import Context, register


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@register("distribution", category="condition", stage="conditions",
          description="pnl_R distribution of active trades: histograms "
                      "(all/wins/losses) plus best/worst 20 day tables.")
def run(ctx: Context) -> dict:
    started_at = _now_iso()
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]  # conditions are IS-only
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy} before is_end {is_end.date()}")

    results, _diag = run_backtest(frame, ctx.config, ctx.params, ctx.generate)

    trades = results[results["side"] != 0].copy()
    trades["Date"] = pd.to_datetime(trades["Date"])
    trades["dow"] = trades["Date"].dt.day_name()
    trades["month"] = trades["Date"].dt.strftime("%b %Y")
    wins = trades[trades["pnl_R"] > 0]
    losses = trades[trades["pnl_R"] < 0]

    outdir = Path(ctx.results_root) / ctx.strategy / "distribution" / ctx.timestamp
    outdir.mkdir(parents=True, exist_ok=True)
    artifacts = []

    if not trades.empty:
        path = histogram(
            trades["pnl_R"],
            f"pnl_R Distribution — All Active Trades ({len(trades):,})",
            "pnl_R", outdir / "01_hist_all.png", color="#2980b9")
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": "all trades"})
    if not wins.empty:
        path = histogram(
            wins["pnl_R"],
            f"pnl_R Distribution — Winning Trades ({len(wins):,})",
            "pnl_R", outdir / "02_hist_wins.png", color="#27ae60")
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": "wins"})
    if not losses.empty:
        path = histogram(
            losses["pnl_R"],
            f"pnl_R Distribution — Losing Trades ({len(losses):,})",
            "pnl_R", outdir / "03_hist_losses.png", color="#c0392b")
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": "losses"})

    for fname, table in (("04_best20.csv", trades.nlargest(20, "pnl_R")),
                         ("05_worst20.csv", trades.nsmallest(20, "pnl_R"))):
        table = table[["Date", "pnl_R", "dow", "month"]].reset_index(drop=True)
        table.index += 1
        table.to_csv(outdir / fname)
        artifacts.append({"type": "csv", "uri": (outdir / fname).as_posix(),
                          "label": fname.split("_")[1].split(".")[0]})

    metrics = {
        "n_trades": int(len(trades)),
        "n_wins": int(len(wins)),
        "n_losses": int(len(losses)),
        "win_rate_pct": (float(len(wins) / len(trades) * 100)
                         if len(trades) else None),
        "mean_pnl_r": float(trades["pnl_R"].mean()) if len(trades) else None,
        "median_pnl_r": float(trades["pnl_R"].median()) if len(trades) else None,
        "best_pnl_r": float(trades["pnl_R"].max()) if len(trades) else None,
        "worst_pnl_r": float(trades["pnl_R"].min()) if len(trades) else None,
    }
    result_path = outdir / "result.json"
    artifacts.append({"type": "json", "uri": result_path.as_posix(),
                      "label": "RunResult"})
    result = {
        "contract": "run_result.v1",
        "schema_version": 1,
        "capability": "distribution",
        "category": "condition",
        "strategy": ctx.strategy,
        "status": "pass",
        "metrics": metrics,
        "verdicts": [],
        "artifacts": artifacts,
        "engine_sha": ctx.engine_sha,
        "spec_hash": ctx.spec_hash,
        "data_hash": ctx.data_hash,
        "timestamps": {"started_at": started_at, "finished_at": _now_iso()},
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
