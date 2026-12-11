"""backtest capability: IS-window engine run -> RunResult + artifacts."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from chiruta.engine.engine import results_csv_frame, run_backtest
from chiruta.engine.metrics import cagr, max_drawdown, price2return, sharpe_ratio
from chiruta.engine.plots import equity_curve

from . import Context, register
from ._multitrade import refuse_if_multi_trade


#: What pnl_R contains, by spread model. The engine refuses a non-zero
#: slippage, so slippage and impact are never inside pnl_R; the slippage
#: capability serves a MODELED estimate beside it.
COST_SCOPE = {
    "bid_only": ("pnl_R includes the declared commission only: it excludes the bid-ask spread, slippage and "
                 "market impact. See the slippage capability, or declare engine.spread_model: bid_ask."),
    "bid_ask": ("pnl_R includes the declared commission and the fill bar's bid-ask spread; it excludes "
                "slippage and market impact. See the slippage capability."),
}


def cost_scope_note(config) -> str:
    """The cost-scope sentence for this run's spread model."""
    ext = getattr(config, "ext", None)
    return COST_SCOPE["bid_ask" if getattr(ext, "spread_model", None) == "bid_ask" else "bid_only"]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@register("backtest", category="backtest", stage="backtest",
          description="In-sample backtest through the standard engine; "
                      "emits equity curve, daily results CSV, and RunResult.")
def run(ctx: Context) -> dict:
    refuse_if_multi_trade(
        ctx.config, "backtest",
        'it reports `n_trades` as `results["in_trade"].sum()`')
    started_at = _now_iso()
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]  # IS window = [start, is_end)
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy}: frame has no days before "
            f"is_end {is_end.date()}")

    results, diag = run_backtest(frame, ctx.config, ctx.params, ctx.generate)

    outdir = Path(ctx.results_root) / ctx.strategy / "backtest" / ctx.timestamp
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "results.csv"
    results_csv_frame(results).to_csv(csv_path, index=False)
    plot_path = equity_curve(results, ctx.strategy, ctx.spec["symbol"],
                             outdir / "equity.png")

    returns = price2return(results["AUM"].values)
    metrics = {
        "final_aum": float(results["AUM"].iloc[-1]),
        "total_return": float(results["AUM"].iloc[-1] / ctx.config.aum_0 - 1),
        "cagr": float(cagr(returns)),
        "sharpe": float(sharpe_ratio(returns)),
        "max_drawdown": float(max_drawdown(returns)),
        "n_days": int(len(results)),
        "n_trades": int(results["in_trade"].sum()),
        "n_long": int(diag["n_long"]),
        "n_short": int(diag["n_short"]),
        "n_stopped": int(diag["n_stopped"]),
        "n_eod": int(diag["n_eod"]),
        **({"engine_spread_model": diag["spread_model"]} if "spread_model" in diag else {}),
        "cost_scope_note": cost_scope_note(ctx.config),
        # Data coverage last: provenance wins a key collision (same rule as
        # _conditions.build_condition_result, which carries every other stage).
        **dict(ctx.data_coverage),
    }
    result_path = outdir / "result.json"
    result = {
        "contract": "run_result.v1",
        "schema_version": 1,
        "capability": "backtest",
        "category": "backtest",
        "strategy": ctx.strategy,
        "status": "pass",
        "metrics": metrics,
        "verdicts": [],
        "artifacts": [
            {"type": "csv", "uri": csv_path.as_posix(), "label": "daily results"},
            {"type": "plot", "uri": Path(plot_path).as_posix(), "label": "equity curve"},
            {"type": "json", "uri": result_path.as_posix(), "label": "RunResult"},
        ],
        "engine_sha": ctx.engine_sha,
        "spec_hash": ctx.spec_hash,
        "data_hash": ctx.data_hash,
        "timestamps": {"started_at": started_at, "finished_at": _now_iso()},
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
