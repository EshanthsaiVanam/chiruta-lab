"""sensitivity capability: IS-only parameter + cost robustness sweeps.

Ported from an earlier standalone implementation. Two sweeps, each
point a full FROZEN-engine run (chiruta.engine.engine.run_backtest with a
dataclasses.replace'd EngineConfig — the engine loop is never reimplemented
here):

- Parameter sweep: setup_bars (== or_candles for opening-range strategies;
  the spec's params.or_candles is inert — the signal reads the engine-sliced
  window) across base-2..base+2 at the base commission.
- Cost sweep: commission at 1x/3x/7x the spec's base (0.0005 -> 0.0005/
  0.0015/0.0035; 7x stands in for a slippage-inclusive cost).

Emits the first non-empty verdicts[]: SENS-NEIGHBOR (neighbor robustness — immediate
neighbors keep Sharpe >= 0.5x base, else likely curve-fit) and SENS-COST (cost
robustness — Sharpe > 0 at 7x costs), both source='auto'. Top-level status
stays 'pass' when verdicts fail: verdicts carry the rubric outcome.

stop_trigger strategies have no setup_bars analog in v1: cost sweep only,
SENS-NEIGHBOR = 'na'.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Sequence

import pandas as pd

from chiruta.engine.engine import EngineConfig, run_backtest
from chiruta.engine.metrics import cagr, max_drawdown, price2return, sharpe_ratio
from chiruta.engine.plots import bar_chart

from . import Context, register
from ._conditions import (build_condition_result, condition_out_dir,
                          count_phrase, now_iso)
from ._multitrade import refuse_if_multi_trade

#: 1x/3x/7x the spec's base commission (original COMMISSIONS, base 0.0005).
COST_MULTIPLIERS = (1, 3, 7)
#: SENS-NEIGHBOR: immediate neighbors must keep Sharpe >= this fraction of base Sharpe.
S1_THRESHOLD = 0.5


def param_values(base: int) -> list[int]:
    """Sweep values base-2..base+2, clamped >= 1 (engine-side validation is
    load-time only; a 0-bar setup window would hand generate() nothing)."""
    return sorted({max(1, v) for v in range(base - 2, base + 3)})


def _sweep_row(frame: pd.DataFrame, config: EngineConfig, ctx: Context) -> dict:
    """One frozen-engine run at `config` -> Sharpe/CAGR/MDD/n_trades."""
    results, _diag = run_backtest(frame, config, ctx.params, ctx.generate)
    returns = price2return(results["AUM"].values)
    return {"sharpe": float(sharpe_ratio(returns)),
            "cagr": float(cagr(returns)),
            "mdd": float(max_drawdown(returns)),
            "n_trades": int(results["in_trade"].sum())}


def param_sweep(frame: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    """setup_bars sweep at the base commission (original Sweep 1)."""
    rows = []
    for v in param_values(ctx.config.setup_bars):
        config = dataclasses.replace(ctx.config, setup_bars=v)
        rows.append({"setup_bars": v, **_sweep_row(frame, config, ctx)})
    return pd.DataFrame(rows)


def cost_sweep(frame: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    """Commission sweep at the base setup_bars (original Sweep 2)."""
    rows = []
    for m in COST_MULTIPLIERS:
        config = dataclasses.replace(ctx.config,
                                     commission=m * ctx.config.commission)
        rows.append({"multiplier": m, "commission": config.commission,
                     **_sweep_row(frame, config, ctx)})
    return pd.DataFrame(rows)


def s1_verdict(values: Sequence[int], sharpes: Sequence[float],
               base_value: int, counts: Sequence[int]) -> dict:
    """SENS-NEIGHBOR neighbor robustness (pure; original rubric). Immediate neighbors
    (index distance 1 from base) must keep Sharpe >= 0.5x base Sharpe;
    fail outright if base Sharpe <= 0.

    Every Sharpe named in the detail carries its OWN row's trade count:
    each sweep point is a separate backtest, so one count for
    the sentence would be a different claim's number. `counts` is the sweep's
    n_trades column, index-aligned with `values`/`sharpes`.
    """
    values, sharpes = list(values), [float(s) for s in sharpes]
    counts = [int(c) for c in counts]
    if not len(values) == len(sharpes) == len(counts):
        raise ValueError("values, sharpes and counts must be the same length")
    if base_value not in values:
        raise ValueError(f"base value {base_value} not in sweep {values}")
    base_idx = values.index(base_value)
    base_sharpe = sharpes[base_idx]
    base_n = count_phrase(counts[base_idx])
    neighbors = [(values[i], sharpes[i], counts[i])
                 for i in (base_idx - 1, base_idx + 1)
                 if 0 <= i < len(values)]
    nbr_txt = ", ".join(f"{v}: {s:.3f} ({count_phrase(c)})"
                        for v, s, c in neighbors)
    if base_sharpe <= 0:
        return {"item": "SENS-NEIGHBOR", "verdict": "fail", "source": "auto",
                "detail": f"base Sharpe {base_sharpe:.3f} ({base_n}) <= 0 — no "
                          f"edge at the base parameter (neighbors {nbr_txt})"}
    threshold = S1_THRESHOLD * base_sharpe
    detail = (f"neighbors of setup_bars={base_value} ({nbr_txt}) vs "
              f"0.5*base = {threshold:.3f} (base Sharpe {base_sharpe:.3f}, "
              f"{base_n})")
    if all(s >= threshold for _v, s, _c in neighbors):
        return {"item": "SENS-NEIGHBOR", "verdict": "pass", "source": "auto",
                "detail": detail}
    return {"item": "SENS-NEIGHBOR", "verdict": "fail", "source": "auto",
            "detail": detail + " — edge exists only at the exact base "
                               "parameter; likely curve-fit"}


def s2_verdict(multipliers: Sequence[int], sharpes: Sequence[float],
               counts: Sequence[int]) -> dict:
    """SENS-COST cost robustness (pure; original rubric): Sharpe must stay > 0 at
    the highest commission multiplier.

    The stated count is the HIGHEST-multiplier row's own — higher
    costs can change which setups clear sizing, so the base run's count would
    describe a different backtest than the Sharpe being judged.
    """
    multipliers, sharpes = list(multipliers), [float(s) for s in sharpes]
    counts = [int(c) for c in counts]
    if not len(multipliers) == len(sharpes) == len(counts):
        raise ValueError(
            "multipliers, sharpes and counts must be the same length")
    idx = max(range(len(multipliers)), key=lambda i: multipliers[i])
    sharpe, mult, n = sharpes[idx], multipliers[idx], count_phrase(counts[idx])
    if sharpe > 0:
        return {"item": "SENS-COST", "verdict": "pass", "source": "auto",
                "detail": f"Sharpe {sharpe:.3f} at {mult}x commission ({n})"}
    return {"item": "SENS-COST", "verdict": "fail", "source": "auto",
            "detail": f"Sharpe {sharpe:.3f} at {mult}x commission ({n}) — edge "
                      f"does not survive realistic costs; do not deploy"}


def _artifacts(param_df: pd.DataFrame | None, cost_df: pd.DataFrame,
               out_dir: Path, strategy: str) -> list[dict]:
    """Write sweep CSVs + originally named bar charts; return artifact dicts."""
    artifacts = []
    if param_df is not None:
        csv_path = out_dir / "param_sweep.csv"
        param_df.to_csv(csv_path, index=False)
        plot = bar_chart(
            pd.DataFrame({"bucket": param_df["setup_bars"],
                          "mean_y": param_df["sharpe"],
                          "count": param_df["n_trades"]}),
            "bucket", "mean_y", "count",
            f"Sharpe vs setup_bars — {strategy} (IS)",
            "setup_bars (or_candles)", "Sharpe",
            out_dir / "01_param_sweep.png")
        artifacts += [{"type": "csv", "uri": csv_path.as_posix(),
                       "label": "param sweep"},
                      {"type": "plot", "uri": Path(plot).as_posix(),
                       "label": "param sweep Sharpe"}]
    csv_path = out_dir / "cost_sweep.csv"
    cost_df.to_csv(csv_path, index=False)
    plot = bar_chart(
        pd.DataFrame({"bucket": [f"${c:g}" for c in cost_df["commission"]],
                      "mean_y": cost_df["sharpe"],
                      "count": cost_df["n_trades"]}),
        "bucket", "mean_y", "count",
        f"Sharpe vs commission/share — {strategy} (IS)",
        "commission $/share", "Sharpe", out_dir / "02_cost_sweep.png")
    artifacts += [{"type": "csv", "uri": csv_path.as_posix(),
                   "label": "cost sweep"},
                  {"type": "plot", "uri": Path(plot).as_posix(),
                   "label": "cost sweep Sharpe"}]
    return artifacts


def _verdict_flag(verdict: dict) -> bool | None:
    """pass -> True, fail -> False, na -> None (metrics allow null)."""
    return {"pass": True, "fail": False}.get(verdict["verdict"])


def _metrics(param_df: pd.DataFrame | None, cost_df: pd.DataFrame,
             ctx: Context, s1: dict, s2: dict) -> dict:
    metrics = {"base_setup_bars": int(ctx.config.setup_bars),
               "base_commission": float(ctx.config.commission),
               "s1_pass": _verdict_flag(s1), "s2_pass": _verdict_flag(s2),
               "n_param_points": 0 if param_df is None else len(param_df),
               "n_cost_points": len(cost_df)}
    if param_df is not None:
        base_row = param_df[param_df["setup_bars"] == ctx.config.setup_bars]
        metrics["base_sharpe"] = float(base_row["sharpe"].iloc[0])
        for row in param_df.itertuples():
            _row_metrics(metrics, f"param_{row.setup_bars}", row)
    else:
        # no param sweep: the cost sweep's 1x row IS the base run
        metrics["base_sharpe"] = float(
            cost_df[cost_df["multiplier"] == 1]["sharpe"].iloc[0])
    for row in cost_df.itertuples():
        _row_metrics(metrics, f"cost_{row.multiplier}x", row)
    return metrics


def _row_metrics(metrics: dict, prefix: str, row) -> None:
    """Flatten one sweep row into metrics; numpy scalars -> JSON-safe."""
    for key in ("sharpe", "cagr", "mdd"):
        metrics[f"{prefix}_{key}"] = float(getattr(row, key))
    metrics[f"{prefix}_n_trades"] = int(row.n_trades)


@register("sensitivity", category="validation", stage="sensitivity",
          description="Parameter (setup_bars +/-2) and cost (1x/3x/7x "
                      "commission) robustness sweeps on IS data through the "
                      "frozen engine; emits SENS-NEIGHBOR/SENS-COST "
                      "rubric verdicts.")
def run(ctx: Context) -> dict:
    refuse_if_multi_trade(
        ctx.config, "sensitivity",
        'each sweep row reports `n_trades` as `results["in_trade"].sum()`, '
        'including the `cost_1x_n_trades` that the report renders '
        'as "Trades (base run)"')
    started_at = now_iso()
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]  # sensitivity is IS-only
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy}: frame has no days before "
            f"is_end {is_end.date()}")

    if ctx.config.entry_type == "next_bar_open":
        param_df = param_sweep(frame, ctx)
        s1 = s1_verdict(param_df["setup_bars"], param_df["sharpe"],
                        ctx.config.setup_bars, param_df["n_trades"])
    else:
        param_df = None
        s1 = {"item": "SENS-NEIGHBOR", "verdict": "na", "source": "auto",
              "detail": f"param sweep skipped: entry_type="
                        f"'{ctx.config.entry_type}' has no setup_bars analog "
                        f"— cost sweep only"}
    cost_df = cost_sweep(frame, ctx)
    s2 = s2_verdict(cost_df["multiplier"], cost_df["sharpe"],
                    cost_df["n_trades"])

    out_dir = condition_out_dir(ctx, "sensitivity")
    artifacts = _artifacts(param_df, cost_df, out_dir, ctx.strategy)
    metrics = _metrics(param_df, cost_df, ctx, s1, s2)
    return build_condition_result(ctx, "sensitivity", out_dir, metrics,
                                  artifacts, started_at, status="pass",
                                  category="validation", verdicts=[s1, s2])
