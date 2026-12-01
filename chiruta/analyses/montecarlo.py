"""montecarlo capability: block-bootstrap the combined IS+OOS return series.

Ported from an earlier standalone implementation. Reads the IS backtest
results.csv and the OOS results.csv (the one oos.py writes), derives daily
returns from the AUM equity curves, concatenates IS then OOS, and block-
bootstraps that series to produce an equity fan chart, Sharpe and max-drawdown
distributions, a summary table (observed vs p5/p50/p95), and the probability
of ruin (AUM ever below 50% of start).

The bootstrap and path-metric math live in the FROZEN engine (block_bootstrap
/ compute_path_metrics in chiruta.engine.metrics; mc_fan / mc_histogram in
chiruta.engine.plots) — this capability reuses them verbatim and never
reimplements the simulation.

montecarlo gates nothing and burns nothing (it is descriptive), so it is not
a locked/one-shot stage. It selects the newest results.csv under each of the
backtest and oos stages, with a lightweight spec_hash sanity check: the
sibling result.json must belong to THIS strategy spec (ctx.spec_hash), else
it refuses rather than silently drawing distributions from the wrong run.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine.metrics import (block_bootstrap, cagr, compute_path_metrics,
                          max_drawdown, sharpe_ratio)
from chiruta.engine.plots import mc_fan, mc_histogram

from . import Context, register
from ._conditions import (build_condition_result, combined_n_trades,
                          condition_out_dir, find_results_csv, now_iso)

N_SIMS = 10000
BLOCK_SIZE = 5
RUIN_THRESHOLD = 0.50
SEED = 42
#: Metrics summarized as observed vs these percentiles.
PCT = (5, 50, 95)
#: Per-path metric keys from compute_path_metrics that we summarize.
_METRIC_KEYS = ("final_aum", "cagr", "sharpe", "mdd")


def load_combined_returns(is_csv: Path | str, oos_csv: Path | str
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Daily returns from each AUM curve (diff/level), IS then OOS
    concatenated; plus the
    chain-linked observed equity curve for the fan overlay (length T+1)."""
    is_aum = pd.read_csv(is_csv)["AUM"].values.astype(float)
    oos_aum = pd.read_csv(oos_csv)["AUM"].values.astype(float)
    if len(is_aum) < 2 or len(oos_aum) < 2:
        raise ValueError(
            "montecarlo: need >= 2 AUM rows in each of the IS and OOS "
            f"results.csv (got IS={len(is_aum)}, OOS={len(oos_aum)})")
    is_ret = np.diff(is_aum) / is_aum[:-1]
    oos_ret = np.diff(oos_aum) / oos_aum[:-1]
    daily_returns = np.concatenate([is_ret, oos_ret])
    # chain-link OOS onto the IS ending AUM; drop the duplicated join point
    oos_chained = oos_aum * (is_aum[-1] / oos_aum[0])
    observed_aum = np.concatenate([is_aum, oos_chained[1:]])
    return daily_returns, observed_aum


def observed_metrics(daily_returns: np.ndarray, aum_0: float) -> dict:
    """Observed metrics from the combined series, rebased to aum_0.
    Sharpe/CAGR/MDD reuse the frozen engine estimators."""
    return {"final_aum": float(aum_0 * np.prod(1 + daily_returns)),
            "cagr": float(cagr(daily_returns)),
            "sharpe": float(sharpe_ratio(daily_returns)),
            "mdd": float(max_drawdown(daily_returns))}


def simulate(daily_returns, aum_0: float, *, n_sims: int = N_SIMS,
             block_size: int = BLOCK_SIZE, seed: int = SEED,
             ruin_threshold: float = RUIN_THRESHOLD) -> dict:
    """Block-bootstrap via the FROZEN engine primitives. Deterministic in seed.
    Returns {path_metrics, prob_ruin, percentiles} where percentiles[key] =
    (p5, p50, p95). The capability owns percentile/ruin aggregation; the
    simulation itself is chiruta.engine.metrics."""
    returns = np.asarray(daily_returns, dtype=float)
    if len(returns) < block_size:
        raise ValueError(
            f"montecarlo: combined series has {len(returns)} returns, "
            f"fewer than block_size {block_size}")
    rng = np.random.default_rng(seed)
    sims = block_bootstrap(returns, n_sims, block_size, rng)
    path_metrics = compute_path_metrics(sims, aum_0, ruin_threshold)
    percentiles = {key: tuple(float(v) for v in
                              np.percentile(path_metrics[key], PCT))
                   for key in _METRIC_KEYS}
    return {"path_metrics": path_metrics,
            "prob_ruin": float(path_metrics["ruin"].mean()),
            "percentiles": percentiles}


_ROW_LABELS = {"final_aum": "Final AUM", "cagr": "CAGR",
               "sharpe": "Sharpe", "mdd": "MDD"}


def _summary_rows(observed: dict, percentiles: dict) -> list[list]:
    """Summary-table rows: Metric / Observed / p5 / Median / p95."""
    rows = [["Metric", "Observed", "p5", "Median", "p95"]]
    for key in _METRIC_KEYS:
        p5, p50, p95 = percentiles[key]
        rows.append([_ROW_LABELS[key], observed[key], p5, p50, p95])
    return rows


def _artifacts(path_metrics: dict, observed_aum: np.ndarray, observed: dict,
               percentiles: dict, out_dir: Path, strategy: str) -> list[dict]:
    subtitle = f"{strategy}  IS + OOS combined  block_size={BLOCK_SIZE}"
    fan = mc_fan(path_metrics["aum_paths"], observed_aum,
                 out_dir / "equity_fan.png", subtitle=subtitle,
                 rng=np.random.default_rng(SEED))
    sharpe = mc_histogram(
        path_metrics["sharpe"], observed["sharpe"],
        f"Sharpe Ratio Distribution — {strategy}  IS+OOS", "Sharpe Ratio",
        out_dir / "sharpe_dist.png")
    mdd = mc_histogram(
        path_metrics["mdd"] * 100, observed["mdd"] * 100,
        f"Max Drawdown Distribution — {strategy}  IS+OOS", "Max Drawdown (%)",
        out_dir / "mdd_dist.png")
    summary_path = out_dir / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(_summary_rows(observed, percentiles))
    return [{"type": "plot", "uri": Path(fan).as_posix(),
             "label": "equity fan chart"},
            {"type": "plot", "uri": Path(sharpe).as_posix(),
             "label": "Sharpe distribution"},
            {"type": "plot", "uri": Path(mdd).as_posix(),
             "label": "max drawdown distribution"},
            {"type": "table", "uri": summary_path.as_posix(),
             "label": "MC summary (observed vs p5/p50/p95)"}]


def _metrics(observed: dict, percentiles: dict, prob_ruin: float, n_is: int,
             n_oos: int, aum_0: float, is_src: str, oos_src: str,
             n_trades: int) -> dict:
    metrics = {"n_sims": N_SIMS, "block_size": BLOCK_SIZE,
               "ruin_threshold": RUIN_THRESHOLD, "aum_0": float(aum_0),
               "seed": SEED, "n_days": n_is + n_oos, "n_is_days": n_is,
               "n_oos_days": n_oos,
               # The trade count behind P(ruin) and the Sharpe
               # percentiles. n_days alone would let a 3-trade strategy over
               # 500 sessions read as well sampled.
               "n_trades": int(n_trades),
               "prob_ruin": float(prob_ruin),
               "is_source": is_src, "oos_source": oos_src}
    for key in _METRIC_KEYS:
        metrics[f"observed_{key}"] = float(observed[key])
        p5, p50, p95 = percentiles[key]
        metrics[f"{key}_p5"] = p5
        metrics[f"{key}_p50"] = p50
        metrics[f"{key}_p95"] = p95
    return metrics


@register("montecarlo", category="validation", stage="montecarlo",
          description="Block-bootstrap Monte Carlo on the combined IS+OOS "
                      "return series (reuses the frozen core simulation); "
                      "equity fan, Sharpe/MDD distributions, ruin probability.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    is_csv = find_results_csv(ctx.results_root, ctx.strategy, "backtest",
                              ctx.spec_hash)
    oos_csv = find_results_csv(ctx.results_root, ctx.strategy, "oos",
                               ctx.spec_hash)
    daily_returns, observed_aum = load_combined_returns(is_csv, oos_csv)
    aum_0 = ctx.config.aum_0
    observed = observed_metrics(daily_returns, aum_0)

    sim = simulate(daily_returns, aum_0)
    n_oos = len(pd.read_csv(oos_csv)) - 1
    n_is = len(daily_returns) - n_oos

    out_dir = condition_out_dir(ctx, "montecarlo")
    artifacts = _artifacts(sim["path_metrics"], observed_aum, observed,
                           sim["percentiles"], out_dir, ctx.strategy)
    metrics = _metrics(observed, sim["percentiles"], sim["prob_ruin"], n_is,
                       n_oos, aum_0, is_csv.as_posix(), oos_csv.as_posix(),
                       combined_n_trades(is_csv, oos_csv,
                                         config=ctx.config))
    return build_condition_result(ctx, "montecarlo", out_dir, metrics,
                                  artifacts, started_at, status="pass",
                                  category="validation")
