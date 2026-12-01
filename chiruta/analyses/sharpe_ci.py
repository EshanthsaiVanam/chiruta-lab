"""sharpe_ci capability: a bootstrap confidence interval on the IS Sharpe.

Wraps chiruta.engine.metrics.bootstrap_sharpe_ci — the FROZEN estimator,
ported from an earlier standalone implementation — with that implementation's
own knobs (n_resamples=1000, ci=0.95, seed=42). The capability owns only the plumbing:
locating the IS backtest results.csv, deriving the daily return series exactly
as backtest.py does (price2return over the AUM column), and assembling the
RunResult. It never reimplements the estimator and never touches the engine.

METHOD, STATED WHERE IT CANNOT BE MISSED. This is an **iid** percentile
bootstrap: each resample draws days with replacement, which destroys the
ordering of the return series and therefore any autocorrelation in it. A
method that preserved ordering (a block bootstrap, as
chiruta/analyses/montecarlo.py uses) would generally produce a WIDER interval. The assumption is emitted as
the `sharpe_ci_method` metric and stated in the sharpe_ci.md artifact, so a
reader of either learns it without opening the docs.

IS ONLY. The only series this capability reads is the IS backtest's, which is
IS-only by construction (chiruta/analyses/backtest.py slices day < is_end). There is no
OOS path and no window parameter — an OOS interval is derivable post-hoc from
the persisted AUM column whenever it is wanted.

NO VERDICT. The original's "CI below 1.0 lower bound" note is an inherited
convention, not this product's doctrine; it is reproduced in the artifact as
the original's own wording and gates nothing. `verdicts` is empty.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine.metrics import bootstrap_sharpe_ci, price2return

from . import Context, register
from ._conditions import (build_condition_result, condition_out_dir,
                          find_results_csv, now_iso)
from ._multitrade import refuse_if_multi_trade

#: The original implementation's own values. Changing any of them
#: changes the interval, which is why all three are emitted as metrics.
N_RESAMPLES = 1000
CI_LEVEL = 0.95
SEED = 42

#: Emitted as a metric so the independence assumption travels with the numbers.
METHOD = "iid_percentile_bootstrap"
#: The window the interval describes. There is no other value today.
WINDOW = "is"


def load_is_returns(is_csv: Path | str) -> tuple[np.ndarray, int]:
    """Daily returns from the IS backtest AUM curve, plus that CSV's trade
    count.

    The return series is derived EXACTLY as chiruta/analyses/backtest.py derives
    the Sharpe it reports — `price2return(results["AUM"].values)` — so the
    point estimate this capability publishes is an interval around the number
    the backtest already published, not around a second computation of it.
    """
    df = pd.read_csv(is_csv)
    if len(df) < 2:
        raise ValueError(
            "sharpe_ci: need >= 2 AUM rows in the IS backtest results.csv "
            f"(got {len(df)})")
    return price2return(df["AUM"].values), int(df["in_trade"].sum())


def _artifact(out_dir: Path, strategy: str, metrics: dict) -> dict:
    """The human-readable venue, shaped after the original's own
    {STRATEGY}_{SYMBOL}_sharpe_ci.md so the two can be read side by side."""
    path = Path(out_dir) / "sharpe_ci.md"
    text = (
        f"# {strategy} — Sharpe Bootstrap CI (in-sample)\n\n"
        f"Point estimate : {metrics['sharpe_point']:.6f}\n"
        f"{int(metrics['ci_level'] * 100)}% CI         : "
        f"[{metrics['sharpe_ci_low']:.4f}, {metrics['sharpe_ci_high']:.4f}]\n"
        f"Resamples      : {metrics['n_resamples']}\n"
        f"Seed           : {metrics['seed']}\n"
        f"Method         : {metrics['sharpe_ci_method']} "
        f"(window: {metrics['sharpe_ci_window']})\n"
        f"Days resampled : n={metrics['n_days']:,}\n"
        f"Trades in that window : n={metrics['n_trades']:,}\n\n"
        "The resampled population is DAYS, not trades: every draw is one "
        "daily return, so `n_days` is this interval's own count and "
        "`n_trades` is context (the trade-count disclosure rule).\n\n"
        "Resampling is iid — days are drawn independently, which destroys "
        "the ordering of the series. If the returns are autocorrelated this "
        "interval will tend to be NARROWER than one produced by a method "
        "that preserves ordering.\n\n"
        "Original note, reproduced as the original's own wording and gating "
        "nothing here: a CI whose lower bound sits below 1.0 flags that the "
        "IS Sharpe is not robustly above that threshold.\n")
    path.write_text(text, encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "Sharpe bootstrap CI (in-sample)"}


@register("sharpe_ci", category="validation", stage="sensitivity",
          description="iid percentile-bootstrap confidence interval on the "
                      "in-sample Sharpe (reuses the frozen engine estimator); "
                      "emits the interval, the method, and its seed / "
                      "resample count / confidence level.")
def run(ctx: Context) -> dict:
    refuse_if_multi_trade(
        ctx.config, "sharpe_ci",
        'it reports `n_trades` as `in_trade.sum()` over the recorded '
        'backtest results.csv, whose artifact prints that number beside '
        '"Trades in that window"')
    started_at = now_iso()
    is_csv = find_results_csv(ctx.results_root, ctx.strategy, "backtest",
                              ctx.spec_hash)
    returns, n_trades = load_is_returns(is_csv)
    point, lo, hi = bootstrap_sharpe_ci(returns, n_resamples=N_RESAMPLES,
                                        ci=CI_LEVEL, seed=SEED)
    metrics = {
        "sharpe_point": float(point),
        "sharpe_ci_low": float(lo),
        "sharpe_ci_high": float(hi),
        # The assumption and the window, as first-class metrics: a reader of a
        # bare result.json must be able to tell this apart from montecarlo's
        # block-bootstrap sharpe_p5/p50/p95 over IS+OOS.
        "sharpe_ci_method": METHOD,
        "sharpe_ci_window": WINDOW,
        # Provenance: the interval must be re-derivable from its own
        # result.json (montecarlo precedent).
        "seed": SEED,
        "n_resamples": N_RESAMPLES,
        "ci_level": CI_LEVEL,
        # Trade-count disclosure rule: this claim's own count. The bootstrap resamples DAYS, so
        # the population size is the number of daily returns actually drawn
        # from — after the NaN drop price2return's first row leaves, which is
        # the same drop chiruta.engine.metrics._clean applies before resampling.
        "n_days": int(np.count_nonzero(~np.isnan(np.asarray(returns,
                                                            dtype=float)))),
        # Context, NOT this claim's count: emitted because n_days alone would
        # let a 3-trade strategy over thousands of sessions read as well sampled.
        "n_trades": n_trades,
        "is_source": Path(is_csv).as_posix(),
    }
    out_dir = condition_out_dir(ctx, "sharpe_ci")
    artifacts = [_artifact(out_dir, ctx.strategy, metrics)]
    return build_condition_result(ctx, "sharpe_ci", out_dir, metrics,
                                  artifacts, started_at, status="pass",
                                  category="validation")
