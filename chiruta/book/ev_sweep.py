"""Expected-value sizing sweep over the book scale k.

For a prop-firm plan, risk per trade trades off two failure modes: too small
and the evaluation never reaches its target (fees keep being paid); too large
and the drawdown limit is hit. `ev_sweep` runs the prop simulator at
risk = k x base_risk for each k in a grid you choose and reports expected
value per attempt with its standard error, plus pass and failure rates.

The grid, the base risk, the number of paths and the path generator are all
yours. Nothing here picks a k for you: read the curve, mind the standard
errors, and remember that the best k on a backtest is itself a selection.

The returned table says so itself: `df.attrs["ev_kind"]` is "descriptive" and
`df.attrs["note"]` explains why. EV read off the best row of a sweep run on the
same history that chose it is a description of that history, not a forecast.
Pass `selected_on` (e.g. "study period 2019-2023") to record which data the
sweep saw; it is copied into every row.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from chiruta.propfirm import rules as R
from chiruta.propfirm import run as PR
from chiruta.propfirm import sim as S

#: Every sweep is descriptive: the same paths both rank k and report its EV.
EV_KIND = "descriptive"
EV_NOTE = ("descriptive EV: the best k on this history is itself a selection; "
           "report a k chosen beforehand, or its EV on data the sweep did not see")


def ev_sweep(tab: dict, plan: R.Plan, k_grid, base_risk: float, unit: str | None,
             make_orders: Callable[[int, int, np.random.Generator], np.ndarray],
             n_paths: int, seed: int, fee_path: str | None = None,
             pess: bool = False, selected_on: str | None = None) -> pd.DataFrame:
    """One row per k. `make_orders(n_paths, length, rng)` returns an int64
    (n_paths, length) array of session indices (your bootstrap or replay).
    The SAME paths are used for every k (common random numbers), so
    differences between rows are not path noise."""
    rng = np.random.default_rng(seed)
    length = S.path_length(plan)
    orders = np.asarray(make_orders(n_paths, length, rng), dtype=np.int64)
    fee_path = fee_path or R.fee_paths(plan)[0]
    rows = []
    for k in k_grid:
        risk = float(k) * base_risk
        res = S.simulate(tab, orders, plan, risk, unit, pess)
        st = PR.cell_stats(plan, res, fee_path)
        rows.append({"k": float(k), "risk": risk, "p_pass": st["p_pass"],
                     "p_fail_max_loss": st["p_fail_max_loss"],
                     "p_fail_daily_loss": st["p_fail_daily_loss"],
                     "ev_per_attempt": st["ev_per_attempt"], "ev_se": st["ev_se"],
                     "fees_per_attempt": st["fees_per_attempt"]})
    out = pd.DataFrame(rows)
    if selected_on is not None:
        out["selected_on"] = selected_on
    out.attrs["ev_kind"] = EV_KIND
    out.attrs["note"] = EV_NOTE
    return out


def iid_orders(n_sessions: int) -> Callable[[int, int, np.random.Generator], np.ndarray]:
    """Path generator: sessions drawn independently with replacement."""
    def make(n_paths: int, length: int, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, n_sessions, size=(n_paths, length))
    return make


def block_orders(n_sessions: int, mean_block: float) -> Callable[[int, int, np.random.Generator], np.ndarray]:
    """Path generator: stationary bootstrap (Politis & Romano 1994) blocks."""
    from chiruta.stats.inference import stationary_bootstrap_indices

    def make(n_paths: int, length: int, rng: np.random.Generator) -> np.ndarray:
        out = np.empty((n_paths, length), dtype=np.int64)
        for i in range(n_paths):
            reps = int(np.ceil(length / n_sessions))
            idx = np.concatenate([stationary_bootstrap_indices(n_sessions, mean_block, rng)
                                  for _ in range(reps)])
            out[i] = idx[:length]
        return out
    return make
