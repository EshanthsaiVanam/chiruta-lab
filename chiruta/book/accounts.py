"""Multi-account simulation and co-failure: the hook into the prop engine.

Running the same book on N prop accounts does NOT give N independent shots:
the accounts see the same trades, so they tend to fail together. This module
runs the prop simulator (`chiruta.propfirm.sim`) for N accounts that share
one market path -- either all started the same day, or staggered -- and
reports how failures cluster, next to the independence baseline (what you
would wrongly expect if the accounts were unrelated).

The path `order` (session indices into the session table) is supplied by
you, e.g. a block bootstrap of history; a staggered account simply starts
later on the same path (sessions before its start are skipped, and the path
is censored with -1 at the end, as the simulator expects).
"""
from __future__ import annotations

from math import comb

import numpy as np

from chiruta.propfirm import rules as R
from chiruta.propfirm import sim as S

FAIL_CODES = (1, 2)            # sim.OUTCOMES: fail_dd, fail_dll


def staggered_orders(order: np.ndarray, offsets, length: int) -> np.ndarray:
    """One row per account: the shared path starting at each offset, padded
    with -1 (censored) to `length`."""
    rows = []
    for off in offsets:
        tail = np.asarray(order[int(off):], dtype=np.int64)
        row = np.full(length, -1, dtype=np.int64)
        row[: min(length, len(tail))] = tail[:length]
        rows.append(row)
    return np.vstack(rows)


def simulate_accounts(tab: dict, plan: R.Plan, risk_frac: float, unit: str | None,
                      pess: bool, paths, offsets) -> dict:
    """Simulate every account on every shared path.

    `paths`: iterable of base orders (each long enough for the latest offset
    plus `sim.path_length(plan)`). Returns {"failed": (n_paths, n_accounts)
    bool, "passed": ..., "outcome": int codes}."""
    length = S.path_length(plan)
    failed, passed, outcome = [], [], []
    for base in paths:
        orders = staggered_orders(base, offsets, length)
        res = S.simulate(tab, orders, plan, risk_frac, unit, pess)
        failed.append(np.isin(res["outcome"], FAIL_CODES))
        passed.append(res["outcome"] == 0)
        outcome.append(res["outcome"])
    return {"failed": np.array(failed), "passed": np.array(passed), "outcome": np.array(outcome)}


def co_failure_summary(failed: np.ndarray) -> dict:
    """Distribution of the number of failed accounts per path, P(all fail),
    and the independence baseline built from the per-account failure rates."""
    n_paths, n_acc = failed.shape
    k = failed.sum(axis=1)
    observed = np.bincount(k, minlength=n_acc + 1) / n_paths
    p = failed.mean(axis=0)
    pbar = float(p.mean())
    independent = np.array([comb(n_acc, j) * pbar ** j * (1 - pbar) ** (n_acc - j)
                            for j in range(n_acc + 1)])
    return {"n_paths": n_paths, "n_accounts": n_acc, "p_fail_each": p.tolist(),
            "p_k_failed": observed.tolist(), "p_k_failed_if_independent": independent.tolist(),
            "p_all_fail": float(observed[-1]), "p_all_fail_if_independent": float(independent[-1]),
            "mean_pairwise_failure_corr": _mean_pair_corr(failed)}


def _mean_pair_corr(x: np.ndarray) -> float:
    x = x.astype(float)
    if x.shape[1] < 2 or np.any(x.std(axis=0) == 0):
        return float("nan")
    c = np.corrcoef(x.T)
    iu = np.triu_indices_from(c, 1)
    return float(c[iu].mean())
