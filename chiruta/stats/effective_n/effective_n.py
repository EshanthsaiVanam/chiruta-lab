"""Effective number of independent trials, the deflated Sharpe ratio at that number, and an SPA / Reality
Check test of one return series against the trials it was selected from.

Everything here takes explicit inputs and reads or writes no files. The "universe" is YOUR set of trials:
one daily return (or P&L) column per trial you evaluated, NaN on days the trial had no position.

    from chiruta.stats.effective_n import n_eff, dsr, spa_test

n_eff(streams, *, cut, min_overlap=MIN_OVERLAP, method="average", n_unobserved=0) -> dict
    Clusters the trials on correlation distance and counts the clusters. Steps: pairwise Pearson correlation
    on overlapping days (pairs with < min_overlap common days count as uncorrelated) -> Higham (2002) nearest
    correlation repair -> hierarchical tree on d = sqrt(0.5 (1 - rho)) (López de Prado 2019) cut at
    t = sqrt(0.5 (1 - cut)), i.e. trials whose linkage correlation is >= `cut` share a cluster.
    `cut` is required: it is a modelling choice with no literature default; report n_eff at a few cuts.
    Returns n_eff (clusters + n_unobserved), n_clusters, n_raw (columns + n_unobserved), labels,
    v_sr_empirical (variance of per-day Sharpe across the clusters' inverse-vol aggregates), v_sr_null (mean
    Mertens / Lo pure-luck variance of those Sharpes), and the repair diagnostics.

dsr(sr, T, skew, kurt, n, v_sr) -> float
    Deflated Sharpe ratio (Bailey & López de Prado 2014): the probability that the true per-day Sharpe exceeds
    the expected maximum of n independent zero-skill trials with cross-trial Sharpe variance v_sr. Identical
    to `chiruta.stats.sharpe.deflated_sharpe` given the same moments.

spa_test(series, universe, reps=1999, block=None, seed=0, n_unobserved=0) -> dict
    Hansen (2005) SPA p-values (lower / consistent / upper) and the White (2000) Reality Check p for `series`
    against `universe`, by a shared-draw stationary bootstrap (Politis & Romano 1994) of studentised Sharpe
    statistics. The series joins the universe as one more column unless it duplicates an existing one.
    Reading the p-value:
    (1) For a series chosen BEFORE looking at the universe, the p answers "does it beat the best of all these
        lucky tries?". That is conservative: under pure luck such a p is usually near 1, so it bounds the luck
        explanation from above rather than being uniform.
    (2) For the series that came out TOP of the universe, the bootstrap p can reject too often under pure luck
        when the universe is sparse (mostly flat days) and has few columns. Treat a borderline p for the best
        series with suspicion and confirm it on data the selection never saw.

References
----------
- Bailey, D. H. & López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias,
  backtest overfitting and non-normality. Journal of Portfolio Management 40(5), 94-107.
- Hansen, P. R. (2005). A test for superior predictive ability. JBES 23(4), 365-380.
- White, H. (2000). A reality check for data snooping. Econometrica 68(5), 1097-1126.
- Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap. JASA 89(428), 1303-1313.
- Politis, D. N. & White, H. (2004). Automatic block-length selection for the dependent bootstrap.
  Econometric Reviews 23(1), 53-70; corrected by Patton, Politis & White (2009), Econometric Reviews 28(4),
  372-375.  (Default block length.)
- Davidson, R. & MacKinnon, J. G. (2000). Bootstrap tests: how many bootstraps? Econometric Reviews 19(1),
  55-68.  (Choose B with alpha (B + 1) an integer; B = 1999 serves alpha = 0.05 and 0.01.)
- Sokal, R. R. & Michener, C. D. (1958). Average linkage (UPGMA). Univ. of Kansas Science Bulletin 38.
See `_core.py` for the remaining references (Higham, Mertens, Lo, Fisher).
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import pandas as pd
from scipy import stats as _st

from chiruta.stats.sharpe import expected_max_sharpe, probabilistic_sharpe

from . import _core as K
from ._core import MIN_OVERLAP

#: Bootstrap replications: Davidson & MacKinnon (2000) - alpha (B + 1) is an integer for alpha = 0.05 and 0.01.
REPS = 1999

#: Arbitrary seed, fixed only so that a rerun on the same inputs reproduces the same p-values.
SEED = 0


def _matrix(streams: pd.DataFrame) -> np.ndarray:
    if not isinstance(streams, pd.DataFrame):
        raise TypeError("streams must be a pandas DataFrame (dates x trials)")
    if streams.shape[1] == 0 or streams.shape[0] < 2:
        raise ValueError("streams needs at least one trial column and two rows")
    if streams.columns.has_duplicates:
        raise ValueError("streams has duplicate trial names")
    M = streams.to_numpy(dtype=float)
    if np.isinf(M).any():
        raise ValueError("streams holds +/-inf; use NaN for days without a position")
    return M


def _null_v(M: np.ndarray, labels: np.ndarray, n_unobserved: int) -> float:
    """Mean Mertens / Lo variance of the clusters' per-day Sharpes. With unobserved trials, the larger of that
    mean and the mean over all units, each unobserved unit at SR 0 (variance 1 / T, T = median cluster length)."""
    vk, tk = [], []
    for c in np.unique(labels):
        x = K.cluster_aggregate(M, np.where(labels == c)[0])
        x = x[np.isfinite(x)]
        sd = x.std()
        if sd <= 0 or len(x) < 3:
            continue
        sr = x.mean() / sd
        vk.append(K.null_variance(sr, len(x), float(_st.skew(x)), float(_st.kurtosis(x, fisher=False))))
        tk.append(len(x))
    if not vk:
        return float("nan")
    vk = np.array(vk)
    if not n_unobserved:
        return float(vk.mean())
    return max(float(vk.mean()), float((vk.sum() + n_unobserved / np.median(tk)) / (len(vk) + n_unobserved)))


def n_eff(streams: pd.DataFrame, *, cut: float, min_overlap: int = MIN_OVERLAP, method: str = "average",
          n_unobserved: int = 0) -> dict:
    """Effective number of independent trials: hierarchical clusters at correlation level `cut`.

    streams: DataFrame, dates x trials, daily returns, NaN = no position that day.
    cut: correlation level in (-1, 1); trials whose linkage correlation is >= cut share a cluster. Required.
    min_overlap: common days needed to estimate a pair's correlation (`_core.MIN_OVERLAP`, justified there).
    method: scipy linkage method; "average" is UPGMA (Sokal & Michener 1958).
    n_unobserved: trials you ran but whose daily series you no longer have; each is counted as one more
        independent cluster (conservative).
    """
    if not -1.0 < cut < 1.0:
        raise ValueError("cut must lie strictly between -1 and 1")
    if n_unobserved < 0 or min_overlap < 2:
        raise ValueError("n_unobserved must be >= 0 and min_overlap >= 2")
    M = _matrix(streams)
    rho, _ = K.pairwise_corr(M, min_overlap)
    rep = K.nearest_corr(rho)
    counts, labs, _ = K.hier_counts(rep.matrix, cuts=(cut,), method=method)
    labels = labs[cut]
    v_emp, _ = K.v_sr(M, labels)
    return {"n_eff": int(counts[cut] + n_unobserved), "n_clusters": int(counts[cut]),
            "n_unobserved": int(n_unobserved), "n_raw": int(M.shape[1] + n_unobserved),
            "labels": pd.Series(labels, index=streams.columns, name="cluster"),
            "v_sr_empirical": v_emp, "v_sr_null": _null_v(M, labels, n_unobserved),
            "cut": float(cut), "min_overlap": int(min_overlap), "method": method,
            "repair_frobenius": rep.frobenius, "repair_neg_eigs_before": rep.neg_eigs_before}


def dsr(sr: float, T: int, skew: float, kurt: float, n: int, v_sr: float) -> float:
    """Deflated Sharpe ratio (Bailey & López de Prado 2014).

    sr: observed per-day (non-annualised) Sharpe; T: number of days; skew; kurt RAW (normal = 3);
    n: number of independent trials (e.g. n_eff(...)["n_eff"]); v_sr: cross-trial variance of per-day Sharpe
    (n_eff(...)["v_sr_null"] for the pure-luck bar, ["v_sr_empirical"] for the observed spread).
    Returns PSR(sr; benchmark = E[max of n zero-skill Sharpes]); for n = 1 the benchmark is 0."""
    return probabilistic_sharpe(sr, expected_max_sharpe(int(n), float(v_sr)), int(T), skew, kurt)


def _duplicate_of(U: np.ndarray, col: np.ndarray) -> int | None:
    """Index of a universe column identical (up to scale) to col: correlation >= 0.9999 on col's days and the
    same set of non-zero days. None when there is none."""
    ok = np.isfinite(col)
    if ok.sum() <= 2:
        return None
    nz = set(np.flatnonzero(np.nan_to_num(col) != 0))
    cand, vv = U[ok], col[ok]
    cs, vs = cand - np.nanmean(cand, axis=0), vv - vv.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.nansum(cs * vs[:, None], axis=0) / np.sqrt(np.nansum(cs * cs, axis=0) * (vs * vs).sum())
    for k in np.flatnonzero(r >= 0.9999):
        if set(np.flatnonzero(np.nan_to_num(U[:, k]) != 0)) == nz:
            return int(k)
    return None


def _auto_block(U: np.ndarray) -> float:
    """Politis & White (2004) / Patton et al. (2009) mean block length per column (flat days as 0), the
    maximum across columns, since every column is resampled on the same days."""
    from chiruta.analyses._bootstrap import politis_white_block_length
    cols = [np.nan_to_num(U[:, j]) for j in range(U.shape[1]) if np.isfinite(U[:, j]).sum() >= 10]
    return max([politis_white_block_length(c) for c in cols] or [1.0])


def spa_test(series: pd.Series, universe: pd.DataFrame, reps: int = REPS, block: float | None = None,
             seed: int = SEED, n_unobserved: int = 0) -> dict:
    """SPA (Hansen 2005) and Reality Check (White 2000) p-values for `series` against `universe`.

    series: daily returns indexed by date (flat days 0, NaN = no position). It is aligned to universe.index;
        dates outside the universe are ignored.
    universe: DataFrame, dates x trials (your own trial streams), NaN = no position.
    reps: bootstrap replications; block: stationary-bootstrap mean block length (None = Politis-White automatic,
        the maximum over columns); seed: reproducibility only; n_unobserved: see `n_eff`.
    Returns t (the series' studentised Sharpe), T (its days), spa_l / spa_c / spa_u / rc p-values, its rank by t
    in the universe, whether it matched an existing column, and the settings used. spa_c is the usual SPA p.
    """
    U0 = _matrix(universe)
    if reps < 1 or n_unobserved < 0:
        raise ValueError("reps must be >= 1 and n_unobserved >= 0")
    v = pd.Series(series, dtype=float)
    col = v.reindex(universe.index).to_numpy(float)
    if np.isfinite(col).sum() < 3:
        raise ValueError("series has fewer than 3 values on the universe's dates")
    j = _duplicate_of(U0, col)
    matched = j is not None
    U = U0 if matched else np.column_stack([U0, col])
    j = j if matched else U.shape[1] - 1
    blk = float(block) if block is not None else _auto_block(U)
    if blk < 1.0:
        raise ValueError("block must be >= 1")
    b = K.bootstrap(U, int(n_unobserved), reps=int(reps), block=blk, seed=int(seed))
    t = float(b.t_obs[j])
    if not math.isfinite(t):
        raise ValueError("the series has zero variance on its days; its t statistic is undefined")
    fin = b.t_obs[np.isfinite(b.t_obs)]
    return {"t": t, "T": int(b.n_obs[j]), **K.pvalues(b, t), "rank": int(1 + (fin > t).sum()), "of": int(len(fin)),
            "matched_existing_column": bool(matched), "n_unobserved": int(n_unobserved), "block": blk,
            "reps": int(reps), "seed": int(seed)}


def main(argv: list[str] | None = None) -> int:
    """CLI: n_eff of a CSV of trial streams (first column = date, one column per trial, empty = no position)."""
    ap = argparse.ArgumentParser(prog="python -m chiruta.stats.effective_n", description=main.__doc__)
    ap.add_argument("csv")
    ap.add_argument("--cut", type=float, required=True, help="correlation level that joins two trials")
    ap.add_argument("--min-overlap", type=int, default=MIN_OVERLAP)
    ap.add_argument("--n-unobserved", type=int, default=0)
    a = ap.parse_args(argv)
    streams = pd.read_csv(a.csv, index_col=0, parse_dates=True, float_precision="round_trip")
    out = n_eff(streams, cut=a.cut, min_overlap=a.min_overlap, n_unobserved=a.n_unobserved)
    out.pop("labels")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
