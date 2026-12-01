"""Numerical core of `effective_n`: pairwise correlation on overlapping days, nearest-correlation repair,
hierarchical clustering, cross-cluster Sharpe variance, and the shared-draw stationary bootstrap behind the
SPA / Reality Check p-values. Pure functions: arrays in, numbers out, no file access.

References
----------
- Higham, N. J. (2002). Computing the nearest correlation matrix - a problem from finance.
  IMA Journal of Numerical Analysis 22(3), 329-343.
- López de Prado, M. (2019). A data science solution to the multiple-testing crisis in financial research.
  Journal of Financial Data Science 1(1), 99-110.  (Correlation distance sqrt(0.5 (1 - rho)).)
- Sokal, R. R. & Michener, C. D. (1958). A statistical method for evaluating systematic relationships.
  University of Kansas Science Bulletin 38, 1409-1438.  (Average linkage, UPGMA.)
- Mertens, E. (2002). Comments on variance of the IID estimator in Lo (2002). Working paper, Univ. of Basel.
- Lo, A. W. (2002). The statistics of Sharpe ratios. Financial Analysts Journal 58(4), 36-52.
- Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap. JASA 89(428), 1303-1313.
- White, H. (2000). A reality check for data snooping. Econometrica 68(5), 1097-1126.
- Hansen, P. R. (2005). A test for superior predictive ability. Journal of Business & Economic Statistics
  23(4), 365-380.
- Fisher, R. A. (1921). On the "probable error" of a coefficient of correlation deduced from a small sample.
  Metron 1, 3-32.  (SE of atanh(rho) = 1 / sqrt(n - 3), used to justify MIN_OVERLAP.)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

#: Minimum number of days on which both trials have a value before their correlation is estimated; below it the
#: pair is treated as uncorrelated (rho = 0), which can only ADD clusters (conservative). 250 days is about one
#: trading year; at that overlap the Fisher (1921) standard error of atanh(rho) is 1 / sqrt(247) = 0.064, so a
#: correlation of 0.5 (atanh = 0.55) sits more than 8 standard errors from 0.
MIN_OVERLAP = 250


def pairwise_corr(M: np.ndarray, min_overlap: int = MIN_OVERLAP) -> tuple[np.ndarray, np.ndarray]:
    """Pearson correlation of every column pair on the rows where both are non-NaN.

    Pairs with < min_overlap common rows, or zero variance on the overlap, get rho = 0.
    Returns (rho, n_overlap). Diagonal = 1.
    """
    V = (~np.isnan(M)).astype(np.float64)
    X = np.where(np.isnan(M), 0.0, M)
    n = V.T @ V
    sx = X.T @ V                      # sx[i, j] = sum of x_i over rows where j is valid (and i valid)
    sxx = (X * X).T @ V
    sxy = X.T @ X
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = sxy - sx * sx.T / n
        vx = sxx - sx * sx / n
        vy = vx.T
        rho = cov / np.sqrt(vx * vy)
    bad = (n < min_overlap) | ~np.isfinite(rho) | (vx <= 1e-18) | (vy <= 1e-18)
    rho = np.where(bad, 0.0, np.clip(rho, -1.0, 1.0))
    np.fill_diagonal(rho, 1.0)
    return rho, n


@dataclass(frozen=True)
class Repair:
    matrix: np.ndarray
    frobenius: float
    max_abs: float
    neg_eigs_before: int
    min_eig_before: float
    iterations: int


def nearest_corr(A: np.ndarray, tol: float = 1e-8, max_iter: int = 1000) -> Repair:
    """Higham (2002) nearest correlation matrix: alternating projections with Dykstra's correction.

    A pairwise-complete correlation matrix need not be positive semi-definite; this returns the nearest one in
    Frobenius norm (A itself when it already is). tol / max_iter are numerical stopping settings."""
    A = (A + A.T) / 2.0
    ev = np.linalg.eigvalsh(A)
    neg = int((ev < -1e-10).sum())
    if neg == 0:
        return Repair(A.copy(), 0.0, 0.0, 0, float(ev.min()), 0)
    Y, dS = A.copy(), np.zeros_like(A)
    it = 0
    for it in range(1, max_iter + 1):
        R = Y - dS
        w, Q = np.linalg.eigh(R)
        X = (Q * np.maximum(w, 0.0)) @ Q.T
        dS = X - R
        Y_old, Y = Y, X.copy()
        np.fill_diagonal(Y, 1.0)
        if np.linalg.norm(Y - Y_old, "fro") / max(np.linalg.norm(Y, "fro"), 1e-12) < tol:
            break
    Y = (Y + Y.T) / 2.0
    np.fill_diagonal(Y, 1.0)
    D = Y - A
    return Repair(Y, float(np.linalg.norm(D, "fro")), float(np.abs(D).max()), neg, float(ev.min()), it)


def onc_x(rho: np.ndarray) -> np.ndarray:
    """Correlation distance d = sqrt(0.5 (1 - rho)) (López de Prado 2019)."""
    return np.sqrt(np.clip(0.5 * (1.0 - rho), 0.0, None))


def hier_counts(rho: np.ndarray, cuts: tuple[float, ...], method: str
                ) -> tuple[dict[float, int], dict[float, np.ndarray], np.ndarray]:
    """Clusters of a hierarchical tree (scipy linkage `method`) on d = sqrt(0.5 (1 - rho)), cut at the distance
    t = sqrt(0.5 (1 - c)) for every correlation level c in `cuts`. Returns ({c: n_clusters}, {c: labels}, Z)."""
    N = rho.shape[0]
    if N == 1:
        return ({c: 1 for c in cuts}, {c: np.ones(1, int) for c in cuts}, np.zeros((0, 4)))
    d = onc_x(rho)
    np.fill_diagonal(d, 0.0)
    Z = linkage(squareform(d, checks=False), method=method)
    labs = {c: fcluster(Z, t=math.sqrt(0.5 * (1.0 - c)), criterion="distance") for c in cuts}
    return {c: int(len(np.unique(v))) for c, v in labs.items()}, labs, Z


def sharpe_day(x: np.ndarray) -> float:
    """Per-day Sharpe, ddof 0, over non-NaN days."""
    x = x[~np.isnan(x)]
    sd = x.std()
    return float(x.mean() / sd) if sd > 0 else float("nan")


def cluster_aggregate(M: np.ndarray, members: np.ndarray, flip: np.ndarray | None = None) -> np.ndarray:
    """Inverse-vol-weighted mean of member columns per day, over the members that are non-NaN that day."""
    X = M[:, members]
    if flip is not None:
        X = X * flip[None, :]
    sd = np.nanstd(X, axis=0)
    w = np.where(sd > 0, 1.0 / np.where(sd > 0, sd, 1.0), 0.0)
    W = np.where(np.isnan(X), 0.0, w[None, :])
    num = np.nansum(np.where(np.isnan(X), 0.0, X) * W, axis=1)
    den = W.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def v_sr(M: np.ndarray, labels: np.ndarray, rho: np.ndarray | None = None, abs_mode: bool = False
         ) -> tuple[float, np.ndarray]:
    """Variance (ddof 1) of the per-day Sharpe of each cluster's representative (its inverse-vol aggregate).

    abs_mode=True flips members that load negatively on the cluster's first principal component before
    aggregating (for clusters held together by |rho|). Returns (variance, per-cluster Sharpes)."""
    srs = []
    for c in np.unique(labels):
        mem = np.where(labels == c)[0]
        flip = None
        if abs_mode and rho is not None and len(mem) > 1:
            w, V = np.linalg.eigh(rho[np.ix_(mem, mem)])
            pc = V[:, -1]
            flip = np.where(pc * np.sign(pc.sum() or 1.0) < 0, -1.0, 1.0)
        srs.append(sharpe_day(cluster_aggregate(M, mem, flip)))
    srs = np.array(srs)
    srs = srs[np.isfinite(srs)]
    return float(np.var(srs, ddof=1)) if len(srs) > 1 else float("nan"), srs


def null_variance(sr: float, T: int, skew: float, kurt: float) -> float:
    """Mertens (2002) / Lo (2002) asymptotic variance of a per-day Sharpe estimate under non-normal returns:
    (1 - skew SR + (kurt - 1) / 4 SR^2) / T, kurt RAW (normal = 3)."""
    return (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr) / T


def t_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Studentised SR per column on its non-NaN rows: sqrt(n) * mean / sd (ddof 0). Returns (t, n)."""
    V = ~np.isnan(X)
    n = V.sum(axis=0).astype(float)
    Z = np.where(V, X, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = Z.sum(axis=0) / n
        var = (Z * Z).sum(axis=0) / n - m * m
        t = np.sqrt(n) * m / np.sqrt(np.clip(var, 0.0, None))
    t = np.where((n > 1) & (var > 1e-300), t, np.nan)
    return t, n


def stationary_index(T: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano (1994) stationary bootstrap index, mean block length `block` (vectorised)."""
    start = rng.random(T) < 1.0 / block
    start[0] = True
    jumps = rng.integers(T, size=T)
    seg = np.cumsum(start) - 1
    seg_start = np.flatnonzero(start)
    offset = np.arange(T) - seg_start[seg]
    return (jumps[seg_start][seg] + offset) % T


def recentre(t_obs: np.ndarray, n_obs: np.ndarray) -> dict[str, np.ndarray]:
    """Hansen (2005) recentring of each trial's null: lower (max(t, 0)), consistent (t, or 0 when
    t < -sqrt(2 log log n)) and upper (t). n is floored at 16 so log log n stays positive."""
    A = np.sqrt(2.0 * np.log(np.log(np.maximum(n_obs, 16.0))))
    t0 = np.nan_to_num(t_obs, nan=0.0)
    return {"l": np.maximum(t0, 0.0), "c": np.where(t0 >= -A, t0, 0.0), "u": t0}


@dataclass
class Boot:
    max_l: np.ndarray       # per rep: max(0, max_k t*_k - g_l) over observed trials and unobserved units
    max_c: np.ndarray
    max_u: np.ndarray
    max_rc: np.ndarray      # g_u maximum, no 0-floor (Reality Check)
    t_obs: np.ndarray
    n_obs: np.ndarray


def bootstrap(U: np.ndarray, n_unobserved: int, reps: int, block: float, seed: int) -> Boot:
    """Shared-draw stationary bootstrap of the universe U (days x trials, NaN = no position).

    Every rep resamples the same day indices for all columns, recomputes each column's t, and stores the maximum
    recentred t (lower / consistent / upper, and the un-floored upper maximum for the Reality Check). Each of the
    n_unobserved trials (trials that were run but whose daily series is not available) enters each rep's maximum
    as an independent standard-normal draw."""
    rng = np.random.default_rng(seed)
    T = U.shape[0]
    t_obs, n_obs = t_stats(U)
    g = recentre(t_obs, n_obs)
    ok = np.isfinite(t_obs)
    out = {k: np.empty(reps) for k in ("l", "c", "u", "rc")}
    for r in range(reps):
        X = U[stationary_index(T, block, rng)]
        ts, _ = t_stats(X)
        z = rng.standard_normal(n_unobserved).max() if n_unobserved else -np.inf
        for k in ("l", "c", "u"):
            v = np.where(ok, ts - g[k], -np.inf)
            out[k][r] = max(0.0, np.nanmax(v), z)
        out["rc"][r] = max(np.nanmax(np.where(ok, ts - g["u"], -np.inf)), z)
    return Boot(out["l"], out["c"], out["u"], out["rc"], t_obs, n_obs)


def pvalues(b: Boot, t_target: float) -> dict[str, float]:
    """Share of bootstrap maxima at or above the target's t: SPA lower / consistent / upper and Reality Check."""
    tt = max(0.0, t_target)
    return {"spa_l": float((b.max_l >= tt).mean()), "spa_c": float((b.max_c >= tt).mean()),
            "spa_u": float((b.max_u >= tt).mean()), "rc": float((b.max_rc >= t_target).mean())}
