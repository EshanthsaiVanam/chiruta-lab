"""Inference helpers: HAC and HC3 standard errors, Holm adjustment, and the
stationary block bootstrap.

Every function is pure (no I/O). The regression helpers reproduce statsmodels'
OLS robust covariances to floating-point precision (the tests check 1e-10), so
a result here can be cross-checked against a reference implementation.

References
----------
- Newey, W. K. & West, K. D. (1987). A simple, positive semi-definite,
  heteroskedasticity and autocorrelation consistent covariance matrix.
  Econometrica 55(3), 703-708.  (Bartlett-kernel HAC.)
- Newey, W. K. & West, K. D. (1994). Automatic lag selection in covariance
  matrix estimation. Review of Economic Studies 61(4), 631-653.
  (The rule-of-thumb lag floor(4 (n/100)^(2/9)).)
- MacKinnon, J. G. & White, H. (1985). Some heteroskedasticity-consistent
  covariance matrix estimators with improved finite sample properties.
  Journal of Econometrics 29(3), 305-325.  (HC3.)
- Holm, S. (1979). A simple sequentially rejective multiple test procedure.
  Scandinavian Journal of Statistics 6(2), 65-70.
- Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap.
  Journal of the American Statistical Association 89(428), 1303-1313.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as _st


@dataclass(frozen=True)
class OLSResult:
    params: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p_two_sided: np.ndarray
    cov: np.ndarray
    n: int
    k: int
    cov_type: str
    lags: int | None = None


def newey_west_lags(n: int) -> int:
    """Newey & West (1994) rule of thumb: floor(4 * (n / 100) ** (2 / 9))."""
    if n < 1:
        raise ValueError("n must be positive")
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def _design(y, X):
    y = np.asarray(y, dtype=float).ravel()
    if X is None:
        X = np.ones((len(y), 1))
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if len(X) != len(y):
        raise ValueError("y and X have different lengths")
    if not (np.isfinite(y).all() and np.isfinite(X).all()):
        raise ValueError("y and X must be finite (drop NaN rows first)")
    n, k = X.shape
    if n <= k:
        raise ValueError(f"need more observations than regressors (n={n}, k={k})")
    return y, X, n, k


def _finish(params, cov, n, k, cov_type, lags=None) -> OLSResult:
    se = np.sqrt(np.diag(cov))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = params / se
    p = 2.0 * _st.norm.sf(np.abs(t))
    return OLSResult(params=params, se=se, t=t, p_two_sided=p, cov=cov,
                     n=n, k=k, cov_type=cov_type, lags=lags)


def ols_hac(y, X=None, lags: int | None = None,
            small_sample: bool = False) -> OLSResult:
    """OLS with a Newey-West (Bartlett kernel) HAC covariance.

    `X=None` regresses on a constant, so `ols_hac(x).t[0]` is the HAC t of the
    mean of `x`. `lags=None` uses `newey_west_lags(n)`. The default matches statsmodels'
    `cov_type="HAC"` (no small-sample factor); `small_sample=True` multiplies
    by n / (n - k), matching `cov_kwds={"use_correction": True}`. p-values use
    the normal distribution (statsmodels' default for robust covariances).
    """
    y, X, n, k = _design(y, X)
    L = newey_west_lags(n) if lags is None else int(lags)
    if L < 0:
        raise ValueError("lags must be >= 0")
    xtx_inv = np.linalg.inv(X.T @ X)
    params = xtx_inv @ (X.T @ y)
    u = X * (y - X @ params)[:, None]          # scores x_t * e_t
    meat = u.T @ u
    for j in range(1, L + 1):
        w = 1.0 - j / (L + 1.0)
        g = u[j:].T @ u[:-j]
        meat += w * (g + g.T)
    cov = xtx_inv @ meat @ xtx_inv
    if small_sample:
        cov *= n / (n - k)
    return _finish(params, cov, n, k, "HAC", L)


def ols_hc3(y, X=None) -> OLSResult:
    """OLS with the HC3 heteroskedasticity-consistent covariance
    (MacKinnon & White 1985): residuals scaled by 1 / (1 - h_tt)."""
    y, X, n, k = _design(y, X)
    xtx_inv = np.linalg.inv(X.T @ X)
    params = xtx_inv @ (X.T @ y)
    e = y - X @ params
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    if np.any(h >= 1.0 - 1e-12):
        raise ValueError("a leverage value is 1; HC3 is undefined")
    w = (e / (1.0 - h)) ** 2
    meat = (X * w[:, None]).T @ X
    cov = xtx_inv @ meat @ xtx_inv
    return _finish(params, cov, n, k, "HC3")


def hac_t(x, lags: int | None = None) -> tuple[float, float, int]:
    """(mean, HAC t of the mean, lags used) for a 1-D series."""
    r = ols_hac(x, None, lags)
    return float(r.params[0]), float(r.t[0]), int(r.lags)


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order.

    adjusted p_(i) = max_{j <= i} min(1, (m - j + 1) * p_(j)), sorted ascending.
    """
    p = np.asarray(pvalues, dtype=float).ravel()
    if p.size == 0:
        return p
    if np.any((p < 0) | (p > 1) | ~np.isfinite(p)):
        raise ValueError("p-values must lie in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="mergesort")
    scaled = (m - np.arange(m)) * p[order]
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))
    out = np.empty(m)
    out[order] = adj_sorted
    return out


def stationary_bootstrap_indices(n: int, mean_block: float,
                                 rng: np.random.Generator) -> np.ndarray:
    """One resample of indices 0..n-1 from the Politis-Romano stationary
    bootstrap: blocks start at uniform positions, have geometric lengths with
    mean `mean_block`, and wrap around the end of the series."""
    if n < 1:
        raise ValueError("n must be positive")
    if mean_block < 1:
        raise ValueError("mean_block must be >= 1")
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    new_block = rng.random(n) < p
    starts = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = starts[t] if new_block[t] else (idx[t - 1] + 1) % n
    return idx


def block_bootstrap(x, stat, n_boot: int, mean_block: float,
                    seed: int) -> np.ndarray:
    """`n_boot` values of `stat(resample)` under the stationary bootstrap."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    return np.array([stat(x[stationary_bootstrap_indices(len(x), mean_block, rng)])
                     for _ in range(int(n_boot))])
