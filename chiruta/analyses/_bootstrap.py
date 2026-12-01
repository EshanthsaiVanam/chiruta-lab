"""Stationary bootstrap (Politis & Romano 1994, JASA 89(428)) with the
automatic block-length rule of Politis & White (2004, Econometric Reviews
23(1)), corrected by Patton, Politis & White (2009, Econometric Reviews
28(4)). Underscore prefix: not auto-registered by `chiruta.analyses.discover()`
— a shared numerical primitive, like `_trials.py`, not a capability.

Built for `chiruta/analyses/spa_rc.py` (Hansen's SPA test and White's Reality
Check) and written generically enough for any future bootstrap-based
capability to reuse rather than re-derive a block-length rule of its own.

NATIVE, NO EXTERNAL CODE. The formulas below were read from the papers'
DOI/journal pages and their author-hosted PDFs; the block-
length formulas specifically were cross-checked against the algorithm
description published in the documentation of the widely-used open-source
`arch` Python package's `arch.bootstrap.optimal_block_length`
(https://arch.readthedocs.io/en/latest/bootstrap/generated/arch.bootstrap.optimal_block_length.html),
which states it implements "Politis and White (2004) ... corrected in
Patton, Politis and White (2009)" — consulted as DOCUMENTATION of the
published method to verify the formula transcribed here, not as a code
source; nothing from that package is imported, vendored or copied.

THE FLAT-TOP LAG WINDOW, `_flat_top_window`. `h(x) = min(1, 2(1-|x|))`,
clipped at 0 for `|x| > 1`: flat at 1 for `|x| <= 1/2`, linearly tapered to 0
over `1/2 < |x| <= 1`. Politis & White choose a flat-top rather than, say,
the Bartlett window specifically so the window does not damp the low-order
autocovariances that dominate `g_hat`/`G_hat` below — a damped window would
systematically under-estimate the long-run variance.

THE BANDWIDTH `M`. Two steps, and they must not be conflated. FIRST find
`m_hat`, the last lag that is
still SIGNIFICANT: scan for the smallest lag at which `k_n` CONSECUTIVE
sample autocorrelations fall inside a shrinking band `+/- 2*sqrt(log10(n)/n)`
— that lag STARTS the negligible run, so `m_hat` is one below it — with
`k_n = max(5, round(log10(n)))`. The scan must reach the LAST admissible
window (`m_max + 1 - k_n`); stopping a window short silently discards a real
run and falls back to `m_max`. THEN take `M = 2*m_hat`, which is Politis &
White's own recommendation ("after identifying m_hat on the correlogram, the
recommendation is to just take M = 2 m_hat"), capped at
`M_max = ceil(sqrt(n)) + k_n` because no autocovariance beyond `M_max` was
estimated. A data-driven rule, so nothing is hand-tuned per series.

THE BLOCK LENGTH. `b_opt = (g_hat^2 * n / G_hat^2) ^ (1/3)` for the
STATIONARY bootstrap specifically (the published constant `c_i` in
`b_opt_i = (2*g_hat^2*n/d_i)^(1/3)`, `d_i = c_i*G_hat^2`, is `c_i=2` for the
stationary bootstrap and `c_i=4/3` for the circular block bootstrap; only
the stationary-bootstrap form is implemented here because `spa_rc` uses only
the stationary bootstrap). Clamped to `[1, floor(n/2)]`: below 1 a "block"
is not a block, and at or above `n/2` the stationary bootstrap's own
resampled series would be dominated by a single wrap-around block, which the
papers do not analyse.

`politis_white_block_length` is computed PER TRIAL COLUMN and `spa_rc.py`
takes the MAX across the trial panel — a conservative, documented choice:
a longer shared block length preserves MORE of every column's serial
dependence than the shortest column's own optimum would, at the cost of a
coarser resample: the papers derive `b_opt` for a SINGLE series and give no
rule for combining several into one shared block length for a joint
(panel) resample, which SPA/RC require (every trial must be resampled at
the SAME time indices in a given bootstrap draw, or the cross-trial
comparison the tests are built on is broken).

STATIONARY BOOTSTRAP RESAMPLING, `stationary_bootstrap_indices`. Politis &
Romano's own construction (1994, section 2): start at a uniform random
index; at each step, with probability `p = 1/mean_block_len` jump to a
fresh uniform random index, otherwise continue at the next index (wrapping
past `n-1` back to `0` — the "stationary" property is exactly this circular
wrap, which is what makes the resampled series stationary in expectation
where the plain, non-wrapping block bootstrap is not). `mean_block_len=1`
degenerates to the ordinary iid bootstrap (every step restarts), which a
test below pins directly.
"""
from __future__ import annotations

import numpy as np

#: Politis & White's `k_n`: the number of CONSECUTIVE autocorrelations that
#: must fall inside the band before `m` is accepted.
def _k_n(n: int) -> int:
    return max(5, int(round(np.log10(n))))


def _flat_top_window(x: np.ndarray) -> np.ndarray:
    """`h(x) = min(1, 2(1-|x|))`, clipped at 0 — flat at 1 for `|x|<=1/2`,
    linear taper to 0 over `1/2 < |x| <= 1`, 0 beyond."""
    return np.clip(np.minimum(1.0, 2.0 * (1.0 - np.abs(x))), 0.0, None)


def _autocovariances(x: np.ndarray, max_lag: int) -> np.ndarray:
    """`gamma_hat[k] = n^-1 * sum_{t=k+1}^{n} (x_t - xbar)(x_{t-k} - xbar)`
    for `k = 0..max_lag`. Population-denominator (`/n`, not `/(n-k)`), the
    convention the block-length papers use throughout."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    xc = x - x.mean()
    out = np.empty(max_lag + 1, dtype=float)
    for k in range(max_lag + 1):
        out[k] = float(np.sum(xc[k:] * xc[: n - k]) / n) if n > k else 0.0
    return out


def _negligible_run_start(rhos: np.ndarray, k_n: int, band: float,
                          m_max: int) -> int | None:
    """The smallest lag that STARTS a run of `k_n` consecutive negligible
    autocorrelations, or None if no such run exists within `m_max`.

    The upper bound is `m_max + 1 - k_n`, the last lag at which a full `k_n`
    window still fits inside `rhos` (which is indexed 0..m_max). Stopping at
    `m_max - k_n`, one window short, would make a run beginning at exactly
    the last admissible lag invisible and the caller would fall back to
    `m_max` — e.g. an n=50 series whose run starts at lag 9 with a last
    admissible start of 9.
    """
    for cand in range(1, m_max + 2 - k_n):
        window = rhos[cand:cand + k_n]
        if len(window) == k_n and np.all(np.abs(window) < band):
            return cand
    return None


def _flat_top_bandwidth(rhos: np.ndarray, k_n: int, band: float,
                        m_max: int) -> int:
    """Politis & White's `M = 2*m_hat`, capped at `m_max`.

    `m_hat` is the last SIGNIFICANT lag, which is one BELOW the start of the
    negligible run — not the run's start itself. Using the run's start
    directly as the bandwidth both mislabels `m_hat` and skips the doubling;
    on a 200-point AR(1) with run start 5, `m_hat = 4` and `M = 8`, not 5.

    Capped at `m_max` because `_autocovariances` estimated nothing beyond it;
    a window wider than the data behind it would read zeros as information.

    `m_hat` ITSELF IS FLOORED AT 1, BEFORE DOUBLING. Flooring `2 * m_hat`
    after doubling (`max(2 * m_hat, 1)`) would let a run starting at lag 1
    give `m_hat = 0` and `M = 1` — not the `M = 2` the selector specifies
    for the smallest possible `m_hat`. `m_hat` is a lag count; it is floored
    like one, and `M = 2 * m_hat` is computed from the floored value.
    """
    start = _negligible_run_start(rhos, k_n, band, m_max)
    m_hat = m_max if start is None else max(start - 1, 1)
    return int(min(2 * m_hat, m_max))


def politis_white_block_length(x, min_block: float = 1.0,
                               max_block_frac: float = 0.5) -> float:
    """The stationary-bootstrap optimal mean block length for one series.

    See the module docstring for the formula and its provenance. Returns a
    float (the stationary bootstrap's block length is a MEAN, not an
    integer count of bars) clamped to `[min_block, floor(max_block_frac * n)]`
    — the upper bound is floored, not the raw fraction.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 10:
        raise ValueError(
            f"politis_white_block_length needs at least 10 observations to "
            f"estimate a bandwidth, got {n}")
    k_n = _k_n(n)
    m_max = int(np.ceil(np.sqrt(n))) + k_n
    m_max = min(m_max, n - 1)
    gammas = _autocovariances(x, m_max)
    gamma0 = gammas[0]
    if gamma0 <= 0:
        # A perfectly constant series: no dispersion to estimate dependence
        # from. Same stance as chiruta.engine.metrics on a zero-sd series (return the
        # floor rather than raise): a flat series needs no block structure.
        return float(min_block)
    band = 2.0 * np.sqrt(np.log10(n) / n)
    rhos = gammas / gamma0
    m = _flat_top_bandwidth(rhos, k_n, band, m_max)
    ks = np.arange(-m, m + 1)
    lag = np.abs(ks)
    gk = gammas[lag]  # gamma_{-k} == gamma_k (real-valued autocovariance)
    w = _flat_top_window(ks / m)
    g_big = float(np.sum(w * gk))          # "G_hat": flat-top long-run variance
    g_small = float(np.sum(w * lag * gk))  # "g_hat": first-derivative-weighted sum
    if g_big <= 0:
        return float(min_block)
    b = (g_small ** 2 / g_big ** 2 * n) ** (1.0 / 3.0)
    # FLOOR, not the raw fraction: the docstring above says the clamp is
    # `[1, floor(n/2)]`, and with an odd n the unfloored form admitted n/2 --
    # 12.5 on a 25-point series.
    upper = float(np.floor(max_block_frac * n))
    return float(np.clip(b, min_block, max(min_block, upper)))


def stationary_bootstrap_indices(n: int, mean_block_len: float,
                                 rng: np.random.Generator) -> np.ndarray:
    """One stationary-bootstrap resample of the time indices `0..n-1`
    (Politis & Romano 1994, section 2). `mean_block_len=1` degenerates to
    the ordinary iid bootstrap (a fresh uniform draw every step)."""
    if n < 1:
        raise ValueError("stationary_bootstrap_indices needs n >= 1")
    p = 1.0 / max(float(mean_block_len), 1.0)
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(0, n)
    restarts = rng.random(n) < p
    for t in range(1, n):
        idx[t] = rng.integers(0, n) if restarts[t] else (idx[t - 1] + 1) % n
    return idx


def stationary_bootstrap_matrix(n: int, mean_block_len: float,
                                n_reps: int,
                                rng: np.random.Generator) -> np.ndarray:
    """`n_reps` independent stationary-bootstrap resamples, stacked
    `(n_reps, n)`. Every row is one full-panel resample: `spa_rc.py` applies
    the SAME row to every trial column so the cross-trial comparison the
    tests are built on survives the resample."""
    return np.array([stationary_bootstrap_indices(n, mean_block_len, rng)
                     for _ in range(n_reps)])
