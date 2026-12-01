"""Tests for chiruta/analyses/_bootstrap.py: the stationary bootstrap (Politis &
Romano 1994) and the automatic block-length rule (Politis & White 2004,
corrected by Patton, Politis & White 2009), shared by chiruta/analyses/spa_rc.py.
"""
from __future__ import annotations

import numpy as np
import pytest

from chiruta.analyses._bootstrap import (_autocovariances, _flat_top_bandwidth,
                                 _flat_top_window, _negligible_run_start,
                                 politis_white_block_length,
                                 stationary_bootstrap_indices,
                                 stationary_bootstrap_matrix)


# -- flat-top lag window (pure, exact) ----------------------------------------

def test_flat_top_window_known_values():
    x = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, -0.5, -1.0])
    got = _flat_top_window(x)
    expected = np.array([1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 1.0, 0.0])
    assert got == pytest.approx(expected, abs=1e-12)


# -- stationary_bootstrap_indices ---------------------------------------------

def test_indices_shape_and_range():
    rng = np.random.default_rng(1)
    idx = stationary_bootstrap_indices(37, 5.0, rng)
    assert idx.shape == (37,)
    assert idx.min() >= 0
    assert idx.max() < 37


def test_mean_block_len_one_is_effectively_iid():
    """p=1/mean_block_len=1: rng.random() in [0,1) is always < 1.0, so every
    step restarts (deterministically, by construction) — the resample is the
    ordinary iid bootstrap. A 'continuation' (idx[t] == (idx[t-1]+1) % n) can
    then only happen by the coincidence of a fresh uniform draw landing on
    that value, which happens with probability ~1/n."""
    rng = np.random.default_rng(7)
    n = 4000
    idx = stationary_bootstrap_indices(n, 1.0, rng)
    continuations = np.mean(idx[1:] == (idx[:-1] + 1) % n)
    assert continuations < 5.0 / n  # generous multiple of the 1/n coincidence rate


def test_larger_block_length_gives_longer_runs():
    def mean_run_length(idx: np.ndarray, n: int) -> float:
        cont = idx[1:] == (idx[:-1] + 1) % n
        runs, current = [], 1
        for c in cont:
            if c:
                current += 1
            else:
                runs.append(current)
                current = 1
        runs.append(current)
        return float(np.mean(runs))

    n = 3000
    short = stationary_bootstrap_indices(n, 1.0, np.random.default_rng(3))
    long_ = stationary_bootstrap_indices(n, 25.0, np.random.default_rng(3))
    assert mean_run_length(long_, n) > mean_run_length(short, n) * 3


def test_stationary_bootstrap_matrix_shape():
    rng = np.random.default_rng(11)
    mat = stationary_bootstrap_matrix(50, 8.0, 6, rng)
    assert mat.shape == (6, 50)
    assert mat.min() >= 0 and mat.max() < 50


def test_indices_rejects_n_below_one():
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(0, 5.0, np.random.default_rng(0))


# -- politis_white_block_length ------------------------------------------------

def test_block_length_needs_at_least_ten_observations():
    with pytest.raises(ValueError, match="10"):
        politis_white_block_length(np.arange(5, dtype=float))


def test_block_length_constant_series_returns_the_floor():
    assert politis_white_block_length(np.full(200, 3.0)) == pytest.approx(1.0)


def test_block_length_is_larger_for_strongly_autocorrelated_series():
    """A white-noise series and an AR(1) series with rho=0.9 built from the
    SAME innovations: the AR(1) series' optimal block length must come out
    larger, because there is real persistence a block bootstrap must
    preserve."""
    rng = np.random.default_rng(21)
    n = 2000
    eps = rng.standard_normal(n)
    white = eps.copy()
    ar1 = np.empty(n)
    ar1[0] = eps[0]
    for t in range(1, n):
        ar1[t] = 0.9 * ar1[t - 1] + eps[t]
    b_white = politis_white_block_length(white)
    b_ar1 = politis_white_block_length(ar1)
    assert b_ar1 > b_white * 2


def test_block_length_never_exceeds_the_clamp():
    rng = np.random.default_rng(5)
    n = 500
    eps = rng.standard_normal(n)
    ar1 = np.empty(n)
    ar1[0] = eps[0]
    for t in range(1, n):
        ar1[t] = 0.97 * ar1[t - 1] + eps[t]
    b = politis_white_block_length(ar1, max_block_frac=0.5)
    assert 1.0 <= b <= 0.5 * n


# -- Politis-White selector: scan, bandwidth and clamp -------------------------
#
# Three properties of one selector, each pinned with its own literal. The AR(1)
# helper below builds fixed seeded series, so these numbers are independent
# hand-checked values and not a restatement of whatever the code happens to do.

def _ar1(seed: int, n: int, phi: float, x0_scale: float) -> np.ndarray:
    z = np.random.default_rng(seed).normal(size=n)
    x = np.empty(n)
    x[0] = z[0] / x0_scale
    for t in range(1, n):
        x[t] = phi * x[t - 1] + z[t]
    return x


def test_negligible_run_scan_reaches_the_last_admissible_window():
    """The scan must reach the last admissible window: a run that begins at
    the last admissible lag must be found rather than falling back to m_max.
    For this n=50 series the run begins at lag 9."""
    x = _ar1(90, 50, 0.75, np.sqrt(1 - 0.75 ** 2))
    gammas = _autocovariances(x, 13)
    band = 2.0 * np.sqrt(np.log10(50) / 50)
    assert _negligible_run_start(gammas / gammas[0], 5, band, 13) == 9


def test_bandwidth_is_twice_the_detected_cutoff():
    """Politis & White take M = 2*m_hat, where m_hat is
    the last SIGNIFICANT lag -- one below the start of the negligible run.
    For this n=200 series: run starts at lag 5, so m_hat=4 and M=8."""
    x = _ar1(12345, 200, 0.7, 1 - 0.7)
    gammas = _autocovariances(x, 20)
    band = 2.0 * np.sqrt(np.log10(200) / 200)
    assert _negligible_run_start(gammas / gammas[0], 5, band, 20) == 5
    assert _flat_top_bandwidth(gammas / gammas[0], 5, band, 20) == 8


def test_block_length_matches_the_corrected_selector_on_the_reviewers_series():
    """The bandwidth rule, end to end: 9.474050 for M=8."""
    x = _ar1(12345, 200, 0.7, 1 - 0.7)
    assert politis_white_block_length(x) == pytest.approx(9.474050, abs=5e-7)


def test_the_bandwidth_cap_holds_when_twice_m_hat_would_exceed_m_max():
    """The scan, end to end. m_hat is FOUND (8) rather than fallen back to,
    but 2*8=16 exceeds m_max=13, so M caps at 13 and the block length
    coincides with the fallback value. This series cannot show the scan in
    the final value, which is why the scan itself is asserted above."""
    x = _ar1(90, 50, 0.75, np.sqrt(1 - 0.75 ** 2))
    assert politis_white_block_length(x) == pytest.approx(9.376688, abs=5e-7)


def test_upper_clamp_is_floor_of_the_fraction_not_the_raw_fraction():
    """With an odd n the clamp is floor(n/2), as the docstring says: 12.0,
    not the raw 12.5."""
    x = _ar1(29, 25, 0.99, 1 - 0.99)
    assert politis_white_block_length(x) == 12.0


# -- m_hat floored BEFORE doubling, and the docstring's clamp claim ----------

def test_flat_top_bandwidth_floors_m_hat_at_one_before_doubling():
    """Flooring the DOUBLED value (`max(2 * m_hat, 1)`) would return M=1 for
    a negligible run starting at lag 1 (m_hat would be 0) instead of the
    specified M=2. Fixture: rhos=[1,0,0,0,0,0,...], k_n=5, band=0.1,
    m_max=10 -- the run starts at lag 1, so m_hat must floor to 1 and
    M = 2*1 = 2."""
    rhos = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert _negligible_run_start(rhos, 5, 0.1, 10) == 1
    assert _flat_top_bandwidth(rhos, 5, 0.1, 10) == 2


def test_the_docstring_states_the_floored_upper_clamp():
    """`politis_white_block_length`'s own docstring must state the floored
    clamp, not the raw fraction (`max_block_frac * n`). The docstring is the
    producer of the claim a reader checks against; it must say what the code
    does."""
    doc = politis_white_block_length.__doc__
    assert "floor(max_block_frac * n)" in doc
    assert "max_block_frac * n`" not in doc
