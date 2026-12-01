"""inference.py against statsmodels on synthetic data (tolerance 1e-10).

Each check can fail: a wrong kernel weight, a missing small-sample factor, a
wrong leverage term or a non-monotone Holm step all move the numbers far more
than 1e-10.
"""
import numpy as np
import pytest
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from chiruta.stats.inference import (block_bootstrap, hac_t, holm,
                                     newey_west_lags, ols_hac, ols_hc3,
                                     stationary_bootstrap_indices)

TOL = 1e-10


def _ar1(n, phi, seed, mu=0.0):
    rng = np.random.default_rng(seed)
    e = rng.standard_t(5, n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x + mu


def _regression(seed, n=400):
    rng = np.random.default_rng(seed)
    X = sm.add_constant(np.column_stack([rng.normal(size=n), _ar1(n, 0.5, seed + 1)]))
    hetero = np.exp(0.5 * X[:, 1])
    y = X @ np.array([0.1, 0.5, -0.3]) + hetero * _ar1(n, 0.4, seed + 2)
    return y, X


@pytest.mark.parametrize("lags", [0, 1, 5, 12])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_hac_matches_statsmodels_regression(lags, seed):
    y, X = _regression(seed)
    ref = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    got = ols_hac(y, X, lags=lags)
    np.testing.assert_allclose(got.params, ref.params, rtol=0, atol=TOL)
    np.testing.assert_allclose(got.cov, ref.cov_params(), rtol=TOL, atol=TOL)
    np.testing.assert_allclose(got.t, ref.tvalues, rtol=TOL, atol=TOL)
    np.testing.assert_allclose(got.p_two_sided, ref.pvalues, rtol=1e-8, atol=TOL)


def test_hac_small_sample_factor_matches_statsmodels_use_correction():
    y, X = _regression(15)
    ref = sm.OLS(y, X).fit(cov_type="HAC",
                           cov_kwds={"maxlags": 6, "use_correction": True})
    got = ols_hac(y, X, lags=6, small_sample=True)
    np.testing.assert_allclose(got.cov, ref.cov_params(), rtol=TOL, atol=TOL)
    assert not np.allclose(ols_hac(y, X, lags=6).cov, ref.cov_params(), rtol=TOL)


@pytest.mark.parametrize("seed", [4, 5])
def test_hac_t_of_a_mean_matches_statsmodels(seed):
    x = _ar1(750, 0.3, seed, mu=0.05)
    L = newey_west_lags(len(x))
    ref = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": L})
    mean, t, lags = hac_t(x)
    assert lags == L
    assert abs(mean - ref.params[0]) < TOL
    assert abs(t - ref.tvalues[0]) < TOL


@pytest.mark.parametrize("seed", [6, 7, 8])
def test_hc3_matches_statsmodels(seed):
    y, X = _regression(seed, n=250)
    ref = sm.OLS(y, X).fit(cov_type="HC3")
    got = ols_hc3(y, X)
    np.testing.assert_allclose(got.cov, ref.cov_params(), rtol=TOL, atol=TOL)
    np.testing.assert_allclose(got.t, ref.tvalues, rtol=TOL, atol=TOL)


def test_hac_is_wider_than_iid_on_positively_autocorrelated_data():
    """Can fail if the lag terms are dropped or carry the wrong sign."""
    x = _ar1(2000, 0.6, 9, mu=0.1)
    iid_t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    _, t, _ = hac_t(x, lags=20)
    assert abs(t) < 0.8 * abs(iid_t)


@pytest.mark.parametrize("seed", [10, 11, 12])
def test_holm_matches_statsmodels(seed):
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.uniform(0, 0.02, 4), rng.uniform(0, 1, 16)])
    rng.shuffle(p)
    _, ref, _, _ = multipletests(p, method="holm")
    np.testing.assert_allclose(holm(p), ref, rtol=0, atol=TOL)


def test_holm_rejects_bad_input():
    with pytest.raises(ValueError):
        holm([0.1, 1.2])


def test_newey_west_lag_rule():
    assert newey_west_lags(100) == 4
    assert newey_west_lags(1000) == int(np.floor(4 * 10 ** (2 / 9)))


def test_stationary_bootstrap_mean_block_length_is_as_asked():
    rng = np.random.default_rng(13)
    lengths = []
    for _ in range(200):
        idx = stationary_bootstrap_indices(500, 10.0, rng)
        breaks = np.flatnonzero(np.diff(idx) % 500 != 1)
        lengths.extend(np.diff(np.concatenate(([-1], breaks, [len(idx) - 1]))))
    assert 8.5 < np.mean(lengths) < 11.5


def test_block_bootstrap_sees_dependence_that_iid_resampling_misses():
    """Can fail if the resampler degenerates to iid draws."""
    x = _ar1(1000, 0.7, 14)
    se_block = block_bootstrap(x, np.mean, 400, 25.0, seed=1).std()
    se_iid = block_bootstrap(x, np.mean, 400, 1.0, seed=1).std()
    assert se_block > 1.5 * se_iid
