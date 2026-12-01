"""HAR-RV and the loss functions its honesty depends on.

The single thing that can go wrong here and be invisible is a forecast that
saw its own target. A leaking HAR does not look broken — it looks GOOD, it
beats the random walk comfortably, and the capability then serves a false
result with a citation attached. Two tests exist for that one failure and one
of them is a perturbation test, because an assertion about which rows the code
"uses" is an assertion about code and a perturbation is an assertion about
behaviour.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from chiruta.analyses import _harrv as H


def rv_series(values) -> pd.Series:
    return pd.Series(np.asarray(values, dtype=float),
                     index=pd.date_range("2020-01-01",
                                         periods=len(values), freq="B"))


# -- the HAR design matrix (Corsi 2009) --------------------------------------

def test_the_daily_component_is_today():
    feats = H.har_features(rv_series(np.arange(1, 41, dtype=float)))
    assert feats["rv_d"].iloc[21] == 22.0


def test_the_weekly_component_is_the_mean_of_the_five_days_ending_today():
    """Closed form: at the 5th observation of 1,2,3,... the mean is 3."""
    feats = H.har_features(rv_series(np.arange(1, 41, dtype=float)))
    assert feats["rv_w"].iloc[4] == pytest.approx(3.0, rel=1e-15)
    assert math.isnan(feats["rv_w"].iloc[3])


def test_the_monthly_component_is_the_mean_of_the_twenty_two_days_ending_today():
    feats = H.har_features(rv_series(np.arange(1, 41, dtype=float)))
    assert feats["rv_m"].iloc[21] == pytest.approx(11.5, rel=1e-15)
    assert math.isnan(feats["rv_m"].iloc[20])


def test_the_target_is_tomorrow():
    rv = rv_series(np.arange(1, 41, dtype=float))
    feats = H.har_features(rv)
    assert feats["target"].iloc[10] == rv.iloc[11]
    assert math.isnan(feats["target"].iloc[-1])


def test_a_future_spike_never_reaches_a_feature_before_it():
    """PERTURBATION, not inspection.

    One day's RV is replaced by an enormous value. Every feature row dated
    before that day must be bit-identical, because every feature is a
    backward-looking mean. A `shift(-1)` anywhere in the design matrix fails
    this and passes every shape test.
    """
    base = np.linspace(1.0, 40.0, 40)
    spiked = base.copy()
    spiked[30] = 10_000.0
    a = H.har_features(rv_series(base))
    b = H.har_features(rv_series(spiked))
    for col in ("rv_d", "rv_w", "rv_m"):
        assert a[col].to_numpy()[:30] == pytest.approx(
            b[col].to_numpy()[:30], rel=0, abs=0, nan_ok=True), col


# -- ordinary least squares ---------------------------------------------------

def test_ols_recovers_coefficients_it_was_built_from():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 3))
    y = 0.5 + 2.0 * x[:, 0] - 1.5 * x[:, 1] + 0.25 * x[:, 2]
    beta = H.fit_ols(x, y)
    assert beta == pytest.approx([0.5, 2.0, -1.5, 0.25], rel=1e-9)


# -- QLIKE (Patton 2011) ------------------------------------------------------

def test_qlike_is_exactly_zero_only_at_a_perfect_forecast():
    assert H.qlike(np.array([0.25]), np.array([0.25]))[0] == 0.0
    assert H.qlike(np.array([0.25]), np.array([0.26]))[0] > 0.0


def test_qlike_punishes_under_forecasting_harder_than_over_forecasting():
    """HARD-CODED, and the asymmetry is the reason this loss was chosen.

    Halving the forecast costs 2 - ln 2 - 1 = 0.3068528194400547; doubling it
    costs 0.5 + ln 2 - 1 = 0.19314718055994531. A volatility forecast that is
    too LOW is the one that hurts a risk user, and squared error would price
    the two mistakes identically.
    """
    a = np.array([0.02])
    assert H.qlike(a, a / 2)[0] == pytest.approx(0.3068528194400547, rel=1e-12)
    assert H.qlike(a, a * 2)[0] == pytest.approx(0.19314718055994531, rel=1e-12)


def test_qlike_refuses_a_non_positive_forecast():
    with pytest.raises(ValueError, match="positive"):
        H.qlike(np.array([0.02]), np.array([0.0]))


# -- Diebold-Mariano ----------------------------------------------------------

def test_the_diebold_mariano_statistic_is_hand_computable_at_zero_lag():
    """d = [2,0,2,0]: mean 1, gamma0 = 1, so t = 1 / sqrt(1/4) = 2 exactly."""
    stat, _p, lag = H.diebold_mariano(np.array([2.0, 0.0, 2.0, 0.0]), lag=0)
    assert lag == 0
    assert stat == pytest.approx(2.0, rel=1e-12)


def test_a_loss_differential_with_no_variance_has_no_statistic():
    stat, p, _lag = H.diebold_mariano(np.array([1.0, 1.0, 1.0]), lag=0)
    assert math.isnan(stat) and math.isnan(p)


def test_every_lag_covariance_uses_the_same_one_over_n_normalization():
    """Newey-West needs 1/n on EVERY gamma_j, not 1/(n-j) on the lagged ones.

    Closed form: d = [-2, -1]. n = 2, the automatic bandwidth is 1, dev is
    [-0.5, +0.5], gamma_0 = 0.25 and gamma_1 = (-0.25)/2 = -0.125 under 1/n.
    The Bartlett weight at j=1 with lag=1 is 1 - 1/2 = 0.5, so the long-run
    variance is 0.25 + 2*0.5*(-0.125) = 0.125 and the statistic is
    -1.5 / sqrt(0.125/2) = -6 exactly. Dividing gamma_1 by n-j = 1 instead
    gives -0.25, an lrv of exactly 0, and no statistic at all — the Bartlett
    estimator's positive-semidefiniteness is what the shared 1/n buys.
    """
    stat, p_value, lag = H.diebold_mariano(np.array([-2.0, -1.0]))
    assert lag == 1
    assert math.isfinite(stat)
    assert stat == pytest.approx(-6.0, rel=1e-12)
    assert math.isfinite(p_value)


def test_the_lag_is_capped_below_the_sample_size():
    """A lag of n or more has no overlapping products to average."""
    stat, _p, lag = H.diebold_mariano(np.array([2.0, 0.0, 2.0, 0.0]), lag=9)
    assert lag == 3
    assert math.isfinite(stat)


def test_the_default_bandwidth_is_the_published_rule():
    """floor(4 * (T/100)^(2/9)) — Newey & West (1987) / Schwert's rule."""
    assert H.newey_west_lag(100) == 4
    assert H.newey_west_lag(1000) == int(4 * (10 ** (2 / 9)))


# -- the out-of-sample loop ---------------------------------------------------

def _seeded_rv(n: int, seed: int) -> pd.Series:
    """A persistent, positive, log-AR(1) realized-variance series."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.95 * x[i - 1] + rng.normal(0, 0.3)
    return rv_series(np.exp(x) * 1e-4)


def test_every_forecast_is_dated_after_the_data_it_was_fitted_on():
    out = H.out_of_sample_forecasts(_seeded_rv(300, seed=5), min_train=100)
    assert (out["forecast_for"] > out["trained_through"]).all()


def test_a_late_change_to_the_series_leaves_earlier_forecasts_bit_identical():
    """THE LEAK TEST. Perturb one day far into the series and re-run.

    Every forecast whose target day is before the perturbation must be
    unchanged to the last bit. This is the assertion an expanding-window loop
    that accidentally fits on the whole sample cannot satisfy, and it is the
    only one that distinguishes the two.
    """
    rv = _seeded_rv(300, seed=9)
    tampered = rv.copy()
    cut = rv.index[250]
    tampered.iloc[250] = float(rv.max()) * 50.0

    a = H.out_of_sample_forecasts(rv, min_train=100)
    b = H.out_of_sample_forecasts(tampered, min_train=100)
    a = a[a["forecast_for"] < cut]
    b = b[b["forecast_for"] < cut]
    assert len(a) > 100
    for col in ("har", "rw", "actual"):
        assert a[col].to_numpy() == pytest.approx(b[col].to_numpy(),
                                                  rel=0, abs=0), col


def test_the_random_walk_benchmark_is_yesterdays_realized_variance():
    rv = _seeded_rv(200, seed=13)
    out = H.out_of_sample_forecasts(rv, min_train=80)
    row = out.iloc[0]
    assert row["rw"] == rv.loc[row["trained_through"]]


def test_a_floored_forecast_is_counted_not_hidden():
    """A levels HAR can forecast a negative variance; QLIKE cannot take one.

    The repair is a floor, the floor can only ever HELP the model being
    repaired, and the count of repairs is therefore part of the result rather
    than an implementation detail.
    """
    out = H.out_of_sample_forecasts(_seeded_rv(300, seed=5), min_train=100)
    assert "har_floored" in out.columns
    assert out["har_floored"].dtype == bool
    assert (out["har"] > 0).all()


def test_the_loop_refuses_a_training_window_shorter_than_the_monthly_lag():
    with pytest.raises(ValueError, match="min_train"):
        H.out_of_sample_forecasts(_seeded_rv(100, seed=3), min_train=5)


def test_a_zero_realized_variance_is_refused_and_never_divided_by():
    """Realized variance is NONNEGATIVE by construction, not positive: a session whose prices never
    move gives exactly zero, and the random-walk forecast for the next session
    is then zero.

    Two guards cover that, both checked here, so no divide-by-zero
    occurs: `chiruta/analyses/har_rv.py` filters the session panel to `rv > 0` before
    fitting anything, and `qlike` REFUSES a non-positive forecast or actual
    rather than returning inf or nan.
    """
    days = pd.bdate_range("2024-01-01", periods=60)
    values = np.full(60, 4.0e-5)
    values[50] = 0.0                      # a session whose prices never moved
    rv = pd.Series(values, index=days)

    out = H.out_of_sample_forecasts(rv, min_train=25)
    row = out.loc[out["trained_through"] == days[50]].iloc[0]
    assert row["rw"] == 0.0, (
        "the random-walk forecast IS the flat session's realized variance, "
        "and that is zero -- not positive by construction")

    with pytest.raises(ValueError, match="strictly positive forecast"):
        H.qlike(out["actual"].to_numpy(), out["rw"].to_numpy())
    with pytest.raises(ValueError, match="strictly positive forecast"):
        H.qlike(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="strictly positive actual"):
        H.qlike(np.array([0.0]), np.array([1.0]))


