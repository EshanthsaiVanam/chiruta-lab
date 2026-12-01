"""Variance ratio, efficiency ratio, and the regime labels built from them.

The regime labels are the output other capabilities are invited to condition
on, which makes their lookahead property the load-bearing one: a label that
quietly used the whole sample's distribution to decide what "high volatility"
means would put future information into every downstream condition analysis
that consumed it. That is tested by perturbation, not by reading the code.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from chiruta.analyses import _regime as G


def series(values, start="2020-01-01") -> pd.Series:
    return pd.Series(np.asarray(values, dtype=float),
                     index=pd.date_range(start, periods=len(values), freq="B"))


# -- variance ratio (Lo & MacKinlay 1988) ------------------------------------

def test_the_variance_ratio_of_a_perfect_two_period_reversal_is_zero():
    """CLOSED FORM. Returns alternate +a, -a with an even count, so the drift
    estimate is exactly zero and EVERY overlapping two-period return is
    exactly zero: VR(2) = 0, the extreme mean-reverting case."""
    r = np.tile([0.01, -0.01], 50)
    out = G.variance_ratio(r, 2)
    assert out["vr"] == pytest.approx(0.0, abs=1e-15)


def test_the_variance_ratio_of_a_constant_return_has_no_denominator():
    """A pure trend has zero return variance around its own drift, so the
    ratio is 0/0. NaN, not 1.0 and not a divide-by-zero warning."""
    out = G.variance_ratio(np.full(100, 0.001), 2)
    assert math.isnan(out["vr"]) and math.isnan(out["z_star"])


def test_the_variance_ratio_of_a_seeded_random_walk_sits_near_one():
    """STATISTICAL, seeded, tolerance stated."""
    rng = np.random.default_rng(4)
    out = G.variance_ratio(rng.normal(0, 0.01, 4000), 4)
    assert out["vr"] == pytest.approx(1.0, abs=0.10)
    assert abs(out["z_star"]) < 3.0


def test_a_positively_autocorrelated_series_ratios_above_one():
    """STATISTICAL, seeded: r_t = 0.4 r_{t-1} + e is trending by construction."""
    rng = np.random.default_rng(6)
    e = rng.normal(0, 0.01, 4000)
    r = np.zeros(4000)
    for i in range(1, 4000):
        r[i] = 0.4 * r[i - 1] + e[i]
    out = G.variance_ratio(r, 2)
    assert out["vr"] > 1.2
    assert out["z_star"] > 3.0


def test_a_variance_ratio_needs_at_least_q_returns():
    with pytest.raises(ValueError, match="q"):
        G.variance_ratio(np.array([0.01, -0.01]), 8)


# -- Kaufman efficiency ratio -------------------------------------------------

def test_the_efficiency_ratio_of_a_monotone_path_is_exactly_one():
    er = G.efficiency_ratio(series([1.0, 2.0, 3.0, 4.0, 5.0]), window=4)
    assert er.iloc[4] == 1.0


def test_the_efficiency_ratio_of_a_path_that_returns_to_its_start_is_zero():
    er = G.efficiency_ratio(series([1.0, 2.0, 1.0, 2.0, 1.0]), window=4)
    assert er.iloc[4] == 0.0


def test_the_efficiency_ratio_is_nan_before_its_window_fills():
    er = G.efficiency_ratio(series([1.0, 2.0, 3.0, 4.0, 5.0]), window=4)
    assert er.iloc[:4].isna().all()


def test_a_flat_path_has_no_efficiency_ratio():
    """Zero travel is 0/0 — undefined, not 'perfectly efficient'."""
    er = G.efficiency_ratio(series([2.0] * 6), window=4)
    assert er.iloc[4:].isna().all()


# -- regime labels ------------------------------------------------------------

def _inputs(n: int, seed: int):
    rng = np.random.default_rng(seed)
    rv = series(np.exp(rng.normal(-9, 0.6, n)))
    er = pd.Series(rng.uniform(0, 1, n), index=rv.index)
    return rv, er


def test_every_label_comes_from_the_declared_vocabulary():
    rv, er = _inputs(400, seed=2)
    labels = G.classify_regimes(rv, er, min_history=100)
    allowed = set(G.REGIME_NAMES) | {G.WARMUP}
    assert set(labels["regime"].unique()) <= allowed


def test_the_warm_up_window_is_labelled_and_not_guessed():
    rv, er = _inputs(400, seed=2)
    labels = G.classify_regimes(rv, er, min_history=100)
    assert (labels["regime"].iloc[:99] == G.WARMUP).all()
    assert (labels["regime"].iloc[100:] != G.WARMUP).all()


def test_classifying_a_prefix_gives_the_prefix_of_the_classification():
    """THE LOOKAHEAD TEST, in its strongest form.

    Label the first 250 days ALONE and label all 400; the first 250 labels
    must be identical. Nothing but a strictly backward-looking ranking can
    satisfy this, and it is the same prefix-invariance idiom
    `chiruta.analyses._apply_daily_features` uses to make the frozen data layer's
    causality mechanical rather than reviewed.
    """
    rv, er = _inputs(400, seed=8)
    whole = G.classify_regimes(rv, er, min_history=100)
    prefix = G.classify_regimes(rv.iloc[:250], er.iloc[:250], min_history=100)
    assert prefix["regime"].tolist() == whole["regime"].tolist()[:250]
    assert prefix["rv_rank"].to_numpy() == pytest.approx(
        whole["rv_rank"].to_numpy()[:250], rel=0, abs=0)


def test_a_later_regime_of_volatility_never_relabels_the_earlier_days():
    """THE SAME PROPERTY BY PERTURBATION.

    Multiplying ONE late day by 500 would be VACUOUS: under a whole-sample
    tercile cut that moves every other day's percentile rank by at most
    1/400, so almost no label crosses a boundary and the test would pass
    against exactly the implementation it exists to forbid.

    This test instead replaces the LAST QUARTER of the sample with a far louder regime,
    which is what a real volatility regime change looks like and what
    compresses every earlier day into the bottom of a whole-sample ranking.
    """
    rv, er = _inputs(400, seed=8)
    tampered = rv.copy()
    tampered.iloc[300:] = tampered.iloc[300:] * 1_000.0
    a = G.classify_regimes(rv, er, min_history=100)
    b = G.classify_regimes(tampered, er, min_history=100)
    assert a["regime"].to_numpy()[:300].tolist() == \
        b["regime"].to_numpy()[:300].tolist()


def test_the_conditioning_column_is_the_previous_days_label():
    rv, er = _inputs(400, seed=8)
    labels = G.classify_regimes(rv, er, min_history=100)
    assert labels["regime_prev"].iloc[200] == labels["regime"].iloc[199]
    assert labels["regime_prev"].iloc[0] is None or \
        pd.isna(labels["regime_prev"].iloc[0])


def test_a_rising_volatility_series_ends_in_the_high_volatility_regime():
    """Discrimination: the labels are not merely from the right vocabulary,
    they track the thing they are named after."""
    n = 400
    rv = series(np.exp(np.linspace(-10.0, -7.0, n)))
    er = pd.Series(np.full(n, 0.5), index=rv.index)
    labels = G.classify_regimes(rv, er, min_history=100)
    assert labels["vol_regime"].iloc[-1] == "HIGH_VOL"


def test_a_falling_volatility_series_ends_in_the_low_volatility_regime():
    n = 400
    rv = series(np.exp(np.linspace(-7.0, -10.0, n)))
    er = pd.Series(np.full(n, 0.5), index=rv.index)
    labels = G.classify_regimes(rv, er, min_history=100)
    assert labels["vol_regime"].iloc[-1] == "LOW_VOL"
