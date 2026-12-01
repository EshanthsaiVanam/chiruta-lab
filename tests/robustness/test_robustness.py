"""Decay, robustness and kill bands on synthetic data only.

Every test plants a known effect (or plants none) and checks the tool finds
exactly that: plant decay -> detected; plant a break -> found near where it
was planted; a healthy stream -> no break, no decay, and a kill band that
fires no more often than its calibrated false-fire rate.
"""
from functools import partial

import numpy as np
import pandas as pd
import pytest

from chiruta.robustness import (breaks, calibration, consistency, decay, edge,
                                haircut, kill_bands as KB, power, shrinkage)


def _noise(n, mean=0.0, sd=1.0, seed=0):
    return np.random.default_rng(seed).normal(mean, sd, n)


# -- edge over time ---------------------------------------------------------------------------------------------------
def test_yearly_edge_locates_the_years_that_carry_the_edge():
    idx = pd.bdate_range("2015-01-01", "2020-12-31")
    x = _noise(len(idx), 0.0, 1.0, seed=1)
    good = (idx.year == 2017) | (idx.year == 2018)
    x[good] += 0.45
    t = edge.yearly_edge(pd.Series(x, index=idx))["hac_t"]
    assert t.loc[2017] > 3 and t.loc[2018] > 3
    assert all(abs(t.loc[y]) < 3 for y in (2015, 2016, 2019, 2020))


def test_rolling_edge_falls_after_planted_decay():
    x = np.r_[_noise(500, 0.3, 1, 2), _noise(500, 0.0, 1, 3)]
    r = edge.rolling_edge(pd.Series(x), window=250, step=50)
    assert r["hac_t"].iloc[0] > 3 and abs(r["hac_t"].iloc[-1]) < 3


# -- breaks -----------------------------------------------------------------------------------------------------------
def test_chow_finds_a_planted_break_and_not_a_fake_one():
    x = np.r_[_noise(300, 0.4, 1, 4), _noise(300, 0.0, 1, 5)]
    assert breaks.chow_test(x, 300)["p_hac_wald"] < 1e-3
    assert breaks.chow_test(_noise(600, 0.2, 1, 6), 300)["p_hac_wald"] > 0.01


def test_sup_wald_locates_an_unknown_break():
    x = np.r_[_noise(240, 0.5, 1, 7), _noise(160, -0.1, 1, 8)]
    r = breaks.sup_wald(x, n_sims=200, seed=1)
    assert abs(r["break_index"] - 240) <= 20
    assert r["sup_F"] > breaks.QLR_CRITICAL_Q1[0.01] and r["p_simulated"] < 0.01


def test_sup_wald_false_positive_rate_is_near_nominal():
    rej = sum(breaks.sup_wald(_noise(400, 0.1, 1, s))["sup_F"] > breaks.QLR_CRITICAL_Q1[0.05]
              for s in range(300))
    assert 0.02 <= rej / 300 <= 0.10


def test_bai_perron_finds_two_planted_breaks_and_none_in_noise():
    x = np.r_[_noise(200, 0.0, 1, 9), _noise(200, 1.0, 1, 10), _noise(200, -0.5, 1, 11)]
    r = breaks.bai_perron_mean(x)
    assert r["n_breaks"] == 2
    assert abs(r["breaks"][0] - 200) <= 15 and abs(r["breaks"][1] - 400) <= 15
    assert breaks.bai_perron_mean(_noise(600, 0.2, 1, 12))["n_breaks"] == 0


# -- decay curve ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape,expected", [("flat", "flat"), ("fade", "fade"), ("cliff", "cliff")])
def test_decay_shape_is_recovered(shape, expected):
    n = 1500
    t = np.linspace(0, 1, n)
    mean = {"flat": np.full(n, 0.2), "fade": 0.5 - 0.6 * t,
            "cliff": np.where(t < 0.6, 0.4, -0.05)}[shape]
    assert decay.fit_decay(mean + _noise(n, 0, 1, 13))["model"] == expected


def test_floor_test_separates_a_live_edge_from_a_dead_one():
    alive = _noise(1000, 0.25, 1, 14)
    dead = np.r_[_noise(500, 0.25, 1, 15), _noise(500, 0.0, 1, 16)]
    assert decay.floor_test(alive, floor=0.0, recent=300)["p_one_sided"] < 0.01
    assert decay.floor_test(dead, floor=0.0, recent=300)["p_one_sided"] > 0.05


# -- consistency ------------------------------------------------------------------------------------------------------
def test_ks_and_binomial_and_runs():
    a, b = _noise(800, 0, 1, 17), _noise(800, 0, 1, 18)
    assert consistency.ks_two_periods(a, b)["p_value"] > 0.05
    assert consistency.ks_two_periods(a, b + 0.4)["p_value"] < 1e-4
    wins = np.where(np.random.default_rng(19).random(1000) < 0.6, 1.0, -1.0)
    assert consistency.win_rate_test(wins, 0.5)["p_value"] < 1e-6
    assert consistency.win_rate_test(wins, 0.6)["p_value"] > 0.05
    rng = np.random.default_rng(20)
    streaky = np.repeat(rng.choice([-1.0, 1.0], 100), 8)            # long win/loss streaks
    assert consistency.runs_test(streaky)["z"] < -5
    assert consistency.runs_test(_noise(800, 0, 1, 21))["p_two_sided"] > 0.05


def test_clustered_losses_make_the_drawdown_extreme_against_an_iid_bootstrap():
    x = _noise(1000, 0.05, 1, 22)
    clustered = np.r_[x[:500], np.sort(x[500:700]), x[700:]]         # bunch 200 results, losers first
    r = consistency.drawdown_vs_bootstrap(clustered, mean_block=1.0, n_boot=400, seed=1)
    assert r["p_value"] < 0.01
    assert consistency.drawdown_vs_bootstrap(x, 1.0, 400, seed=1)["p_value"] > 0.05


# -- shrinkage and haircut --------------------------------------------------------------------------------------------
def test_skeptical_prior_and_shrinkage_behave_as_the_algebra_says():
    sd = shrinkage.skeptical_prior_sd(0.1)
    from scipy import stats
    assert stats.norm.sf(0.1, 0, sd) == pytest.approx(0.05)
    x = _noise(500, 0.08, 1, 23)
    r = shrinkage.shrink(x, prior_sd=sd)
    assert 0 < r["posterior_mean"] < r["observed_mean"]
    big = shrinkage.shrink(_noise(200_000, 0.08, 1, 24), prior_sd=sd)
    assert big["posterior_mean"] == pytest.approx(big["observed_mean"], rel=0.02)
    tiny = shrinkage.shrink(x, prior_sd=1e-6)
    assert abs(tiny["posterior_mean"]) < 1e-4


def test_haircut_is_a_mean_shift_on_gross_not_a_scaling():
    g = _noise(400, 0.3, 1, 25)
    r = haircut.apply_haircut(g, cost=0.05, h=0.5)
    assert r["gross_mean_after"] == pytest.approx(0.5 * g.mean())
    assert r["gross_shifted"].std() == pytest.approx(g.std())          # scaling would halve it
    assert r["net_mean_after"] == pytest.approx(0.5 * g.mean() - 0.05)  # costs not haircut
    h0 = haircut.breakeven_haircut(g, 0.05)
    assert haircut.apply_haircut(g, 0.05, h0)["net_mean_after"] == pytest.approx(0.0, abs=1e-12)


# -- power ------------------------------------------------------------------------------------------------------------
def test_power_formula_matches_simulation():
    rng = np.random.default_rng(26)
    hits = 0
    for _ in range(2000):
        a, b = rng.normal(0.2, 1, 200), rng.normal(0.0, 1, 200)
        z = (b.mean() - a.mean()) / np.sqrt(1 / 200 + 1 / 200)
        hits += z < -1.6448536269514722
    assert hits / 2000 == pytest.approx(power.power_mean_drop(200, 200, 1.0, 0.2, 0.05), abs=0.03)


def test_no_decay_claim_refuses_when_underpowered():
    short = _noise(60, 0.2, 1, 27)
    assert power.no_decay_claim(short, 30, delta=0.2, alpha=0.05)["verdict"].startswith("UNDERPOWERED")
    long = _noise(8000, 0.2, 1, 28)
    assert power.no_decay_claim(long, 4000, delta=0.2, alpha=0.05)["verdict"].startswith("no decay")
    drop = np.r_[_noise(1000, 0.3, 1, 29), _noise(1000, 0.0, 1, 30)]
    assert power.no_decay_claim(drop, 1000, delta=0.2, alpha=0.05)["significant_drop"]


# -- kill bands + calibration -----------------------------------------------------------------------------------------
EDGE, SD, HORIZON = 0.1, 1.0, 250


def _healthy(rng):
    return rng.normal(EDGE, SD, HORIZON)


def _decayed(rng):
    onset = 100
    return np.r_[rng.normal(EDGE, SD, onset), rng.normal(-0.4, SD, HORIZON - onset)], onset


RULES = {
    "cusum": partial(KB.cusum_lower, target_mean=EDGE, sd=SD),
    "rolling": partial(KB.fire_rolling_expectancy,
                       band=KB.rolling_expectancy_band(_noise(3000, EDGE, SD, 31), window=50,
                                                       alpha=0.005, n_boot=4000, seed=1)),
    "drawdown": partial(KB.fire_drawdown,
                        band=KB.drawdown_band(_noise(3000, EDGE, SD, 32), HORIZON, q=0.95,
                                              n_boot=1500, seed=2)),
}


@pytest.mark.parametrize("name", sorted(RULES))
def test_healthy_stream_does_not_trip_beyond_the_calibrated_false_fire_rate(name):
    rule = RULES[name]
    stated = calibration.false_fire_rate(rule, _healthy, n_sims=400, seed=100)
    fresh = calibration.false_fire_rate(rule, _healthy, n_sims=400, seed=200)
    assert fresh["false_fire_rate"] <= stated["false_fire_rate"] + 3 * max(stated["se"], 0.01)


@pytest.mark.parametrize("name", sorted(RULES))
def test_planted_decay_is_detected_and_faster_than_chance(name):
    rule = RULES[name]
    healthy = calibration.false_fire_rate(rule, _healthy, n_sims=300, seed=300)["false_fire_rate"]
    det = calibration.detection_delay(rule, _decayed, n_sims=300, seed=400)
    assert det["p_detect"] > max(0.6, healthy + 0.3)
    assert det["median_delay"] < HORIZON - 100


def test_sprt_error_rates_respect_walds_bounds():
    alpha, beta = 0.05, 0.10
    run = partial(KB.sprt, mu0=EDGE, mu1=-0.2, sd=SD, alpha=alpha, beta=beta)
    rng = np.random.default_rng(33)
    false_decayed = np.mean([run(rng.normal(EDGE, SD, 2000))["decision"] == "decayed" for _ in range(500)])
    missed = np.mean([run(rng.normal(-0.2, SD, 2000))["decision"] == "healthy" for _ in range(500)])
    assert false_decayed <= alpha / (1 - beta) + 0.03
    assert missed <= beta / (1 - alpha) + 0.03
