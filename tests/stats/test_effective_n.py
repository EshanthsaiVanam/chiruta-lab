"""effective_n on synthetic data with a planted answer. Each test can fail: a wrong distance, cut or linkage
changes the cluster count; a wrong DSR formula breaks the agreement with chiruta.stats.sharpe; a wrong
recentring or p-value direction flips the SPA results."""
import numpy as np
import pandas as pd
import pytest

from chiruta.stats import sharpe as SH
from chiruta.stats.effective_n import MIN_OVERLAP, dsr, n_eff, spa_test

T = 1000


def _dates(n):
    return pd.bdate_range("2001-01-01", periods=n)


def _planted(groups=5, per=6, noise=0.23, seed=0):
    """groups x per streams; within a group corr ~ 1 / (1 + noise^2) ~ 0.95, across groups ~ 0."""
    rng = np.random.default_rng(seed)
    cols = {}
    for g in range(groups):
        f = rng.normal(0.0, 0.01, T)
        for k in range(per):
            cols[f"g{g}_{k}"] = f + rng.normal(0.0, 0.01 * noise, T)
    return pd.DataFrame(cols, index=_dates(T))


def test_planted_clusters_are_recovered():
    streams = _planted()
    out = n_eff(streams, cut=0.5)
    assert out["n_eff"] == 5 and out["n_clusters"] == 5 and out["n_raw"] == 30
    groups = streams.columns.str.split("_").str[0]
    assert out["labels"].groupby(groups).nunique().eq(1).all()      # each planted group is one cluster
    assert out["labels"].nunique() == 5                               # and no two groups merged


def test_independent_streams_are_all_distinct():
    rng = np.random.default_rng(1)
    streams = pd.DataFrame(rng.normal(0.0, 0.01, (T, 12)), index=_dates(T))
    assert n_eff(streams, cut=0.5)["n_eff"] == 12


def test_a_high_cut_splits_the_planted_groups():
    """At cut 0.99 the ~0.95 within-group correlation no longer joins anything."""
    assert n_eff(_planted(), cut=0.99)["n_eff"] == 30


def test_pairs_without_enough_overlap_are_not_merged():
    rng = np.random.default_rng(2)
    x = rng.normal(0.0, 0.01, T)
    a = pd.Series(x, index=_dates(T))
    b = a.copy()
    a.iloc[600:] = np.nan                              # identical wherever both exist, but they share
    b.iloc[: 600 - (MIN_OVERLAP - 1)] = np.nan         # only MIN_OVERLAP - 1 days
    assert (a.notna() & b.notna()).sum() == MIN_OVERLAP - 1
    assert n_eff(pd.DataFrame({"a": a, "b": b}), cut=0.5)["n_eff"] == 2
    b.iloc[600 - MIN_OVERLAP] = x[600 - MIN_OVERLAP]   # one more common day: now they are one trial
    assert n_eff(pd.DataFrame({"a": a, "b": b}), cut=0.5)["n_eff"] == 1


def test_unobserved_trials_add_clusters():
    out = n_eff(_planted(), cut=0.5, n_unobserved=7)
    assert out["n_eff"] == 12 and out["n_raw"] == 37


def test_null_variance_is_one_over_T_for_zero_skill_normal_streams():
    rng = np.random.default_rng(3)
    streams = pd.DataFrame(rng.normal(0.0, 0.01, (T, 10)), index=_dates(T))
    out = n_eff(streams, cut=0.5)
    assert out["v_sr_null"] == pytest.approx(1.0 / T, rel=0.05)
    assert out["v_sr_empirical"] == pytest.approx(1.0 / T, rel=0.8)   # sampling spread of 10 Sharpes


def test_cut_is_validated():
    with pytest.raises(ValueError):
        n_eff(_planted(), cut=1.0)


@pytest.mark.parametrize("n,v", [(1, 1e-3), (5, 1e-3), (100, 4e-4), (5000, 2e-3)])
def test_dsr_agrees_with_the_generic_deflated_sharpe(n, v):
    rng = np.random.default_rng(4)
    x = rng.standard_t(5, 750) * 0.01 + 0.0012
    ref = SH.deflated_sharpe(x, n, v)
    got = dsr(ref["sharpe"], len(x), ref["skew"], ref["kurtosis"], n, v)
    assert got == pytest.approx(ref["dsr"], abs=1e-14)


def test_dsr_falls_as_trials_grow():
    vals = [dsr(0.08, 750, 0.0, 3.0, n, 1e-3) for n in (1, 10, 100, 1000)]
    assert all(a > b for a, b in zip(vals, vals[1:]))


def _universe(k=20, n=750, seed=5):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0, 0.01, (n, k)), index=_dates(n))


def test_spa_rejects_a_planted_edge():
    U = _universe()
    rng = np.random.default_rng(6)
    strong = pd.Series(rng.normal(0.0015, 0.01, len(U)), index=U.index)     # per-day SR 0.15, t ~ 4
    out = spa_test(strong, U, reps=300, block=5, seed=1)
    assert out["spa_c"] < 0.05 and out["rc"] < 0.05
    assert out["rank"] == 1 and out["of"] == 21 and not out["matched_existing_column"]


def test_spa_does_not_reject_a_zero_edge_series():
    U = _universe()
    rng = np.random.default_rng(7)
    z = rng.normal(0.0, 0.01, len(U))
    z = z - z.mean() + z.std() / np.sqrt(len(z))      # a lucky-looking but ordinary t of exactly +1
    out = spa_test(pd.Series(z, index=U.index), U, reps=300, block=5, seed=1)
    assert out["t"] == pytest.approx(1.0)
    assert out["spa_c"] > 0.2 and out["rc"] > 0.2
    assert out["spa_l"] <= out["spa_c"] <= out["spa_u"]          # Hansen (2005): p_l <= p_c <= p_u


def test_spa_matches_an_existing_column_and_picks_a_block_length():
    U = _universe()
    out = spa_test(U.iloc[:, 3] * 2.0, U, reps=50, seed=1)       # same stream, other scale
    assert out["matched_existing_column"] and out["of"] == 20
    assert out["block"] >= 1.0
