"""Book construction: every check plants a known structure and must find it."""
import numpy as np
import pandas as pd
import pytest

from chiruta.book import accounts, caps, diagnostics as D, ev_sweep, sizing, weights as W
from chiruta.propfirm import rules as R
from chiruta.stats.sharpe import deflated_sharpe, moments, probabilistic_sharpe, sharpe


# -- sizing -----------------------------------------------------------------------------------------------------------
def test_worst_point_sizing_hits_its_quantile():
    rng = np.random.default_rng(0)
    mae = np.abs(rng.standard_t(3, 2000)) * 0.004
    frac = sizing.notional_fraction(mae, q=0.95, budget=0.005)
    breach = sizing.realised_worst_point_breaches(mae, frac, 0.005)
    assert 0.03 < breach <= 0.05 + 1e-12
    # a fatter tail must get a smaller position
    assert sizing.notional_fraction(mae * 2, 0.95, 0.005) == pytest.approx(frac / 2)


def test_size_units_rounds_down_and_caps_leverage():
    u = sizing.size_units(100_000, 50.0, [0.01, 0.02, 0.05], q=0.5, budget=0.01, lot=10)
    assert u == 1000.0                      # 0.01 / 0.02 = 0.5 notional -> 50,000 / 50
    assert sizing.size_units(100_000, 50.0, [0.0001], 0.5, 0.01, max_leverage=2.0) == 4000.0


# -- weights ----------------------------------------------------------------------------------------------------------
def test_handcraft_splits_equally_at_each_level():
    w = W.handcraft({"g1": ["a", "b"], "g2": {"x": ["c"], "y": ["d", "e"]}})
    assert w == pytest.approx({"a": .25, "b": .25, "c": .25, "d": .125, "e": .125})


def test_diversification_multiplier_known_cases():
    names = list("abcd")
    w = {n: 0.25 for n in names}
    ident = pd.DataFrame(np.eye(4), index=names, columns=names)
    ones = pd.DataFrame(np.ones((4, 4)), index=names, columns=names)
    assert W.diversification_multiplier(w, ident) == pytest.approx(2.0)
    assert W.diversification_multiplier(w, ones) == pytest.approx(1.0)
    neg = ident.copy()
    neg.loc["a", "b"] = neg.loc["b", "a"] = -0.9
    assert W.diversification_multiplier(w, neg) == pytest.approx(2.0)   # negatives floored
    ten = [str(i) for i in range(10)]
    assert W.diversification_multiplier({n: .1 for n in ten},
                                        pd.DataFrame(np.eye(10), index=ten, columns=ten)) == 2.5


def test_erc_equalises_risk_contributions():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(500, 4)) @ rng.normal(size=(4, 4))
    cov = pd.DataFrame(np.cov(a.T), index=list("abcd"), columns=list("abcd"))
    w = W.erc_weights(cov)
    rc = W.risk_contributions(w, cov)
    assert max(rc.values()) - min(rc.values()) < 1e-8
    diag = pd.DataFrame(np.diag([1.0, 4.0]), index=["p", "q"], columns=["p", "q"])
    assert W.erc_weights(diag) == pytest.approx(W.equal_risk({"p": 1.0, "q": 2.0}))


def test_erc_sleeves_refuse_thin_overlap():
    df = pd.DataFrame({"a": [1, 2, np.nan, 4.0], "b": [np.nan, 1, 2, 3.0]})
    with pytest.raises(ValueError):
        W.erc_sleeves(df, {"s": ["a", "b"]}, min_overlap=5)


# -- caps -------------------------------------------------------------------------------------------------------------
def test_group_caps_hold_and_redistribute():
    w = {"a": .4, "b": .3, "c": .2, "d": .1}
    g = {"a": "eq", "b": "eq", "c": "cur", "d": "rates"}
    out = caps.apply_group_caps(w, g, {"eq": 0.5})
    assert out["a"] + out["b"] == pytest.approx(0.5)
    assert sum(out.values()) == pytest.approx(1.0)
    assert out["c"] / out["d"] == pytest.approx(2.0)
    with pytest.raises(ValueError):
        caps.apply_group_caps(w, g, {"eq": .2, "cur": .2, "rates": .2})


def test_open_risk_cap_is_never_exceeded():
    t0 = pd.Timestamp("2024-01-01")
    trades = pd.DataFrame({"entry": [t0 + pd.Timedelta(hours=h) for h in (0, 1, 2, 3)],
                           "exit": [t0 + pd.Timedelta(hours=h) for h in (10, 10, 10, 2.5)],
                           "risk": [400.0, 400.0, 400.0, 100.0]})
    out = caps.open_risk_cap(trades, equity=100_000, cap=0.01)
    assert caps.max_open_risk(out) <= 1000.0 + 1e-9
    assert caps.max_open_risk(trades, "risk") > 1000.0            # the cap mattered
    assert out.loc[2, "scale"] == pytest.approx(0.5)


# -- diagnostics ------------------------------------------------------------------------------------------------------
def _crash_correlated(seed=2, n=3000):
    rng = np.random.default_rng(seed)
    crash = rng.random(n) < 0.08
    common = rng.normal(-3.0, 1.5, n)
    a = np.where(crash, common + rng.normal(0, .2, n), rng.normal(0.05, 1, n))
    b = np.where(crash, common + rng.normal(0, .2, n), rng.normal(0.05, 1, n))
    return pd.DataFrame({"a": a, "b": b}, index=pd.bdate_range("2010-01-01", periods=n))


def test_worst_day_correlation_reveals_crash_coupling():
    df = _crash_correlated()
    all_days = D.corr_all_days(df).loc["a", "b"]
    worst = D.corr_worst_days(df, share=0.05).loc["a", "b"]
    assert worst > all_days + 0.3


def test_rolling_correlation_tracks_a_regime_change():
    rng = np.random.default_rng(8)
    z = rng.normal(size=1000)
    df = pd.DataFrame({"a": z, "b": np.r_[rng.normal(size=500), z[500:] + 0.1 * rng.normal(size=500)]})
    rc = D.rolling_corr(df, "a", "b", window=100)
    assert abs(rc.iloc[450]) < 0.3 and rc.iloc[-1] > 0.9


def test_same_day_losses_and_joint_loss():
    df = pd.DataFrame({"a": [-1, -1, 1, 1.0], "b": [-1, 1, -1, 1.0], "c": [-1, -1, 1, np.nan]})
    assert D.same_day_losses(df).to_dict() == {0: 1, 1: 1, 2: 1, 3: 1}
    assert D.pairwise_joint_loss(df).loc["a", "c"] == pytest.approx(2 / 3)


def test_leave_one_out_flags_a_harmful_member():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"good1": rng.normal(.1, 1, 2000), "good2": rng.normal(.1, 1, 2000),
                       "bad": rng.normal(-.3, 1, 2000)})
    loo = D.leave_one_out(df)
    assert loo.loc["bad", "contribution"] < 0 < loo.loc["good1", "contribution"]


def test_drawdown_overlap_identical_and_disjoint():
    s = pd.Series([1, -2, -1, 3, 1.0])
    df = pd.DataFrame({"a": s, "b": s, "c": [-1, 2, 1, 1, 1.0]})
    ov = D.drawdown_overlap(df)
    assert ov.loc["a", "b"] == 1.0
    assert ov.loc["a", "c"] < 0.5


def test_dsr_penalises_best_of_many_noise_but_not_a_real_edge():
    rng = np.random.default_rng(4)
    trials = rng.normal(0, 0.01, size=(200, 1000))
    srs = np.array([sharpe(t) for t in trials])
    best = trials[srs.argmax()]
    noise = deflated_sharpe(best, n_trials=200, var_sr=srs.var(ddof=1))
    edge = deflated_sharpe(rng.normal(0.002, 0.01, 1000), n_trials=200, var_sr=srs.var(ddof=1))
    assert noise["dsr"] < 0.9 < edge["dsr"]
    x = rng.normal(0.001, 0.01, 500)
    sk, ku = moments(x)
    assert deflated_sharpe(x, 1, 0.0)["dsr"] == pytest.approx(
        probabilistic_sharpe(sharpe(x), 0.0, 500, sk, ku))
    bk = D.book_deflated_sharpe(pd.DataFrame({"x": x}), 1, 0.0)
    assert bk["dsr"] == pytest.approx(deflated_sharpe(x, 1, 0.0)["dsr"])


# -- prop accounts and EV sweep ---------------------------------------------------------------------------------------
@pytest.fixture
def plan(monkeypatch):
    # Arbitrary test values for the user-supplied commission and XFA caps.
    monkeypatch.setattr(R, "COMM_RT", {"TOPSTEP": {"mini": 4.0, "micro": 1.0}})
    spec = next(s for s in R.plan_specs() if s["name"] == "Topstep 50K STANDARD")
    return R.build_plan(spec, {"funded.cap_low_micro": 50, "funded.cap_high_micro": 50})


def _tab(edge, n=800, seed=5):
    rng = np.random.default_rng(seed)
    traded = rng.random(n) < 0.9
    r = np.where(traded, rng.normal(edge, 1.0, n), 0.0)
    stop = traded & (r < -1)
    r = np.where(stop, -1.0, r)
    return {"traded": traded, "R": r, "stop": stop, "sp": np.full(n, 10.0), "inst": "ES"}


def test_same_start_accounts_fail_together(plan):
    tab = _tab(0.0)
    rng = np.random.default_rng(6)
    length = accounts.S.path_length(plan)
    paths = [rng.integers(0, 800, length + 50) for _ in range(150)]
    same = accounts.co_failure_summary(
        accounts.simulate_accounts(tab, plan, 0.15, "micro", False, paths, [0, 0, 0])["failed"])
    stag = accounts.co_failure_summary(
        accounts.simulate_accounts(tab, plan, 0.15, "micro", False, paths, [0, 20, 40])["failed"])
    assert same["p_all_fail"] == pytest.approx(same["p_fail_each"][0])
    assert same["p_all_fail"] > same["p_all_fail_if_independent"] + 0.1
    assert stag["mean_pairwise_failure_corr"] < same["mean_pairwise_failure_corr"]


def test_ev_sweep_has_an_interior_optimum_for_a_real_edge(plan):
    tab = _tab(0.3)
    table = ev_sweep.ev_sweep(tab, plan, k_grid=[0.02, 0.1, 0.5, 2.0, 6.0, 15.0], base_risk=0.1,
                              unit="micro", make_orders=ev_sweep.iid_orders(800),
                              n_paths=400, seed=7)
    best = int(table["ev_per_attempt"].idxmax())
    assert 0 < best < len(table) - 1, table
    assert table["p_fail_max_loss"].iloc[-1] > table["p_fail_max_loss"].iloc[1]


def test_ev_sweep_says_its_ev_is_descriptive(plan):
    """v0.1.2: the sweep ranks k on the same paths that report EV, so
    the table carries that label; the numbers themselves are unchanged."""
    tab = _tab(0.3)
    kw = dict(k_grid=[0.5, 2.0], base_risk=0.1, unit="micro",
              make_orders=ev_sweep.iid_orders(800), n_paths=60, seed=7)
    plain = ev_sweep.ev_sweep(tab, plan, **kw)
    tagged = ev_sweep.ev_sweep(tab, plan, selected_on="synthetic study period", **kw)
    for t in (plain, tagged):
        assert t.attrs["ev_kind"] == "descriptive"
        assert "itself a selection" in t.attrs["note"]
    assert "selected_on" not in plain.columns
    assert (tagged["selected_on"] == "synthetic study period").all()
    pd.testing.assert_frame_equal(plain, tagged.drop(columns="selected_on"))


def test_block_orders_generator_shape():
    make = ev_sweep.block_orders(300, mean_block=5.0)
    out = make(4, 700, np.random.default_rng(0))
    assert out.shape == (4, 700) and out.min() >= 0 and out.max() < 300
