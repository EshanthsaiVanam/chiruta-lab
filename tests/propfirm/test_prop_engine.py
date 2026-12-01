"""Prop-firm engine: sourced rules, refusal on UNVERIFIED values, and the
fast simulator agreeing exactly with the independent reference simulator."""
import numpy as np
import pytest

from chiruta.propfirm import ref, rules as R, sim

FUT_OVERRIDES = {"MFFU Builder 50K": {"fees.price_once": 100.0, "funded.day_threshold": 150.0},
                 "MFFU Pro 50K": {"fees.price_once": 100.0},
                 "MFFU Rapid EOD 50K": {"fees.price_once": 100.0, "phases[0].cap_micro": 30}}
#: Arbitrary test values for fields the public pages did not state.
TOPSTEP_OVERRIDES = {"funded.cap_low_micro": 20, "funded.cap_high_micro": 20}
FTMO_OVERRIDES = {"funded.dd": 10_000.0, "funded.dd_mode": R.DD_STATIC, "funded.dll": 5_000.0,
                  "funded.dll_mode": R.DLL_FAIL, "funded.period": R.SESSIONS_14D,
                  "fees.price_once": 500.0}


@pytest.fixture(autouse=True)
def _user_settings(monkeypatch):
    """Commissions and the CFD price step are the user's own numbers. These
    are arbitrary test values, not any firm's or broker's."""
    monkeypatch.setattr(R, "COMM_RT", {k: {"mini": 4.0, "micro": 1.0}
                                       for k in ("TOPSTEP", "MFFU", "APEX")})
    monkeypatch.setattr(R, "CFD_TICK_PTS", 0.1)


def test_every_verified_value_names_its_page():
    for spec in R.plan_specs():
        for row in R.sources(spec):
            if row["status"] == "VERIFIED":
                assert row["url"].startswith("https://"), row
                assert row["accessed"] == R.ACCESSED
            assert row["caveat"] == "verify before use"


def test_unverified_values_refuse_until_supplied():
    ftmo = next(s for s in R.plan_specs() if s["name"] == "FTMO 2-Step Standard 100K")
    with pytest.raises(R.UnverifiedRuleError, match="fees.price_once"):
        R.build_plan(ftmo)
    plan = R.build_plan(ftmo, FTMO_OVERRIDES)
    assert "USER-SUPPLIED" in plan.tags and "verify before use" in plan.tags


def test_apex_ships_no_values():
    apex = [s for s in R.plan_specs() if s["firm"] == "Apex"]
    assert apex and all(v is None for s in apex for v in
                        (row["value"] for row in R.sources(s)))


def test_simulator_refuses_without_user_commission(monkeypatch):
    monkeypatch.setattr(R, "COMM_RT", {})
    spec = next(s for s in R.plan_specs() if s["firm"] == "Topstep")
    plan = R.build_plan(spec, TOPSTEP_OVERRIDES)
    with pytest.raises(R.UnverifiedRuleError):
        sim.encode(plan, 0.1, "micro", "ES", False)


def _fut_tab(rng, n, edge):
    traded = rng.random(n) < 0.8
    Rr = np.where(traded, rng.normal(edge, 1.0, n), 0.0)
    stop = traded & (Rr < -0.9)
    Rr = np.where(stop, -1.0, Rr)
    return {"traded": traded, "R": Rr, "stop": stop, "sp": rng.uniform(4, 20, n), "inst": "ES"}


def _cfd_tab(rng, n, edge):
    t = _fut_tab(rng, n, edge)
    return {"traded": t["traded"], "R": t["R"], "stop": t["stop"],
            "dist_bp": rng.uniform(20, 80, n), "cost_R": np.where(t["traded"], 0.02, 0.0),
            "entry": rng.uniform(4000, 5000, n)}


def _plans():
    out = []
    for spec in R.plan_specs():
        if spec["firm"] == "FTMO":
            out.append(R.build_plan(spec, FTMO_OVERRIDES))
        elif spec["firm"] == "Topstep":
            out.append(R.build_plan(spec, TOPSTEP_OVERRIDES))
        elif spec["name"] in FUT_OVERRIDES:
            out.append(R.build_plan(spec, FUT_OVERRIDES[spec["name"]]))
    return out


@pytest.mark.parametrize("edge", [-0.2, 0.0, 0.25])
def test_fast_simulator_matches_reference_exactly(edge):
    rng = np.random.default_rng(42)
    n_paths = 12
    for plan in _plans():
        tab = _cfd_tab(rng, 600, edge) if plan.kind == "cfd" else _fut_tab(rng, 600, edge)
        length = sim.path_length(plan)
        units = [None] if plan.kind == "cfd" else ["mini", "micro"]
        risks = (0.005, 0.01) if plan.kind == "cfd" else (0.1, 0.2)
        for unit in units:
            for risk in risks:
                for pess in (False, True):
                    for _ in range(n_paths):
                        order = rng.integers(0, 600, length)
                        a = sim.simulate_path(tab, order, plan, risk, unit, pess)
                        b = ref.simulate_path(tab, order, plan, risk, unit, pess)
                        assert set(a) == set(b)
                        for k in a:
                            if isinstance(a[k], float):
                                assert a[k] == pytest.approx(b[k], rel=1e-12, abs=1e-9), (plan.name, k)
                            else:
                                assert a[k] == b[k], (plan.name, unit, risk, pess, k, a[k], b[k])


def test_a_strong_planted_edge_passes_and_a_planted_loss_fails():
    """Can fail if pass/fail logic is inverted or the drawdown is ignored."""
    plan = next(p for p in _plans() if p.name == "Topstep 50K STANDARD")
    rng = np.random.default_rng(1)
    order = rng.integers(0, 600, sim.path_length(plan))
    win = sim.simulate_path(_fut_tab(rng, 600, 1.0), order, plan, 0.1, "micro", False)
    lose = sim.simulate_path(_fut_tab(rng, 600, -1.0), order, plan, 0.1, "micro", False)
    assert win["outcome"] == "pass"
    assert lose["outcome"] in ("fail_dd", "fail_dll")
