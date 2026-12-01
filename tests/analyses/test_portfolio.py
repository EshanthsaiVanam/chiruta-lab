"""Tests for the portfolio validation capability (chiruta/analyses/portfolio.py).

Covers the acceptance criteria: combining two synthetic strategies
produces correct combined metrics and correlation, HAND-VERIFIED on a simple
case (two known return series -> known combined Sharpe and known correlation).
The date-alignment (outer join on Date, fillna 0) and the correlation basis
(computed on the joined series, not the raw individual ones) are pinned so a
misalignment can't produce confidently-wrong diversification numbers.
"""
import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses import portfolio
from chiruta.analyses.portfolio import (align_and_combine, build, combined_metrics,
                                daily_loss_breach_days,
                                correlation_matrix, funded_daily_loss_limits,
                                portfolio_label, portfolio_spec_hash, slug,
                                utilization_metrics)
from chiruta.contracts.loader import validate
from chiruta.engine import guards
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]
DATES = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"])


def _member(pnl, in_trade=None, margin=None, dates=DATES) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame({
        "Date": dates, "pnl_R": pnl,
        "in_trade": in_trade if in_trade is not None else [1] * n,
        "margin_pct": margin if margin is not None else [0.0] * n})


# -- registry -------------------------------------------------------------------

def test_registry_metadata():
    registry = discover()
    assert registry["portfolio"].category == "validation"
    assert registry["portfolio"].stage == "portfolio"


def test_run_capability_refuses_single_ctx(tmp_path):
    """portfolio is multi-strategy — run_capability (single Context) must
    refuse with guidance toward the CLI."""
    sdir = tmp_path / "ORB_SYN"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(STRATEGY_DOC),
                                        encoding="utf-8")
    ctx = make_context(sdir, SyntheticProvider(seed=42),
                       results_root=tmp_path / "results", root=REPO_ROOT,
                       timestamp="20260714_000000")
    with pytest.raises(ValueError, match="portfolio.build"):
        run_capability("portfolio", ctx)


# -- HAND-CHECKED combined case (Sharpe + correlation together) -----------------

def test_combined_metrics_and_correlation_hand_checked():
    # A=[2,0,2,0], B=[2,2,0,0] -> mean pnl_R [2,1,1,0]; at risk 0.01 the
    # actual returns [0.02,0.01,0.01,0] have mean 0.01, std sqrt(5e-5), so
    # Sharpe = sqrt(2)*sqrt(252) = sqrt(504). A and B are orthogonal -> corr 0.
    members = {"A": _member([2, 0, 2, 0]), "B": _member([2, 2, 0, 0])}
    pf = align_and_combine(members, risk=0.01, aum_0=25000)
    assert list(pf["pnl_R"]) == [2.0, 1.0, 1.0, 0.0]

    combined = combined_metrics(pf, 0.01)
    assert combined["sharpe"] == pytest.approx(np.sqrt(504))

    corr = correlation_matrix(pf, ["A", "B"])
    assert corr.loc["A", "B"] == pytest.approx(0.0, abs=1e-9)
    assert corr.loc["A", "A"] == pytest.approx(1.0)


def test_correlation_extremes():
    def corr_ab(a, b):
        df = pd.DataFrame({"pnl_R_A": a, "pnl_R_B": b})
        return correlation_matrix(df, ["A", "B"]).loc["A", "B"]

    assert corr_ab([1, -1, 1, -1], [1, -1, 1, -1]) == pytest.approx(1.0)
    assert corr_ab([1, -1, 1, -1], [-1, 1, -1, 1]) == pytest.approx(-1.0)
    assert corr_ab([1, -1, 1, -1], [1, 1, -1, -1]) == pytest.approx(0.0, abs=1e-9)


def test_aum_reconstruction_hand_checked():
    # equal-weight book: AUM[0]=aum_0, AUM[i]=AUM[i-1]*(1+mean_pnl_R[i]*risk)
    members = {"A": _member([2, 0, 2, 0]), "B": _member([2, 2, 0, 0])}
    pf = align_and_combine(members, risk=0.01, aum_0=25000)
    aum = pf["AUM"].values
    assert aum[0] == 25000.0
    assert aum[1] == pytest.approx(25000.0 * (1 + 1.0 * 0.01))       # mean 1
    assert aum[2] == pytest.approx(aum[1] * (1 + 1.0 * 0.01))        # mean 1
    assert aum[3] == pytest.approx(aum[2] * (1 + 0.0 * 0.01))        # mean 0


# -- date alignment (outer join + zero-fill) ------------------------------------

def test_union_alignment_zero_fills_idle_days():
    a_dates = pd.to_datetime(["2026-01-05", "2026-01-06"])
    b_dates = pd.to_datetime(["2026-01-06", "2026-01-07"])
    members = {"A": _member([1.0, 2.0], dates=a_dates),
               "B": _member([3.0, 4.0], dates=b_dates)}
    pf = align_and_combine(members, risk=0.01, aum_0=25000)
    assert list(pf["Date"]) == list(pd.to_datetime(
        ["2026-01-05", "2026-01-06", "2026-01-07"]))
    # A idle on 01-07 -> 0; B idle on 01-05 -> 0
    assert list(pf["pnl_R_A"]) == [1.0, 2.0, 0.0]
    assert list(pf["pnl_R_B"]) == [0.0, 3.0, 4.0]
    # portfolio pnl_R = equal-weight mean including the zero-fills
    assert list(pf["pnl_R"]) == [0.5, 2.5, 2.0]


def test_utilization_metrics_hand_checked():
    members = {"A": _member([1, 1, 0, 0], in_trade=[1, 1, 0, 0],
                            margin=[40.0, 60.0, 0.0, 0.0]),
               "B": _member([1, 0, 1, 0], in_trade=[1, 0, 1, 0],
                            margin=[20.0, 0.0, 20.0, 0.0])}
    pf = align_and_combine(members, risk=0.01, aum_0=25000)
    util = utilization_metrics(pf, ["A", "B"])
    assert util["per_strategy"]["A"]["max_margin"] == 60.0
    assert util["per_strategy"]["A"]["trade_day_pct"] == 50.0  # 2 of 4 days
    # daily_utilization = mean margin: [30,30,10,0]; overlap (both in_trade)
    # only day0; idle (neither) only day3
    assert util["max_utilization"] == 30.0
    assert util["pct_days_overlap"] == 25.0
    assert util["pct_days_idle"] == 25.0


# -- label / hash helpers -------------------------------------------------------

def test_label_and_spec_hash():
    assert portfolio_label(["ORB_SYN", "BAND_SYN"]) == "PORTFOLIO_ORB_SYN_BAND_SYN"
    import re
    assert re.match(r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
                    portfolio_label(["ORB_SYN", "BAND_SYN"]))
    # deterministic + order-independent (portfolio identity, not arg order)
    h1 = portfolio_spec_hash(["a" * 64, "b" * 64])
    h2 = portfolio_spec_hash(["b" * 64, "a" * 64])
    assert h1 == h2 and len(h1) == 64 and int(h1, 16) >= 0
    assert slug("ORB-SYN") == "orb_syn"


# -- CLI end-to-end (two real synthetic strategies) -----------------------------

@pytest.fixture(scope="module")
def two_strategies(tmp_path_factory):
    """Build two strategy dirs and run backtest -> lock -> oos for each into a
    shared results_root, so portfolio has both members' IS + OOS results.csv."""
    tmp = tmp_path_factory.mktemp("port")
    strategies_dir = tmp / "strategies"
    strategies_dir.mkdir()
    results_root = tmp / "results"
    for i, (name, setup_bars) in enumerate([("ORB_SYN", 5), ("ORB2_SYN", 3)]):
        doc = copy.deepcopy(STRATEGY_DOC)
        doc["spec"]["name"] = name
        doc["spec"]["dates"] = {"start": "2025-09-01", "is_end": "2025-12-01",
                                "end": "2026-04-01"}
        doc["spec"]["params"]["or_candles"] = setup_bars
        doc["engine"]["setup_bars"] = setup_bars
        sdir = strategies_dir / name
        sdir.mkdir()
        (sdir / "strategy.yaml").write_text(yaml.safe_dump(doc),
                                            encoding="utf-8")
        ctx = make_context(sdir, SyntheticProvider(seed=42),
                           results_root=results_root, root=REPO_ROOT,
                           timestamp=f"2026071{i}_000000")
        run_capability("backtest", ctx)
        mpath = sdir / "manifest.json"
        m = guards.load_manifest(mpath, ctx.strategy)
        m = guards.record_stage(m, "backtest", ctx.lock_hash, ctx.data_hash)
        m = guards.lock_oos(m, ctx.spec, lock_hash=ctx.lock_hash)
        guards.save_manifest(mpath, m)
        octx = dataclasses.replace(ctx, manifest_path=mpath,
                                   timestamp=f"2026071{i}_000001")
        run_capability("oos", octx)
    return strategies_dir, results_root


def test_daily_loss_breach_days_hand_checked():
    """A prop-firm daily-loss floor is `start-of-day balance - pct x initial capital`, so it
    moves down with the balance. Hand-walked at 3% from 1.0:

        day 0  -2%   -> 0.98      floor 1.0000 - 0.03 = 0.9700   alive
        day 1  -2%   -> 0.9604    floor 0.9800 - 0.03 = 0.9500   alive
        day 2  -4%   -> 0.921984  floor 0.9604 - 0.03 = 0.9304   BREACH
        day 3  +1%   -> 0.931204  floor 0.9220 - 0.03 = 0.8920   alive

    Two days of -2% do not breach a 3% limit even though they total -4%: the
    anchor resets every day. That is the whole difference between a daily
    limit and a rolling one, and it is why the third day breaches on -4% while
    the first two do not.
    """
    rule = 0.03
    walk = daily_loss_breach_days(np.array([-0.02, -0.02, -0.04, 0.01]), rule)
    assert walk["breach_days"] == [2]
    assert walk["first_breach"] == 2
    assert walk["n_days"] == 4


def test_daily_loss_walk_keeps_going_after_a_breach_and_says_so():
    """Two different questions, two different numbers. `first_breach` is when
    a real funded account would have been closed; `breach_days` counts how
    often the rule binds across the whole recorded history, which requires
    trading past a breach the firm would not have allowed."""
    rule = 0.03
    walk = daily_loss_breach_days(np.array([-0.05, 0.10, -0.05]), rule)
    assert walk["first_breach"] == 0
    assert walk["breach_days"] == [0, 2]


def test_funded_daily_loss_limits_are_only_what_the_caller_passes():
    assert funded_daily_loss_limits() == []
    assert [lim["pct"] for lim in funded_daily_loss_limits((0.05, 0.03, 0.05))] == [0.03, 0.05]
