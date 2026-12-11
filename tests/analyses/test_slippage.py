"""Tests for the slippage validation capability
(chiruta/analyses/slippage.py).

A REPORTING OVERLAY of MODELED fill cost (CSV spread + an Amihud-form
impact term), served BESIDE the existing, unchanged pnl_R — never altering
engine fills. Declines by name when the frame carries no per-bar `spread`
column (only a CSV source that carries one provides it).
"""
from __future__ import annotations

import copy
from pathlib import Path

import math

import numpy as np
from chiruta.engine.metrics import sharpe_ratio
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, get, make_context, run_capability
from chiruta.analyses.slippage import (combined_modeled_cost,
                               daily_modeled_cost, prev_aum_series,
                               slippage_summary,
                               _entry_bar_features, amihud_impact_cost,
                               spread_cost)
from chiruta.contracts.loader import validate
from chiruta.engine.execution import SPREAD_POINT as POINT
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]


class SpreadProvider:
    """Decorates SyntheticProvider with a deterministic per-bar `spread`
    column on the 1Min frame only — the shape a CSV provider with a `spread`
    column produces (spread rides through prepare_data's merge untouched
    onto ctx.frame). Not pretending to be real data; just a minimal fixture
    provider exercising the same DataProvider interface (name + fetch_bars)
    with a spread column present, so this capability's real path (not the
    decline path) is exercised without a CSV file."""

    name = "test_spread"

    def __init__(self, inner, seed: int = 99):
        self._inner = inner
        self._rng = np.random.default_rng(seed)

    def fetch_bars(self, symbol, timeframe, start_date, end_date,
                   adjustment: str = "raw"):
        bars = self._inner.fetch_bars(symbol, timeframe, start_date,
                                      end_date, adjustment)
        if timeframe == "1Min":
            bars = bars.copy()
            bars["spread"] = self._rng.integers(1, 6, size=len(bars)).astype(
                float)
        return bars


NO_SPREAD_DOC = copy.deepcopy(STRATEGY_DOC)
NO_SPREAD_DOC["spec"]["name"] = "NOSPREAD_SYN"

SPREAD_DOC = copy.deepcopy(STRATEGY_DOC)
SPREAD_DOC["spec"]["name"] = "SPREAD_SYN"


def _ctx_for(doc, provider, tmp_path_factory, name, timestamp):
    tmp = tmp_path_factory.mktemp(name)
    strategy_dir = tmp / doc["spec"]["name"]
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(yaml.safe_dump(doc),
                                                 encoding="utf-8")
    return make_context(strategy_dir, provider, results_root=tmp / "results",
                        root=REPO_ROOT, timestamp=timestamp)


@pytest.fixture(scope="module")
def no_spread_ctx(tmp_path_factory):
    return _ctx_for(NO_SPREAD_DOC, SyntheticProvider(seed=42),
                    tmp_path_factory, "slip_decline", "20260901_200000")


@pytest.fixture(scope="module")
def spread_ctx(tmp_path_factory):
    return _ctx_for(SPREAD_DOC, SpreadProvider(SyntheticProvider(seed=42)),
                    tmp_path_factory, "slip_run", "20260901_200001")


@pytest.fixture(scope="module")
def decline_result(no_spread_ctx):
    return run_capability("slippage", no_spread_ctx)


@pytest.fixture(scope="module")
def run_result(spread_ctx):
    return run_capability("slippage", spread_ctx)


def _outdir(ctx, strategy) -> Path:
    return Path(ctx.results_root) / strategy / "slippage" / ctx.timestamp


# -- registration ---------------------------------------------------------

def test_registry_metadata():
    registry = discover()
    assert registry["slippage"].category == "validation"


# -- pure cost formulas (hand-computable) -------------------------------

def test_spread_cost_is_round_trip_shares_times_points():
    # shares=100, bar_spread=3 (SPREAD_POINT units) -> 100*3*0.1*2
    got = spread_cost(shares=pd.Series([100.0]), bar_spread=pd.Series([3.0]))
    assert got.iloc[0] == pytest.approx(100 * 3 * POINT * 2)


def test_spread_cost_is_nan_when_spread_is_missing():
    got = spread_cost(shares=pd.Series([100.0]),
                      bar_spread=pd.Series([np.nan]))
    assert np.isnan(got.iloc[0])


def test_amihud_impact_cost_known_value():
    # bar_return=0.02, bar_volume=1000 -> illiq=2e-5; impact_frac = illiq*shares
    # shares=50 -> impact_frac=1e-3; cost = impact_frac * bar_close * shares
    # bar_close=100 -> cost = 1e-3 * 100 * 50 = 5.0
    got = amihud_impact_cost(shares=pd.Series([50.0]),
                             bar_return=pd.Series([0.02]),
                             bar_volume=pd.Series([1000.0]),
                             bar_close=pd.Series([100.0]))
    assert got.iloc[0] == pytest.approx(5.0)


def test_amihud_impact_cost_guards_zero_volume():
    got = amihud_impact_cost(shares=pd.Series([50.0]),
                             bar_return=pd.Series([0.02]),
                             bar_volume=pd.Series([0.0]),
                             bar_close=pd.Series([100.0]))
    assert np.isnan(got.iloc[0])


# -- _entry_bar_features (pure, on a hand-built frame) ------------------

def test_entry_bar_features_takes_the_last_setup_bar():
    day = pd.Timestamp("2026-01-05")
    frame = pd.DataFrame({
        "caldt": [day + pd.Timedelta(minutes=i) for i in range(5)],
        "day": [day] * 5,
        "open": [10.0, 10.1, 10.2, 10.3, 10.4],
        "close": [10.1, 10.2, 10.3, 10.4, 10.5],
        "volume": [100, 200, 300, 400, 500],
        "spread": [1, 2, 3, 4, 5],
    })
    got = _entry_bar_features(frame, setup_bars=3)
    assert len(got) == 1
    row = got.iloc[0]
    # setup_bars=3 -> last setup bar is index 2 (0-indexed third bar)
    assert row["bar_open"] == pytest.approx(10.2)
    assert row["bar_close"] == pytest.approx(10.3)
    assert row["bar_volume"] == pytest.approx(300)
    assert row["bar_spread"] == pytest.approx(3)


def test_entry_bar_features_skips_days_shorter_than_setup_bars():
    day = pd.Timestamp("2026-01-05")
    frame = pd.DataFrame({
        "caldt": [day, day + pd.Timedelta(minutes=1)],
        "day": [day, day],
        "open": [10.0, 10.1], "close": [10.1, 10.2],
        "volume": [100, 200], "spread": [1, 2],
    })
    got = _entry_bar_features(frame, setup_bars=5)
    assert got.empty


# -- decline path ---------------------------------------------------------

def test_decline_when_no_spread_column(decline_result):
    validate(decline_result)
    assert decline_result["status"] == "declined"
    assert decline_result["capability"] == "slippage"
    assert decline_result["verdicts"] == []
    assert "spread" in decline_result["decline"]["reason"]


def test_decline_writes_no_csv(no_spread_ctx, decline_result):
    out = _outdir(no_spread_ctx, "NOSPREAD_SYN")
    assert not list(out.glob("*.csv"))


# -- the real run ----------------------------------------------------------

def test_run_validates_and_never_gates(run_result):
    validate(run_result)
    assert run_result["status"] == "pass"
    assert run_result["capability"] == "slippage"
    assert run_result["verdicts"] == []


def test_run_reports_gross_and_net_side_by_side(run_result):
    m = run_result["metrics"]
    assert "slippage_gross_mean_pnl_r" in m
    assert "slippage_net_of_modeled_mean_pnl_r" in m
    assert m["slippage_net_of_modeled_mean_pnl_r"] <= m[
        "slippage_gross_mean_pnl_r"]  # modeled cost only ever subtracts
    assert m["slippage_n_trades"] > 0


def test_run_trades_csv_has_both_columns_and_gross_unchanged(
        spread_ctx, run_result):
    out = _outdir(spread_ctx, "SPREAD_SYN")
    df = pd.read_csv(out / "trades.csv")
    assert "pnl_R" in df.columns
    assert "pnl_R_net_of_modeled_slippage" in df.columns
    assert "modeled_slippage_R" in df.columns
    assert (df["pnl_R_net_of_modeled_slippage"] <= df["pnl_R"] + 1e-12).all()


def test_never_touches_data_at_or_after_is_end(spread_ctx):
    is_end = pd.Timestamp(spread_ctx.spec["dates"]["is_end"])
    out = _outdir(spread_ctx, "SPREAD_SYN")
    df = pd.read_csv(out / "trades.csv", parse_dates=["Date"])
    assert (df["Date"] < is_end).all()


def test_every_artifact_exists_and_pngs_are_pngs(run_result):
    png_magic = b"\x89PNG\r\n\x1a\n"
    for art in run_result["artifacts"]:
        path = Path(art["uri"])
        assert path.exists()
        assert path.stat().st_size > 0
        if path.suffix.lower() == ".png":
            assert path.read_bytes()[:8] == png_magic


# -- prev_aum, cost propagation and row alignment ----------------------------

def test_prev_aum_uses_the_engines_starting_value_on_the_first_row():
    """`AUM.shift(1)` leaves row 0 NaN, so a trade on the first in-sample
    day used to get a NaN modeled cost even though the engine had
    a real starting account value. The pre-trade equity for row 0 IS AUM_0."""
    results = pd.DataFrame({"AUM": [25000.0, 25100.0, 24900.0]})
    got = prev_aum_series(results, aum_0=25000.0)
    assert list(got) == [25000.0, 25000.0, 25100.0]


def test_a_missing_cost_component_propagates_instead_of_becoming_zero():
    """`s_cost.fillna(0) + i_cost.fillna(0)` once reported a
    $4 total for a trade whose spread cost was unknown, as though the unknown
    component were free. A sum with an unknown term is unknown."""
    s_cost = pd.Series([2.0, float("nan"), 1.0])
    i_cost = pd.Series([4.0, 4.0, float("nan")])
    got = combined_modeled_cost(s_cost, i_cost)
    assert got[0] == 6.0
    assert math.isnan(got[1])
    assert math.isnan(got[2])


def test_daily_cost_lands_on_the_trades_own_result_rows():
    """The bar-feature merge resets `trades.index` to a fresh RangeIndex, so
    assigning by that index once charged the cost to the
    FIRST rows of the results frame instead of the rows the trades happened
    on. Here the only trade is on result row 2; row 0 is idle."""
    results = pd.DataFrame({"pnl_R": [0.0, 0.0, 1.5]})
    slippage_r = pd.Series([0.25], index=[2])
    daily, undefined = daily_modeled_cost(results, slippage_r)
    assert list(daily) == [0.0, 0.0, 0.25]
    assert list(undefined) == []


def test_a_trade_with_undefined_cost_is_dropped_from_both_series_not_zeroed():
    """The two fixes above together. An unknown cost must not be spent as
    a zero. The row is excluded from the gross AND net series alike, so the
    Sharpe comparison stays like-for-like, and the row is named."""
    results = pd.DataFrame({"pnl_R": [0.0, 1.0, 2.0]})
    slippage_r = pd.Series([0.5, float("nan")], index=[1, 2])
    daily, undefined = daily_modeled_cost(results, slippage_r)
    assert list(daily) == [0.0, 0.5, 0.0]
    assert list(undefined) == [2]


# -- gross unmasked, and an explicit comparable pair ------------------------

def test_gross_and_net_summary_serves_the_three_way_distinction():
    """`results` has 4 days; trades on rows 0, 1, 3.
    Row 3's cost is undefined. GROSS metrics must cover ALL trades/days
    (unchanged from before any masking existed); the COMPARABLE pair must
    use the identical mask on both sides, distinct from gross."""
    results = pd.DataFrame({"pnl_R": [0.0, 1.0, 0.0, 10.0]})
    slippage_r = pd.Series([0.1, 0.2, float("nan")], index=[0, 1, 3])
    trades = pd.DataFrame(
        {"pnl_R": [0.0, 1.0, 10.0],
         "pnl_R_net_of_modeled_slippage": pd.Series(
             [0.0, 1.0, 10.0], index=[0, 1, 3]) - slippage_r},
        index=[0, 1, 3])
    daily_slippage_r, undefined_rows = daily_modeled_cost(results, slippage_r)
    summary = slippage_summary(results, trades, slippage_r, daily_slippage_r,
                              undefined_rows, risk=1.0)

    # GROSS: unmasked, all three trades / all four days.
    assert summary["slippage_gross_mean_pnl_r"] == pytest.approx(
        (0.0 + 1.0 + 10.0) / 3)
    assert summary["slippage_gross_sharpe"] == pytest.approx(
        float(sharpe_ratio(results["pnl_R"].to_numpy())))

    # COMPARABLE: masked to the two trades/days with a defined cost (0, 1).
    assert summary["slippage_comparable_gross_mean_pnl_r"] == pytest.approx(
        (0.0 + 1.0) / 2)
    assert summary[
        "slippage_comparable_net_of_modeled_mean_pnl_r"] == pytest.approx(
        ((0.0 - 0.1) + (1.0 - 0.2)) / 2)
    # The DAILY (results-level) mask keeps every row but the undefined one
    # (row 3) -- including row 2, an IDLE day with no trade, at its
    # already-zero cost, exactly as daily_modeled_cost intends.
    masked_gross = np.array([0.0, 1.0, 0.0])
    masked_net = np.array([0.0 - 0.1, 1.0 - 0.2, 0.0])
    assert summary["slippage_comparable_gross_sharpe"] == pytest.approx(
        float(sharpe_ratio(masked_gross)))
    assert summary[
        "slippage_comparable_net_of_modeled_sharpe"] == pytest.approx(
        float(sharpe_ratio(masked_net)))
    # The comparable net Sharpe agrees with the plain net Sharpe: both are
    # already masked to defined-cost days, by different routes.
    assert summary["slippage_comparable_net_of_modeled_sharpe"] == pytest.approx(
        summary["slippage_net_of_modeled_sharpe"])


def test_gross_sharpe_is_unmasked_even_when_every_trade_has_a_cost(
        run_result):
    """The fixture used throughout this file has spread cycling 1..5 (never
    missing), so gross_sharpe and comparable_gross_sharpe should already
    agree there -- this is the sanity check that the split doesn't silently
    diverge when there is nothing to mask."""
    m = run_result["metrics"]
    assert m["slippage_gross_sharpe"] == pytest.approx(
        m["slippage_comparable_gross_sharpe"])


# -- every trade's cost undefined --------------------------------------------

class AllMissingSpreadProvider:
    """Like SpreadProvider, but every bar's `spread` is NaN -- the frame
    carries the column (so the no-spread-column decline does not fire) but
    every trade's modeled cost is undefined."""

    name = "test_all_missing_spread"

    def __init__(self, inner):
        self._inner = inner

    def fetch_bars(self, symbol, timeframe, start_date, end_date,
                   adjustment: str = "raw"):
        bars = self._inner.fetch_bars(symbol, timeframe, start_date,
                                      end_date, adjustment)
        if timeframe == "1Min":
            bars = bars.copy()
            bars["spread"] = float("nan")
        return bars


ALL_UNDEFINED_DOC = copy.deepcopy(STRATEGY_DOC)
ALL_UNDEFINED_DOC["spec"]["name"] = "ALLUNDEFINED_SYN"


@pytest.fixture(scope="module")
def all_undefined_ctx(tmp_path_factory):
    return _ctx_for(ALL_UNDEFINED_DOC,
                    AllMissingSpreadProvider(SyntheticProvider(seed=42)),
                    tmp_path_factory, "slip_all_undefined", "20260902_000000")


def test_declines_when_the_spread_column_exists_but_every_trade_is_undefined(
        all_undefined_ctx):
    """The column exists (so the no-spread-column decline never fires), but
    every trade's spread is NaN, so every trade's modeled cost is undefined. Reporting a summary here would mean
    or NaN metrics, or a comparable pair computed over zero rows -- neither
    is a result."""
    result = run_capability("slippage", all_undefined_ctx)
    validate(result)
    assert result["status"] == "declined"
    assert result["verdicts"] == []
    reason = result["decline"]["reason"]
    assert "spread" in reason.lower()
    assert "no trade had a defined cost" in reason


def test_declined_result_serializes_as_valid_json(all_undefined_ctx):
    result = run_capability("slippage", all_undefined_ctx)
    import json
    json.dumps(result, allow_nan=False)


# -- reconciliation: overlay estimate vs engine-charged spread ---------------
#
# These call `chiruta.analyses.slippage.run` directly rather than through
# `run_capability`, so they do not depend on `verify_or_die` (the engine-hash
# pin is a separate step). Nothing else differs: `register` returns
# the function unchanged.

BID_ASK_DOC = copy.deepcopy(STRATEGY_DOC)
BID_ASK_DOC["spec"]["name"] = "SPREAD_BIDASK_SYN"
BID_ASK_DOC["engine"]["spread_model"] = "bid_ask"


def test_reconciliation_compares_only_trades_the_overlay_could_price():
    from chiruta.analyses.slippage import engine_spread_reconciliation
    trades = pd.DataFrame({"fill_bar_spread_cost": [10.0, 20.0, 5.0]})
    overlay = pd.Series([30.0, np.nan, 12.0])
    m = engine_spread_reconciliation(trades, overlay, n_filled_without_spread=1)
    assert m["slippage_engine_spread_model"] == "bid_ask"
    assert m["slippage_engine_fill_bar_spread_cost_dollar"] == 35.0
    assert m["slippage_reconciled_n_trades"] == 2
    assert m["slippage_reconciled_engine_spread_dollar"] == 15.0
    assert m["slippage_reconciled_overlay_spread_dollar"] == 42.0
    assert m["slippage_overlay_to_engine_spread_ratio"] == pytest.approx(
        2.8, abs=1e-12)
    assert m["slippage_engine_trades_filled_without_spread"] == 1


def test_reconciliation_reports_zero_spread_fills_beside_missing_ones():
    """v0.1.2: the engine's zero-or-less spread count reaches the report; it
    defaults to 0 for callers that do not pass it."""
    from chiruta.analyses.slippage import engine_spread_reconciliation
    trades = pd.DataFrame({"fill_bar_spread_cost": [1.0, 0.0]})
    m = engine_spread_reconciliation(trades, pd.Series([1.0, 1.0]), 0,
                                     n_filled_at_nonpositive_spread=1)
    assert m["slippage_engine_trades_filled_at_nonpositive_spread"] == 1
    m0 = engine_spread_reconciliation(trades, pd.Series([1.0, 1.0]), 0)
    assert m0["slippage_engine_trades_filled_at_nonpositive_spread"] == 0


def test_reconciliation_ratio_is_null_when_the_engine_charged_nothing():
    from chiruta.analyses.slippage import engine_spread_reconciliation
    trades = pd.DataFrame({"fill_bar_spread_cost": [0.0, 0.0]})
    m = engine_spread_reconciliation(trades, pd.Series([4.0, 6.0]),
                                     n_filled_without_spread=2)
    assert m["slippage_overlay_to_engine_spread_ratio"] is None
    assert m["slippage_reconciled_overlay_spread_dollar"] == 10.0


@pytest.fixture(scope="module")
def bid_ask_result(tmp_path_factory):
    import chiruta.analyses.slippage as slippage
    ctx = _ctx_for(BID_ASK_DOC, SpreadProvider(SyntheticProvider(seed=42)),
                   tmp_path_factory, "slip_bidask", "20260921_120000")
    return slippage.run(ctx), ctx


def test_bid_ask_run_serves_the_reconciliation_keys(bid_ask_result):
    result, _ = bid_ask_result
    m = result["metrics"]
    assert result["status"] == "pass"
    assert m["slippage_engine_spread_model"] == "bid_ask"
    assert m["slippage_engine_fill_bar_spread_cost_dollar"] > 0.0
    assert "slippage_bid_ask_caveat" in m
    validate(result, "run_result.v1")


def test_bid_ask_note_states_the_reconciliation(bid_ask_result):
    _, ctx = bid_ask_result
    note = (_outdir(ctx, "SPREAD_BIDASK_SYN") / "slippage.md").read_text(
        encoding="utf-8")
    assert "## Reconciliation against the engine's bid_ask fills" in note


def test_bid_only_metrics_carry_no_reconciliation_keys(tmp_path_factory):
    import chiruta.analyses.slippage as slippage
    ctx = _ctx_for(SPREAD_DOC, SpreadProvider(SyntheticProvider(seed=42)),
                   tmp_path_factory, "slip_bidonly", "20260921_120001")
    m = slippage.run(ctx)["metrics"]
    assert not [k for k in m if k.startswith(("slippage_engine_",
                                              "slippage_reconciled_"))]
    assert "slippage_bid_ask_caveat" not in m
