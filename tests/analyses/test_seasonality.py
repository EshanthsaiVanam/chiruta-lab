"""Tests for the seasonality condition capability (chiruta/analyses/seasonality.py).

Calendar conditions are lookahead-safe by nature (always knowable): no shift,
no tamper test. The substance here is bucket membership — known dates land
in the correct calendar bins.
"""
import copy
import json
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.seasonality import calendar_labels, is_opex_week, week_of_month
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

# Standard widened window: IS trades span 2025-11-03 .. 2026-01-08 —
# months Nov/Dec/Jan, quarters Q4+Q1, years 2025+2026, and the OpEx weeks
# around 2025-11-21 and 2025-12-19 (2026-01-16 is past is_end).
SEAS_DOC = copy.deepcopy(STRATEGY_DOC)
SEAS_DOC["spec"]["dates"] = {"start": "2025-11-03", "is_end": "2026-01-09",
                             "end": "2026-01-13"}


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("seasonality")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(SEAS_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260713_000000")


@pytest.fixture(scope="module")
def result(ctx):
    return run_capability("seasonality", ctx)


def test_seasonality_capability(ctx, result):
    registry = discover()
    assert registry["seasonality"].category == "condition"
    assert registry["seasonality"].stage == "conditions"

    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "seasonality"
    m = result["metrics"]
    assert m["n_trades"] >= 25, "synthetic run should trade"

    outdir = (Path(ctx.results_root) / "ORB_SYN" / "seasonality"
              / "20260713_000000")
    for fname in ("01_day_of_week.png", "02_day_of_month.png",
                  "03_week_of_month.png", "04_month_of_year.png",
                  "05_quarter.png", "06_annual_sharpe.png",
                  "07_opex_week.png", "result.json"):
        assert (outdir / fname).exists(), fname
        assert (outdir / fname).stat().st_size > 0, fname

    # 49 business days cover every weekday
    for d in ("mon", "tue", "wed", "thu", "fri"):
        assert f"dow_{d}_mean_pnl_r" in m and f"dow_{d}_count" in m, d
    # observed months exactly Nov/Dec/Jan; no other month keys
    months_present = {k.split("_")[1] for k in m if k.startswith("month_")}
    assert months_present == {"nov", "dec", "jan"}
    # quarters exactly Q4 + Q1
    quarters_present = {k.split("_")[1] for k in m if k.startswith("quarter_")}
    assert quarters_present == {"q1", "q4"}
    # both years, sharpe + count
    assert "year_2025_sharpe" in m and "year_2026_sharpe" in m
    assert "year_2025_count" in m and "year_2026_count" in m
    # window spans two OpEx weeks -> both categories observed
    assert "opex_opex_week_mean_pnl_r" in m
    assert "opex_non_opex_mean_pnl_r" in m
    # wom/dom keys are subsets of the full order (empty categories dropped)
    wom_present = {k.split("_")[1] for k in m if k.startswith("wom_")}
    assert wom_present <= {"w1", "w2", "w3", "w4", "w5"}
    dom_present = {int(k.split("_")[1]) for k in m if k.startswith("dom_")}
    assert dom_present <= set(range(1, 32))

    on_disk = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_calendar_labels_hand_check():
    dates = pd.Series(pd.to_datetime([
        "2025-11-03",  # Monday, day 3, W1, Nov, Q4
        "2025-12-19",  # 3rd Friday of Dec -> OpEx Week
        "2025-11-17",  # Monday of the Nov OpEx week (3rd Fri = Nov 21)
        "2025-11-14",  # Friday BEFORE the OpEx week
        "2025-11-24",  # Monday AFTER the OpEx week
    ]))
    labels = calendar_labels(dates)
    assert labels.loc[0, "dow"] == "Mon"
    assert labels.loc[0, "dom"] == 3
    assert labels.loc[0, "wom"] == "W1 (1-5)"
    assert labels.loc[0, "month"] == "Nov"
    assert labels.loc[0, "quarter"] == "Q4"
    assert labels.loc[0, "year"] == 2025
    assert labels.loc[1, "opex"] == "OpEx Week"
    assert labels.loc[2, "opex"] == "OpEx Week"
    assert labels.loc[3, "opex"] == "Non-OpEx"
    assert labels.loc[4, "opex"] == "Non-OpEx"

    # week_of_month fixed-threshold boundaries (verbatim)
    assert week_of_month(5) == "W1 (1-5)"
    assert week_of_month(6) == "W2 (6-10)"
    assert week_of_month(15) == "W3 (11-15)"
    assert week_of_month(20) == "W4 (16-20)"
    assert week_of_month(21) == "W5 (21+)"

    # is_opex_week directly: the 3rd Friday itself and 4 days before,
    # inclusive; nothing outside
    days = pd.Series(pd.to_datetime(
        ["2025-11-16", "2025-11-17", "2025-11-21", "2025-11-22"]))
    flags = is_opex_week(days)
    assert flags.tolist() == [False, True, True, False]


def _is_trades(ctx):
    from chiruta.analyses._conditions import run_backtest_trades
    return run_backtest_trades(ctx)


def test_trades_land_in_correct_buckets(ctx, result):
    """A known Monday trade appears in the Monday bin: dow_mon metrics equal
    the hand-selected Monday trades' count and mean pnl_R. Same for Nov."""
    trades = _is_trades(ctx)
    m = result["metrics"]

    mondays = trades[trades["Date"].dt.dayofweek == 0]
    assert len(mondays) >= 1
    assert m["dow_mon_count"] == len(mondays)
    assert m["dow_mon_mean_pnl_r"] == pytest.approx(
        mondays["pnl_R"].mean(), rel=1e-12)

    nov = trades[trades["Date"].dt.month == 11]
    assert len(nov) >= 1
    assert m["month_nov_count"] == len(nov)
    assert m["month_nov_mean_pnl_r"] == pytest.approx(
        nov["pnl_R"].mean(), rel=1e-12)


def test_annual_sharpe_formula(ctx, result):
    """Per-year Sharpe recomputed verbatim: mean/std(ddof=0)*sqrt(252),
    guarded to 0 when std <= 0."""
    trades = _is_trades(ctx)
    m = result["metrics"]
    for year, grp in trades.groupby(trades["Date"].dt.year):
        std = grp["pnl_R"].std(ddof=0)
        expected = (grp["pnl_R"].mean() / std * math.sqrt(252)
                    if std > 0 else 0.0)
        assert m[f"year_{int(year)}_sharpe"] == pytest.approx(expected,
                                                              rel=1e-12)
        assert m[f"year_{int(year)}_count"] == len(grp)
