"""Known-answer engine tests: 3 hand-derived synthetic days (independently verified).

Cases (ORB-mode: next_bar_open + gap_aware, or_candles=2, entry at bar-3 open):
  1. long, EOD exit          — AUM 25145.392, pnl_R 0.581568, 208 shares
  2. short, gap-through stop — bar 5 opens beyond the stop; fills at the
                               worse price (the open): AUM 24626.022
  3. zero signal             — OR close == day open -> sign 0 -> no trade
Values verified three ways before coding: hand arithmetic, engine run, and
an independent blind recomputation.
"""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.engine.engine import (
    RESULT_CSV_COLUMNS,
    EngineConfigError,
    load_strategy,
    results_csv_frame,
    run_backtest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

STRATEGY_DOC = {
    "spec": {
        "contract": "strategy_spec.v2",
        "schema_version": 2,
        "name": "ORB_TEST",
        "version": 1,
        "symbol": "TEST",
        "dates": {"start": "2026-01-05", "is_end": "2026-01-07", "end": "2026-01-07"},
        "params": {"or_candles": 2},
        "costs": {
            "commission": {"value": 0.0005, "unit": "per_share"},
            "slippage": {"value": 0.0, "unit": "per_share"},
        },
        "signal_ref": "chiruta/examples/orb_demo/signal.py",
        "execution": {
            "entry_type": "next_bar_open",
            "stop_fill": "gap_aware",
            "atr_period": 14,
            "daily_adjustment": "raw",
        },
    },
    "engine": {
        "setup_bars": 2,
        "risk": 0.01,
        "max_Lev": 4,
        "AUM_0": 25000,
        "one_trade_per_day": True,
        "stop_tp_conflict": "earliest_hit_wins",
    },
}


@pytest.fixture
def orb2(tmp_path):
    """The real ORB signal under a 2-bar setup config, via load_strategy."""
    (tmp_path / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    spec, config, params, generate = load_strategy(tmp_path, root=REPO_ROOT)
    return config, params, generate


def day_frame(day: str, bars, d_open: float) -> pd.DataFrame:
    ts = pd.Timestamp(day)
    return pd.DataFrame({
        "caldt": [ts + pd.Timedelta(hours=9, minutes=30 + i) for i in range(len(bars))],
        "open": [b[0] for b in bars], "high": [b[1] for b in bars],
        "low": [b[2] for b in bars], "close": [b[3] for b in bars],
        "volume": 1000, "day": ts, "dOpen": d_open,
        "ATR": float("nan"), "prev_close": float("nan"),
        "prev_day_ret": float("nan"),
    })


SEED_DAY = [(100.0, 100.0, 100.0, 100.0)] * 3  # day 0 only seeds AUM

CASE1_LONG_EOD = [
    (100.00, 100.50, 99.50, 100.40),
    (100.40, 100.80, 100.20, 100.60),
    (100.70, 101.00, 100.50, 100.90),
    (100.90, 101.20, 100.70, 101.10),
    (101.10, 101.50, 101.00, 101.40),
]
CASE2_SHORT_GAP_STOP = [
    (200.00, 200.30, 199.00, 199.20),
    (199.20, 199.50, 198.80, 199.00),
    (198.90, 199.10, 198.50, 198.70),
    (199.00, 200.00, 198.80, 199.90),
    (201.00, 201.50, 200.80, 201.20),  # opens beyond the 200.30 stop
]
CASE3_ZERO_SIGNAL = [
    (150.00, 150.20, 149.80, 150.10),
    (150.10, 150.30, 149.90, 150.00),  # OR close == day open -> side 0
    (150.05, 150.15, 149.95, 150.05),
    (150.05, 150.10, 149.90, 150.00),
    (150.00, 150.20, 149.95, 150.10),
]


def run_case(orb2, bars):
    config, params, generate = orb2
    p = pd.concat([
        day_frame("2026-01-05", SEED_DAY, 100.0),
        day_frame("2026-01-06", bars, bars[0][0]),
    ], ignore_index=True)
    results, diag = run_backtest(p, config, params, generate)
    assert results.loc[0, "AUM"] == 25000  # seed day untouched
    return results.iloc[1], results, diag


def test_case1_long_eod_exit(orb2):
    row, results, diag = run_case(orb2, CASE1_LONG_EOD)
    assert row["shares"] == 208
    assert row["side"] == 1 and row["in_trade"] == 1
    assert row["AUM"] == pytest.approx(25145.392, abs=1e-6)
    assert row["pnl_R"] == pytest.approx(0.581568, abs=1e-9)
    assert row["margin_pct"] == pytest.approx(20.9456, abs=1e-9)
    assert diag["n_long"] == 1 and diag["n_eod"] == 1 and diag["n_stopped"] == 0


def test_case2_short_stopped_gap_through(orb2):
    row, results, diag = run_case(orb2, CASE2_SHORT_GAP_STOP)
    assert row["shares"] == 178
    assert row["side"] == -1 and row["in_trade"] == 1
    # Fill at the bar OPEN (201.00), the worse price, not the stop (200.30).
    assert row["AUM"] == pytest.approx(24626.022, abs=1e-6)
    assert row["pnl_R"] == pytest.approx(-1.495912, abs=1e-9)
    assert row["margin_pct"] == pytest.approx(35.4042, abs=1e-9)
    assert diag["n_short"] == 1 and diag["n_stopped"] == 1 and diag["n_eod"] == 0


def test_case3_zero_signal_no_trade(orb2):
    row, results, diag = run_case(orb2, CASE3_ZERO_SIGNAL)
    assert row["AUM"] == 25000.0
    assert row["pnl_R"] == 0.0
    assert row["side"] == 0 and row["in_trade"] == 0
    assert row["shares"] == 0 and row["margin_pct"] == 0.0
    assert diag["n_no_trade"] == 1
    assert diag["n_long"] == diag["n_short"] == 0


def test_csv_columns_match_v1_reference(orb2):
    _, results, _ = run_case(orb2, CASE1_LONG_EOD)
    csv = results_csv_frame(results)
    assert list(csv.columns) == RESULT_CSV_COLUMNS
    assert RESULT_CSV_COLUMNS == ["Date", "AUM", "pnl_R", "in_trade",
                                  "shares", "margin_pct"]


def test_example_strategy_package_loads():
    spec, config, params, generate = load_strategy(
        REPO_ROOT / "chiruta" / "examples" / "orb_demo", root=REPO_ROOT)
    assert spec["name"] == "orb_demo"
    assert callable(generate)
    assert config.entry_type == "next_bar_open"


def test_engine_refuses_spec_missing_a_knob(tmp_path):
    import copy
    doc = copy.deepcopy(STRATEGY_DOC)
    del doc["spec"]["execution"]["daily_adjustment"]
    (tmp_path / "strategy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(EngineConfigError, match="daily_adjustment"):
        load_strategy(tmp_path, root=REPO_ROOT)
