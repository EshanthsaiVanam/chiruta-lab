"""Tests for the volatility condition capability (chiruta/analyses/volatility.py)."""
import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.volatility import volatility_conditions
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

# ATR (period 14, min_periods=period, shift(1)) is NaN for the first 14
# trading days — the shared 4-day doc is far too short. Same widened window
# as the trend/vix tests: 49 IS business days, 35 ATR-valid.
VOL_DOC = copy.deepcopy(STRATEGY_DOC)
VOL_DOC["spec"]["dates"] = {"start": "2025-11-03", "is_end": "2026-01-09",
                            "end": "2026-01-13"}
IS_END = pd.Timestamp(VOL_DOC["spec"]["dates"]["is_end"])


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("volatility")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(VOL_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260713_000000")


def test_volatility_capability(ctx):
    registry = discover()
    assert registry["volatility"].category == "condition"
    assert registry["volatility"].stage == "conditions"

    result = run_capability("volatility", ctx)
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "volatility"
    assert result["metrics"]["n_trades"] >= 25, "synthetic run should trade"

    outdir = (Path(ctx.results_root) / "ORB_SYN" / "volatility"
              / "20260713_000000")
    for fname in ("01_atr_quintiles.png", "02_atr_deciles.png",
                  "03_realized_vol_quintiles.png", "result.json"):
        assert (outdir / fname).exists(), fname
        assert (outdir / fname).stat().st_size > 0, fname

    expected_bins = (("atr_", [f"q{i}" for i in range(1, 6)]
                      + [f"d{i}" for i in range(1, 11)]),
                     ("realized_vol_", [f"q{i}" for i in range(1, 6)]))
    for prefix, bins in expected_bins:
        for b in bins:
            assert f"{prefix}{b}_mean_pnl_r" in result["metrics"], (prefix, b)
            assert f"{prefix}{b}_count" in result["metrics"], (prefix, b)
    # ATR bins see only post-warm-up trades (first non-NaN ATR at trading
    # day 14) — still enough for deciles.
    atr_binned = sum(result["metrics"][f"atr_q{i}_count"] for i in range(1, 6))
    assert atr_binned >= 10

    on_disk = json.loads((outdir / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_volatility_conditions_match_hand_computation(ctx):
    """Pin both condition columns by independent recomputation from raw
    intraday bars (valid on SyntheticProvider: daily bars aggregate the same
    minutes, and VOL_DOC uses daily_adjustment=raw)."""
    frame = ctx.frame[ctx.frame["day"] < IS_END]
    conds = volatility_conditions(frame).set_index("day")
    daily = frame.groupby("day").agg(open=("open", "first"),
                                     high=("high", "max"),
                                     low=("low", "min"),
                                     close=("close", "last"))
    assert len(daily) > 25

    # TR/ATR recomputed exactly as the frozen engine's data.calculate_atr does
    # (HC/LC/HL max; TR row 0 is valid because max skips NaN).
    prev_close = daily["close"].shift(1)
    tr = pd.concat([(daily["high"] - prev_close).abs(),
                    (prev_close - daily["low"]).abs(),
                    (daily["high"] - daily["low"]).abs()], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean().shift(1)
    rvol = daily["close"].pct_change().rolling(5).std().shift(1)

    # split_adj == 1.0 exactly on synthetic data: daily dOpen IS the first
    # intraday open (1D bars aggregate the same minutes).
    dopen = frame.drop_duplicates(subset="day").set_index("day")["dOpen"]
    assert (daily["open"] == dopen).all()

    for i, day in enumerate(daily.index):
        if i >= 14:  # ATR: TR of days t-14..t-1 fill the first full window
            assert conds.loc[day, "ATR_prev"] == pytest.approx(
                atr.iloc[i], rel=1e-12)
        else:
            assert pd.isna(conds.loc[day, "ATR_prev"])
        if i >= 6:   # realized_vol: returns of days t-5..t-1
            assert conds.loc[day, "realized_vol"] == pytest.approx(
                rvol.iloc[i], rel=1e-12)
        else:
            assert pd.isna(conds.loc[day, "realized_vol"])
    # Exact warm-up boundaries: ATR NaN through row 13, first valid row 14;
    # realized_vol NaN through row 5, first valid row 6.
    assert pd.notna(conds["ATR_prev"].iloc[14])
    assert pd.notna(conds["realized_vol"].iloc[6])


def test_volatility_conditions_ignore_post_entry_data(ctx):
    """No condition may use post-entry data: garbling the last IS day's bars
    — high/low/close on ALL bars, open on all bars EXCEPT the day's first —
    must leave every condition value unchanged. The first bar's 9:30 open is
    exempt because split_adj legitimately consumes it (same-day but
    pre-entry, exact). Trips if anyone removes a shift.
    """
    frame = (ctx.frame[ctx.frame["day"] < IS_END]
             .sort_values("caldt").reset_index(drop=True))
    base = volatility_conditions(frame)

    tampered = frame.copy()
    last_day = tampered["day"].max()
    day_rows = tampered.index[tampered["day"] == last_day]
    tampered.loc[day_rows, ["high", "low", "close"]] *= 10.0
    tampered.loc[day_rows[1:], "open"] *= 10.0  # first-bar open exempt
    pd.testing.assert_frame_equal(volatility_conditions(tampered), base)


def test_split_adj_applied():
    """Pin the ATR x split_adj multiplication with a hand-built frame where
    dOpen differs from the first intraday open (synthetic ctx can't:
    split_adj is exactly 1.0 there)."""
    day = pd.Timestamp("2026-01-05")
    frame = pd.DataFrame({
        "caldt": pd.date_range("2026-01-05 09:30", periods=3, freq="1min"),
        "day": [day] * 3,
        "open": [100.0, 101.0, 102.0],   # first intraday open = 100
        "prev_close": [99.0] * 3,
        "ATR": [4.0] * 3,
        "dOpen": [200.0] * 3,            # split_adj = 100/200 = 0.5
    })
    conds = volatility_conditions(frame)
    assert len(conds) == 1
    assert conds["ATR_prev"].iloc[0] == pytest.approx(4.0 * 0.5)
