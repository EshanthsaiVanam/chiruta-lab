"""Tests for chiruta/analyses/_conditions.py — the shared condition-analysis helper."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context
from chiruta.analyses._conditions import (bin_and_plot, bin_metrics,
                                  build_condition_result, category_and_plot,
                                  cut_and_plot, now_iso, run_backtest_trades)
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cond_helper")
    strategy_dir = tmp / "ORB_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260713_000000")


def _trades8():
    return pd.DataFrame({
        "Date": pd.date_range("2026-01-05", periods=8, freq="B"),
        "cond": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "pnl_R": [-1.0, -0.5, 0.5, 1.5, 2.0, 3.0, 4.0, 5.0],
    })


def test_quartile_bins_hand_verified(tmp_path):
    agg, path = bin_and_plot(_trades8(), "cond", tmp_path, "Condition", n_bins=4)
    assert list(agg["bucket"].astype(str)) == ["Q1\n(low)", "Q2", "Q3",
                                               "Q4\n(high)"]
    assert agg["mean_y"].tolist() == [-0.75, 1.0, 2.5, 4.5]
    assert agg["count"].tolist() == [2, 2, 2, 2]
    plot = Path(path)
    assert plot == tmp_path / "cond_4bins.png"
    assert plot.exists() and plot.stat().st_size > 0


def test_decile_labels(tmp_path):
    trades = pd.DataFrame({
        "Date": pd.date_range("2026-01-05", periods=10, freq="B"),
        "cond": [float(i) for i in range(1, 11)],
        "pnl_R": [float(i) for i in range(1, 11)],
    })
    agg, _ = bin_and_plot(trades, "cond", tmp_path, "Condition", n_bins=10)
    assert list(agg["bucket"].astype(str)) == [f"D{i}" for i in range(1, 11)]
    assert agg["count"].tolist() == [1] * 10
    assert agg["mean_y"].tolist() == trades["cond"].tolist()


def test_nan_condition_rows_dropped(tmp_path):
    trades = _trades8()
    trades.loc[len(trades)] = {"Date": pd.Timestamp("2026-01-15"),
                               "cond": np.nan, "pnl_R": 1.0}
    agg, _ = bin_and_plot(trades, "cond", tmp_path, "Condition", n_bins=4)
    assert int(agg["count"].sum()) == 8


def test_bin_and_plot_failures(tmp_path):
    with pytest.raises(ValueError, match="no trades"):
        bin_and_plot(_trades8().iloc[0:0], "cond", tmp_path, "C", n_bins=4)
    with pytest.raises(ValueError, match="non-NaN rows"):
        bin_and_plot(_trades8().head(3), "cond", tmp_path, "C", n_bins=4)
    constant = _trades8().assign(cond=5.0)
    with pytest.raises(ValueError, match="cannot qcut"):
        bin_and_plot(constant, "cond", tmp_path, "C", n_bins=4)


def test_bin_metrics_keys(tmp_path):
    agg, _ = bin_and_plot(_trades8(), "cond", tmp_path, "Condition", n_bins=4)
    assert bin_metrics(agg) == {
        "q1_mean_pnl_r": -0.75, "q1_count": 2,
        "q2_mean_pnl_r": 1.0, "q2_count": 2,
        "q3_mean_pnl_r": 2.5, "q3_count": 2,
        "q4_mean_pnl_r": 4.5, "q4_count": 2,
    }
    assert all("\n" not in k for k in bin_metrics(agg))
    prefixed = bin_metrics(agg, prefix="atr_")
    assert set(prefixed) == {f"atr_q{i}_{s}" for i in range(1, 5)
                             for s in ("mean_pnl_r", "count")}


def test_cut_and_plot_fixed_bins(tmp_path):
    # cond values 1..8 into fixed bins: (0,2]->{1,2}, (2,5]->{3,4,5},
    # (5,inf)->{6,7,8}; the (8,9] bin is empty and dropped (observed=True).
    bins = [0, 2, 5, 8.5, 100]
    labels = ["low", "mid", "high", "empty"]
    agg, path = cut_and_plot(_trades8(), "cond", bins, labels, tmp_path,
                             "Cond Level", "03_thresholds.png",
                             "Fixed Thresholds — Mean pnl_R")
    assert list(agg["bucket"].astype(str)) == ["low", "mid", "high"]
    assert agg["mean_y"].tolist() == [-0.75, 4.0 / 3.0, 4.0]
    assert agg["count"].tolist() == [2, 3, 3]
    plot = Path(path)
    assert plot == tmp_path / "03_thresholds.png"
    assert plot.exists() and plot.stat().st_size > 0

    # NaN condition rows dropped
    trades = _trades8()
    trades.loc[0, "cond"] = np.nan
    agg2, _ = cut_and_plot(trades, "cond", bins, labels, tmp_path,
                           "Cond Level", "03b.png", "t")
    assert int(agg2["count"].sum()) == 7

    with pytest.raises(ValueError, match="no trades"):
        cut_and_plot(_trades8().iloc[0:0], "cond", bins, labels, tmp_path,
                     "C", "x.png", "t")
    with pytest.raises(ValueError, match="no non-NaN"):
        cut_and_plot(_trades8().assign(cond=np.nan), "cond", bins, labels,
                     tmp_path, "C", "y.png", "t")


def test_category_and_plot(tmp_path):
    trades = _trades8().assign(
        label=["Mon", "Mon", "Tue", "Tue", "Tue", "Fri", "Fri", "Fri"])
    cats = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    agg, path = category_and_plot(trades, "label", cats, tmp_path,
                                  "Day", "01_dow.png", "Day — Mean pnl_R")
    # explicit category order respected; empty categories (Wed/Thu) dropped
    assert list(agg["bucket"].astype(str)) == ["Mon", "Tue", "Fri"]
    assert agg["mean_y"].tolist() == [-0.75, 4.0 / 3.0, 4.0]
    assert agg["count"].tolist() == [2, 3, 3]
    plot = Path(path)
    assert plot == tmp_path / "01_dow.png"
    assert plot.exists() and plot.stat().st_size > 0

    # NaN label rows dropped
    trades.loc[0, "label"] = np.nan
    agg2, _ = category_and_plot(trades, "label", cats, tmp_path,
                                "Day", "01b.png", "t")
    assert int(agg2["count"].sum()) == 7

    with pytest.raises(ValueError, match="no trades"):
        category_and_plot(trades.iloc[0:0], "label", cats, tmp_path,
                          "D", "x.png", "t")
    with pytest.raises(ValueError, match="no non-NaN"):
        category_and_plot(trades.assign(label=np.nan), "label", cats,
                          tmp_path, "D", "y.png", "t")


def test_run_backtest_trades_merges_shifted_features(ctx):
    trades = run_backtest_trades(ctx)
    assert len(trades) >= 1
    assert (trades["side"] != 0).all()
    assert {"Date", "pnl_R", "prev_close", "prev_day_ret", "ATR"} <= set(
        trades.columns)
    is_end = pd.Timestamp(STRATEGY_DOC["spec"]["dates"]["is_end"])
    assert trades["Date"].max() < is_end

    expected = ctx.frame.drop_duplicates(subset="day").set_index("day")
    for _, row in trades.iterrows():
        for col in ("prev_close", "prev_day_ret", "ATR"):
            want = expected.loc[row["Date"], col]
            got = row[col]
            assert (pd.isna(want) and pd.isna(got)) or want == got
    # atr_period=14 > 4 IS days: the merge must carry warm-up NaN through,
    # never fabricate values.
    assert trades["ATR"].isna().all()


def test_build_condition_result_validates(ctx, tmp_path):
    started_at = now_iso()
    artifacts = [{"type": "plot", "uri": "some/plot.png", "label": "bins"}]
    result = build_condition_result(
        ctx, "cond_helper_test", tmp_path,
        {"q1_mean_pnl_r": -0.75, "q1_count": 2}, artifacts, started_at)
    validate(result)
    assert result["category"] == "condition"
    assert result["verdicts"] == []
    assert result["artifacts"][-1] == {
        "type": "json", "uri": (tmp_path / "result.json").as_posix(),
        "label": "RunResult"}
    assert artifacts == [{"type": "plot", "uri": "some/plot.png",
                          "label": "bins"}]  # caller's list not mutated
    on_disk = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_helper_not_registered():
    import chiruta.analyses._conditions  # noqa: F401
    from chiruta import analyses
    assert all(cap.fn.__module__ != "analyses._conditions"
               for cap in discover().values())
