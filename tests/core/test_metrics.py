"""Metrics against hand-computed small arrays."""
import numpy as np
import pandas as pd
import pytest

from chiruta.engine.metrics import (
    block_bootstrap,
    bootstrap_sharpe_ci,
    cagr,
    compute_path_metrics,
    max_drawdown,
    monthly_performance_table,
    price2return,
    sharpe_ratio,
    summary_statistics,
)


def test_price2return_hand():
    # 110/100 - 1 = 0.10 ; 99/110 - 1 = -0.10
    out = price2return([100.0, 110.0, 99.0])
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(0.10)
    assert out[2] == pytest.approx(-0.10)


def test_sharpe_hand():
    # mean = 0.02; population std = sqrt(((0.01)^2 + 0 + (0.01)^2)/3)
    r = [0.01, 0.02, 0.03]
    expected = 0.02 / (0.01 * np.sqrt(2.0 / 3.0)) * np.sqrt(252)
    assert sharpe_ratio(r) == pytest.approx(expected)
    assert sharpe_ratio([0.01, 0.01]) == 0.0  # zero std -> 0 by convention


def test_cagr_hand():
    # total = 1.1*0.9 - 1 = -0.01 ; years = 2/252 ; CAGR = 0.99^126 - 1
    assert cagr([0.10, -0.10]) == pytest.approx(0.99 ** 126 - 1)
    assert cagr([]) == 0.0


def test_max_drawdown_hand():
    # nav 1.1, 0.88, 0.968 ; peak stays 1.1 ; worst dd = (0.88-1.1)/1.1 = -0.20
    assert max_drawdown([0.10, -0.20, 0.10]) == pytest.approx(-0.20)
    assert max_drawdown([0.05, 0.05]) == 0.0  # monotonic up -> no drawdown


def test_summary_statistics_hand():
    stats = summary_statistics([0.10, -0.10]).set_index("Metric")["Value"]
    assert stats["Total Return (%)"] == "-1.0000"       # 1.1*0.9 - 1
    assert stats["Sharpe Ratio"] == "0.000000"          # mean 0
    assert stats["Max Drawdown (%)"] == "-10.0000"
    assert stats["Win Rate (%)"] == "50.00"
    assert stats["Win Days"] == "1" and stats["Loss Days"] == "1"


def test_monthly_table_hand():
    table = monthly_performance_table(
        [0.10, 0.10], ["2026-01-15", "2026-02-15"])
    row = table.loc[2026]
    assert row["Jan"] == "10.00%"
    assert row["Feb"] == "10.00%"
    assert row["Year Total"] == "21.00%"  # 1.1*1.1 - 1


def test_bootstrap_sharpe_ci_deterministic_and_ordered():
    rng = np.random.default_rng(7)
    r = rng.normal(0.001, 0.01, 60)
    point1, lo1, hi1 = bootstrap_sharpe_ci(r, n_resamples=500, seed=42)
    point2, lo2, hi2 = bootstrap_sharpe_ci(r, n_resamples=500, seed=42)
    assert (point1, lo1, hi1) == (point2, lo2, hi2)  # seeded -> reproducible
    assert lo1 < hi1
    assert point1 == pytest.approx(sharpe_ratio(r))


def test_block_bootstrap_shape_and_contiguity():
    returns = np.arange(10) * 0.01  # distinct values -> blocks are locatable
    sims = block_bootstrap(returns, n_sim=8, block_size=3,
                           rng=np.random.default_rng(0))
    assert sims.shape == (8, 10)
    assert np.isin(sims, returns).all()
    # First block of first sim must be a contiguous slice of the original.
    first = sims[0, :3]
    starts = [s for s in range(8) if np.array_equal(returns[s:s + 3], first)]
    assert starts, "resampled block is not contiguous in the source series"


def test_compute_path_metrics_single_hand_path():
    m = compute_path_metrics(np.array([[0.10, -0.10]]), aum_0=100.0)
    assert m["aum_paths"][0] == pytest.approx([110.0, 99.0])
    assert m["final_aum"][0] == pytest.approx(99.0)
    assert m["cagr"][0] == pytest.approx(0.99 ** 126 - 1)
    assert m["sharpe"][0] == 0.0          # mean of [0.1, -0.1] is 0
    assert m["mdd"][0] == pytest.approx(-0.10)
    assert not m["ruin"][0]               # never below 50% of start
    assert compute_path_metrics(np.array([[0.10, -0.10]]), 100.0,
                                ruin_threshold=1.0)["ruin"][0]  # 99 < 100
