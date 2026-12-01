"""Tests for the portfolio_corr validation capability
(chiruta/analyses/portfolio_corr.py).

Correlation-aware weights across a book
of strategies via EQUAL RISK CONTRIBUTION (Maillard, Roncalli & Teiletche
2010, Journal of Portfolio Management 36(4), "The Properties of Equally
Weighted Risk Contribution Portfolios") -- each asset's contribution to
total portfolio risk equalised, solved natively from the return covariance
matrix. Weights are REPORTED ONLY: nothing in this codebase applies them to
size a position, and nothing here grades a strategy against them --
`verdicts` is always `[]`.

Multi-strategy, like chiruta/analyses/portfolio.py and
chiruta/analyses/book_corr.py: `run(ctx)` (single-strategy Context) refuses
with guidance toward calling `build()` directly. No CLI wiring -- the same
conservative choice book_corr.py records for itself.

Member CSVs are FABRICATED directly (pd.DataFrame.to_csv), never produced by
running backtest/oos/lock -- these tests never touch the OOS split, the
manifest, or any lock.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.portfolio_corr import (build, common_sample, covariance_matrix,
                                     erc_weights)
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]
DATES = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07",
                        "2026-01-08"])


def _member_df(pnl, dates=DATES) -> pd.DataFrame:
    n = len(dates)
    return pd.DataFrame({"Date": dates, "AUM": 25000.0, "pnl_R": pnl,
                         "in_trade": [1] * n, "shares": [10] * n,
                         "margin_pct": [1.0] * n})


def _write_member(tmp_path, name: str, pnl, dates=DATES) -> dict:
    is_csv = tmp_path / f"{name}_is.csv"
    oos_csv = tmp_path / f"{name}_oos.csv"
    df = _member_df(pnl, dates)
    df.iloc[: len(df) // 2].to_csv(is_csv, index=False)
    df.iloc[len(df) // 2:].to_csv(oos_csv, index=False)
    return {"name": name, "spec_hash": "a" * 64, "data_hash": "b" * 64,
           "is_csv": is_csv, "oos_csv": oos_csv}


# -- registry -----------------------------------------------------------

def test_registry_metadata():
    registry = discover()
    assert registry["portfolio_corr"].category == "validation"


def test_run_capability_refuses_single_ctx(tmp_path):
    import yaml
    sdir = tmp_path / "ORB_SYN"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(STRATEGY_DOC),
                                        encoding="utf-8")
    ctx = make_context(sdir, SyntheticProvider(seed=42),
                       results_root=tmp_path / "results", root=REPO_ROOT,
                       timestamp="20260901_400000")
    with pytest.raises(ValueError, match="portfolio_corr.build"):
        run_capability("portfolio_corr", ctx)


# -- erc_weights: the ERC solver, hand-checked (no fixtures, no I/O) ----

def test_erc_weights_two_uncorrelated_assets_matches_closed_form():
    """Two uncorrelated assets with volatilities 1 and 2: the closed-form
    ERC answer is w1 = 2/3, w2 = 1/3 (equal risk contribution requires
    w1^2 * var1 == w2^2 * var2 with var1=1, var2=4, so w1 = 2*w2, and
    w1 + w2 == 1). Literal expected values -- not derived from the code
    under test."""
    cov = np.array([[1.0, 0.0], [0.0, 4.0]])
    w, converged, n_iter = erc_weights(cov)
    assert w[0] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert w[1] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert converged is True
    assert n_iter > 0


def test_erc_weights_symmetric_assets_are_equal_weighted():
    """Three assets with identical variance and identical pairwise
    correlation are, by symmetry, equal-weighted at 1/3 each."""
    cov = np.array([[1.0, 0.2, 0.2],
                    [0.2, 1.0, 0.2],
                    [0.2, 0.2, 1.0]])
    w, converged, _ = erc_weights(cov)
    assert w == pytest.approx([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], abs=1e-6)
    assert converged is True


def test_erc_weights_sum_to_one():
    cov = np.array([[2.0, 0.3], [0.3, 1.0]])
    w, _converged, _ = erc_weights(cov)
    assert sum(w) == pytest.approx(1.0, abs=1e-9)


def test_erc_weights_equalises_risk_contribution():
    """The defining property, checked directly on the solver's own output:
    at convergence, every asset's risk contribution w_i * (cov @ w)_i is
    the same (up to tolerance), independent of the closed-form test above."""
    cov = np.array([[3.0, 0.5, 0.1],
                    [0.5, 1.0, 0.2],
                    [0.1, 0.2, 0.7]])
    w, converged, _ = erc_weights(cov)
    assert converged is True
    rc = w * (cov @ w)
    assert rc[0] == pytest.approx(rc[1], abs=1e-6)
    assert rc[1] == pytest.approx(rc[2], abs=1e-6)


# -- common_sample: the N-way overlap (reuses book_corr's inner-join idea) -

def test_common_sample_is_the_n_way_intersection():
    later = pd.to_datetime(["2026-01-07", "2026-01-08", "2026-01-09",
                            "2026-01-10"])
    a = _member_df([1, 2, 3, 4], dates=DATES)
    b = _member_df([1, 2, 3, 4], dates=later)
    sample = common_sample({"A": a, "B": b})
    assert len(sample) == 2  # only 01-07 and 01-08 overlap
    assert set(sample.columns) == {"Date", "A", "B"}


def test_covariance_matrix_diagonal_is_variance():
    a = _member_df([1, 2, 3, 4])
    b = _member_df([4, 3, 2, 1])
    sample = common_sample({"A": a, "B": b})
    cov = covariance_matrix(sample, ["A", "B"])
    assert cov.loc["A", "A"] == pytest.approx(np.var([1, 2, 3, 4], ddof=1))


# -- build(): the real capability ----------------------------------------

def test_build_declines_with_fewer_than_two_members(tmp_path):
    m1 = _write_member(tmp_path, "SOLO", [1, -1, 2, -2])
    result = build([m1], tmp_path, "20260901_400001")
    validate(result)
    assert result["status"] == "declined"
    assert result["verdicts"] == []
    assert "member" in result["decline"]["reason"].lower()


def test_build_declines_with_no_return_overlap(tmp_path):
    later = pd.to_datetime(["2026-03-01", "2026-03-02", "2026-03-03",
                            "2026-03-04"])
    m1 = _write_member(tmp_path, "A", [1, -1, 2, -2], dates=DATES)
    m2 = _write_member(tmp_path, "B", [1, -1, 2, -2], dates=later)
    result = build([m1, m2], tmp_path, "20260901_400002")
    validate(result)
    assert result["status"] == "declined"
    assert result["verdicts"] == []
    assert "overlap" in result["decline"]["reason"].lower()


def test_build_reports_weights_and_never_applies_them(tmp_path):
    m1 = _write_member(tmp_path, "MEMBER_A", [2, -2, 2, -2])
    m2 = _write_member(tmp_path, "MEMBER_B", [1, -1, 1, -1])
    result = build([m1, m2], tmp_path, "20260901_400003")
    validate(result)
    assert result["status"] == "pass"
    assert result["verdicts"] == []
    m = result["metrics"]
    assert m["portfolio_corr_n_members"] == 2
    assert m["portfolio_corr_n_overlap_days"] == 4
    assert m["portfolio_corr_weight_member_a"] + m["portfolio_corr_weight_member_b"] \
        == pytest.approx(1.0, abs=1e-6)
    # the hard rule: weights are reported numbers, nothing applies them
    assert m["portfolio_corr_weights_applied"] is False


def test_build_writes_result_json_and_note(tmp_path):
    m1 = _write_member(tmp_path, "MEMBER_A", [1, -1, 2, -2])
    m2 = _write_member(tmp_path, "MEMBER_B", [1, 1, -1, -1])
    result = build([m1, m2], tmp_path, "20260901_400004")
    validate(result)
    for art in result["artifacts"]:
        path = Path(art["uri"])
        assert path.exists()
        assert path.stat().st_size > 0


# -- negative covariance is not degeneracy ----------------------------------

def test_erc_solves_a_positive_definite_matrix_with_negative_covariance():
    """The old multiplicative sweep divided by a risk
    contribution, so the first iterate's negative rc was treated as terminal
    and it returned the equal-weight start with converged=False -- which
    build() then published under the ERC weight fields with pass status.

    The reviewer's matrix is positive definite (eigenvalues 0.379, 4.621) and
    HAS a valid long-only ERC solution: w = [2/3, 1/3] contributes 1/9 each,
    against the [0.5, 0.5] / [-0.125, 0.625] the solver returned."""
    cov = np.array([[1.0, -1.5], [-1.5, 4.0]])
    w, converged, _iters = erc_weights(cov)
    assert converged is True
    assert w == pytest.approx([2.0 / 3.0, 1.0 / 3.0], abs=1e-9)
    rc = w * (cov @ w)
    assert rc == pytest.approx([1.0 / 9.0, 1.0 / 9.0], abs=1e-9)


# -- converged before the first mutation ------------------------------------

def test_erc_returns_immediately_when_equal_weights_already_converge():
    """The solver used to mutate the equal-weight start before
    testing whether it already satisfied equal risk contribution. For
    [[1,-0.999],[-0.999,1]] equal weights [0.5,0.5] ALREADY have exactly
    equal risk contributions; the old solver returned approximately
    [0.49999532, 0.50000468], converged=False after 1000 sweeps -- it moved
    away from, and never found its way back to, an already-exact answer."""
    cov = np.array([[1.0, -0.999], [-0.999, 1.0]])
    w, converged, n_iter = erc_weights(cov)
    assert converged is True
    assert w == pytest.approx([0.5, 0.5], abs=1e-9)
    assert n_iter == 0
