"""Tests for the book_corr validation capability (chiruta/analyses/book_corr.py).

Daily-return correlation of a candidate
strategy vs the existing book (equal-weight combined) AND vs each member,
each pair carrying its OWN sample length (the days the pair's two combined
IS+OOS series actually overlap — an inner join, not the whole book's
0-filled union portfolio.py's own correlation_matrix uses, because a
per-pair sample length is only meaningful if it can differ pair to pair).

Multi-strategy, like chiruta/analyses/portfolio.py: `run(ctx)`
(single-strategy Context) refuses with guidance toward calling `build()`
directly. There is no CLI wiring for it.

Member CSVs are FABRICATED directly (pd.DataFrame.to_csv), never produced
by running backtest/oos/lock — these tests never touch the OOS split, the
manifest, or any lock.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.book_corr import (book_correlation_matrix, build,
                                correlation_bar_frame, pair_correlation)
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


# -- registry ---------------------------------------------------------------

def test_registry_metadata():
    registry = discover()
    assert registry["book_corr"].category == "validation"


def test_run_capability_refuses_single_ctx(tmp_path):
    import yaml
    sdir = tmp_path / "ORB_SYN"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(STRATEGY_DOC),
                                        encoding="utf-8")
    ctx = make_context(sdir, SyntheticProvider(seed=42),
                       results_root=tmp_path / "results", root=REPO_ROOT,
                       timestamp="20260901_300000")
    with pytest.raises(ValueError, match="book_corr.build"):
        run_capability("book_corr", ctx)


# -- pair_correlation (hand-checked) -----------------------------------------

def test_pair_correlation_orthogonal_is_zero():
    a = _member_df([2, 0, 2, 0])
    b = _member_df([2, 2, 0, 0])
    got = pair_correlation(a, b)
    assert got["correlation"] == pytest.approx(0.0, abs=1e-9)
    assert got["n"] == 4


def test_pair_correlation_identical_is_one():
    a = _member_df([1, 2, 3, 4])
    got = pair_correlation(a, a.copy())
    assert got["correlation"] == pytest.approx(1.0)
    assert got["n"] == 4


def test_pair_correlation_opposite_is_minus_one():
    a = _member_df([1, 2, 3, 4])
    b = _member_df([-1, -2, -3, -4])
    got = pair_correlation(a, b)
    assert got["correlation"] == pytest.approx(-1.0)


def test_pair_correlation_sample_length_is_the_inner_join():
    """Two series covering DIFFERENT date ranges get a smaller, honestly
    distinct sample length than a book-wide 0-filled union would report."""
    later_dates = pd.to_datetime(["2026-01-07", "2026-01-08", "2026-01-09",
                                  "2026-01-10"])
    a = _member_df([1, 2, 3, 4], dates=DATES)
    b = _member_df([1, 2, 3, 4], dates=later_dates)
    got = pair_correlation(a, b)
    assert got["n"] == 2  # only 01-07 and 01-08 overlap


def test_pair_correlation_below_two_overlapping_days_is_undefined():
    later_dates = pd.to_datetime(["2026-02-01", "2026-02-02", "2026-02-03",
                                  "2026-02-04"])
    a = _member_df([1, 2, 3, 4], dates=DATES)
    b = _member_df([1, 2, 3, 4], dates=later_dates)
    got = pair_correlation(a, b)
    assert got["correlation"] is None
    assert got["n"] == 0


# -- build(): the real capability --------------------------------------------

def test_build_declines_with_an_empty_book(tmp_path):
    candidate = _write_member(tmp_path, "CANDIDATE", [1, -1, 2, -2])
    result = build(candidate, [], tmp_path, "20260901_300001")
    validate(result)
    assert result["status"] == "declined"
    assert result["verdicts"] == []
    assert "book" in result["decline"]["reason"].lower()


def test_build_reports_vs_book_and_vs_each_member(tmp_path):
    candidate = _write_member(tmp_path, "CANDIDATE", [2, 0, 2, 0])
    m1 = _write_member(tmp_path, "MEMBER_A", [2, 2, 0, 0])
    m2 = _write_member(tmp_path, "MEMBER_B", [2, 0, 2, 0])  # identical to candidate
    result = build(candidate, [m1, m2], tmp_path,
                   "20260901_300002")
    validate(result)
    assert result["status"] == "pass"
    assert result["verdicts"] == []
    m = result["metrics"]
    assert m["book_corr_vs_book_n"] > 0
    assert -1.0 <= m["book_corr_vs_book_correlation"] <= 1.0
    assert m["book_corr_vs_member_a_correlation"] == pytest.approx(0.0,
                                                                   abs=1e-9)
    assert m["book_corr_vs_member_a_n"] == 4
    assert m["book_corr_vs_member_b_correlation"] == pytest.approx(1.0)
    assert m["book_corr_n_book_members"] == 2


def test_build_writes_result_json_and_note(tmp_path):
    candidate = _write_member(tmp_path, "CANDIDATE", [1, -1, 2, -2])
    m1 = _write_member(tmp_path, "MEMBER_A", [1, 1, -1, -1])
    result = build(candidate, [m1], tmp_path, "20260901_300003")
    validate(result)
    for art in result["artifacts"]:
        path = Path(art["uri"])
        assert path.exists()
        assert path.stat().st_size > 0


def test_book_correlation_matrix_is_symmetric_with_unit_diagonal():
    a = _member_df([2, 0, 2, 0])
    b = _member_df([2, 2, 0, 0])
    c = _member_df([1, 2, 3, 4])
    mat = book_correlation_matrix({"A": a, "B": b, "C": c})
    assert mat.loc["A", "A"] == pytest.approx(1.0)
    assert mat.loc["A", "B"] == pytest.approx(mat.loc["B", "A"])


# -- undefined is not zero ---------------------------------------------------

def test_one_overlapping_day_reports_its_real_sample_length():
    """A single overlapping day cannot yield a
    correlation, but it IS one overlapping day. Reporting n=0 told the note
    the series never overlapped at all."""
    a = pd.DataFrame({"Date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                      "pnl_R": [1.0, 2.0]})
    b = pd.DataFrame({"Date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                      "pnl_R": [3.0, 4.0]})
    got = pair_correlation(a, b)
    assert got == {"correlation": None, "n": 1}


def test_zero_overlap_still_reports_zero():
    a = pd.DataFrame({"Date": pd.to_datetime(["2024-01-01"]), "pnl_R": [1.0]})
    b = pd.DataFrame({"Date": pd.to_datetime(["2024-06-01"]), "pnl_R": [2.0]})
    assert pair_correlation(a, b) == {"correlation": None, "n": 0}


def test_the_chart_omits_undefined_correlations_rather_than_plotting_zero():
    """`correlation or 0.0` drew an undefined
    correlation as a measured 0.0 next to its real sample count -- a member
    with 100 constant days appeared as 'uncorrelated over 100 days' when the
    truth is that no correlation exists for it. Undefined bars are omitted
    and named instead."""
    vs_book = {"correlation": 0.4, "n": 50}
    vs_members = {"A": {"correlation": None, "n": 100},
                  "B": {"correlation": -0.2, "n": 50}}
    bar_df, omitted = correlation_bar_frame(vs_book, vs_members, ["A", "B"])
    assert list(bar_df["bucket"]) == ["BOOK", "B"]
    assert list(bar_df["mean_y"]) == [0.4, -0.2]
    assert omitted == ["A"]
