"""turn_of_month: the Ariel (1987, JFE) turn-of-month calendar window plus
day-of-week cross-conditioning -- end to end on SyntheticProvider.

WHAT THIS FILE IS FOR. Not seasonality.py's day-of-week/week-of-month
charts -- those are unchanged and untested here. This is the CONTRACT and
HONESTY test for a NEW capability: that it runs, emits a valid
run_result.v1, emits NO verdict, reads no bar at or past is_end, computes
the TOM window exactly as Ariel (1987) defines it (pinned by hand on a
known calendar span, never by interpolating the function under test into
its own assertion), and serves its two caveats (the McLean & Pontiff 2016
decay flag and the window-definition caveat) in the description and
metrics a surface will render, not only in a source comment.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses import turn_of_month as TOM
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

REPO_ROOT = Path(__file__).resolve().parents[2]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

#: The verbatim decay flag the capability must serve in the payload.
DECAY_FLAG = ("Calendar effects decay post-publication (McLean & Pontiff "
              "2016). Weak conditioning variable.")

STRATEGY_DOC = {
    "spec": {
        "contract": "strategy_spec.v2",
        "schema_version": 2,
        "name": "ORB_TURNOFMONTH_SYN",
        "version": 1,
        "symbol": "SYN",
        "dates": {"start": "2023-01-02", "is_end": "2025-07-01",
                  "end": "2025-09-01"},
        "params": {"or_candles": 5},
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
        "setup_bars": 5, "risk": 0.01, "max_Lev": 4, "AUM_0": 25000,
        "one_trade_per_day": True, "stop_tp_conflict": "earliest_hit_wins",
    },
}


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("turnofmonth")
    strategy_dir = tmp / "ORB_TURNOFMONTH_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=13),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260901_000000")


@pytest.fixture(scope="module")
def result(ctx):
    return run_capability("turn_of_month", ctx)


# -- the window definition, pinned BY HAND on a known calendar span --------

def test_turn_of_month_window_matches_ariels_definition_by_hand():
    """Ariel (1987) footnote 3: the 'first half' proxy is the first nine
    trading days of the TRADING month, where trading-month day 1 is the
    last trading day of the calendar month (his 'day -1'). That is: the
    last trading day of month M, plus the first eight trading days of
    month M+1. Pinned against a hand-picked business-day span straddling
    January/February 2024 -- January 31, 2024 is a Wednesday (real
    calendar), so this is not a contrived week.

    LITERAL assertion: the expected date sets are typed out by hand, never
    derived from calling turn_of_month_labels a second way.
    """
    trading_days = pd.bdate_range("2024-01-25", "2024-02-16")
    labels = TOM.turn_of_month_labels(trading_days)

    expected_tom = {
        "2024-01-31",  # last trading day of January == Ariel's day -1
        "2024-02-01", "2024-02-02", "2024-02-05", "2024-02-06",
        "2024-02-07", "2024-02-08", "2024-02-09", "2024-02-12",
        # first EIGHT trading days of February
    }
    expected_non_tom = {
        "2024-01-25", "2024-01-26", "2024-01-29", "2024-01-30",
        "2024-02-13", "2024-02-14", "2024-02-15", "2024-02-16",
    }
    assert len(expected_tom) == 9
    assert len(expected_non_tom) == 8
    assert len(expected_tom) + len(expected_non_tom) == len(trading_days)

    got_tom = set(labels.index[labels == "TOM"].strftime("%Y-%m-%d"))
    got_non_tom = set(labels.index[labels == "NON_TOM"].strftime("%Y-%m-%d"))
    assert got_tom == expected_tom
    assert got_non_tom == expected_non_tom


def test_a_month_end_absent_from_trading_days_tags_nothing_around_it():
    """Positional convention (same as _calendar.py:prior_trading_day): a
    month boundary the instrument never traded through contributes no TOM
    day. A span that starts and ends strictly INSIDE one calendar month
    (no month boundary at all) must be entirely NON_TOM."""
    trading_days = pd.bdate_range("2024-03-05", "2024-03-15")
    labels = TOM.turn_of_month_labels(trading_days)
    assert (labels == "NON_TOM").all()


# -- registration ------------------------------------------------------------

def test_registered_as_an_is_only_condition_capability():
    from chiruta.engine.guards import IS_ONLY_STAGES
    reg = discover()["turn_of_month"]
    assert reg.category == "condition"
    assert reg.stage in IS_ONLY_STAGES


def test_runs_and_validates_against_the_contract(result):
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "turn_of_month"


def test_emits_no_verdict(result):
    assert result["verdicts"] == []


def test_every_artifact_exists_is_non_empty_and_pngs_are_really_pngs(result):
    for art in result["artifacts"]:
        path = Path(art["uri"])
        assert path.exists(), art["uri"]
        assert path.stat().st_size > 0, art["uri"]
        if path.suffix.lower() == ".png":
            assert path.read_bytes()[:8] == PNG_MAGIC, path


def test_the_result_on_disk_is_the_result_that_was_returned(ctx, result):
    on_disk = json.loads(
        (Path(ctx.results_root) / ctx.strategy / "turn_of_month"
         / ctx.timestamp / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_no_row_is_dated_at_or_past_is_end(ctx, result):
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("turn_of_month.csv"))
    table = pd.read_csv(uri, parse_dates=["day"])
    assert table["day"].max() < is_end


@pytest.fixture(scope="module")
def perturbed_result(ctx, tmp_path_factory):
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])

    def perturb(bars, date_col):
        out = bars.copy()
        mask = out[date_col] >= is_end
        assert mask.any(), "perturbation is vacuous"
        for col in ("open", "high", "low", "close", "dOpen", "ATR",
                    "prev_close", "prev_day_ret"):
            if col in out.columns:
                out.loc[mask, col] = out.loc[mask, col] * 1.37 + 11.0
        if "volume" in out.columns:
            out.loc[mask, "volume"] = out.loc[mask, "volume"] * 3
        return out

    perturbed = dataclasses.replace(
        ctx, frame=perturb(ctx.frame, "day"),
        results_root=tmp_path_factory.mktemp("turnofmonth_oos_perturbed"))
    return run_capability("turn_of_month", perturbed)


def test_reads_no_bar_at_or_past_is_end(result, perturbed_result):
    clean = json.dumps(result["metrics"], sort_keys=True)
    moved = json.dumps(perturbed_result["metrics"], sort_keys=True)
    assert clean == moved


def test_does_not_write_a_different_in_sample_csv_out_of_sample(
        result, perturbed_result):
    def csvs(r):
        return {Path(a["uri"]).name: Path(a["uri"]).read_bytes()
                for a in r["artifacts"]
                if Path(a["uri"]).suffix.lower() == ".csv"}
    clean, moved = csvs(result), csvs(perturbed_result)
    assert clean
    assert set(clean) == set(moved)
    for name, body in clean.items():
        assert body == moved[name], name


# -- the caveats are SERVED, not commented -----------------------------------

def test_the_decay_flag_is_served_verbatim_in_metrics(result):
    assert result["metrics"]["tom_decay_flag"] == DECAY_FLAG


def test_the_decay_flag_is_served_verbatim_in_the_description():
    assert DECAY_FLAG in discover()["turn_of_month"].description


def test_the_decay_flag_is_served_verbatim_in_the_note(result):
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("turn_of_month.md"))
    text = Path(uri).read_text(encoding="utf-8")
    assert DECAY_FLAG in text


def test_the_window_definition_caveat_cites_ariel_and_is_served(result):
    m = result["metrics"]
    assert "tom_window_caveat" in m
    assert "Ariel" in m["tom_window_caveat"]
    assert "1987" in m["tom_window_caveat"]


def test_the_description_declares_no_verdict():
    text = discover()["turn_of_month"].description.lower()
    assert "no verdict" in text


# -- what is NEW vs what seasonality.py already covers -----------------------

def test_does_not_reuse_seasonalitys_week_of_month_bucketing(result):
    """seasonality.py's week-of-month is a FIXED calendar-day bucket
    (days 1-5, 6-10, ...) that never crosses back into the prior month.
    turn_of_month's window is trading-day-COUNT based and crosses the
    month boundary by construction (day -1 is in the PRIOR month) -- the
    metrics keys must not collide with seasonality's wom_* keys."""
    m = result["metrics"]
    assert not any(k.startswith("wom_") for k in m)


def test_cross_conditioning_by_day_of_week_is_reported(result):
    """The genuinely new part: TOM-window membership CROSSED with
    day-of-week, which seasonality.py never computes (its dow and wom
    charts are independent univariate cuts, never joint)."""
    m = result["metrics"]
    for dow in ("mon", "tue", "wed", "thu", "fri"):
        assert f"tomdow_tom-{dow}_mean_pnl_r" in m
        assert f"tomdow_non_tom-{dow}_mean_pnl_r" in m


def test_tom_vs_rest_conditional_performance_is_reported(result):
    m = result["metrics"]
    assert "tom_tom_mean_pnl_r" in m
    assert "tom_non_tom_mean_pnl_r" in m
    assert "tom_n_tom_days" in m
    assert "tom_n_non_tom_days" in m


# -- correctness --------------------------------------------------------------

def test_every_label_is_from_the_declared_vocabulary(result):
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("turn_of_month.csv"))
    table = pd.read_csv(uri)
    labels = set(table["tom_label"].dropna().unique())
    assert labels <= set(TOM.TOM_CATS)


def test_tom_days_are_a_strict_subset_none_vacuous(result):
    m = result["metrics"]
    assert 0 < m["tom_n_tom_days"] < m["tom_n_days"]
    assert m["tom_n_tom_days"] + m["tom_n_non_tom_days"] == m["tom_n_days"]
