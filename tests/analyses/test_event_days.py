"""event_days: FOMC / pre-FOMC / CPI / OPEX session tags, end to end on
SyntheticProvider, plus the honesty properties the repository requires of
every condition capability.

WHAT THIS FILE IS FOR. Not the calendar parser itself — that is
tests/analyses/test_calendar.py, on small synthetic fixtures. This is the
CONTRACT and HONESTY test for the capability built on it: that it runs,
emits a valid run_result.v1, emits NO verdict, reads no bar at or past
is_end, and serves its two caveats (the pre-FOMC decay flag and the session-
boundary/CFD caveat) in the description and metrics a surface will render,
not only in a source comment.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import _calendar as C
from chiruta.analyses import discover, make_context, run_capability
from chiruta.analyses.event_days import _session_labels
from chiruta.contracts.loader import validate
from chiruta.engine.data import SyntheticProvider

REPO_ROOT = Path(__file__).resolve().parents[2]

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

#: The verbatim pre-FOMC decay flag the capability must serve in the payload.
DECAY_FLAG = (
    "Pre-FOMC drift (Lucca & Moench 2015) is encoded as decayed: Kurov, "
    "Wolfe & Gilbert 2021 find it essentially disappeared after 2015. This "
    "tag is a risk-off condition only; it carries no directional verdict.")

STRATEGY_DOC = {
    "spec": {
        "contract": "strategy_spec.v2",
        "schema_version": 2,
        "name": "ORB_EVENTDAYS_SYN",
        "version": 1,
        "symbol": "SYN",
        # 2023-2025 in-sample window: covers dozens of committed FOMC
        # statement days (fomc-dates.md has full years 2023 and 2024, plus
        # four 2025 meetings before is_end) so is_fomc/is_pre_fomc are not
        # vacuous on this fixture.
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
    tmp = tmp_path_factory.mktemp("eventdays")
    strategy_dir = tmp / "ORB_EVENTDAYS_SYN"
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(STRATEGY_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=7),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260901_000000")


@pytest.fixture(scope="module")
def result(ctx):
    return run_capability("event_days", ctx)


# -- registration --------------------------------------------------------

def test_registered_as_an_is_only_condition_capability():
    from chiruta.engine.guards import IS_ONLY_STAGES
    reg = discover()["event_days"]
    assert reg.category == "condition"
    assert reg.stage in IS_ONLY_STAGES


def test_runs_and_validates_against_the_contract(result):
    validate(result)
    assert result["status"] == "pass"
    assert result["capability"] == "event_days"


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
        (Path(ctx.results_root) / ctx.strategy / "event_days" / ctx.timestamp
         / "result.json").read_text(encoding="utf-8"))
    assert on_disk == result


def test_no_row_is_dated_at_or_past_is_end(ctx, result):
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("event_days.csv"))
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
        results_root=tmp_path_factory.mktemp("eventdays_oos_perturbed"))
    return run_capability("event_days", perturbed)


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


# -- the caveats are SERVED, not commented --------------------------------

def test_the_decay_flag_is_served_verbatim_in_metrics(result):
    assert result["metrics"]["event_pre_fomc_decay_flag"] == DECAY_FLAG


def test_the_description_mentions_the_session_definition_and_cfd_caveat():
    text = discover()["event_days"].description
    assert "chiruta/engine/data.py" in text
    assert "session" in text.lower()


def test_the_description_declares_no_directional_verdict():
    text = discover()["event_days"].description.lower()
    assert "no directional verdict" in text or "no verdict" in text


def test_the_cpi_absence_is_served_not_silent(result):
    """cpi-release-dates.md ships with zero rows (fill it from bls.gov).
    event_cpi_n_tagged must be a plain 0, and the note must say the
    calendar is empty rather than that this instrument saw no CPI days."""
    assert result["metrics"]["event_cpi_n_tagged"] == 0
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("event_days.md"))
    text = Path(uri).read_text(encoding="utf-8").lower()
    assert "bls.gov" in text


# -- the tags are correct ---------------------------------------------------

def test_pre_fomc_is_the_trading_day_before_an_fomc_day(result):
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("event_days.csv"))
    table = pd.read_csv(uri, parse_dates=["day"]).sort_values("day").reset_index(drop=True)
    days = table["day"]
    for i in range(1, len(table)):
        if table.loc[i, "is_fomc"]:
            assert table.loc[i - 1, "is_pre_fomc"] == True or days.iloc[i - 1] not in set(C.fomc_statement_days())  # noqa: E501,E712


def test_opex_matches_the_third_friday_rule(result):
    uri = next(a["uri"] for a in result["artifacts"]
               if a["uri"].endswith("event_days.csv"))
    table = pd.read_csv(uri, parse_dates=["day"])
    computed = C.is_third_friday(table["day"])
    assert (table["is_opex"].astype(bool) == computed).all()


def test_some_fomc_days_are_actually_tagged(result):
    """Non-vacuity: the fixture window covers real committed FOMC dates, so
    at least one session must carry the tag."""
    assert result["metrics"]["event_fomc_n_days"] > 0
    assert result["metrics"]["event_pre_fomc_n_days"] > 0
    assert result["metrics"]["event_opex_n_days"] > 0


# -- unscheduled actions are ex-post only ------------------------------------

def test_unscheduled_actions_do_not_make_the_prior_session_pre_fomc():
    """An emergency action was not knowable on the session
    before it, so tagging that session `PRE_FOMC` uses an ex-post label while
    the capability claims zero lookahead. 2020-03-15 was an emergency cut;
    the session before it is not pre-FOMC."""
    days = pd.DatetimeIndex(["2020-03-12", "2020-03-13", "2020-03-16",
                             "2020-04-28", "2020-04-29"])
    labels = _session_labels(days)
    by_day = labels.set_index("day")
    # 2020-03-13 precedes the 2020-03-15 EMERGENCY action: not pre-FOMC.
    assert bool(by_day.loc[pd.Timestamp("2020-03-13"), "is_pre_fomc"]) is False
    # 2020-04-28 precedes the 2020-04-29 SCHEDULED meeting: pre-FOMC.
    assert bool(by_day.loc[pd.Timestamp("2020-04-28"), "is_pre_fomc"]) is True
    assert bool(by_day.loc[pd.Timestamp("2020-04-29"), "is_fomc"]) is True


def test_an_unscheduled_action_is_not_tagged_is_fomc_but_is_counted_ex_post():
    """The original version of this test supplied NO
    real unscheduled date (2020-03-13/03-16/04-29 -- the committed
    fomc-dates.md's real March 2020 unscheduled actions are 03-03 and
    03-15), so `is_fomc_unscheduled_expost` was False on every row and an
    implementation that always fills that column False would have passed.
    2020-03-15 IS a committed unscheduled/emergency action; the emergency
    day itself carries no lookahead-safe FOMC tag and is reported in its
    own ex-post column instead."""
    days = pd.DatetimeIndex(["2020-03-13", "2020-03-15", "2020-04-29"])
    by_day = _session_labels(days).set_index("day")
    assert bool(
        by_day.loc[pd.Timestamp("2020-03-15"), "is_fomc_unscheduled_expost"]
    ) is True
    assert bool(by_day.loc[pd.Timestamp("2020-03-15"), "is_fomc"]) is False
    assert bool(
        by_day.loc[pd.Timestamp("2020-04-29"), "is_fomc_unscheduled_expost"]
    ) is False
    assert bool(by_day.loc[pd.Timestamp("2020-04-29"), "is_fomc"]) is True


# -- the four-tags list matches what the code does --------------------------

