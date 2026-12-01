"""chiruta/analyses/_calendar.py: the dated-row parser and the two pure calendar
transforms (third-Friday OPEX, prior-trading-day lookup) event_days.py is
built on.

WHAT THIS PINS. The parser reads `| YYYY-MM-DD | time | note |` rows out of
a markdown file regardless of surrounding prose (module docstring); this
file proves that against small synthetic fixtures rather than against the
real calendar docs, so a future edit to the real docs' prose cannot make
this test pass or fail for the wrong reason. The real docs are exercised by
tests/analyses/test_event_days.py instead, which reads them through
chiruta/analyses/event_days.py's actual run.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from chiruta.analyses import _calendar as C

FIXTURE = """# A calendar fixture

Some prose above the table, deliberately, to prove the parser does not
depend on section position.

| date | published ET time or "unknown" | note |
|---|---|---|
| 2020-03-03 | 10:00 a.m. EST | unscheduled |
| 2020-03-15 | 5:00 p.m. EDT | unscheduled |
| 2021-01-27 | unknown | scheduled |

More prose below the table, and a paragraph mentioning `2099-01-01` inline
that is NOT a table row and must not be picked up.
"""

EMPTY_FIXTURE = """# An empty calendar

| date | published ET time or "unknown" | note |
|---|---|---|

(No rows.)
"""


@pytest.fixture
def fixture_path(tmp_path):
    p = tmp_path / "fixture-dates.md"
    p.write_text(FIXTURE, encoding="utf-8")
    return p


@pytest.fixture
def empty_path(tmp_path):
    p = tmp_path / "empty-dates.md"
    p.write_text(EMPTY_FIXTURE, encoding="utf-8")
    return p


def test_dated_rows_are_parsed_regardless_of_surrounding_prose(fixture_path):
    rows = C._load_dated_rows(fixture_path)
    assert list(rows["date"]) == [pd.Timestamp("2020-03-03"),
                                  pd.Timestamp("2020-03-15"),
                                  pd.Timestamp("2021-01-27")]


def test_an_inline_date_mention_outside_a_table_row_is_not_picked_up(fixture_path):
    rows = C._load_dated_rows(fixture_path)
    assert pd.Timestamp("2099-01-01") not in set(rows["date"])


def test_fomc_statement_days_reads_the_real_committed_file():
    days = C.fomc_statement_days()
    assert pd.Timestamp("2020-03-03") in days
    assert pd.Timestamp("2020-03-15") in days
    assert len(days) > 100


def test_cpi_release_days_is_empty_on_the_real_committed_file():
    """cpi-release-dates.md ships empty; the reader must not invent rows to
    fill the gap."""
    days = C.cpi_release_days()
    assert len(days) == 0
    assert isinstance(days, pd.DatetimeIndex)


def test_an_empty_table_parses_to_zero_rows(empty_path):
    rows = C._load_dated_rows(empty_path)
    assert len(rows) == 0
    assert list(rows.columns) == ["date", "time", "note"]


def test_third_friday_is_computed_not_listed():
    # December 2026: Fridays fall on 4, 11, 18, 25 -- the third is the 18th.
    dates = pd.to_datetime(["2026-12-04", "2026-12-11", "2026-12-18",
                            "2026-12-25"])
    flags = C.is_third_friday(dates)
    assert list(flags) == [False, False, True, False]


def test_third_friday_rejects_a_non_friday():
    dates = pd.to_datetime(["2026-12-17"])  # a Thursday, day-of-month 17
    assert list(C.is_third_friday(dates)) == [False]


def test_prior_trading_day_is_positional_not_calendar_arithmetic():
    """The trading calendar skips a weekend: Fri 5th -> Mon 8th -> Tue 9th.
    The event day is the Tuesday; its PRIOR TRADING DAY is the Monday, not
    `event_day - 1 calendar day` (which would land on the Sunday, not a
    trading day at all)."""
    trading_days = pd.to_datetime(["2026-01-05", "2026-01-08", "2026-01-09"])
    prior = C.prior_trading_day(trading_days, [pd.Timestamp("2026-01-09")])
    assert list(prior) == [pd.Timestamp("2026-01-08")]


def test_prior_trading_day_of_the_first_session_contributes_nothing():
    trading_days = pd.to_datetime(["2026-01-05", "2026-01-06"])
    prior = C.prior_trading_day(trading_days, [pd.Timestamp("2026-01-05")])
    assert len(prior) == 0


def test_prior_trading_day_of_a_non_trading_event_day_contributes_nothing():
    trading_days = pd.to_datetime(["2026-01-05", "2026-01-06"])
    prior = C.prior_trading_day(trading_days, [pd.Timestamp("2026-06-15")])
    assert len(prior) == 0


# -- scheduled vs unscheduled ------------------------------------------------

def test_unscheduled_rows_are_separated_from_scheduled_ones(tmp_path):
    """The calendar marks emergency/intermeeting actions
    `unscheduled` in the note column and the capability must read that mark:
    an unscheduled action was not knowable in advance, so neither it nor the
    session before it is a lookahead-safe calendar condition.

    NOTE THE SUBSTRING TRAP: "unscheduled" CONTAINS "scheduled", so a naive
    `"scheduled" in note` test classifies every row as scheduled."""
    doc = tmp_path / "fomc.md"
    doc.write_text(
        "| 2020-01-29 | unknown | scheduled meeting (Jan 28-29) |\n"
        "| 2020-03-15 | 5:00 p.m. EDT | **unscheduled, emergency** — cut |\n"
        "| 2020-04-29 | unknown | scheduled meeting (Apr 28-29) |\n",
        encoding="utf-8")
    assert list(C.scheduled_fomc_days(doc).strftime("%Y-%m-%d")) == [
        "2020-01-29", "2020-04-29"]
    assert list(C.unscheduled_fomc_days(doc).strftime("%Y-%m-%d")) == [
        "2020-03-15"]
    # the undivided accessor still returns every statement day
    assert len(C.fomc_statement_days(doc)) == 3


def test_the_real_committed_calendar_splits_into_both_kinds():
    scheduled = C.scheduled_fomc_days()
    unscheduled = C.unscheduled_fomc_days()
    assert len(scheduled) + len(unscheduled) == len(C.fomc_statement_days())
    assert len(unscheduled) > 0
    assert set(scheduled).isdisjoint(set(unscheduled))


# -- whole-word match, not substring -----------------------------------------

def test_unscheduled_mark_matches_as_a_whole_word_not_a_substring():
    """`str.contains(_UNSCHEDULED_MARK, regex=False)` is plain substring
    matching, while the adjacent comment promised whole-word. A
    note reading 'unscheduledness review' contains the substring
    'unscheduled' but is not describing an unscheduled meeting."""
    note = pd.Series(["unscheduledness review", "unscheduled, emergency",
                      "scheduled meeting (Jan 5-6)"])
    got = C._is_unscheduled(note)
    assert list(got) == [False, True, False]
