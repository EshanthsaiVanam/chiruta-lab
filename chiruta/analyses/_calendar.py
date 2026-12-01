"""Named-date calendars: FOMC statement days and CPI release days. Not a
capability (underscore prefix: skipped by analyses.discover()).

THE DATES ARE NEVER IN THIS FILE. They live in
`chiruta/params/references/fomc-dates.md` and
`chiruta/params/references/cpi-release-dates.md`, to be transcribed from
official publisher pages (federalreserve.gov, bls.gov) with every URL read and
the date it was read recorded alongside the table. A date hard-coded in a Python
module is a date nobody can audit back to its source; a date read from a
table row in a cited document is.

THE PARSE IS A REGEX OVER THE WHOLE FILE, NOT A SECTION-AWARE DOCUMENT
PARSER. Both calendar files carry substantial prose — sources blocks,
per-year deviation notes, excluded-row explanations — around their tables,
and that prose is expected to grow. A parser keyed to "the table under this
year's heading" breaks the moment a maintainer adds a paragraph in the wrong
place; a parser that matches every well-formed `| YYYY-MM-DD | ... | ... |`
row anywhere in the file does not care where the row sits. The trade-off is
accepted deliberately: a stray table row outside the calendar's own tables
would be picked up too, and nothing here guards against that but the files'
own review.

CPI READS AS EMPTY UNTIL YOU FILL IT. The CPI table ships empty (a header and
no rows); fill it from bls.gov as `cpi-release-dates.md` describes.
`cpi_release_days()` returns an empty index rather than raising — a capability calling it must decide for itself
whether an empty CPI calendar is worth a caveat in its own served output
(chiruta/analyses/event_days.py does), because "the table is empty" and
"this instrument never traded near a CPI release" would read identically to
a caller that did not check.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

PARAMS = Path(__file__).resolve().parents[1] / "params"
REFERENCES_DIR = PARAMS / "references"

#: The two source documents. Read, never inlined — see module docstring.
FOMC_DOC = REFERENCES_DIR / "fomc-dates.md"
CPI_DOC = REFERENCES_DIR / "cpi-release-dates.md"

#: Matches `| 2020-03-15 | 5:00 p.m. EDT | note text |`. Deliberately NOT
#: anchored to a table header or a year heading — see module docstring.
_DATE_ROW_RE = re.compile(
    r'^\|\s*(\d{4}-\d{2}-\d{2})\s*\|\s*([^|]*?)\s*\|\s*([^|]*?)\s*\|\s*$',
    re.MULTILINE)


def _load_dated_rows(path: Path | str) -> pd.DataFrame:
    """[date, time, note] for every dated table row in `path`, deduplicated
    and sorted. Empty (zero rows, right columns) when the file has none."""
    text = Path(path).read_text(encoding="utf-8")
    matches = [(m.group(1), m.group(2), m.group(3))
               for m in _DATE_ROW_RE.finditer(text)]
    out = pd.DataFrame(matches, columns=["date", "time", "note"])
    if out.empty:
        return out
    out["date"] = pd.to_datetime(out["date"])
    return (out.drop_duplicates(subset="date")
            .sort_values("date").reset_index(drop=True))


#: The mark `fomc-dates.md` puts in the note column of an emergency or
#: intermeeting action. Matched as a whole word against the LOWERCASED note.
#:
#: THE SUBSTRING TRAP, STATED SO NOBODY SIMPLIFIES IT BACK: "unscheduled"
#: CONTAINS "scheduled", so a test of the form `"scheduled" in note` matches
#: every row in the file and classifies emergency actions as scheduled ones.
#: Always test for the unscheduled mark, never for the scheduled one.
_UNSCHEDULED_MARK = "unscheduled"


def _is_unscheduled(note: pd.Series) -> pd.Series:
    # Word-boundary regex: `regex=False` is plain
    # substring matching, which the adjacent comment never promised and
    # which matches "unscheduledness review" on the substring alone.
    return note.str.contains(rf"\b{_UNSCHEDULED_MARK}\b", case=False,
                             regex=True, na=False)


def scheduled_fomc_days(path: Path | str | None = None) -> pd.DatetimeIndex:
    """FOMC statement days from REGULARLY SCHEDULED meetings only.

    These are the lookahead-safe ones: the calendar of scheduled meetings is
    published a year ahead, so a session's "there is an FOMC statement today"
    and "there is one tomorrow" are both knowable before any trade. An
    emergency or intermeeting action is not — see `unscheduled_fomc_days`.
    """
    rows = _load_dated_rows(FOMC_DOC if path is None else path)
    if rows.empty:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(rows.loc[~_is_unscheduled(rows["note"]), "date"])


def unscheduled_fomc_days(path: Path | str | None = None) -> pd.DatetimeIndex:
    """FOMC statement days from UNSCHEDULED/emergency actions only.

    EX-POST ONLY. Nobody knew on the preceding session that these were
    coming, so they cannot be used as a pre-trade condition and the session
    before one is not "pre-FOMC" in any knowable sense. They are reported as
    a separate, explicitly ex-post count.
    """
    rows = _load_dated_rows(FOMC_DOC if path is None else path)
    if rows.empty:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(rows.loc[_is_unscheduled(rows["note"]), "date"])


def fomc_statement_days(path: Path | str | None = None) -> pd.DatetimeIndex:
    """Every FOMC statement day this repository has sourced (scheduled and
    unscheduled/emergency alike — both are statement days; see
    `fomc-dates.md` for which meetings were which)."""
    rows = _load_dated_rows(FOMC_DOC if path is None else path)
    return pd.DatetimeIndex(rows["date"]) if not rows.empty else pd.DatetimeIndex([])


def cpi_release_days(path: Path | str | None = None) -> pd.DatetimeIndex:
    """Every CPI release day this repository has sourced. See the module
    docstring: the table ships EMPTY, and that is documented, not silent."""
    rows = _load_dated_rows(CPI_DOC if path is None else path)
    return pd.DatetimeIndex(rows["date"]) if not rows.empty else pd.DatetimeIndex([])


def is_third_friday(dates) -> pd.Series:
    """True where `dates` is the third Friday of its month (OPEX day).

    COMPUTED, not looked up against a listed calendar: the third Friday of
    any month always falls on a day-of-month between 15 and 21 inclusive —
    the first Friday is in [1,7], the second in [8,14], the third in
    [15,21] — so `weekday == Friday AND 15 <= day <= 21` is an exact
    identity, not an approximation, and needs no per-month iteration.
    """
    d = pd.to_datetime(pd.Series(dates))
    return (d.dt.weekday == 4) & (d.dt.day >= 15) & (d.dt.day <= 21)


def prior_trading_day(trading_days, event_days) -> pd.DatetimeIndex:
    """The trading day immediately BEFORE each of `event_days`, for every
    event day that is itself present in `trading_days`.

    An event date that is not one of THIS instrument's trading sessions
    (a weekend/holiday in the source calendar, or simply outside the run's
    date range) contributes nothing: there is no prior session to name
    relative to a session that never existed in this data. This is why the
    lookup is positional against the instrument's own session index rather
    than calendar-day arithmetic (`event_day - 1 day`), which would land on
    a weekend/holiday whenever the event day follows one.
    """
    td = pd.DatetimeIndex(sorted(pd.DatetimeIndex(trading_days).unique()))
    pos = {d: i for i, d in enumerate(td)}
    out = set()
    for ev in pd.DatetimeIndex(event_days):
        i = pos.get(ev)
        if i is not None and i > 0:
            out.add(td[i - 1])
    return pd.DatetimeIndex(sorted(out))
