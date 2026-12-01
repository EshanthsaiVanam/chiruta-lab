# CPI release dates

**This table ships EMPTY.** Fill it yourself from the official source before
relying on the CPI tag.

## What it is for

`chiruta/analyses/event_days.py` tags each session as a CPI release day or
not, reading this file through the same `chiruta/analyses/_calendar.py`
loader it uses for `fomc-dates.md`. With the table empty the CPI tag
classifies zero sessions: the capability still runs, reports
`event_cpi_n_tagged: 0`, and its served note says the calendar is empty
rather than implying no session coincided with a CPI release.

## Source

Official schedule, U.S. Bureau of Labor Statistics:
https://www.bls.gov/schedule/news_release/cpi.htm (current and upcoming
releases; archived per-year schedules are linked from bls.gov). Use bls.gov
only, and record the URL and the date you read it next to the rows you add.

## How to fill it

Add one table row per release under the header below. The loader matches
every line of the form `| YYYY-MM-DD | <time> | <note> |` anywhere in the
file, so keep exactly three cells per row:

| date | published ET time or "unknown" | note |
|---|---|---|

Example row (format only, not a sourced date):
`| YYYY-MM-DD | 8:30 a.m. ET | CPI for <reference month> |`
