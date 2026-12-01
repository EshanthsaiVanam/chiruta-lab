"""event_days capability: tags each in-sample session as an FOMC statement
day, a pre-FOMC session, a CPI release day, an OPEX day, or none of those,
and reports mean pnl_R and realized variance for each tag against its
complement. Emits no verdict.

THE GAP THIS CLOSES. No other capability runs event studies beyond one-off
X-vs-Y comparisons. This is narrower than a general event-study framework and says so: it tags four
NAMED, pre-registered calendar events and reports the same two numbers
(mean pnl_R, mean realized variance) beside each. It is not a framework for
an arbitrary new event; a fifth tag is a new capability or a change to this
one, not a parameter.

THE FOUR TAGS.
  * FOMC statement day — the last calendar day of a REGULARLY SCHEDULED
    FOMC meeting, read from `chiruta/params/references/fomc-dates.md`.
    SCHEDULED MEETINGS ONLY: unscheduled/
    emergency actions are excluded from this tag and reported separately,
    ex-post only, in `is_fomc_unscheduled_expost` — see `_session_labels`
    below.
  * Pre-FOMC session — the trading day immediately before a SCHEDULED FOMC
    statement day, positional against THIS instrument's own session index
    (`chiruta/analyses/_calendar.py:prior_trading_day`), not calendar-day
    arithmetic. Also scheduled-meetings-only, for the same reason.
  * CPI release day — read from `chiruta/params/references/cpi-release-dates.md`,
    which ships EMPTY: fill it from bls.gov (see that file). Until then
    `event_cpi_n_tagged` is 0, and the served note says why, so a reader
    cannot mistake "the calendar is empty" for "this instrument never traded
    near a CPI release".
  * OPEX day — the third Friday of the month, COMPUTED directly
    (`chiruta/analyses/_calendar.py:is_third_friday`) rather than read from any
    listed calendar: it needs no external source, only the calendar itself.
    THIS IS A SINGLE DAY, not `chiruta/analyses/seasonality.py`'s "OpEx Week" (the
    third Friday AND the four calendar days before it) — a different
    condition under a similar name, kept distinct on purpose. seasonality.py
    is unchanged by this capability.

LOOKAHEAD DOCTRINE, THE SAME ONE `seasonality.py` USES. All four
tags are calendar conditions: REGULARLY SCHEDULED FOMC meeting dates are
published by the Federal Reserve up to a year in advance, CPI release dates
are published by the BLS on a similar horizon, and OPEX/pre-FOMC are
deterministic functions of the calendar. None of the four could not have
been known before the trade that carries them. No shift needed, no
expanding-window machinery of the kind `chiruta/analyses/_regime.py` needs for a
STATISTICAL threshold — a calendar date is not a statistic.

WITH ONE EXCEPTION, AND IT IS EXCLUDED RATHER THAN EXPLAINED AWAY. An
UNSCHEDULED/emergency FOMC action appears on no published calendar before it
happens, so neither it nor the session preceding it is knowable in advance.
Reading every statement day alike would make the session before an emergency
cut `PRE_FOMC` — an ex-post label — while this very paragraph claims zero
lookahead risk. Unscheduled actions therefore feed NO lookahead-safe tag; they are counted in
their own `is_fomc_unscheduled_expost` column, labelled ex-post wherever
they are served, and `fomc-dates.md`'s own `unscheduled` mark is what
identifies them.

THE PRE-FOMC DRIFT DECAY FLAG IS SERVED, NOT COMMENTED. Lucca & Moench
(2015) documented a positive pre-FOMC drift; Kurov, Wolfe & Gilbert (2021)
find it essentially disappeared after 2015. The flag below is served
VERBATIM as a metric (`event_pre_fomc_decay_flag`) and in the note, so a
surface rendering only the metrics table still carries the caveat:

    Pre-FOMC drift (Lucca & Moench 2015) is encoded as decayed: Kurov,
    Wolfe & Gilbert 2021 find it essentially disappeared after 2015. This
    tag is a risk-off condition only; it carries no directional verdict.

SESSION DEFINITION AND THE CFD CAVEAT. Every metric here that touches
realized variance is built on `chiruta/analyses/_realized.py`'s session machinery,
which in turn depends on the RTH session `chiruta/engine/data.py` defines
(`_MARKET_OPEN = 09:30`, `_MARKET_CLOSE = 15:59` ET, 1Min bars only). For a
broker-quoted CFD source (near-24h quoting), "open" and
"close" are this SESSION's, not the calendar day's — the instrument may have
traded for hours before 09:30 or after 15:59 and none of that is inside the
session this capability's realized-variance numbers describe.

NO VERDICT. `verdicts` is `[]`. None of the four tags has a pre-registered
performance threshold, and CPI in particular has an
empty calendar today — grading a comparison against zero tagged sessions
would be grading noise dressed as a finding.

METHOD SOURCES.
  * David O. Lucca & Emanuel Moench, "The Pre-FOMC Announcement Drift",
    Journal of Finance 70(1), 2015, 329-371.
    Fetched: https://ideas.repec.org/a/bla/jfinan/v70y2015i1p329-371.html
    (via https://doi.org/10.1111/jofi.12196, which redirected to a page this
    tool could not fetch directly) on 2026-09-01.
  * Alexander Kurov, Marketa Halova Wolfe & Thomas Gilbert, "The
    Disappearing Pre-FOMC Announcement Drift", Finance Research Letters 40,
    2021, 101781.
    Fetched: https://ideas.repec.org/a/eee/finlet/v40y2021ics1544612320315956.html
    and https://econpapers.repec.org/RePEc:eee:finlet:v:40:y:2021:i:c:s1544612320315956
    (via https://doi.org/10.1016/j.frl.2020.101781) on 2026-09-01.
  * Pavel Savor & Mungo Wilson, "How Much Do Investors Care About
    Macroeconomic Risk? Evidence from Scheduled Economic Announcements",
    Journal of Financial and Quantitative Analysis 48(2), 2013, 343-375 —
    cited for the general finding that scheduled-announcement days carry a
    disproportionate share of the equity risk premium, the motivation for
    tagging FOMC/CPI days at all; this capability does not reproduce their
    regression.
    Fetched: https://www.cambridge.org/core/product/identifier/S002210901300015X/type/journal_article
    (via https://doi.org/10.1017/S002210901300015X) on 2026-09-01.
  * Louis H. Ederington & Jae Ha Lee, "How Markets Process Information: News
    Releases and Volatility", Journal of Finance 48(4), 1993, 1161-1191 —
    cited for the finding that scheduled macro announcements drive most
    time-of-day volatility patterns, the reason this capability reports
    realized variance beside pnl_R rather than pnl_R alone.
    Fetched: https://ideas.repec.org/a/bla/jfinan/v48y1993i4p1161-91.html
    (via https://doi.org/10.1111/j.1540-6261.1993.tb04750.x, which
    redirected to a page this tool could not fetch directly) on 2026-09-01.

Realized-volatility-by-tag is served as METRICS and a note TABLE rather than
a fifth family of charts: the four categorical performance charts below are
this capability's core artifact surface, and a fifth chart family per tag
would double the image count for numbers that are exactly as inspectable in
a table. Stated here as a scope choice, not an oversight.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import Context, register
from . import _calendar as C
from . import _realized as R
from ._conditions import (bin_metrics, build_condition_result,
                          category_and_plot, condition_out_dir, now_iso,
                          run_backtest_trades)
from .realized_vol import in_sample_frame

#: The served decay-flag string. Spelled ONCE so the metric, the note and
#: this module's docstring cannot drift into three different wordings.
PRE_FOMC_DECAY_FLAG = (
    "Pre-FOMC drift (Lucca & Moench 2015) is encoded as decayed: Kurov, "
    "Wolfe & Gilbert 2021 find it essentially disappeared after 2015. This "
    "tag is a risk-off condition only; it carries no directional verdict.")

#: The session-boundary/CFD caveat, spelled once for the same reason.
SESSION_CAVEAT = (
    "Every realized-variance figure here is built on the RTH session "
    "`chiruta/engine/data.py` defines (09:30-15:59 ET, 1Min bars only). For a "
    "broker-quoted CFD source (near-24h quoting), \"open\" and \"close\" "
    "are this SESSION's, not the calendar day's.")

CPI_ABSENCE_CAVEAT = (
    "The CPI release calendar (chiruta/params/references/cpi-release-dates.md) "
    "ships EMPTY; fill it from bls.gov "
    "(https://www.bls.gov/schedule/news_release/cpi.htm). "
    "event_cpi_n_tagged=0 below means the calendar is empty, "
    "NOT that this instrument never traded near a CPI release.")

TAGS = ("fomc", "pre_fomc", "cpi", "opex")
_TAG_LABEL = {"fomc": "FOMC statement day", "pre_fomc": "Pre-FOMC session",
             "cpi": "CPI release day", "opex": "OpEx day (3rd Friday)"}
_CATS = {tag: (tag.upper(), f"NON_{tag.upper()}") for tag in TAGS}


def _session_labels(trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """[day, is_fomc, is_pre_fomc, is_cpi, is_opex] for every session in
    `trading_days`, plus the ex-post-only `is_fomc_unscheduled_expost`.

    Every LOOKAHEAD-SAFE column is a deterministic function of the calendar
    date — nothing here reads a later session.

    UNSCHEDULED ACTIONS ARE EXCLUDED FROM THE SAFE TAGS.
    `fomc-dates.md` marks emergency and intermeeting actions `unscheduled`.
    Reading every statement day alike would make the session before an
    EMERGENCY cut "pre-FOMC" — a label nobody could have carried into that
    session, since the meeting was not on any published calendar — while
    the capability's own note claims zero lookahead risk. Scheduled meetings are published a year ahead and are
    genuinely knowable; emergency actions are not, so they are reported in
    their own explicitly EX-POST column and tagged nowhere else.
    """
    fomc_days = C.scheduled_fomc_days()
    unscheduled_days = C.unscheduled_fomc_days()
    cpi_days = C.cpi_release_days()
    pre_fomc_days = C.prior_trading_day(trading_days, fomc_days)
    out = pd.DataFrame({"day": trading_days})
    out["is_fomc"] = out["day"].isin(fomc_days)
    out["is_pre_fomc"] = out["day"].isin(pre_fomc_days)
    out["is_fomc_unscheduled_expost"] = out["day"].isin(unscheduled_days)
    out["is_cpi"] = out["day"].isin(cpi_days)
    out["is_opex"] = C.is_third_friday(out["day"]).to_numpy()
    return out


def _tag_column(labels: pd.DataFrame, tag: str) -> pd.Series:
    event, non_event = _CATS[tag]
    return pd.Series(
        [event if flag else non_event for flag in labels[f"is_{tag}"]],
        index=labels.index)


def _rv_table(labels: pd.DataFrame, rv: pd.Series) -> dict:
    """Mean realized variance for each tag's event vs non-event sessions,
    as flat metrics — the served substitute for a fifth chart family (see
    module docstring)."""
    joined = labels.set_index("day").join(rv.rename("rv"))
    out: dict = {}
    for tag in TAGS:
        mask = joined[f"is_{tag}"]
        event_rv = joined.loc[mask, "rv"]
        non_rv = joined.loc[~mask, "rv"]
        # None (JSON null), never NaN: a metrics dict containing a NaN does
        # not equal itself after a json.dumps/json.loads round trip (NaN !=
        # NaN), which is exactly the property
        # test_the_result_on_disk_is_the_result_that_was_returned checks.
        # CPI's "event" side is empty by construction today (the calendar
        # has zero rows — see CPI_ABSENCE_CAVEAT), so this path is not a
        # hypothetical.
        out[f"event_{tag}_mean_rv"] = (float(event_rv.mean())
                                       if len(event_rv) else None)
        out[f"event_non_{tag}_mean_rv"] = (float(non_rv.mean())
                                           if len(non_rv) else None)
    return out


def _note(out_dir: Path, ctx: Context, m: dict, labels: pd.DataFrame) -> dict:
    path = Path(out_dir) / "event_days.md"
    def _fmt(value):
        return f"{value:.6g}" if value is not None else "n/a (0 sessions)"

    rows = "\n".join(
        f"| {_TAG_LABEL[tag]} | {m[f'event_{tag}_n_days']:,} | "
        f"{_fmt(m[f'event_{tag}_mean_rv'])} | "
        f"{_fmt(m[f'event_non_{tag}_mean_rv'])} |"
        for tag in TAGS)
    path.write_text(
        f"# {ctx.strategy} — event-day tags (in-sample)\n\n"
        f"Sessions tagged          : {int(labels[[f'is_{t}' for t in TAGS]].any(axis=1).sum()):,} "
        f"of {len(labels):,}\n\n"
        "## Sessions and realized variance by tag (event vs non-event)\n\n"
        "| tag | sessions tagged | mean RV (event) | mean RV (non-event) |\n"
        "|---|---|---|---|\n" + rows + "\n\n"
        f"## {SESSION_CAVEAT}\n\n"
        f"## The CPI calendar\n\n{CPI_ABSENCE_CAVEAT}\n\n"
        f"## The pre-FOMC drift caveat\n\n{PRE_FOMC_DECAY_FLAG}\n\n"
        "## No verdict\n\n"
        "`verdicts` is `[]`. None of the four tags has a pre-registered "
        "performance threshold; the CPI tag in "
        "particular has zero sessions today, and grading a zero-sample "
        "comparison would be reporting the missing calendar as a finding.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "event-day note"}


@register("event_days", category="condition", stage="conditions",
          description="in-sample calendar-event tagger: FOMC statement day, "
                      "pre-FOMC session, CPI release day and OpEx day "
                      "(3rd Friday, computed) vs non-event, calendar "
                      "conditions known well before entry so no "
                      "lookahead machinery is needed. UNSCHEDULED/emergency "
                      "FOMC actions are excluded from the FOMC and PRE_FOMC "
                      "tags and counted separately as EX-POST ONLY, because "
                      "they are on no published calendar in advance. "
                      "Reports mean pnl_R "
                      "and realized variance per tag and carries no "
                      "directional verdict on any of them. Realized-"
                      "variance figures are built on the RTH session "
                      "chiruta/engine/data.py defines; a broker-quoted CFD "
                      "source's near-24h session means \"open\"/\"close\" "
                      "are the SESSION's, not the calendar day's. The CPI "
                      "calendar ships empty (fill it from bls.gov) and the "
                      "served note says so.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    rv = R.realized_variance(frame, R.DEFAULT_SAMPLING_MINUTES)
    trading_days = pd.DatetimeIndex(sorted(rv.index))
    labels = _session_labels(trading_days)

    trades = run_backtest_trades(ctx)
    trades["Date"] = pd.to_datetime(trades["Date"])
    for tag in TAGS:
        trades[f"tag_{tag}"] = trades["Date"].map(
            dict(zip(labels["day"], _tag_column(labels, tag))))

    out_dir = condition_out_dir(ctx, "event_days")
    metrics: dict = {
        "event_n_days": int(len(labels)),
        "event_n_trades": int(len(trades)),
        "event_pre_fomc_decay_flag": PRE_FOMC_DECAY_FLAG,
        "event_session_caveat": SESSION_CAVEAT,
        "event_cpi_absence_caveat": CPI_ABSENCE_CAVEAT,
        "event_fomc_unscheduled_expost_n_days": int(
            labels["is_fomc_unscheduled_expost"].sum()),
        "event_unscheduled_expost_caveat": (
            "unscheduled/emergency FOMC actions are EXCLUDED from the "
            "FOMC and PRE_FOMC tags and counted separately above. They "
            "appear on no published calendar beforehand, so neither the "
            "action nor the session preceding it could have been known at "
            "entry; counting them would put an ex-post label on a "
            "condition this capability serves as knowable in advance. The "
            "separate count is EX-POST ONLY and must not be conditioned on."),
    }
    for tag in TAGS:
        metrics[f"event_{tag}_n_days"] = int(labels[f"is_{tag}"].sum())
    metrics["event_cpi_n_tagged"] = metrics["event_cpi_n_days"]
    metrics.update(_rv_table(labels, rv))

    artifacts = []
    for i, tag in enumerate(TAGS, start=1):
        event, non_event = _CATS[tag]
        title = f"Mean pnl_R by {_TAG_LABEL[tag]} vs non-event — {ctx.strategy}"
        agg, path = category_and_plot(
            trades, f"tag_{tag}", [event, non_event], out_dir,
            _TAG_LABEL[tag], f"0{i}_{tag}.png", title)
        metrics.update(bin_metrics(agg, prefix=f"event_{tag}_"))
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})

    events_csv = out_dir / "event_days.csv"
    labels.to_csv(events_csv, index=False, date_format="%Y-%m-%d")

    artifacts = [
        {"type": "csv", "uri": events_csv.as_posix(),
         "label": "per-session event-day tags"},
        *artifacts,
        _note(out_dir, ctx, metrics, labels),
    ]
    return build_condition_result(ctx, "event_days", out_dir, metrics,
                                  artifacts, started_at)
