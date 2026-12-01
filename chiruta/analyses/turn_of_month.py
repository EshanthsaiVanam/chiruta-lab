"""turn_of_month capability: the Ariel (1987, JFE) turn-of-month calendar
window, plus its cross-conditioning with day-of-week, reported as mean
pnl_R against the rest of the month. Emits no verdict.

THE GAP THIS CLOSES, AND WHAT IT DOES NOT DUPLICATE. `chiruta/analyses/seasonality.py`
ALREADY covers day-of-week (its `dow` chart) and a week-of-month bucket
(`wom`: FIXED calendar-day ranges 1-5, 6-10, 11-15, 16-20, 21+). Neither of
those is the turn-of-month effect, and this module changes nothing about
either:

  * seasonality's `wom` bucket is a CALENDAR-DAY count within one month and
    never looks at the prior month at all — its "W1 (1-5)" bucket cannot
    contain a day from the previous month by construction. Ariel's window
    is a TRADING-DAY count that explicitly STRADDLES the month boundary
    (it starts on the last trading day of the PRIOR month) — a different
    construction, not a renamed W1.
  * seasonality's `dow` chart is day-of-week ALONE, unconditioned by
    position in the month. This module's day-of-week reporting is ALWAYS
    crossed with turn-of-month membership (10 categories: TOM/NON_TOM x
    Mon..Fri) — seasonality.py never computes that cross-tabulation; its
    `dow` and `wom` charts are independent univariate cuts, never joint.

This module therefore reports exactly two things seasonality.py does not:
(1) Ariel's own straddling window, TOM vs the rest of the month, and (2)
that window crossed with day-of-week. It does not re-plot day-of-week
alone (that number is already served, byte-identical, by seasonality.py's
own chart) and it reuses seasonality.py's day-name vocabulary
(`DOW_ORDER`/`DAY_NAMES`) rather than re-coining it. `chiruta/analyses/seasonality.py`
is unchanged by this capability and neither reads the other's output.

THE WINDOW, STATED EXPLICITLY. Ariel (1987) labels the last trading day of
a calendar month "day -1" and the first trading day of the next calendar
month "day 1" (Section 2.1), and defines a "trading month" to run from the
last trading day of one calendar month (inclusive) to the last trading day
of the next (exclusive) (Section 2.2). His footnote 3 states the "first
half" proxy used throughout the paper's turn-of-month comparisons: "the
first nine trading days of each trading month" -- i.e. trading-month days
1 through 9, which is day -1 (the prior month's last trading day) plus
days +1 through +8 of the new month. THIS MODULE IMPLEMENTS THAT WINDOW
EXACTLY: TOM = the last trading day of a calendar month, plus the first
TOM_DAYS_AFTER=8 trading days of the following calendar month (9 trading
days total). The same footnote also mentions a "first ten trading days"
convention for a separate dummy-variable regression test elsewhere in the
paper; that different convention is NOT what this module implements, and
is named here only so nobody mistakes the choice for an oversight.

The window is computed POSITIONALLY against THIS instrument's own
trading-day index -- the same convention `chiruta/analyses/_calendar.py:
prior_trading_day` uses for pre-FOMC sessions -- never by calendar-day
arithmetic. A month boundary this instrument never traded through (e.g.
the very first partial month in a run that starts mid-month) contributes
no TOM day around it, the same "event day absent from trading_days
contributes nothing" rule `prior_trading_day` documents.

LOOKAHEAD DOCTRINE, THE SAME ONE `seasonality.py` AND
`event_days.py` USE. "The last trading day of a calendar month" is a
deterministic function of the trading calendar (which holidays and
weekends fall where), published and knowable arbitrarily far in advance —
not a statistic estimated from returns. Zero lookahead risk: no shift is
needed, and no expanding-window machinery of the kind `chiruta/analyses/
vol_regime.py` needs for a statistical threshold applies here.
`chiruta/analyses/_conditions.py::category_and_plot`'s own docstring states this
doctrine for calendar labels generally.

SCOPE: A CONDITION ON THIS STRATEGY'S OWN TRADES, NOT A REPLICATION OF
ARIEL'S FINDING. Ariel (1987) measured raw CRSP equally- and value-weighted
index returns, 1963-1981. This capability conditions THIS STRATEGY's own
trade `pnl_R` by the same calendar window; it is not a test of whether the
turn-of-month effect exists in the underlying instrument's raw returns, a
narrower claim stated here rather than implied. `tom_scope_caveat` below
carries this verbatim.

THE DECAY FLAG IS SERVED, NOT COMMENTED. Calendar effects of this kind are
known to decay after publication (McLean & Pontiff 2016 document this
broadly for published anomalies, turn-of-month among the calendar effects
they discuss). The flag is served VERBATIM as the metric `tom_decay_flag`,
in the `@register` description, and in the note, so a surface rendering
only the metrics table still carries the caveat:

    Calendar effects decay post-publication (McLean & Pontiff 2016). Weak
    conditioning variable.

NO SESSION/CFD CAVEAT. Unlike `chiruta/analyses/day_type.py` or `chiruta/analyses/
event_days.py`, this module computes nothing from within-session OHLC or
realized variance -- it only labels each session's CALENDAR DATE and
averages the engine's own `pnl_R` per trade. It therefore does not depend
on the RTH session boundary `chiruta/engine/data.py` defines, the same reason
`chiruta/analyses/seasonality.py` (day-of-week/month/quarter, also pure calendar
labels on `pnl_R`) carries no session caveat either.

NO VERDICT. `verdicts` is `[]`. No turn-of-month or cross-conditioned
bucket has a pre-registered performance threshold, and the decay flag above is exactly why one should not be
invented here.

METHOD SOURCES.
  * Robert A. Ariel, "A Monthly Effect in Stock Returns", Journal of
    Financial Economics 18(1), 1987, 161-174. Bibliographic details
    fetched https://econpapers.repec.org/RePEc:eee:jfinec:v:18:y:1987:i:1:p:161-174
    on 2026-09-01. The published article itself
    (https://www.sciencedirect.com/science/article/abs/pii/0304405X87900663)
    returned HTTP 403 (paywalled) on every fetch attempt; the exact window
    definition above (Sections 2.1, 2.2 and footnote 3) was sourced from
    Ariel's MIT Sloan School working-paper predecessor of the same title
    (WP #1629-84), an Internet Archive scan, fetched
    https://archive.org/details/monthlyeffectins00arie (landing page) and
    its full text at
    https://dn720004.ca.archive.org/0/items/monthlyeffectins00arie/monthlyeffectins00arie_djvu.txt
    (reached via a redirect from
    https://archive.org/download/monthlyeffectins00arie/monthlyeffectins00arie_djvu.txt)
    on 2026-09-01.
  * R. David McLean & Jeffrey Pontiff, "Does Academic Research Destroy
    Stock Return Predictability?", Journal of Finance 71(1), 2016, 5-32.
    Fetched https://ideas.repec.org/a/bla/jfinan/v71y2016i1p5-32.html on
    2026-09-01 (https://onlinelibrary.wiley.com/doi/10.1111/jofi.12365
    returned HTTP 403).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import Context, register
from ._conditions import (bin_metrics, build_condition_result,
                          category_and_plot, condition_out_dir, now_iso,
                          run_backtest_trades)
from .realized_vol import in_sample_frame
from .seasonality import DAY_NAMES, DOW_ORDER

#: Ariel (1987) footnote 3's "first nine trading days of [the] trading
#: month" convention: day -1 (the prior month's last trading day) plus
#: this many trading days of the new month. See module docstring.
TOM_DAYS_AFTER = 8

TOM_CATS = ("TOM", "NON_TOM")
#: TOM-window membership crossed with day-of-week, in a fixed display
#: order -- the genuinely new part this capability reports (module
#: docstring). Built from seasonality.py's own DOW_ORDER, not re-coined.
TOM_DOW_CATS = tuple(f"TOM-{d}" for d in DOW_ORDER) \
    + tuple(f"NON_TOM-{d}" for d in DOW_ORDER)

#: The served decay-flag string. Spelled ONCE so the metric, the
#: description and the note cannot drift into three different wordings.
DECAY_FLAG = ("Calendar effects decay post-publication (McLean & Pontiff "
              "2016). Weak conditioning variable.")

#: The window-definition caveat, spelled once for the same reason.
WINDOW_CAVEAT = (
    f"TOM = the last trading day of a calendar month, plus the first "
    f"{TOM_DAYS_AFTER} trading days of the following calendar month "
    f"({TOM_DAYS_AFTER + 1} trading days total) -- Ariel (1987) footnote "
    f"3's 'first nine trading days of [the] trading month' convention "
    f"(trading-month day 1 = the prior month's last trading day, his "
    f"'day -1'). Computed positionally against this instrument's own "
    f"trading-day index, never calendar-day arithmetic.")

#: The overclaim guard: a condition on THIS strategy's trades, not a
#: replication of Ariel's own index-return finding.
SCOPE_CAVEAT = (
    "This conditions THIS STRATEGY's own trade pnl_R by the Ariel (1987) "
    "calendar window; it is not a replication of Ariel's finding, which "
    "was measured on raw CRSP index returns (1963-1981), not on any one "
    "strategy's trades.")


def turn_of_month_labels(trading_days) -> pd.Series:
    """TOM / NON_TOM label per session in `trading_days` (module
    docstring for the exact window and why it is computed positionally).

    Pure function of a DatetimeIndex-like -- no `Context`, no I/O -- so
    tests/analyses/test_turn_of_month.py can pin the window by hand
    directly on it.
    """
    td = pd.DatetimeIndex(sorted(pd.DatetimeIndex(trading_days).unique()))
    months = pd.PeriodIndex(td, freq="M")
    is_tom = np.zeros(len(td), dtype=bool)
    for i in range(len(td) - 1):
        if months[i] == months[i + 1]:
            continue
        # td[i] is the last trading day of its month (day -1).
        is_tom[i] = True
        for k in range(1, TOM_DAYS_AFTER + 1):
            j = i + k
            if j < len(td) and months[j] == months[i + 1]:
                is_tom[j] = True
    labels = np.where(is_tom, TOM_CATS[0], TOM_CATS[1])
    return pd.Series(labels, index=td)


@register("turn_of_month", category="condition", stage="conditions",
          description="in-sample Ariel (1987) turn-of-month window: the "
                      "last trading day of a calendar month plus the "
                      "first 8 trading days of the next (footnote 3's "
                      "'first nine trading days of the trading month' "
                      "convention), computed positionally against this "
                      "instrument's own trading-day index (calendar-only, "
                      "lookahead-safe by nature). Reports mean pnl_R for "
                      "TOM vs the rest of the month AND that window "
                      "crossed with day-of-week (TOM/NON_TOM x Mon..Fri) "
                      "-- the cross-conditioning "
                      "analyses/seasonality.py's independent dow/wom "
                      "charts never compute. Carries no verdict. "
                      "Calendar effects decay post-publication (McLean & "
                      "Pontiff 2016). Weak conditioning variable.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    trading_days = pd.DatetimeIndex(sorted(pd.Series(frame["day"].unique())))
    labels = turn_of_month_labels(trading_days)

    condition = pd.DataFrame({"day": labels.index,
                              "tom_label": labels.to_numpy()})
    trades = run_backtest_trades(ctx)
    trades["Date"] = pd.to_datetime(trades["Date"])
    trades = (trades.merge(condition, left_on="Date", right_on="day",
                           how="left").drop(columns="day"))
    trades["dow"] = trades["Date"].dt.dayofweek.map(DAY_NAMES)
    trades["tom_dow"] = np.where(
        trades["tom_label"].notna() & trades["dow"].notna(),
        trades["tom_label"].astype(str) + "-" + trades["dow"].astype(str),
        np.nan)

    counts = labels.value_counts()
    out_dir = condition_out_dir(ctx, "turn_of_month")
    metrics: dict = {
        "tom_n_days": int(len(labels)),
        "tom_n_tom_days": int(counts.get("TOM", 0)),
        "tom_n_non_tom_days": int(counts.get("NON_TOM", 0)),
        "tom_n_trades": int(len(trades)),
        "tom_days_after": TOM_DAYS_AFTER,
        "tom_decay_flag": DECAY_FLAG,
        "tom_window_caveat": WINDOW_CAVEAT,
        "tom_scope_caveat": SCOPE_CAVEAT,
    }

    title1 = f"Mean pnl_R — turn-of-month vs rest of month — {ctx.strategy}"
    agg1, path1 = category_and_plot(
        trades, "tom_label", list(TOM_CATS), out_dir, "window",
        "01_tom_vs_rest.png", title1)
    metrics.update(bin_metrics(agg1, prefix="tom_"))

    title2 = (f"Mean pnl_R — turn-of-month x day-of-week — {ctx.strategy}")
    agg2, path2 = category_and_plot(
        trades, "tom_dow", list(TOM_DOW_CATS), out_dir,
        "window x day-of-week", "02_tom_dow_cross.png", title2)
    metrics.update(bin_metrics(agg2, prefix="tomdow_"))

    tom_csv = out_dir / "turn_of_month.csv"
    labels.rename("tom_label").rename_axis("day").reset_index().to_csv(
        tom_csv, index=False, date_format="%Y-%m-%d")

    artifacts = [
        {"type": "csv", "uri": tom_csv.as_posix(),
         "label": "per-session turn-of-month tags"},
        {"type": "plot", "uri": Path(path1).as_posix(), "label": title1},
        {"type": "plot", "uri": Path(path2).as_posix(), "label": title2},
        _note(out_dir, ctx, metrics, counts),
    ]
    return build_condition_result(ctx, "turn_of_month", out_dir, metrics,
                                  artifacts, started_at)


def _note(out_dir: Path, ctx: Context, m: dict, counts: pd.Series) -> dict:
    path = Path(out_dir) / "turn_of_month.md"
    rows = "\n".join(
        f"| {cat} | {int(counts.get(cat, 0)):,} | "
        + (f"{m['tom_' + cat.lower() + '_mean_pnl_r']:+.4f} | "
           f"{m['tom_' + cat.lower() + '_count']:,} |"
           if f"tom_{cat.lower()}_mean_pnl_r" in m else "n/a | 0 |")
        for cat in TOM_CATS)
    cross_rows = "\n".join(
        f"| {cat} | "
        + (f"{m['tomdow_' + cat.lower() + '_mean_pnl_r']:+.4f} | "
           f"{m['tomdow_' + cat.lower() + '_count']:,} |"
           if f"tomdow_{cat.lower()}_mean_pnl_r" in m else "n/a | 0 |")
        for cat in TOM_DOW_CATS)
    path.write_text(
        f"# {ctx.strategy} — turn-of-month (in-sample)\n\n"
        f"Sessions tagged TOM     : {m['tom_n_tom_days']:,} of "
        f"{m['tom_n_days']:,}\n\n"
        f"## {WINDOW_CAVEAT}\n\n"
        "## TOM vs rest of month — mean pnl_R\n\n"
        "| window | sessions | mean pnl_R | trades |\n|---|---|---|---|\n"
        + rows + "\n\n"
        "## TOM x day-of-week — mean pnl_R\n\n"
        "| window x day | mean pnl_R | trades |\n|---|---|---|\n"
        + cross_rows + "\n\n"
        f"## {SCOPE_CAVEAT}\n\n"
        f"## {DECAY_FLAG}\n\n"
        "## What this does NOT duplicate\n\n"
        "`analyses/seasonality.py` already reports day-of-week alone and "
        "a FIXED calendar-day week-of-month bucket that never crosses "
        "into the prior month. This capability reports Ariel's own "
        "trading-day-count window, which STRADDLES the month boundary by "
        "construction, and that window crossed with day-of-week -- "
        "neither of which seasonality.py computes. seasonality.py is "
        "unchanged.\n\n"
        "## No verdict\n\n"
        "`verdicts` is `[]`. No turn-of-month or cross-conditioned bucket "
        "has a pre-registered performance threshold.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
           "label": "turn-of-month note"}
