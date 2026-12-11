"""slippage capability: a REPORTING OVERLAY of MODELED fill cost — the CSV
`spread` column plus an Amihud-form price-impact term — served BESIDE the
existing, UNCHANGED `pnl_R`, labelled `MODELED`. It never alters engine
fills: `chiruta/engine/engine.py` is frozen and this capability writes no
new engine result, only a per-trade cost estimate computed from data the
engine and the data source already published.

WHAT IT IS NOT. Applying a per-bar spread to the fill price is the
engine's job, and the engine can do it: a spec declaring
`engine.spread_model: bid_ask` fills buy legs on the ask inside
`chiruta/engine/execution.py`. This capability still changes nothing about which trades
exist, when they exit, or how many shares they take; it publishes
`pnl_R_net_of_modeled_slippage` as a SECOND column beside `pnl_R`, never in
place of it.

RECONCILIATION UNDER bid_ask. When the spec runs `bid_ask`, the
engine's results carry `fill_bar_spread_cost` per trade (shares * the
crossing-leg fill bar's spread * POINT), and this capability serves
`slippage_engine_*` / `slippage_reconciled_*` keys comparing that against
this overlay's own spread estimate, over the trades the overlay could price
-- the `spread_proxies` pattern: the engine's figure is PRIMARY, the overlay
is reconciliation only. Under `bid_ask` the gross `pnl_R` already contains
the spread, so the overlay's "net of modeled" figures charge it a second
time; a served caveat says so. Under `bid_only` (every spec that does not
declare the key) none of these keys appear and every existing figure is
unchanged.

DECLINES BY NAME WHEN `spread` IS ABSENT. `spread` exists only on a CSV
source that carries a `spread` column (`chiruta/data/csv_source.py`,
typically loaded with --bid-quoted); the Alpaca equity source
carries no such column (`chiruta/engine/data.py`), and neither does
`chiruta.engine.data.SyntheticProvider`. A capability that requires `spread` and does
not find it declines rather than silently modeling zero cost — a silent
zero would be indistinguishable from "measured and found to be free."

WHICH BAR THIS CAPABILITY READS, AND WHY IT IS AN APPROXIMATION FOR BOTH
ENTRY TYPES. The frozen `run_backtest` result (`chiruta/engine/engine.py`)
carries `Date/AUM/pnl_R/side/in_trade/shares/margin_pct` — no entry price,
no entry bar index. For `next_bar_open` the entry bar is deterministically
the first bar past the setup window (`chiruta/engine/engine.py`: `generate` sees
`day_data.iloc[:config.setup_bars]`, and `_resolve_next_bar_open` enters at
the very next bar). For `stop_trigger` the entry bar is wherever the
engine's level scan (`chiruta/engine/engine.py`) first touches a candidate level
— a function of intraday price action this capability cannot see without
re-deriving that frozen scan, which it refuses to do (the hard line for
every reporting overlay: never alter, and never quietly re-implement,
engine fills). This capability therefore reads the LAST BAR OF THE SETUP
WINDOW (`_entry_bar_features`, index `setup_bars - 1`) as a SAME-DAY PROXY
for the entry bar's market conditions, for BOTH entry types. Stated plainly:
for `next_bar_open` this is the bar immediately BEFORE the true entry bar;
for `stop_trigger` it may be several bars before the true (data-dependent)
entry. The approximation is disclosed in every served artifact, not only
here.

THE TWO COST TERMS.

  SPREAD, `spread_cost`. `shares * bar_spread * POINT * 2` — `POINT`
  (`chiruta.engine.execution.SPREAD_POINT`, 0.1 by default) converts the
  `spread` column's SPREAD_POINT units into price units, and the `*2` charges the
  cost on both legs of the round trip, mirroring the frozen engine's own
  commission convention (`shares * config.commission * 2`, `trade_pnl` in
  `chiruta/engine/engine.py`). THE `*2` IS SUPERSEDED as a model of the fill by
  the engine's `bid_ask` spread model: on bid-quoted data a round trip crosses the spread ONCE, on its
  buy leg. The overlay keeps `*2` unchanged so its existing figures stay
  comparable across runs; the reconciliation keys above measure the gap. `bar_spread` is NaN on a bar where the file
  recorded no spread (`spread == 0` means MISSING, never zero cost —
  the CSV source's own convention, reused rather than reinvented); `spread_cost` propagates that NaN rather than silently
  treating "no data" as "no cost".

  IMPACT, `amihud_impact_cost` — Yakov Amihud (2002), "Illiquidity and
  Stock Returns: Cross-Section and Time-Series Effects", Journal of
  Financial Markets 5(1), 31-56. Amihud's own ILLIQ is a MARKET-LEVEL
  illiquidity indicator, `|return_t| / dollar_volume_t`, typically averaged
  over many days for one instrument — not a per-trade transaction-cost
  formula. Using it here as one is a DOUBLE EXTRAPOLATION, stated rather
  than hidden:
    1. ILLIQ is read on ONE bar (the proxy entry bar above) and scaled by
       THIS TRADE'S OWN share count rather than averaged across a sample —
       treating the bar's own realized `|return|/volume` sensitivity as a
       linear price-impact-per-unit-traded coefficient, the standard
       informal use of Amihud's ratio as a market-impact proxy in the
       microstructure literature, but not the statistic the 2002 paper
       itself computes.
    2. Amihud's `volume` is DOLLAR volume. This capability's `volume`
       column may be a TICK COUNT on CFD feeds (the sources that usually
       carry `spread`) — not share volume, not dollar volume. The ratio
       computed here is `|bar_return| / bar_volume` with `bar_volume`
       possibly in ticks, which is a second, independent departure from the published
       ILLIQ on top of the first. `impact_frac = illiq * shares`; the
       dollar cost is `impact_frac * bar_close * shares` — quadratic in
       trade size, consistent with the market-impact literature's general
       shape (impact grows super-linearly with size) but not derived from
       any specific published transaction-cost model.
  Guarded against `bar_volume == 0` (division by zero): a tick-count
  volume is normally never zero, so this guard is defensive.

BOTH TERMS ARE CONVERTED TO AN R-MULTIPLE THE SAME WAY THE ENGINE ITSELF
CONVERTS DOLLAR P&L: `slippage_R = modeled_cost_dollar / (config.risk *
prev_aum)` — the identical denominator `chiruta/engine/engine.py` uses for
`pnl_R`, read from the results frame's own `AUM` one row before the trade
(`prev_aum`), never recomputed independently.

NO VERDICT, ALWAYS A REPORTING OVERLAY. `verdicts` is `[]`: no
pre-registered cost threshold exists for either term, and a reporting
overlay must not invent one. `pnl_R` itself, and every
metric this repository's other capabilities already compute from it, are
UNCHANGED — this capability reads trades and writes its own separate
artifacts; it does not touch `results.csv` or any other capability's
output.

IN-SAMPLE ONLY (a conservative reading of the rule "nothing touches the
OOS split"). The
frame is sliced to strictly before `spec.dates.is_end` before any engine
run, exactly as `chiruta/analyses/sensitivity.py` and `chiruta/analyses/param_sweep.py` do.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine.engine import run_backtest
from chiruta.engine.metrics import sharpe_ratio
from chiruta.engine.plots import histogram

from . import Context, register
from ._conditions import build_condition_result, condition_out_dir, now_iso
from chiruta.engine.execution import SPREAD_POINT as POINT


def _entry_bar_features(frame: pd.DataFrame, setup_bars: int) -> pd.DataFrame:
    """Per day: the LAST bar of the setup window (0-indexed `setup_bars -
    1`) — the same-day proxy for the entry bar's market conditions (module
    docstring). Days with fewer than `setup_bars` bars are skipped, the
    same threshold the frozen engine itself applies
    (`chiruta/engine/engine.py`).
    """
    rows = []
    for day, g in frame.sort_values("caldt").groupby("day"):
        g = g.reset_index(drop=True)
        if len(g) < setup_bars:
            continue
        bar = g.iloc[setup_bars - 1]
        bar_open = float(bar["open"])
        bar_return = ((bar["close"] - bar_open) / bar_open
                      if bar_open else np.nan)
        rows.append({
            "day": day, "bar_open": bar_open,
            "bar_close": float(bar["close"]),
            "bar_volume": float(bar["volume"]),
            "bar_spread": (float(bar["spread"])
                           if "spread" in g.columns
                           and not pd.isna(bar["spread"]) else np.nan),
            "bar_return": bar_return,
        })
    return pd.DataFrame(rows)


def spread_cost(shares: pd.Series, bar_spread: pd.Series) -> pd.Series:
    """Round-trip modeled spread cost, in dollars: `shares * bar_spread *
    POINT * 2`. NaN propagates: a missing vendor spread is not a zero cost
    (see module docstring)."""
    return shares * bar_spread * POINT * 2


def amihud_impact_cost(shares: pd.Series, bar_return: pd.Series,
                       bar_volume: pd.Series,
                       bar_close: pd.Series) -> pd.Series:
    """Modeled price-impact cost, in dollars (module docstring: a DOUBLE
    extrapolation of Amihud (2002)'s ILLIQ, stated there). `bar_volume ==
    0` guards to NaN rather than raising or silently zeroing."""
    volume = bar_volume.where(bar_volume != 0)
    illiq = bar_return.abs() / volume
    impact_frac = illiq * shares
    return impact_frac * bar_close * shares


def prev_aum_series(results: pd.DataFrame, aum_0: float) -> pd.Series:
    """Pre-trade account equity for every result row.

    `AUM.shift(1)` is right for every row but the first, which has no
    predecessor — and the engine does have a real starting value there
    (`chiruta/engine/engine.py` seeds `results.loc[0, "AUM"] = config.aum_0`).
    Leaving it NaN would make a trade on the first in-sample day carry an
    undefined modeled cost that is then spent as zero.
    """
    prev = results["AUM"].shift(1)
    if len(prev):
        prev.iloc[0] = float(aum_0)
    return prev


def combined_modeled_cost(s_cost: pd.Series, i_cost: pd.Series) -> pd.Series:
    """Spread cost + impact cost, PROPAGATING a missing component.

    `spread_cost` returns NaN for a bar the vendor recorded no spread on, and
    the module docstring says it "propagates that NaN rather than silently
    treating 'no data' as 'no cost'". Adding `.fillna(0.0)` to each side
    would undo exactly that: a trade with an unknown spread and a $4 impact
    estimate would report a $4 total. A sum with an unknown term is
    unknown.
    """
    return s_cost + i_cost


def engine_spread_reconciliation(trades: pd.DataFrame,
                                 overlay_spread_cost: pd.Series,
                                 n_filled_without_spread: int,
                                 n_filled_at_nonpositive_spread: int = 0) -> dict:
    """Overlay spread estimate vs the spread the engine charged (bid_ask).

    `trades["fill_bar_spread_cost"]` is the engine's per-trade figure
    (`chiruta/engine/execution.run_day`). The pair is compared only over trades whose
    overlay estimate is DEFINED -- an undefined overlay cost is not a zero
    one (never `fillna(0)` an unknown cost) -- and the ratio is
    null when the engine charged nothing over that set, because a ratio
    against zero is not a measurement.
    """
    engine = trades["fill_bar_spread_cost"].astype(float).reset_index(
        drop=True)
    overlay = overlay_spread_cost.astype(float).reset_index(drop=True)
    defined = overlay.notna()
    engine_on = float(engine[defined].sum())
    overlay_on = float(overlay[defined].sum())
    return {
        "slippage_engine_spread_model": "bid_ask",
        "slippage_engine_fill_bar_spread_cost_dollar": float(engine.sum()),
        "slippage_engine_trades_filled_without_spread": int(
            n_filled_without_spread),
        "slippage_engine_trades_filled_at_nonpositive_spread": int(
            n_filled_at_nonpositive_spread),
        "slippage_reconciled_n_trades": int(defined.sum()),
        "slippage_reconciled_engine_spread_dollar": engine_on,
        "slippage_reconciled_overlay_spread_dollar": overlay_on,
        "slippage_overlay_to_engine_spread_ratio": (
            overlay_on / engine_on if engine_on > 0 else None),
    }


BID_ASK_CAVEAT = (
    "this spec runs engine.spread_model: bid_ask, so the GROSS pnl_R already "
    "pays the spread at each trade's crossing-leg fill bar. The "
    "overlay's NET-of-modeled figures subtract its own spread estimate on "
    "top of that, charging the spread twice; read them as an upper bound on "
    "cost, and read slippage_engine_* / slippage_reconciled_* for the "
    "engine's own figure.")


def daily_modeled_cost(results: pd.DataFrame,
                       slippage_r: pd.Series) -> tuple[pd.Series, pd.Index]:
    """`(daily cost per result row, the result rows whose cost is undefined)`.

    `slippage_r` must be indexed by RESULT ROW, not by position in the trades
    frame. The bar-feature merge resets `trades.index` to a fresh RangeIndex,
    so assigning by that index would charge each trade's cost to the first N
    rows of the results frame rather than to the rows the trades occurred on
    — the cost would leave the trade's own day and land on an idle one.

    A trade whose cost is undefined is NOT zeroed. It is reported in the
    second return value so the caller can drop that row from the gross and
    net series alike, which keeps the two comparable instead of quietly
    crediting an unknown cost as free.
    """
    daily = pd.Series(0.0, index=results.index)
    defined = slippage_r.notna()
    daily.loc[slippage_r.index[defined]] = slippage_r[defined].to_numpy()
    return daily, slippage_r.index[~defined]


def slippage_summary(results: pd.DataFrame, trades: pd.DataFrame,
                     slippage_r: pd.Series, daily_slippage_r: pd.Series,
                     undefined_rows, risk: float) -> dict:
    """The gross/net metrics, in THREE distinct shapes:

    1. **GROSS, unmasked.** `slippage_gross_mean_pnl_r` and
       `slippage_gross_sharpe` cover every trade and every original result
       row -- exactly the figures this capability would report if it
       computed no cost at all. They never change with how many trades have
       an undefined cost, because they do not read `undefined_rows`.
    2. **NET, masked implicitly.** `slippage_net_of_modeled_mean_pnl_r` and
       `slippage_net_of_modeled_sharpe` are net of a cost that must be
       KNOWN to be net of -- a trade with an undefined cost cannot appear
       in a net figure, so these are computed only where the cost is
       defined (a `.mean()` over a column already containing NaN there;
       an explicit mask for the Sharpe).
    3. **COMPARABLE, explicit paired mask.** `slippage_comparable_gross_*`
       and `slippage_comparable_net_of_modeled_*` apply the IDENTICAL mask
       to both sides, so a reader comparing gross to net is comparing the
       same trades/days on both, never gross-including-everything against
       net-silently-excluding-some. `comparable_net_of_modeled_*` equals
       the plain `net_of_modeled_*` value (both already use the
       defined-cost mask); it is served under its own key so the PAIR is
       self-describing without a reader having to know that.

    `slippage_gross_sharpe` is therefore never computed on the masked
    (comparable) subset: under the GROSS name that would be the opposite of
    what "gross" means here, and a value that moved every time the
    undefined-cost count changed even though nothing about gross pnl_R had.
    """
    gross_mean = float(trades["pnl_R"].mean())
    net_mean = float(trades["pnl_R_net_of_modeled_slippage"].mean())
    gross_sharpe = float(sharpe_ratio(results["pnl_R"].to_numpy() * risk))

    defined = ~trades.index.isin(undefined_rows)
    comparable_gross_mean = float(trades.loc[defined, "pnl_R"].mean())
    comparable_net_mean = float(
        trades.loc[defined, "pnl_R_net_of_modeled_slippage"].mean())

    keep = ~results.index.isin(undefined_rows)
    comparable_gross_sharpe = float(
        sharpe_ratio(results.loc[keep, "pnl_R"].to_numpy() * risk))
    net_return = ((results.loc[keep, "pnl_R"] - daily_slippage_r[keep]
                   ).to_numpy() * risk)
    net_sharpe = float(sharpe_ratio(net_return))

    return {
        "slippage_gross_mean_pnl_r": gross_mean,
        "slippage_gross_sharpe": gross_sharpe,
        "slippage_net_of_modeled_mean_pnl_r": net_mean,
        "slippage_net_of_modeled_sharpe": net_sharpe,
        "slippage_comparable_gross_mean_pnl_r": comparable_gross_mean,
        "slippage_comparable_net_of_modeled_mean_pnl_r": comparable_net_mean,
        "slippage_comparable_gross_sharpe": comparable_gross_sharpe,
        "slippage_comparable_net_of_modeled_sharpe": net_sharpe,
        "slippage_n_days_in_sharpe": int(keep.sum()),
    }


def _decline_all_undefined(n_trades: int) -> dict:
    """Every trade has an undefined modeled cost:
    the `spread` column existed (the no-spread-column decline never fires),
    but no trade's proxy bar had a defined spread and impact together.
    Reporting a summary here would mean either NaN metrics or a comparable
    pair computed over zero rows -- neither is a result."""
    return {
        # the decline shape chiruta/analyses/_conditions.py documents
        "requested_capability": "slippage",
        "reason": (
            f"the spread column existed, but no trade had a defined cost: "
            f"all {n_trades} trade(s)' proxy bars had a missing spread, a "
            "missing impact input, or both. A gross-only report with no "
            "modeled figures would misstate what this capability does; it "
            "declines rather than serve an overlay with nothing to "
            "overlay."),
    }


def _decline() -> dict:
    return {
        # the decline shape chiruta/analyses/_conditions.py documents
        "requested_capability": "slippage",
        "reason": (
            "this data source carries no per-bar spread column. spread "
            "exists only on a CSV source that carries a "
            "spread column (chiruta/data/csv_source.py); the Alpaca equity "
            "source and chiruta.engine.data.SyntheticProvider carry no such column. "
            "Modeled slippage cannot be estimated without it, and reporting "
            "a zero cost here would be indistinguishable from 'measured "
            "and found to be free' rather than 'not measurable at all'."),
    }


def _reconciliation_section(m: dict) -> str:
    """The bid_ask reconciliation block of the note; empty otherwise."""
    if "slippage_engine_spread_model" not in m:
        return ""
    ratio = m["slippage_overlay_to_engine_spread_ratio"]
    ratio_text = ("n/a (the engine charged nothing on these trades)"
                  if ratio is None else f"{ratio:.4f}")
    return (
        "## Reconciliation against the engine's bid_ask fills\n\n"
        "This spec declares `engine.spread_model: bid_ask`, so the engine "
        "itself filled every buy leg on the ask. The engine's "
        "figure is PRIMARY; this overlay is reconciliation only.\n\n"
        f"Engine-charged spread, all trades : "
        f"${m['slippage_engine_fill_bar_spread_cost_dollar']:,.2f}\n"
        f"Trades the overlay could price    : "
        f"{m['slippage_reconciled_n_trades']:,}\n"
        f"  engine spread on those trades   : "
        f"${m['slippage_reconciled_engine_spread_dollar']:,.2f}\n"
        f"  overlay spread on those trades  : "
        f"${m['slippage_reconciled_overlay_spread_dollar']:,.2f}\n"
        f"  overlay / engine                : {ratio_text}\n"
        "Trades filled at bid because the fill bar recorded no spread: "
        f"{m['slippage_engine_trades_filled_without_spread']:,}\n"
        "Trades whose fill bar recorded a spread of zero or less: "
        f"{m['slippage_engine_trades_filled_at_nonpositive_spread']:,}\n\n"
        f"**Caveat.** {m['slippage_bid_ask_caveat']}\n\n")


def _note(out_dir: Path, ctx: Context, trades: pd.DataFrame, m: dict) -> dict:
    path = Path(out_dir) / "slippage.md"
    path.write_text(
        f"# {ctx.strategy} — modeled slippage overlay (in-sample)\n\n"
        f"Trades              : {m['slippage_n_trades']:,}\n"
        f"Gross mean pnl_R    : {m['slippage_gross_mean_pnl_r']:+.4f} "
        "(UNCHANGED — this is what every other capability already "
        "reports)\n"
        f"**Net of MODELED slippage mean pnl_R: "
        f"{m['slippage_net_of_modeled_mean_pnl_r']:+.4f}**\n"
        f"Gross Sharpe        : {m['slippage_gross_sharpe']:+.4f} "
        "(UNCHANGED — every original day, none excluded)\n"
        f"Net of MODELED Sharpe: {m['slippage_net_of_modeled_sharpe']:+.4f}\n"
        f"Mean modeled cost   : {m['slippage_mean_cost_r']:.4f} R/trade\n"
        f"Total spread cost   : ${m['slippage_total_spread_cost_dollar']:,.2f}\n"
        f"Total impact cost   : ${m['slippage_total_impact_cost_dollar']:,.2f}\n\n"
        + _reconciliation_section(m) +
        "## THREE SHAPES, NOT TWO\n\n"
        "**Gross** (above) covers every trade/day, unconditionally — it is "
        "what every other capability already reports and never moves with "
        "how many trades have an undefined cost. **Net of MODELED** "
        "(above) is computed only where the cost is defined, because a net "
        "figure cannot net out a cost nobody measured. Neither is directly "
        "comparable to the other when any trade's cost is undefined, "
        "because they may be computed over different trades. The "
        "**comparable** pair below applies the IDENTICAL mask to both "
        "sides for a valid side-by-side:\n\n"
        f"Comparable gross mean pnl_R : "
        f"{m['slippage_comparable_gross_mean_pnl_r']:+.4f}\n"
        f"Comparable net mean pnl_R   : "
        f"{m['slippage_comparable_net_of_modeled_mean_pnl_r']:+.4f}\n"
        f"Comparable gross Sharpe     : "
        f"{m['slippage_comparable_gross_sharpe']:+.4f}\n"
        f"Comparable net Sharpe       : "
        f"{m['slippage_comparable_net_of_modeled_sharpe']:+.4f}\n"
        f"({m['slippage_n_days_in_sharpe']:,} of "
        f"{m['slippage_n_trades']:,} trades have a defined cost)\n\n"
        "## MODELED, REPORTED, NEVER A GATE\n\n"
        "Every number labelled MODELED above is an estimate, served beside "
        "the unchanged existing figures it never replaces. `verdicts` is "
        "`[]`: no cost threshold is pre-registered. This capability alters no engine fill, no "
        "`results.csv`, and no other capability's output — it reads "
        "trades and writes only its own artifacts.\n\n"
        "## Two extrapolations, stated rather than hidden\n\n"
        "**Entry bar.** Both cost terms are read off the LAST bar of the "
        "setup window as a same-day proxy for the true entry bar, because "
        "the frozen engine's result carries no entry price or entry bar "
        "index and re-deriving the entry scan (`chiruta/engine/engine.py`, "
        "`stop_trigger` only) would mean re-implementing frozen fill "
        "logic. For `next_bar_open` this proxy is one bar early; for "
        "`stop_trigger` it may be several bars early.\n\n"
        "**Amihud impact.** Amihud (2002)'s ILLIQ is a market-level "
        "illiquidity indicator, `|return|/DOLLAR volume`, not a per-trade "
        "cost formula. This capability scales one bar's own ratio by this "
        "trade's own share count, and its `volume` may be a TICK COUNT "
        "(on CFD feeds, the sources that usually carry `spread`) — "
        "neither share volume nor dollar volume. Both "
        "departures are on top of each other; the impact figure is a "
        "modeled estimate, not the published measure.\n\n"
        "## Method\n\n"
        "Spread: `shares * bar_spread * SPREAD_POINT * 2` (round "
        "trip), the same `*2` convention the frozen engine's own "
        "commission uses. "
        "That `*2` is SUPERSEDED as a model of the fill by the engine's "
        "bid_ask spread model: on "
        "bid-quoted data a round trip crosses the spread once, on its buy "
        "leg, and a spec declaring `engine.spread_model: bid_ask` has the "
        "engine charge it there. The overlay keeps `*2` unchanged so its "
        "figures stay comparable across runs. Impact: Yakov Amihud (2002), *Illiquidity and "
        "Stock Returns: Cross-Section and Time-Series Effects*, Journal "
        "of Financial Markets 5(1), 31-56. Both converted to an R-multiple "
        "by the same denominator the engine itself uses for `pnl_R`: "
        "`modeled_cost_dollar / (risk * prev_aum)`.\n\n"
        "All windows are IN-SAMPLE. Nothing here reads a bar at or past "
        "`is_end`.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "slippage note"}


@register("slippage", category="validation", stage="conditions",
          description="REPORTING OVERLAY of MODELED fill cost — the "
                      "CSV spread column (sources that carry one) plus an "
                      "Amihud-form price-impact term — served BESIDE the "
                      "existing, unchanged pnl_R and Sharpe, labelled "
                      "MODELED. Never alters engine fills. Declines by "
                      "name when the frame has no spread column.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    out_dir = condition_out_dir(ctx, "slippage")

    if "spread" not in ctx.frame.columns:
        return build_condition_result(
            ctx, "slippage", out_dir, {}, [], started_at,
            status="declined", category="validation", verdicts=[],
            decline=_decline())

    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]  # IS-only (conservative)
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy} before is_end "
            f"{is_end.date()}")

    results, diag = run_backtest(frame, ctx.config, ctx.params, ctx.generate)
    results = results.copy()
    results["prev_aum"] = prev_aum_series(results, ctx.config.aum_0)
    trades = results[results["side"] != 0].copy()
    trades["Date"] = pd.to_datetime(trades["Date"])

    # Carry the RESULT-ROW labels through the merge, which otherwise replaces
    # them with a fresh RangeIndex and sends every cost to the wrong day
    # (see `daily_modeled_cost`).
    trade_rows = trades.index.to_numpy()
    bar_feats = _entry_bar_features(frame, ctx.config.setup_bars)
    trades = trades.merge(bar_feats, left_on="Date", right_on="day",
                          how="left").drop(columns="day")
    trades.index = pd.Index(trade_rows, name=results.index.name)

    s_cost = spread_cost(trades["shares"], trades["bar_spread"])
    i_cost = amihud_impact_cost(trades["shares"], trades["bar_return"],
                                trades["bar_volume"], trades["bar_close"])
    modeled_cost_dollar = combined_modeled_cost(s_cost, i_cost)
    slippage_r = modeled_cost_dollar / (ctx.config.risk * trades["prev_aum"])
    trades["spread_cost_dollar"] = s_cost
    trades["impact_cost_dollar"] = i_cost
    trades["modeled_slippage_R"] = slippage_r
    trades["pnl_R_net_of_modeled_slippage"] = trades["pnl_R"] - slippage_r

    # Daily series (idle days included, cost 0) for a like-for-like Sharpe,
    # the same risk-scaling convention chiruta/analyses/portfolio.py:combined_metrics
    # uses (actual = pnl_R * risk).
    daily_slippage_r, undefined_rows = daily_modeled_cost(results, slippage_r)

    if len(trades) > 0 and len(undefined_rows) == len(trades):
        # Every trade's cost is undefined: the
        # comparable pair would be computed over zero trade-level rows and
        # NaN would reach result.json.
        return build_condition_result(
            ctx, "slippage", out_dir, {"slippage_n_trades": int(len(trades))},
            [], started_at, status="declined", category="validation",
            verdicts=[], decline=_decline_all_undefined(len(trades)))

    summary = slippage_summary(results, trades, slippage_r, daily_slippage_r,
                              undefined_rows, ctx.config.risk)
    metrics = {
        "slippage_n_trades": int(len(trades)),
        **summary,
        "slippage_mean_cost_r": float(slippage_r.mean()),
        "slippage_total_spread_cost_dollar": float(s_cost.fillna(0.0).sum()),
        "slippage_total_impact_cost_dollar": float(i_cost.fillna(0.0).sum()),
        "slippage_n_missing_spread": int(trades["bar_spread"].isna().sum()),
        "slippage_n_trades_with_undefined_cost": int(len(undefined_rows)),
        "slippage_undefined_cost_caveat": (
            f"{len(undefined_rows)} trade(s) had at least one missing cost "
            "component (no vendor spread, or no volume for the impact term), "
            "so their MODELED cost is undefined rather than zero. GROSS "
            "figures (slippage_gross_*) cover every trade/day regardless; "
            "NET figures (slippage_net_of_modeled_*) are computed only "
            "where the cost is defined; COMPARABLE figures "
            "(slippage_comparable_*) apply the SAME mask to gross and net "
            "so the two are validly compared side by side."),
    }
    if diag.get("spread_model") == "bid_ask":
        metrics.update(engine_spread_reconciliation(
            trades, s_cost, diag["trades_filled_without_spread"],
            diag.get("trades_filled_at_nonpositive_spread", 0)))
        metrics["slippage_bid_ask_caveat"] = BID_ASK_CAVEAT

    trades_csv = out_dir / "trades.csv"
    trades[["Date", "pnl_R", "shares", "bar_spread", "bar_volume",
           "spread_cost_dollar", "impact_cost_dollar", "modeled_slippage_R",
           "pnl_R_net_of_modeled_slippage"]].to_csv(
        trades_csv, index=False, float_format="%.17g")

    hist_path = histogram(
        trades["modeled_slippage_R"].dropna(),
        f"Modeled slippage cost per trade — {ctx.strategy} (IS, MODELED, "
        "not gated)",
        "modeled_slippage_R", out_dir / "01_modeled_cost.png")

    artifacts = [
        {"type": "csv", "uri": trades_csv.as_posix(),
         "label": "per-trade gross vs net-of-modeled-slippage"},
        {"type": "plot", "uri": Path(hist_path).as_posix(),
         "label": "modeled slippage cost distribution"},
        _note(out_dir, ctx, trades, metrics),
    ]
    return build_condition_result(ctx, "slippage", out_dir, metrics,
                                  artifacts, started_at, status="pass",
                                  category="validation", verdicts=[])
