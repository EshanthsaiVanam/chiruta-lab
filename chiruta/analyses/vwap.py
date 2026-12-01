"""vwap capability: session VWAP and distance-from-VWAP (in units of the
session's own realized volatility) as a prior-session condition.

THE GAP THIS CLOSES. No other capability reads the minute frame as a
volume-weighted price benchmark. `chiruta/analyses/volume.py` conditions on prior-day
TOTAL volume; this conditions on where the PRICE sat relative to that
session's volume-weighted average price, in units of that session's own
realized volatility.

WHAT VWAP MEANS HERE, STATED BECAUSE IT IS AN APPROXIMATION. A true VWAP is
built from every trade's own price and size. This repository has only
one-minute OHLCV bars, so each bar is represented by its TYPICAL PRICE
(high + low + close) / 3, weighted by that bar's volume:

    VWAP_t = sum_i( typical_price_i * volume_i ) / sum_i( volume_i )

over session t's minute bars. Typical price is NOT the true traded average of
a minute's prints, so this is an approximation of VWAP, not VWAP itself — the
same caveat is true of every bar-based VWAP estimate, and it is served in the
description and the note below rather than left in this docstring alone.

METHOD SOURCE. Stephen A. Berkowitz, Dennis E. Logue & Eugene A. Noser Jr.,
"The Total Cost of Transactions on the NYSE", Journal of Finance 43(1), 1988,
97-112 (fetched https://api.semanticscholar.org/graph/v1/paper/DOI:10.1111/j.1540-6261.1988.tb02591.x
2026-09-01) — VWAP as an execution benchmark, built from actual trade prices
and volumes over a trading day. Their VWAP is the object this module
approximates from bars, not the object this module measures directly.

THE CONDITION IS THE PRIOR SESSION'S DISTANCE, NOT TODAY'S. A trade fires
early in the session (this repository's engine takes at most one
next_bar_open/stop_trigger entry per day), so today's own VWAP is not known
at entry time — the same reason `chiruta/analyses/volume.py` shifts full-day volume
one session. `dist_t = log(close_t / VWAP_t) / sigma_t` is today's session
distance, in units of today's own realized volatility (sigma_t, from
`chiruta/analyses/_realized.py`'s 5-minute realized variance); `dist_prev` is that
value shifted one session, which is the column trades are binned on.

SESSION CAVEAT. See `chiruta.analyses._volume_caveats.SESSION_CAVEAT`: session
boundaries are chiruta/engine/data.py (09:30-15:59 ET), 1Min bars only; on the
CFD source, quoting is near-24h, so "open"/"close" are the SESSION's, not the
calendar day's.

VOLUME CAVEAT. See `chiruta.analyses._volume_caveats.VOLUME_CAVEAT`: this capability
can run on either the equity (Alpaca) or a CSV (e.g. CFD) source, and "volume"
means a different thing on each — read `ctx.data_coverage["data_source"]`.

OHLC CAVEAT. See `chiruta.analyses._volume_caveats.OHLC_BID_CAVEAT`. Typical price
approximates Berkowitz, Logue & Noser's execution benchmark, which is built
from actual TRADE prices — on a bid-quoted CFD source, the OHLC this module
reads are themselves BID prices, not trade prices, so on that source VWAP
here is a bid-side approximation of a trade-price benchmark, not a
trade-price one. This narrows the claim already made above (typical price
is not the true traded average); it does not change the computation.

IS-only (`stage="conditions"`, `chiruta.engine.guards.IS_ONLY_STAGES`). NO VERDICT: no
VWAP-distance edge threshold is pre-registered.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import Context, register
from . import _realized as R
from ._conditions import (bin_and_plot, bin_metrics, build_condition_result,
                          condition_out_dir, now_iso, run_backtest_trades)
from ._volume_caveats import OHLC_BID_CAVEAT, SESSION_CAVEAT, VOLUME_CAVEAT
from .realized_vol import in_sample_frame

#: Quintile bins for the VWAP-distance condition chart.
N_BINS = 5


def session_vwap(frame: pd.DataFrame) -> pd.Series:
    """Per-session VWAP from bar TYPICAL PRICE (H+L+C)/3, volume-weighted.

    Indexed by `day`, sorted. Not the true traded average (see the module
    docstring): the input is minute OHLCV bars, not individual trades.
    """
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    weighted = typical * frame["volume"]
    num = weighted.groupby(frame["day"]).sum()
    den = frame["volume"].groupby(frame["day"]).sum()
    out = (num / den.where(den > 0)).sort_index()
    out.name = "vwap"
    return out


def vwap_distance(vwap: pd.Series, close: pd.Series, sigma: pd.Series
                  ) -> pd.Series:
    """log(close / vwap) / sigma — dimensionless distance from the session's
    own VWAP, in units of the session's own realized volatility.

    NaN where vwap, close or sigma is missing or non-positive: a distance
    normalised by zero volatility is not a number, and reporting one would
    be a fabricated precision on exactly the sessions where nothing is known.
    """
    idx = vwap.index
    c = close.reindex(idx)
    s = sigma.reindex(idx)
    safe_vwap = vwap.where(vwap > 0)
    safe_close = c.where(c > 0)
    safe_sigma = s.where(s > 0)
    import numpy as np
    # `sigma` ALREADY IS a standard deviation: the caller passes
    # `rv.pow(0.5)`. Taking a second root here would divide by the
    # FOURTH root of realized variance, not the session's own volatility, so the
    # quintile a session fell into could be wrong. The MAGNITUDE would move
    # in different directions depending on sigma -- for sigma < 1 the fourth
    # root is LARGER than sigma, understating the served distance; for
    # sigma > 1 it is SMALLER, overstating it. Only the wrong DENOMINATOR
    # is unconditional; the direction of the error is not.
    out = np.log(safe_close / safe_vwap) / safe_sigma
    out.name = "dist"
    return out


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "vwap.md"
    path.write_text(
        f"# {ctx.strategy} — session VWAP distance (in-sample)\n\n"
        f"Sessions measured: {m['vwap_n_days']:,}\n"
        f"Mean distance (log-close-over-vwap / session sigma): "
        f"{m['vwap_dist_mean']:+.4f}\n\n"
        "## What VWAP means here\n\n"
        "Each session's VWAP is built from one-minute bars, not individual "
        "trades: `VWAP_t = sum(typical_price_i * volume_i) / sum(volume_i)` "
        "over the session's bars, where typical price is "
        "`(high + low + close) / 3`. **Typical price is NOT the true traded "
        "average** of a minute's prints — this is an approximation of VWAP "
        "built from bars, not VWAP computed from trades.\n\n"
        "## The condition is the PRIOR session's distance\n\n"
        "A trade fires early in the session, so today's own VWAP is not "
        "known at entry time. `dist_prev` — today's row carrying "
        "YESTERDAY's distance — is the column trades are binned on, the "
        "same shift `analyses/volume.py` applies to full-day volume.\n\n"
        f"## Caveats\n\n- {SESSION_CAVEAT}.\n- {VOLUME_CAVEAT}.\n"
        f"- {OHLC_BID_CAVEAT}.\n\n"
        "## Method source\n\n"
        "Stephen A. Berkowitz, Dennis E. Logue & Eugene A. Noser Jr., "
        "\"The Total Cost of Transactions on the NYSE\", *Journal of "
        "Finance* 43(1), 1988, 97-112 — VWAP as an execution benchmark "
        "built from actual trade prices and volumes. This module "
        "approximates that object from bars; it does not measure it "
        "directly.\n\n"
        "## No verdict\n\n`verdicts` is `[]`. No VWAP-distance edge "
        "threshold is pre-registered for this capability.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "vwap note"}


@register("vwap", category="condition", stage="conditions",
          description="session VWAP approximated from bar TYPICAL PRICE "
                      "(high+low+close)/3, volume-weighted -- typical price "
                      "is not the true traded average -- and the prior "
                      "session's distance from it in units of that "
                      "session's own realized volatility (regime-relative, "
                      "expanding realized variance from analyses/_realized.py), "
                      "published as a per-session table and binned "
                      "(quintiles) against mean pnl_R. Session boundaries "
                      "are chiruta/engine/data.py (09:30-15:59 ET), applied to "
                      "1Min bars only; CFD quoting is near-24h, so open/"
                      "close here are the SESSION's, not the day's. Volume "
                      "is a broker-quoted series -- on CFD feeds it may be "
                      "a tick count, not contracts. On a CSV loaded with "
                      "--bid-quoted, OHLC are "
                      "themselves BID prices, not trade prices -- typical "
                      "price there is a bid-side approximation of the cited "
                      "trade-price VWAP benchmark, not a trade-price one. "
                      "Cites Berkowitz, Logue & Noser 1988, "
                      "Journal of Finance 43(1), 97-112. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)

    vwap = session_vwap(frame)
    ohlc = R.session_ohlc(frame)
    rv = R.realized_variance(frame, R.DEFAULT_SAMPLING_MINUTES)
    sigma = rv.pow(0.5)
    dist = vwap_distance(vwap, ohlc["close"], sigma)
    dist_prev = dist.shift(1)

    condition = pd.DataFrame({"day": dist_prev.index,
                              "vwap_dist_prev": dist_prev.to_numpy()})
    trades = run_backtest_trades(ctx)
    trades = (trades.merge(condition, left_on="Date", right_on="day",
                           how="left").drop(columns="day"))

    out_dir = condition_out_dir(ctx, "vwap")
    metrics = {
        "vwap_n_days": int(vwap.notna().sum()),
        "vwap_dist_mean": float(dist.mean()),
        "vwap_dist_median": float(dist.median()),
        "vwap_n_trades": int(len(trades)),
    }

    title = "Mean pnl_R by prior-session VWAP distance quintile"
    agg, bin_path = bin_and_plot(trades, "vwap_dist_prev", out_dir,
                                 "VWAP distance quintile (prior session)",
                                 N_BINS, filename="01_vwap_dist_quintiles.png",
                                 title=f"{title} — {ctx.strategy}")
    metrics.update(bin_metrics(agg, prefix="vwap_dist_"))

    sessions_csv = out_dir / "vwap_sessions.csv"
    pd.DataFrame({"day": vwap.index, "vwap": vwap.to_numpy(),
                 "close": ohlc["close"].reindex(vwap.index).to_numpy(),
                 "sigma": sigma.reindex(vwap.index).to_numpy(),
                 "dist": dist.to_numpy(),
                 "dist_prev": dist_prev.to_numpy()}
                ).to_csv(sessions_csv, index=False, float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": sessions_csv.as_posix(),
         "label": "per-session VWAP/distance table"},
        _note(out_dir, ctx, metrics),
        {"type": "plot", "uri": Path(bin_path).as_posix(), "label": title},
    ]
    return build_condition_result(ctx, "vwap", out_dir, metrics, artifacts,
                                  started_at)
