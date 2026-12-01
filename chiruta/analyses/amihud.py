"""amihud capability: the Amihud (2002) illiquidity ratio |return| / notional
volume, session and rolling, as a liquidity-regime condition.

THE GAP THIS CLOSES. No other capability measures illiquidity in the
Amihud (2002) sense: how much a session's price moved PER UNIT of volume
traded. `volume` and `relative_volume` condition on volume
LEVEL; this conditions on RETURN PER UNIT of volume, which is a different
axis (a session can have high volume and still be illiquid, if price moved
a lot on that volume).

METHOD SOURCE. Yakov Amihud, "Illiquidity and stock returns: cross-section
and time-series effects", Journal of Financial Markets 5, 2002, 31-56
(fetched 2026-09-01 via
https://ideas.repec.org/a/eee/finmar/v5y2002i1p31-56.html, title/author/
journal/volume/pages/year confirmed). The measure:

    ILLIQ_t = |r_t| / VOLD_t

where r_t is the period return and VOLD_t is period dollar (notional)
trading volume, conventionally scaled by 10^6 for readability
(`AMIHUD_SCALE`).

CAVEAT 1 -- A TIME-SERIES VARIABLE, NOT A CROSS-SECTIONAL PREMIUM. Amihud
(2002)'s central empirical claims are BOTH cross-sectional (illiquid STOCKS
earn a higher average return than liquid ones, ranked across many
securities in the same period) AND time-series (expected MARKET illiquidity
predicts the market return over time). This repository evaluates ONE
instrument at a time -- there is no panel of securities to rank -- so only
the TIME-SERIES reading is available here: ILLIQ_t as a liquidity-regime
series for THIS instrument, over time. No cross-sectional illiquidity
premium can be measured, tested, or implied from a single-instrument series,
and this capability makes no such claim.

CAVEAT 2 -- NOTIONAL VOLUME IS AN APPROXIMATION, MOST SEVERELY ON CFD
FEEDS. True notional (dollar) volume is price times ACTUALLY TRADED
size. This repository's `volume` column is whatever the active
DataProvider serves as such (see `analyses._volume_caveats.VOLUME_CAVEAT`):
on CFD feeds volume may be a TICK COUNT,
not a traded-size count at all -- so `notional_volume_t = volume_t *
close_t` is, on such a source, price times a TICK COUNT, not price times
shares/contracts traded. WHAT WOULD BE NEEDED FOR TRUE NOTIONAL: the
provider would have to serve actual traded contract/share size (or
exchange/broker-reported dollar turnover) rather than a tick count. On the
equity (Alpaca) source, `volume` is closer to true traded
share count, so the approximation is milder there but still not tick-level
dollar turnover.

CAVEATS 3-4. See `analyses._volume_caveats.SESSION_CAVEAT` and
`VOLUME_CAVEAT`.

IS-only (`stage="conditions"`). NO VERDICT: no illiquidity-regime edge
threshold is pre-registered for it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import Context, register
from ._conditions import (bin_and_plot, bin_metrics, build_condition_result,
                          condition_out_dir, now_iso, run_backtest_trades)
from ._realized import session_ohlc
from ._volume_caveats import (OHLC_BID_CAVEAT, SESSION_CAVEAT,
                              VOLUME_CAVEAT)
from .realized_vol import in_sample_frame

#: Conventional readability scale (Amihud 2002 and most of the literature
#: that followed report ILLIQ x 10^6; the raw ratio is otherwise a very
#: small number).
AMIHUD_SCALE = 1.0e6
#: Rolling window, in sessions, matching this repository's established
#: 20-day convention (the `volume` capability's rvol).
AMIHUD_ROLLING_WINDOW = 20


def session_log_return(ohlc: pd.DataFrame) -> pd.Series:
    """Session close-to-close log return. NaN on the first session (no
    predecessor close), not zero."""
    close = ohlc["close"].astype(float)
    return np.log(close / close.shift(1)).rename("session_ret")


def session_notional_volume(frame: pd.DataFrame,
                            ohlc: pd.DataFrame) -> pd.Series:
    """Approximate per-session dollar volume: summed intraday volume times
    the session's close. See CAVEAT 2 in the module docstring -- on CFD
    feeds `volume` may be a tick count, not a traded-size count."""
    vol = frame.groupby("day")["volume"].sum().astype(float)
    vol = vol.reindex(ohlc.index)
    return (vol * ohlc["close"].astype(float)).rename("notional_volume")


def amihud_illiquidity(ret: pd.Series, notional: pd.Series,
                       scale: float = AMIHUD_SCALE) -> pd.Series:
    """ILLIQ_t = scale * |r_t| / notional_t. NaN where notional is missing
    or non-positive -- a ratio over zero traded volume is not a number."""
    denom = notional.reindex(ret.index).where(notional > 0)
    return (scale * ret.abs() / denom).rename("illiq")


def rolling_amihud(illiq: pd.Series,
                   window: int = AMIHUD_ROLLING_WINDOW) -> pd.Series:
    return (illiq.rolling(window, min_periods=window).mean()
           .rename(f"illiq_{window}d"))


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "amihud.md"
    path.write_text(
        f"# {ctx.strategy} — Amihud illiquidity (in-sample)\n\n"
        f"Sessions measured: {m['amihud_n_days']:,}\n"
        f"Mean ILLIQ (x{AMIHUD_SCALE:.0g}): {m['amihud_mean']:+.6f}\n"
        f"Rolling window: {m['amihud_rolling_window']} sessions\n\n"
        "## Caveat 1 — a TIME-SERIES variable, not a cross-sectional premium\n\n"
        "Amihud (2002)'s central claims are both cross-sectional (illiquid "
        "STOCKS earn a higher average return than liquid ones, ranked "
        "across many securities) and time-series (expected MARKET "
        "illiquidity predicts the market return over time). This "
        "repository evaluates ONE instrument at a time — there is no panel "
        "to rank — so only the time-series reading applies here: ILLIQ_t "
        "as a liquidity-regime series for THIS instrument. No "
        "cross-sectional illiquidity premium is measured, tested, or "
        "implied.\n\n"
        "## Caveat 2 — notional volume is an approximation\n\n"
        "`notional_volume_t = volume_t * close_t`. On CFD feeds "
        "(see chiruta/data/csv_source.py), `volume_t` may be a TICK COUNT, not "
        "a traded-size count — so there this is price times a tick count, not "
        "price times shares/contracts traded. What would be needed for "
        "TRUE notional: the provider would have to serve actual traded "
        "contract/share size, or exchange/broker-reported dollar turnover. "
        "On the equity (Alpaca) source the approximation is milder "
        "(`volume` is closer to true traded share count) but still not "
        "tick-level dollar turnover.\n\n"
        f"## Other caveats\n\n- {SESSION_CAVEAT}.\n- {VOLUME_CAVEAT}.\n"
        f"- {OHLC_BID_CAVEAT}.\n\n"
        "## Method source\n\nYakov Amihud, \"Illiquidity and stock "
        "returns: cross-section and time-series effects\", *Journal of "
        "Financial Markets* 5, 2002, 31-56.\n\n"
        "## No verdict\n\n`verdicts` is `[]`. No illiquidity-regime edge "
        "threshold is pre-registered for this capability.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "amihud note"}


@register("amihud", category="condition", stage="conditions",
          description="the Amihud (2002) illiquidity ratio, |return| / "
                      "notional volume, computed per session and as a "
                      f"{AMIHUD_ROLLING_WINDOW}-session rolling mean, "
                      "published as a per-session table and binned "
                      "(quintiles, on the PRIOR session's rolling value) "
                      "against mean pnl_R. This repository evaluates ONE "
                      "instrument at a time, so this is a TIME-SERIES "
                      "liquidity-regime variable for that instrument, not "
                      "a cross-sectional illiquidity premium (Amihud "
                      "2002's other, cross-sectional, claim needs a panel "
                      "of securities this repository does not have). "
                      "Notional volume is an APPROXIMATION -- volume times "
                      "close price -- and on CFD feeds "
                      "volume may be a TICK COUNT, not a "
                      "traded-size count, so notional there is price times "
                      "a tick count, not true dollar turnover; true "
                      "notional would need actual traded contract/share "
                      "size or exchange-reported turnover. Session "
                      "boundaries are chiruta/engine/data.py (09:30-15:59 ET), "
                      "applied to 1Min bars only; CFD quoting is "
                      "near-24h. " + OHLC_BID_CAVEAT + ". Cites Amihud "
                      "2002, Journal of Financial "
                      "Markets 5, 31-56. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)

    ohlc = session_ohlc(frame)
    ret = session_log_return(ohlc)
    notional = session_notional_volume(frame, ohlc)
    illiq = amihud_illiquidity(ret, notional)
    rolling = rolling_amihud(illiq)
    rolling_prev = rolling.shift(1)

    condition = pd.DataFrame({"day": rolling_prev.index,
                              "illiq_rolling_prev": rolling_prev.to_numpy()})
    trades = run_backtest_trades(ctx)
    trades = (trades.merge(condition, left_on="Date", right_on="day",
                           how="left").drop(columns="day"))

    out_dir = condition_out_dir(ctx, "amihud")
    metrics = {
        "amihud_n_days": int(illiq.notna().sum()),
        "amihud_mean": float(illiq.mean()),
        "amihud_median": float(illiq.median()),
        "amihud_scale": AMIHUD_SCALE,
        "amihud_rolling_window": AMIHUD_ROLLING_WINDOW,
        "amihud_n_trades": int(len(trades)),
    }

    title = "Mean pnl_R by prior-session rolling Amihud illiquidity quintile"
    agg, bin_path = bin_and_plot(
        trades, "illiq_rolling_prev", out_dir,
        "Rolling Amihud illiquidity quintile (prior session)", 5,
        filename="01_amihud_quintiles.png", title=f"{title} — {ctx.strategy}")
    metrics.update(bin_metrics(agg, prefix="amihud_"))

    sessions_csv = out_dir / "amihud_sessions.csv"
    pd.DataFrame({"day": illiq.index, "session_ret": ret.to_numpy(),
                 "notional_volume": notional.to_numpy(),
                 "illiq": illiq.to_numpy(),
                 "illiq_rolling": rolling.to_numpy(),
                 "illiq_rolling_prev": rolling_prev.to_numpy()}
                ).to_csv(sessions_csv, index=False, float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": sessions_csv.as_posix(),
         "label": "per-session Amihud illiquidity table"},
        _note(out_dir, ctx, metrics),
        {"type": "plot", "uri": Path(bin_path).as_posix(), "label": title},
    ]
    return build_condition_result(ctx, "amihud", out_dir, metrics, artifacts,
                                  started_at)
