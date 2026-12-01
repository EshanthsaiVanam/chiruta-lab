"""variance_premium capability: the CROSS-MARKET VARIANCE SPREAD between
VIX-squared and this frame's realized variance — not the frame instrument's own
variance risk premium, and the output says so everywhere.

THE GAP THIS CLOSES. `chiruta/analyses/vix.py` bins trades on the prior day's VIX
LEVEL and its daily CHANGE. Neither says anything about the gap between what
the option market charged for variance and what variance was then delivered —
the quantity the VIX is most often claimed to be informative about, and the one
a level chart cannot show.

WHAT THE TWO TERMS ACTUALLY ARE, WHICH IS THE FIRST CAVEAT AND THE REASON FOR
THE NAME. The implied side is ALWAYS the VIX, and Cboe defines the VIX on S&P
500 (SPX) options. The realized side is whatever instrument `ctx.frame`
carries — for example a sector or other index ETF. So unless the frame
is itself an S&P 500 instrument, the two terms describe DIFFERENT UNDERLYINGS,
and their difference is a CROSS-MARKET VARIANCE SPREAD carrying cross-underlying
basis risk. It is NOT that instrument's variance risk premium, and it cannot
support the sentence "options were priced above what this instrument then
delivered": no option-implied variance for the frame's own instrument is used
anywhere in this capability. During an instrument-specific volatility shock with
stable S&P 500 volatility the realized side rises while the VIX need not, and
the spread turns negative with no statement about that instrument's options in
it at all. Both underlyings are emitted as metrics
(`vspread_implied_underlying`, `vspread_realized_symbol`) so a reader never has
to infer which is which.

METHOD SOURCE. Tim Bollerslev, George Tauchen & Hao Zhou, "Expected Stock
Returns and Variance Risk Premia", Review of Financial Studies 22(11), 2009,
4463-4492. Their premium is the difference between the risk-neutral and the
objective expectation of return variance ON ONE UNDERLYING, and their result —
that it predicts aggregate returns — is documented AT A QUARTERLY HORIZON.

THE HORIZON, AND WHY THIS IS A ONE-SESSION PROXY. The VIX is a risk-neutral
expectation of variance over the NEXT THIRTY CALENDAR DAYS. What this
capability subtracts from it is ONE SESSION of realized variance, annualized,
dated the same day. A thirty-day-forward expectation minus a one-session
backward realization is not a premium at any horizon; it is a difference of two
differently-dated quantities, and it inherits the whole volatility-of-volatility
of a single session. It is served as a PROXY, under that word.

WHY THE MATCHED FORWARD HORIZON IS NOT COMPUTED HERE, STATED CORRECTLY. It
is tempting to claim a thirty-day forward realized variance would carry the
series beyond `is_end`. THAT IS WRONG, and the error would flatter the code it
defended: only the anchors inside the final thirty-day
boundary window lack a complete in-sample target, and those rows would simply be
dropped. The real reason is what this capability is FOR. Its output is a
conditioning column, and a forward realization dated day t is not observable
until t+30, so it cannot bin a trade entered on t+1 without lookahead; lagging
it until it is observable makes the condition a statement about a month-old
horizon, which is a different capability. The descriptive statistics are
therefore reported on the SAME one-session proxy the condition uses, so the
table, the charts and the bins all describe one series rather than two
differently-dated ones.

DIRECTION OF TIME. The published premium compares an expectation with the
realization it was an expectation OF. This series compares day t's expectation
with day t's own realization, which the expectation was made before and only
partly about.

WHAT IS STILL WORTH HAVING. The sign and the persistence of the daily spread
are real and are what a condition analysis can use: they say whether S&P 500
option-implied variance stood above or below what THIS instrument then
delivered, day by day, and whether the strategy's edge differs across those
days. The conditioning column is the PRIOR SESSION's value, shifted on the full
session index, per the `_conditions` lookahead rule.

UNITS, STATED ONCE. Both sides are ANNUALIZED VARIANCE in decimal form: the
VIX close is a percentage annualized volatility, so it becomes `(VIX/100)^2`,
and the realized variance of one session is multiplied by
`chiruta.engine.metrics.TRADING_DAYS`. A capability that mixed the two conventions would
produce a number four orders of magnitude wrong and still plot smoothly.

NO VERDICT. `verdicts` is `[]`. No variance-spread threshold is pre-registered,
and given the cross-underlying basis and the horizon mismatch
above, one invented here would be worse than none.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from chiruta.engine.plots import scatter_ols  # noqa: E402

from . import Context, register  # noqa: E402
from . import _realized as R  # noqa: E402
from ._conditions import (bin_and_plot, bin_metrics,  # noqa: E402
                          build_condition_result, condition_out_dir, now_iso,
                          run_backtest_trades)
from .realized_vol import in_sample_frame  # noqa: E402

N_BINS = 5

#: What the implied side is implied BY. Cboe defines the VIX from SPX option
#: prices, whatever instrument the realized side happens to be.
IMPLIED_UNDERLYING = "S&P 500 (SPX options, via the VIX)"


def variance_spread_series(vix_daily: pd.DataFrame,
                           rv: pd.Series) -> pd.DataFrame:
    """[iv, rv_ann, spread] per session, in annualized variance units.

    `spread` is `iv - rv_ann`: S&P 500 option-implied variance minus the
    realized variance of whatever instrument `rv` was computed on. The two
    terms describe different underlyings unless that instrument IS an S&P 500
    instrument, which is why the column is called a spread and not a premium.

    `vix_daily` is a 1D bar frame (core BAR_COLUMNS) whose `close` is the VIX
    level in annualized volatility PERCENT — hence the /100 before squaring.
    """
    vix = vix_daily.sort_values("caldt").copy()
    vix["day"] = pd.to_datetime(vix["caldt"]).dt.normalize()
    iv = pd.Series((vix["close"].to_numpy() / 100.0) ** 2,
                   index=pd.DatetimeIndex(vix["day"]))
    iv = iv[~iv.index.duplicated(keep="last")]
    rv_ann = R.annualize_variance(rv)
    joined = pd.DataFrame({"iv": iv.reindex(rv_ann.index),
                           "rv_ann": rv_ann})
    joined["spread"] = joined["iv"] - joined["rv_ann"]
    return joined


def prior_session_spread(spread: pd.DataFrame) -> pd.DataFrame:
    """[day, vspread_prev] over the FULL session index, shifted ONE SESSION.

    The shift is applied to the UNCOMPACTED frame on purpose.
    `variance_spread_series` returns one row per session the realized variance
    covers, with NaN where the VIX has no close; shifting a `dropna()`-compacted
    copy would mean "previous AVAILABLE observation", so a session whose
    predecessor is missing would silently inherit a value from days earlier
    instead of NaN, and a trade would be binned on a number that was never the
    prior session's.
    """
    return pd.DataFrame({"day": spread.index,
                         "vspread_prev": spread["spread"].shift(1).to_numpy()})


def _series_chart(spread: pd.DataFrame, path: Path, strategy: str,
                  symbol: str) -> str:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [1.4, 1]})
    ax1.plot(spread.index, spread["iv"], color="#8e44ad", linewidth=0.7,
             label="VIX^2 — S&P 500 option-implied, 30-day horizon")
    ax1.plot(spread.index, spread["rv_ann"], color="#2471a3", linewidth=0.5,
             alpha=0.8,
             label=f"realized variance — {symbol}, 1 session, annualized")
    ax1.set_ylabel("annualized variance")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25, linewidth=0.5)
    ax1.set_title(
        f"Cross-market variance spread — {strategy} (IS)\n"
        f"VIX^2 is implied by S&P 500 options; the realized side is {symbol} "
        f"— different underlyings, and differently dated: see the note")
    series = spread["spread"]
    ax2.fill_between(spread.index, series, 0, where=series >= 0,
                     color="#2471a3", alpha=0.5, linewidth=0)
    ax2.fill_between(spread.index, series, 0, where=series < 0,
                     color="#c0392b", alpha=0.5, linewidth=0)
    ax2.axhline(0, color="black", linewidth=0.9)
    ax2.set_ylabel(f"VIX^2 - {symbol} RV (annualized variance)")
    ax2.set_xlabel("date")
    ax2.grid(alpha=0.25, linewidth=0.5)
    ax2.margins(x=0.01)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "variance_premium.md"
    symbol = m["vspread_realized_symbol"]
    path.write_text(
        f"# {ctx.strategy} — cross-market variance spread (in-sample)\n\n"
        f"Implied side (VIX)        : {m['vspread_implied_underlying']}\n"
        f"Realized side             : {symbol} (this strategy's own frame)\n"
        f"Sessions with both series : {m['vspread_n_days']:,}\n"
        f"Mean VIX^2                : {m['vspread_mean_iv']:.5f} "
        f"(annualized variance)\n"
        f"Mean realized variance    : {m['vspread_mean_rv_ann']:.5f} "
        f"(annualized)\n"
        f"Mean spread               : {m['vspread_mean']:+.5f}\n"
        f"Median spread             : {m['vspread_median']:+.5f}\n"
        f"Days spread is positive   : {m['vspread_positive_pct']:.2f}%\n"
        f"Correlation VIX^2 vs RV   : {m['vspread_corr_iv_rv']:.4f}\n\n"
        "## THE CROSS-UNDERLYING CAVEAT — read this before reading any "
        "number above\n\n"
        "**This is not a variance risk premium, and it is not named as one.** "
        "Cboe defines the VIX on **S&P 500 (SPX) options**. The realized side "
        f"above is **{symbol}**, this strategy's own instrument. Unless the "
        "two are the same underlying, their difference is a **cross-market "
        "variance spread** carrying cross-underlying basis risk, and **no "
        f"option-implied variance for {symbol} is used anywhere in this "
        "capability**. In particular the line above cannot be read as "
        f"\"options were priced above what {symbol} then delivered\": during "
        f"a {symbol}-specific volatility shock with stable S&P 500 "
        f"volatility, {symbol} realized variance rises while the VIX need "
        "not, and this spread goes negative without a single "
        f"{symbol}-implied number in it.\n\n"
        "Repairing that needs a documented option-implied variance series for "
        "the SAME underlying as the frame — a sector or index-specific "
        "implied-volatility index for a strategy on that index, or the VIX paired with SPX/SPY realization. This "
        "repository transports neither today (its only implied-volatility "
        "source is the CBOE VIX history), so the honest move is to name the "
        "quantity for what it is rather than to label it a premium.\n\n"
        "## THE HORIZON CAVEAT — this is a one-session PROXY\n\n"
        "Bollerslev, Tauchen & Zhou (*RFS* 22(11), 2009) build the variance "
        "risk premium from **one-month** variation measures, on one "
        "underlying: the risk-neutral variance implied by S&P 500 options at "
        "a one-month maturity, minus realized variance over the holding "
        "period. **QUARTERLY is that paper's return-regression horizon** — "
        "the horizon at which their predictability result is strongest — and "
        "not the horizon of the premium itself. What is "
        "computed here is a **daily** series, so reading it as their result is "
        "an **extrapolation, not an instance of it**. Two specific "
        "mismatches:\n\n"
        "1. **Horizon.** The VIX is a risk-neutral expectation of variance "
        "over the next **thirty calendar days**. The realized variance "
        "subtracted from it is **one session**, annualized. A thirty-day "
        "forward expectation minus a one-session backward realization is not "
        "a premium at any horizon — it is a difference of two "
        "differently-dated quantities, and it inherits the entire "
        "volatility-of-volatility of a single session. The series is served "
        "as a **one-session proxy**, under that word.\n"
        "2. **Direction of time.** The published premium compares an "
        "expectation with the realization it was an expectation *of*. This "
        "series compares day t's expectation with day t's own realization, "
        "which that expectation was formed before and is only partly about.\n\n"
        "**Why the matched forward horizon is not computed here.** Not "
        "because a thirty-day forward realized variance would carry the "
        "series beyond `is_end`: only anchors inside the final thirty-day "
        "boundary window lack a complete in-sample target, and those rows "
        "would simply be dropped. The reason is what this capability is for. Its "
        "output is a **conditioning column**, and a forward realization dated "
        "day *t* is not observable until *t+30*, so it cannot bin a trade "
        "entered on *t+1* without lookahead; lagging it until it is "
        "observable makes the condition a statement about a month-old "
        "horizon, which is a different capability. The descriptive statistics "
        "above are reported on the **same one-session proxy the condition "
        "uses**, so the table, the charts and the bins all describe one "
        "series rather than two differently-dated ones.\n\n"
        "## What the series is still good for\n\n"
        "The **sign** and the **persistence** are real: the series says "
        "whether S&P 500 option-implied variance stood above or below what "
        f"**{symbol}** then delivered, session by session. Chart 3 bins "
        "trades on the **prior session's** spread — shifted one session on "
        "the full session index, per the `_conditions` lookahead rule — which "
        "is a question this repository could not ask before, because "
        "`chiruta/analyses/vix.py` bins on the VIX level and its change and neither "
        "of those is a spread against realization.\n\n"
        f"Mean pnl_R spread across the quintiles: "
        f"{m['vspread_spread_pnl_r']:+.4f} R (top minus bottom).\n\n"
        "## Units\n\n"
        "Both sides are **annualized variance in decimal form**. The VIX "
        "close is an annualized volatility in percent, so it enters as "
        "`(VIX/100)^2`; the realized variance of one session is multiplied by "
        "`chiruta.engine.metrics.TRADING_DAYS`. Mixing the two conventions produces a "
        "number four orders of magnitude wrong that still plots smoothly, "
        "which is why the convention is written down rather than assumed.\n\n"
        "VIX transport is the official CBOE daily history, the "
        "same source `chiruta/analyses/vix.py` uses. All windows are IN-SAMPLE. This "
        "capability emits **no verdict**: no variance-spread threshold is "
        "pre-registered, and given the cross-underlying basis "
        "and the horizon mismatch above, one invented here would be worse "
        "than none.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "cross-market variance spread note"}


@register("variance_premium", category="condition", stage="conditions",
          description="in-sample CROSS-MARKET VARIANCE SPREAD: VIX-squared "
                      "minus this frame's annualized realized variance, plus "
                      "mean pnl_R by prior-session spread quintile. TWO "
                      "CAVEATS ARE SERVED WITH THE RESULT AND ARE WHY THIS IS "
                      "NOT CALLED A VARIANCE RISK PREMIUM. (1) CROSS-"
                      "UNDERLYING: Cboe defines the VIX on S&P 500 options, "
                      "while the realized side is whatever instrument the "
                      "frame carries, so unless they are the same underlying "
                      "the difference carries cross-underlying basis risk and "
                      "no option-implied variance for the frame's own "
                      "instrument is used at all. (2) HORIZON: the published "
                      "premium (Bollerslev, Tauchen & Zhou 2009) is built "
                      "from ONE-MONTH variation measures on ONE underlying "
                      "-- QUARTERLY is that paper's RETURN-REGRESSION "
                      "horizon, not the premium's own -- and this "
                      "is a one-session backward PROXY against a 30-day "
                      "forward expectation, so reading it as that premium is "
                      "an extrapolation. Emits no verdicts.",
          requires=("VIX",))
def run(ctx: Context) -> dict:
    started_at = now_iso()
    if "VIX" not in ctx.aux:
        raise ValueError(
            "variance_premium requires ctx.aux['VIX'] (1D VIX bars) — build "
            "the context with aux_symbols=('VIX',); the CLI wires this from "
            "Capability.requires")
    frame = in_sample_frame(ctx)
    rv = R.realized_variance(frame, R.DEFAULT_SAMPLING_MINUTES)
    sessions = variance_spread_series(ctx.aux["VIX"], rv)
    spread = sessions.dropna()
    if spread.empty:
        raise ValueError(
            "no session has both a VIX close and a realized variance — the "
            "VIX history does not overlap this strategy's in-sample window")

    condition = prior_session_spread(sessions)
    trades = run_backtest_trades(ctx)
    trades = (trades.merge(condition, left_on="Date", right_on="day",
                           how="left").drop(columns="day"))

    out_dir = condition_out_dir(ctx, "variance_premium")
    # The realized side's instrument, read from the spec this run was served
    # rather than assumed. Emitted beside the implied side's so a
    # reader of result.json can see the two underlyings without inferring them.
    symbol = str(ctx.spec["symbol"])
    metrics = {
        "vspread_implied_underlying": IMPLIED_UNDERLYING,
        "vspread_realized_symbol": symbol,
        "vspread_n_days": int(len(spread)),
        "vspread_n_trades": int(len(trades)),
        "vspread_mean_iv": float(spread["iv"].mean()),
        "vspread_mean_rv_ann": float(spread["rv_ann"].mean()),
        "vspread_mean": float(spread["spread"].mean()),
        "vspread_median": float(spread["spread"].median()),
        "vspread_std": float(spread["spread"].std(ddof=1)),
        "vspread_positive_pct": float((spread["spread"] > 0).mean() * 100.0),
        "vspread_corr_iv_rv": float(spread["iv"].corr(spread["rv_ann"])),
        "vspread_min": float(spread["spread"].min()),
        "vspread_min_date": str(spread["spread"].idxmin().date()),
    }

    title3 = ("Cross-Market Variance Spread Quintiles (prev session) — "
              "Mean pnl_R")
    agg, bin_path = bin_and_plot(trades, "vspread_prev", out_dir,
                                 "VIX^2 - RV Quintile (prev session)", N_BINS,
                                 filename="03_spread_quintiles.png",
                                 title=title3)
    metrics.update(bin_metrics(agg, prefix="vspread_"))
    metrics["vspread_spread_pnl_r"] = float(agg["mean_y"].iloc[-1]
                                            - agg["mean_y"].iloc[0])

    csv = out_dir / "variance_premium.csv"
    spread.to_csv(csv, index_label="day", float_format="%.17g")

    fit = scatter_ols(
        spread["iv"], spread["rv_ann"],
        f"VIX^2 (S&P 500-implied) vs {symbol} realized variance — "
        f"{ctx.strategy} (annualized, IS)",
        "VIX^2 (S&P 500 option-implied, 30-day horizon)",
        f"realized variance ({symbol}, 1 session, annualized)",
        out_dir / "02_iv_vs_rv.png")
    if fit.slope is not None:
        metrics["vspread_iv_rv_slope"] = float(fit.slope)
    if fit.r2 is not None:
        metrics["vspread_iv_rv_r2"] = float(fit.r2)

    artifacts = [
        {"type": "csv", "uri": csv.as_posix(),
         "label": "daily cross-market variance spread"},
        _note(out_dir, ctx, metrics),
        {"type": "plot",
         "uri": _series_chart(spread, out_dir / "01_spread_series.png",
                              ctx.strategy, symbol),
         "label": "cross-market variance spread series"},
        {"type": "plot", "uri": Path(fit.path).as_posix(),
         "label": f"VIX^2 (S&P 500-implied) vs {symbol} realized variance"},
        {"type": "plot", "uri": Path(bin_path).as_posix(), "label": title3},
    ]
    return build_condition_result(ctx, "variance_premium", out_dir, metrics,
                                  artifacts, started_at)
