"""session_decomp capability: splits every in-sample session's own return and
variance into a close-to-open (overnight) leg and an open-to-close (intraday)
leg, reports each leg's mean/annualized-Sharpe, their correlation, and the
two legs' cumulative paths beside the actual combined session return. Emits
no verdict.

WHAT IT MEASURES. For session t, `overnight_ret_t = log(open_t /
close_{t-1})` (`_realized.overnight_log_return`, reused rather
than recomputed) and `intraday_ret_t = log(close_t / open_t)`, the session's
own return apart from the gap. The two sum EXACTLY to the session's
close-to-close return:

    overnight_ret_t + intraday_ret_t = log(close_t / close_{t-1})

an algebraic identity, not a fit (`split_session_returns` carries both legs
and the sum; a test pins the identity to 1e-9). Three CUMULATIVE paths are
then drawn from the same daily series: what an overnight-only holder would
have earned, what an intraday-only holder would have earned, and the actual
combined path — the Lou-Polk-Skouras "tug of war" chart.

THE VARIANCE SPLIT IS THE SAME NUMBER `realized_vol.py` ALREADY
REPORTS, REUSED RATHER THAN REDEFINED. `sd_overnight_var_share_pct` is
`mean(overnight_ret**2) / (mean(overnight_ret**2) + mean(rv))`, computed from
the identical `_realized.py` functions `realized_vol.py`'s own
`rv_overnight_share_pct` uses — the two numbers therefore AGREE on the same
frame, and a test pins that agreement rather than trusting it. This
capability's OWN content is the RETURN decomposition and the correlation
between the legs, which `realized_vol.py` does not report; the variance
share is served alongside it for the "return and variance split" LPS
motivates, not duplicated as a second chart family (that plot already
exists at `realized_vol.py`'s `04_overnight_split.png`).

THE CORRELATION IS THE PAPER'S NAMED MECHANISM. Lou, Polk & Skouras (2019)
title their result "A Tug of War" because overnight and intraday returns are
frequently NEGATIVELY related in their cross-section: a stock's overnight
gain is partly given back (or extended) intraday. `sd_corr_overnight_intraday`
reports this instrument's own same-day Pearson correlation between the two
legs, with a scatter+OLS chart (`chiruta.engine.plots.scatter_ols`, reused
rather than redrawn) showing the fit that was actually drawn.

THE CROSS-SECTIONAL-ORIGIN CAVEAT IS SERVED, NOT COMMENTED. Lou, Polk &
Skouras's result is a CROSS-SECTIONAL EQUITY finding: overnight and intraday
returns are compared ACROSS many stocks, and the "tug of war" is a
cross-sectional offsetting pattern (a stock with unusually high overnight
demand tends to have unusually low intraday demand, RELATIVE TO OTHER
STOCKS). On one instrument there is no cross-section to compare against, so
what this capability performs is an ATTRIBUTION of ONE instrument's own
return and variance into its two legs — a decomposition, not a test of the
paper's cross-sectional premium. The flag is served VERBATIM as the metric
`sd_cross_sectional_caveat`:

    Lou, Polk & Skouras (2019) is a CROSS-SECTIONAL EQUITY result: overnight
    and intraday returns are compared ACROSS many stocks. On one instrument
    there is no cross-section to compare against, so this capability
    performs an ATTRIBUTION of one instrument's own return and variance
    into its two legs, not a test of the paper's premium.

LOOKAHEAD. `overnight_ret_t` and `intraday_ret_t` are both properties of
session t alone (the close-to-open jump and the session's own open-to-close
move), fully realized by session t's own close. Nothing here reads a later
session, and no expanding-window ranking is used — every quantity is a
direct function of the session it describes, so there is no warm-up label
of the kind `gap_class.py`/`vol_regime.py` need.

SESSION DEFINITION AND THE CFD CAVEAT. `overnight_ret` and `intraday_ret`
are both built on `_realized.py`'s session machinery, which depends
on the RTH session `chiruta/engine/data.py` defines (09:30-15:59 ET, 1Min
bars only). For a broker-quoted CFD source (near-24h quoting), "open" and
"close" are this SESSION's, not the calendar day's — the overnight leg this
capability measures is the return across the SESSION boundary, not
necessarily across a true market closure.

METHOD SOURCES.
  * Dong Lou, Christopher Polk & Spyros Skouras, "A Tug of War: Overnight
    versus Intraday Expected Returns", Journal of Financial Economics
    134(1), 2019, 192-213.
    https://researchonline.lse.ac.uk/id/eprint/87481/ (via
    https://doi.org/10.1016/j.jfineco.2019.03.011).
  * Realized variance and the session/overnight-return machinery — see
    `_realized.py`'s own method sources (ABDL 2001, 2003), reused
    rather than re-derived.

NO VERDICT. `verdicts` is `[]`. No overnight/intraday return split, Sharpe,
or correlation has a pre-registered threshold, and
the cross-sectional caveat above is exactly why one should not be invented
here.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chiruta.engine.plots import scatter_ols  # noqa: E402

from . import Context, register  # noqa: E402
from . import _realized as R  # noqa: E402
from ._conditions import build_condition_result, condition_out_dir, now_iso  # noqa: E402
from .realized_vol import in_sample_frame  # noqa: E402

#: The served cross-sectional-origin caveat. Spelled ONCE so the metric, the
#: note and this module's docstring cannot drift into three different
#: wordings.
CROSS_SECTIONAL_CAVEAT = (
    "Lou, Polk & Skouras (2019) is a CROSS-SECTIONAL EQUITY result: overnight "
    "and intraday returns are compared ACROSS many stocks. On one instrument "
    "there is no cross-section to compare against, so this capability "
    "performs an ATTRIBUTION of one instrument's own return and variance "
    "into its two legs, not a test of the paper's premium.")

#: The session-boundary/CFD caveat, the same wording `event_days.py`
#: and `gap_class.py` serve, adapted to this capability's own legs. The
#: wording (including its file reference) is pinned by a test.
SESSION_CAVEAT = (
    "overnight_ret and intraday_ret are both built on the RTH session "
    "`chiruta/engine/data.py` defines (09:30-15:59 ET, 1Min bars only). For a "
    "broker-quoted CFD source (near-24h quoting), \"open\" and \"close\" "
    "are this SESSION's, not the calendar day's.")


def annualized_sharpe(ret: pd.Series) -> float:
    """Original convention (`seasonality._annual_sharpe`):
    mean/std(ddof=0)*sqrt(252), 0 when std <= 0 -- reused verbatim rather
    than re-derived so the two capabilities cannot disagree about what
    "annualized Sharpe" means for a daily return series."""
    std = ret.std(ddof=0)
    return float(ret.mean() / std * math.sqrt(252)) if std > 0 else 0.0


def split_session_returns(frame: pd.DataFrame) -> pd.DataFrame:
    """[overnight_ret, intraday_ret, total_ret, overnight_var, intraday_var],
    indexed by day.

    A pure function of `frame` -- no `Context`, no I/O -- so
    tests/analyses/test_session_decomp.py can pin the return-split identity
    directly on it without running the whole capability twice.
    """
    ohlc = R.session_ohlc(frame)
    rv = R.realized_variance(frame, R.DEFAULT_SAMPLING_MINUTES)
    overnight_ret = R.overnight_log_return(ohlc)
    intraday_ret = np.log(ohlc["close"] / ohlc["open"])
    total_ret = np.log(ohlc["close"] / ohlc["close"].shift(1))
    return pd.DataFrame({
        "overnight_ret": overnight_ret, "intraday_ret": intraday_ret,
        "total_ret": total_ret, "overnight_var": overnight_ret ** 2,
        "intraday_var": rv.reindex(ohlc.index),
    }, index=ohlc.index)


def _cumulative_paths_chart(daily: pd.DataFrame, path: Path,
                            strategy: str) -> str:
    """The "tug of war" chart: cumulative overnight-only, intraday-only and
    actual combined log-return paths, drawn directly -- three lines on one
    axis is not a `chiruta.engine.plots` primitive, and adding one would
    change the hash-frozen engine."""
    work = daily.dropna(subset=["overnight_ret"])
    fig, ax = plt.subplots(figsize=(11.5, 5))
    ax.plot(work.index, work["overnight_ret"].cumsum(), color="#8e44ad",
           linewidth=1.0, label="overnight-only (cumulative log return)")
    ax.plot(work.index, work["intraday_ret"].cumsum(), color="#2471a3",
           linewidth=1.0, label="intraday-only (cumulative log return)")
    ax.plot(work.index, work["total_ret"].cumsum(), color="#1a7f4b",
           linewidth=1.2, label="actual combined session return")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title(f"Overnight vs intraday cumulative return — {strategy} "
                 f"(IS, close-to-close decomposition)")
    ax.set_ylabel("cumulative log return")
    ax.set_xlabel("date")
    ax.grid(alpha=0.2, linewidth=0.5)
    ax.legend(fontsize=8)
    ax.margins(x=0.01)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def variance_share_pct(overnight_var_mean: float,
                       intraday_var_mean: float) -> float | None:
    """The overnight leg's share of total variance, as a percentage, or
    `None` when there is no total variance to take a share OF.

    A window of two or more constant-price sessions makes both leg variances
    exactly 0.0, and the expression was `overnight / (overnight + intraday)`
    with no guard — `0.0 / 0.0`, which took the whole capability down with a
    ZeroDivisionError instead of reporting the share as undefined. `None`
    and not NaN: a metrics dict carrying a NaN does not
    survive `json.dumps` as valid JSON, the convention this module's
    `_rv_table` sibling already follows.
    """
    total = overnight_var_mean + intraday_var_mean
    if not np.isfinite(total) or total <= 0:
        return None
    return float(overnight_var_mean / total * 100.0)


def _note(out_dir: Path, ctx: Context, m: dict, fit) -> dict:
    path = Path(out_dir) / "session_decomp.md"
    path.write_text(
        f"# {ctx.strategy} — overnight/intraday return decomposition "
        "(in-sample)\n\n"
        f"Sessions measured        : {m['sd_n_days']:,}\n"
        f"Mean overnight return    : {m['sd_mean_overnight_ret']:+.6f} "
        f"(annualized Sharpe {m['sd_ann_sharpe_overnight']:+.4f})\n"
        f"Mean intraday return     : {m['sd_mean_intraday_ret']:+.6f} "
        f"(annualized Sharpe {m['sd_ann_sharpe_intraday']:+.4f})\n"
        f"Same-day correlation     : {m['sd_corr_overnight_intraday']:+.4f}\n\n"
        "## Variance split (the same formula `chiruta/analyses/realized_vol.py` "
        "reports)\n\n"
        "Overnight share of variance: "
        + (f"{m['sd_overnight_var_share_pct']:.2f}%"
           if m["sd_overnight_var_share_pct"] is not None
           else "n/a (unavailable — total variance is zero over this "
                "window, so there is no total to take a share of)")
        + "\n\n"
        "## The scatter fit\n\n"
        + (f"y = {fit.slope:.4f}x + {fit.intercept:.4f}, R² = {fit.r2:.4f}, "
           f"n = {fit.n:,}\n\n"
           if fit.degenerate is None else
           f"No fit drawn: {fit.degenerate} (n = {fit.n:,}).\n\n") +
        f"## {CROSS_SECTIONAL_CAVEAT}\n\n"
        f"## {SESSION_CAVEAT}\n\n"
        "## Nothing here may see the future\n\n"
        "Every quantity is a direct function of the session it describes -- "
        "the overnight leg is the jump across THIS session's own open, the "
        "intraday leg is THIS session's own open-to-close move -- so no "
        "expanding-window ranking and no warm-up label are needed.\n\n"
        "## No verdict\n\n"
        "`verdicts` is `[]`. No overnight/intraday return split, Sharpe or "
        "correlation has a pre-registered threshold, and the "
        "cross-sectional caveat above is exactly why "
        "one should not be invented here.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "session decomposition note"}


@register("session_decomp", category="condition", stage="conditions",
          description="in-sample close-to-open (overnight) vs open-to-close "
                      "(intraday) return and variance split (Lou, Polk & "
                      "Skouras 2019 JFE 134(1)): each leg's mean and "
                      "annualized Sharpe, their same-day correlation (the "
                      "paper's 'tug of war' mechanism, via a scatter+OLS "
                      "fit), and the three cumulative return paths "
                      "(overnight-only, intraday-only, actual combined). "
                      "The variance share reuses realized_vol.py's own "
                      "overnight-share formula. CROSS-SECTIONAL-ORIGIN "
                      "CAVEAT served verbatim: the paper's result is "
                      "cross-sectional equity, compared across many "
                      "stocks; on one instrument this capability performs "
                      "an attribution of that instrument's own return and "
                      "variance, not a test of the paper's premium. Emits "
                      "no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    daily = split_session_returns(frame)

    overnight = daily["overnight_ret"].dropna()
    intraday = daily.loc[overnight.index, "intraday_ret"]
    overnight_var_mean = float(daily["overnight_var"].mean())
    intraday_var_mean = float(daily["intraday_var"].mean())

    out_dir = condition_out_dir(ctx, "session_decomp")
    scatter_path = out_dir / "02_overnight_vs_intraday.png"
    fit = scatter_ols(
        overnight.to_numpy(), intraday.to_numpy(),
        f"Overnight vs same-day intraday return — {ctx.strategy} (IS)",
        "overnight return (close-to-open, log)",
        "intraday return (open-to-close, log)", scatter_path)

    corr = float(np.corrcoef(overnight.to_numpy(),
                              intraday.to_numpy())[0, 1]) if len(overnight) > 1 \
        else float("nan")

    metrics: dict = {
        "sd_n_days": int(len(daily)),
        "sd_mean_overnight_ret": float(overnight.mean()),
        "sd_mean_intraday_ret": float(intraday.mean()),
        "sd_std_overnight_ret": float(overnight.std(ddof=0)),
        "sd_std_intraday_ret": float(intraday.std(ddof=0)),
        "sd_ann_sharpe_overnight": annualized_sharpe(overnight),
        "sd_ann_sharpe_intraday": annualized_sharpe(intraday),
        "sd_corr_overnight_intraday": corr,
        "sd_overnight_var_mean": overnight_var_mean,
        "sd_intraday_var_mean": intraday_var_mean,
        "sd_overnight_var_share_pct": variance_share_pct(
            overnight_var_mean, intraday_var_mean),
        "sd_cum_overnight_ret_total": float(overnight.sum()),
        "sd_cum_intraday_ret_total": float(intraday.sum()),
        "sd_cum_total_ret_total": float(daily["total_ret"].dropna().sum()),
        "sd_ols_slope": fit.slope,
        "sd_ols_intercept": fit.intercept,
        "sd_ols_r2": fit.r2,
        "sd_ols_n": fit.n,
        "sd_ols_degenerate": fit.degenerate,
        "sd_cross_sectional_caveat": CROSS_SECTIONAL_CAVEAT,
        "sd_session_caveat": SESSION_CAVEAT,
    }

    csv_path = out_dir / "session_decomp.csv"
    daily.to_csv(csv_path, index_label="day", float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": csv_path.as_posix(),
         "label": "per-session overnight/intraday decomposition"},
        {"type": "plot",
         "uri": _cumulative_paths_chart(
             daily, out_dir / "01_cumulative_paths.png", ctx.strategy),
         "label": "cumulative overnight vs intraday return"},
        {"type": "plot", "uri": Path(scatter_path).as_posix(),
         "label": "overnight vs intraday return scatter"},
        _note(out_dir, ctx, metrics, fit),
    ]
    return build_condition_result(ctx, "session_decomp", out_dir, metrics,
                                  artifacts, started_at)
