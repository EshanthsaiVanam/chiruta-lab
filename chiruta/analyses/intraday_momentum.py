"""intraday_momentum capability: the Gao, Han, Li & Zhou (2018) first/last
half-hour regression, plus a net-of-declared-cost strategy return built from
it. Emits no verdict.

THE SIGNAL. Every full RTH session's first 30-minute return, measured FROM
THE PRIOR SESSION'S CLOSE (not from today's open — that is GHLZ's own
convention, "the first half-hour return since the previous day's market
close"), regressed against the SAME session's last 30-minute return.
`chiruta.engine.plots.scatter_ols` draws the fit and is the one producer of
the slope, intercept and r2 (a second computation of a number already drawn
would be a second producer able to disagree with the first);
this module derives the slope's standard error and t-statistic from the
SAME fitted line rather than re-fitting.

THE STRATEGY THIS REPORTS IS THE SIGNAL'S OWN, NOT THE LOADED STRATEGY'S.
`position_t = sign(r_first30_t)`, held through the last half hour, earning
`position_t * r_last30_t`. This is GHLZ's own intraday-momentum strategy on
whatever symbol the loaded strategy names — it does not touch, bin, or read
`run_backtest_trades`, and it is not a statement about the loaded strategy's
signal.py. That is a narrower claim than "conditions this strategy's trades
on the GHLZ signal" and is the one this capability actually makes.

COST, STATED HONESTLY. This repository's primary equity data path
(Alpaca/SyntheticProvider) carries no bid-ask spread column — only a
CSV source with a `spread` column does, and this
capability does not read that source-specific field. "Net of cost" here means
net of the STRATEGY'S OWN DECLARED PER-SHARE COMMISSION (the engine's cost
convention: `EngineConfig.commission`, dollars per share, charged for both
the entry and the exit — the same `* 2` the engine itself applies), converted
to a return by dividing by the position's entry price. This is a real,
declared cost the strategy's own spec commits to, and it is NOT a literal
market bid-ask spread — the served caveat and this docstring both say so
rather than letting "net of cost" imply a vendor spread this data path does
not carry.

GROSS IS SERVED BESIDE NET, LABELLED. Every `im_gross_*` metric is the
signal's return before that cost; every `im_net_*` metric is after it. The
served note's table headers say GROSS and NET in those words, because a
reader skimming only one column must not mistake which is which.

THE HARVEY-LIU-ZHU HURDLE, REPORTED AGAINST THE NET SERIES.
`chiruta/analyses/_hurdle.py`'s t > 3.0 comparison is computed on `im_net_ret` — the return
series net of cost is the one that could plausibly be called an "edge";
computing it on the gross series would report a hurdle comparison against a
number nobody could actually earn. As everywhere else in this repository,
the hurdle GATES NOTHING: it is a reported comparison, never a refusal.

THE COST/DECAY FLAG IS SERVED, NOT COMMENTED. Two independent findings
narrow the claim before it is even read: arXiv:2605.04004's systematic
falsification of OHLCV-based intraday signals on liquid index futures after
transaction costs, and Li, Sakkas & Urquhart's (2021/2022) finding that the
GHLZ effect itself replicates in only 12 of the 16 markets they tested
internationally. The exact string below is carried unchanged as the metric
`im_cost_decay_flag` on every run, regardless of anything this module could
independently verify about either citation (see METHOD SOURCES):

    Cost/decay flag: arXiv:2605.04004 finds OHLCV directional signals on
    liquid index futures fail after transaction costs; Li, Sakkas &
    Urquhart 2021 replicate the effect in 12 of 16 markets. Treat as a
    hypothesis, not an edge.

LOOKAHEAD. The regression and the strategy return are BOTH computed inside
in-sample sessions only (`in_sample_frame`), and both windows (first 30
minutes, last 30 minutes) sit entirely inside one session's own bars —
nothing here reads a bar from a later session to price an earlier one. The
"held through the last half hour" strategy is a within-session return; it
does not carry a position overnight (this repository's reference engine
path does not model multi-day holding either).

SESSION DEFINITION AND THE CFD CAVEAT. Only FULL RTH sessions
(`chiruta/analyses/_realized.py:SESSION_MINUTES` = 390 one-minute bars, the
session `chiruta/engine/data.py` defines: `_MARKET_OPEN = 09:30`,
`_MARKET_CLOSE = 15:59` ET) are used; a session with any other bar count is excluded and
counted (`im_n_days_excluded`), for the same reason `_realized.volatility_
signature` excludes them — mixing session lengths would put the "first 30
minutes" of a late-open session at a different clock time than everyone
else's. For a broker-quoted CFD source (near-24h quoting), "open" and
"close" are this SESSION's, not the calendar day's.

METHOD SOURCES.
  * Lei Gao, Yufeng Han, Sophia Zhengzi Li & Guofu Zhou, "Market Intraday
    Momentum", Journal of Financial Economics 129(2), 2018, 394-414 —
    DOI 10.1016/j.jfineco.2018.05.009; the publisher page could not be
    fetched directly (redirect chain not followed to a readable page). UNVERIFIED against a directly
    fetched primary page; the metadata is corroborated across independent
    index/abstract sources (SemanticScholar, SSRN listing) but no single
    fetch of the journal or DOI page succeeded.
  * Mathias Mesfin, "Structural Limits of OHLCV-Based Intraday Signals in
    MNQ Futures: A Systematic Falsification Study", arXiv:2605.04004.
    Fetched https://arxiv.org/abs/2605.04004 on 2026-09-01: confirms the
    finding that none of fourteen tested OHLCV signal families on MNQ
    futures cleared a fixed two-point round-trip friction cost after gross
    edges of 0.07-1.50 points/trade.
  * Zeming Li, Athanasios Sakkas & Andrew Urquhart, "Intraday Time Series
    Momentum: Global Evidence and Links to Market Characteristics", Journal
    of Financial Markets 57, 2022 (online 2021), 100619. UNVERIFIED — tried
    the DOI (10.1016/j.finmar.2021.100619, redirected to a ScienceDirect
    page that could not be fetched), the SSRN listing, the Reading/
    Nottingham/Lancaster working-paper mirrors, ResearchGate and a Springer
    citing article — every one returned HTTP 403, a redirect that could not
    be followed to readable content, or an unreadable binary. The
    "12 of 16 markets" figure in the decay flag above is carried as written
    regardless of this module's ability to verify it independently, and is
    not re-derived or re-checked by any test in this family.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine.plots import scatter_ols

from . import Context, register
from . import _realized as R
from ._conditions import build_condition_result, condition_out_dir, now_iso
from ._hurdle import hurdle_note, hurdle_report
from .realized_vol import in_sample_frame

#: The window each half-hour spans, in one-minute bars.
HALF_HOUR_BARS = 30

#: The cost/decay flag served unchanged in every payload.
COST_DECAY_FLAG = (
    "Cost/decay flag: arXiv:2605.04004 finds OHLCV directional signals on "
    "liquid index futures fail after transaction costs; Li, Sakkas & "
    "Urquhart 2021 replicate the effect in 12 of 16 markets. Treat as a "
    "hypothesis, not an edge.")

COST_BASIS_CAVEAT = (
    "\"Net of cost\" is net of the strategy's own declared per-share "
    "commission (the engine's convention: EngineConfig.commission, "
    "charged for both entry and exit), converted to a return by the "
    "position's entry price. This repository's primary equity data path "
    "(Alpaca/SyntheticProvider) carries no bid-ask spread column — only "
    "a CSV source with a `spread` column does, and this capability does not read it — "
    "so this is NOT a literal market bid-ask spread.")


def _first_last_half_hour(frame: pd.DataFrame) -> pd.DataFrame:
    """[day, r_first30, r_last30, entry_price, n_bars] for every FULL RTH
    session, plus the excluded (partial-session) day count on
    `.attrs["n_days_excluded"]`.

    `r_first30` is measured from the PRIOR session's close (GHLZ's own
    convention); the first session in the frame has no predecessor and is
    excluded the same way `_realized.overnight_log_return` excludes it.
    `entry_price` is the price at the 30-minutes-before-close mark — the
    price at which the last-half-hour position is actually taken, and the
    basis the cost conversion below uses.
    """
    paths = R.session_paths(frame)
    ohlc = R.session_ohlc(frame)
    prior_close = ohlc["close"].shift(1)

    rows = []
    excluded = 0
    for day in sorted(paths):
        path = paths[day]
        n_bars = len(path) - 1
        if n_bars != R.SESSION_MINUTES:
            excluded += 1
            continue
        pc = prior_close.get(day, float("nan"))
        if not (pc > 0):
            excluded += 1  # first session: no predecessor to measure from
            continue
        p_open30 = path[HALF_HOUR_BARS]
        p_entry_last = path[n_bars - HALF_HOUR_BARS]
        p_close = path[n_bars]
        rows.append({
            "day": day,
            "r_first30": float(np.log(p_open30 / pc)),
            "r_last30": float(np.log(p_close / p_entry_last)),
            "entry_price": float(p_entry_last),
        })
    out = pd.DataFrame(rows)
    out.attrs["n_days_excluded"] = excluded
    return out


def _regression_tstat(x: np.ndarray, y: np.ndarray, fit) -> dict:
    """Standard error and t-stat for `fit.slope`, computed from the SAME
    fitted line `scatter_ols` drew rather than a second, independent fit
    (see module docstring). None on a degenerate input, matching
    `chiruta.engine.plots.OLSFit`'s own convention: a NaN or a meaningless number
    reaching `result.json` is worse than an honest absence."""
    if fit.degenerate is not None or fit.slope is None:
        return {"beta_se": None, "beta_t": None}
    xm = np.asarray(x, dtype=float)
    ym = np.asarray(y, dtype=float)
    mask = ~(np.isnan(xm) | np.isnan(ym))
    xm, ym = xm[mask], ym[mask]
    n = len(xm)
    dof = n - 2
    if dof < 1:
        return {"beta_se": None, "beta_t": None}
    resid = ym - (fit.slope * xm + fit.intercept)
    sigma2 = float(np.sum(resid ** 2) / dof)
    sxx = float(np.sum((xm - xm.mean()) ** 2))
    if sxx <= 0:
        return {"beta_se": None, "beta_t": None}
    se = math.sqrt(sigma2 / sxx)
    return {"beta_se": se, "beta_t": (fit.slope / se) if se > 0 else None}


def _cumulative_chart(table: pd.DataFrame, path: Path, strategy: str) -> str:
    """Cumulative gross vs net strategy return over time — drawn directly:
    no `chiruta.engine.plots` primitive draws two cumulative series on one
    axis, and adding one would be a change to the frozen engine. The whole point
    of a MANDATORY net-of-cost figure is the gap between these two lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = table.sort_values("day")
    fig, ax = plt.subplots(figsize=(10.5, 5))
    ax.plot(ordered["day"], ordered["gross_ret"].cumsum(), color="#999999",
            linewidth=1.1, label="cumulative GROSS")
    ax.plot(ordered["day"], ordered["net_ret"].cumsum(), color="#c0392b",
            linewidth=1.3, label="cumulative NET (declared cost)")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(f"Intraday-momentum strategy: cumulative GROSS vs NET — "
                 f"{strategy} (IS)")
    ax.set_ylabel("cumulative log return")
    ax.set_xlabel("date")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2, linewidth=0.5)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "intraday_momentum.md"
    beta_se = m["im_beta_se"]
    beta_t = m["im_beta_t"]
    path.write_text(
        f"# {ctx.strategy} — intraday momentum (Gao, Han, Li & Zhou 2018), in-sample\n\n"
        f"Sessions used     : {m['im_n_days']:,} full RTH sessions "
        f"({m['im_n_days_excluded']:,} excluded: partial session or no prior close)\n"
        f"Long / short / flat: {m['im_n_long']:,} / {m['im_n_short']:,} / "
        f"{m['im_n_flat']:,}\n\n"
        "## Regression: last 30-min return on first 30-min return "
        "(measured from the PRIOR session's close)\n\n"
        f"slope (beta)      : {m['im_beta']!r}\n"
        f"slope std. error  : {beta_se!r}\n"
        f"slope t-statistic : {beta_t!r}\n"
        f"intercept         : {m['im_const']!r}\n"
        f"R-squared         : {m['im_r2']!r}\n"
        f"n                 : {m['im_regression_n']:,}\n\n"
        "## Strategy return: GROSS vs NET (mandatory) of declared cost\n\n"
        "| | GROSS | NET (declared cost) |\n|---|---|---|\n"
        f"| mean return | {m['im_gross_mean_return']:.6g} | "
        f"{m['im_net_mean_return']:.6g} |\n"
        f"| annualized Sharpe | {m['im_gross_ann_sharpe']:.4f} | "
        f"{m['im_net_ann_sharpe']:.4f} |\n"
        f"| total return | {m['im_gross_total_return']:.6g} | "
        f"{m['im_net_total_return']:.6g} |\n\n"
        f"Declared commission: ${m['im_commission_per_share']:.5f}/share, "
        "charged twice (entry + exit) per the engine's convention. "
        f"Mean cost when positioned: {m['im_mean_cost_bp']:.3f} bp.\n\n"
        f"## {COST_BASIS_CAVEAT}\n\n"
        f"## {COST_DECAY_FLAG}\n\n"
        + hurdle_note(m) +
        "\n## No verdict\n\n"
        "`verdicts` is `[]`. The regression and the strategy return are "
        "reported; the Harvey-Liu-Zhu comparison above is reported beside "
        "them and gates nothing. No pre-registered performance threshold "
        "for this signal exists.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "intraday-momentum note"}


@register("intraday_momentum", category="condition", stage="conditions",
          description="in-sample Gao-Han-Li-Zhou (2018) intraday momentum: "
                      "regresses each full session's last 30-minute return "
                      "on its first 30-minute return, the LATTER measured "
                      "from the PREVIOUS session's close. Reports the "
                      "regression (slope, t-stat, r2) and the signal's own "
                      "strategy return, both GROSS and NET of the "
                      "strategy's declared per-share commission (NOT a "
                      "literal bid-ask spread, which this data path does "
                      "not carry) — net is mandatory and gross is labelled "
                      "GROSS beside it. Reports the Harvey-Liu-Zhu t "
                      "hurdle against the net series. Carries a served "
                      "cost/decay caveat (arXiv:2605.04004; Li, Sakkas & "
                      "Urquhart 2021) and emits no verdict.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    table = _first_last_half_hour(frame)
    if table.empty:
        raise ValueError(
            f"no full RTH session with a prior close for {ctx.strategy} — "
            "the intraday-momentum regression has nothing to fit")

    out_dir = condition_out_dir(ctx, "intraday_momentum")
    fit = scatter_ols(
        table["r_first30"], table["r_last30"],
        f"Intraday momentum — {ctx.strategy} (IS)\n"
        "last 30-min return vs first 30-min return (from prior close)",
        "first 30-min return (from prior session close)",
        "last 30-min return", out_dir / "01_regression.png")
    tstat = _regression_tstat(table["r_first30"], table["r_last30"], fit)

    position = np.sign(table["r_first30"].to_numpy())
    commission = float(ctx.config.commission)
    cost_ret = np.where(
        position != 0, 2.0 * commission / table["entry_price"].to_numpy(), 0.0)
    gross_ret = position * table["r_last30"].to_numpy()
    net_ret = gross_ret - cost_ret
    table = table.assign(position=position.astype(int), cost_ret=cost_ret,
                         gross_ret=gross_ret, net_ret=net_ret)

    def _ann_sharpe(r: np.ndarray) -> float:
        std = float(np.std(r, ddof=0))
        return float(np.mean(r) / std * math.sqrt(252)) if std > 0 else 0.0

    n = len(table)
    metrics: dict = {
        "im_n_days": n,
        "im_n_days_excluded": int(table.attrs.get("n_days_excluded", 0)),
        "im_n_long": int((position > 0).sum()),
        "im_n_short": int((position < 0).sum()),
        "im_n_flat": int((position == 0).sum()),
        "im_beta": fit.slope, "im_const": fit.intercept, "im_r2": fit.r2,
        "im_beta_se": tstat["beta_se"], "im_beta_t": tstat["beta_t"],
        "im_regression_n": fit.n, "im_regression_degenerate": fit.degenerate,
        "im_commission_per_share": commission,
        "im_mean_cost_bp": (float(np.mean(cost_ret[position != 0])) * 1e4
                            if (position != 0).any() else 0.0),
        "im_gross_mean_return": float(np.mean(gross_ret)),
        "im_gross_total_return": float(np.sum(gross_ret)),
        "im_gross_ann_sharpe": _ann_sharpe(gross_ret),
        "im_net_mean_return": float(np.mean(net_ret)),
        "im_net_total_return": float(np.sum(net_ret)),
        "im_net_ann_sharpe": _ann_sharpe(net_ret),
        "im_cost_decay_flag": COST_DECAY_FLAG,
        "im_cost_basis_caveat": COST_BASIS_CAVEAT,
    }
    metrics.update(hurdle_report(net_ret))

    events_csv = out_dir / "intraday_momentum.csv"
    table.to_csv(events_csv, index=False, date_format="%Y-%m-%d")

    artifacts = [
        {"type": "csv", "uri": events_csv.as_posix(),
         "label": "per-session first/last half-hour returns and strategy P&L"},
        {"type": "plot", "uri": fit.path, "label": "first vs last half-hour return"},
        {"type": "plot",
         "uri": _cumulative_chart(table, out_dir / "02_cumulative.png",
                                  ctx.strategy),
         "label": "cumulative GROSS vs NET strategy return"},
        _note(out_dir, ctx, metrics),
    ]
    return build_condition_result(ctx, "intraday_momentum", out_dir, metrics,
                                  artifacts, started_at)
