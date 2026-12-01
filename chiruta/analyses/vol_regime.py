"""vol_regime capability: named volatility/trend regimes other capabilities can
condition on, plus the two statistics they are built from.

THE GAP THIS CLOSES. `seasonality.py`/`volatility.py`/`trend.py` already
cover static condition-bucket slices; none of them is a regime-SWITCHING
classification.

A quintile of ATR is a slice of a distribution. A REGIME is a label a day
carries, that persists, and that another analysis can join on. This capability
produces that label — one row per session, written to `regimes.csv` with the
lookahead-safe `regime_prev` column beside it — and reports what the strategy's
per-trade edge looked like in each.

WHAT IT IS NOT. It is not regime tagging "across all analyses". Nothing here
retro-tags another capability's results; it publishes a table another
capability could join on, and no other capability joins on it yet.

METHOD SOURCES.
  * Andrew W. Lo & A. Craig MacKinlay, "Stock Market Prices Do Not Follow
    Random Walks: Evidence from a Simple Specification Test", Review of
    Financial Studies 1(1), 1988, 41-66 — the variance ratio and its
    heteroskedasticity-consistent statistic z*.
  * Perry J. Kaufman, *Smarter Trading* (McGraw-Hill, 1995) — the efficiency
    ratio: net move over gross travel across a window.
  * Realized variance from the minute frame, per `chiruta/analyses/_realized.py` and
    its ABDL citations.

THE LABELS ARE STRICTLY BACKWARD-LOOKING, AND THAT IS THE WHOLE DESIGN. A
regime label is offered as a CONDITION, and this repository's condition rule is
that a condition may use only information available before entry. So today's
volatility tercile is today's realized variance ranked against every session up
to AND INCLUDING today, never against the whole sample — a whole-sample tercile
would put the last day of the window into the definition of what "high
volatility" meant on the first, and every downstream analysis binning on it
would inherit that. A prefix-invariance test pins it: classifying the first 250
sessions alone gives the same 250 labels as classifying all of them.

THE COST OF THAT CHOICE IS REPORTED, NOT HIDDEN. Expanding ranks are unstable
early — session 100 is ranked against 100 observations and session 2000 against
2000 — so the first year's labels are noisier than the last's, and everything
before `min_history` is labelled `WARMUP` rather than absorbed into the middle
bucket. "We have not seen enough history to say" is a different statement from
"mid volatility", and a bin that quietly merged them would report the warm-up
as a finding.

WHY THE THRESHOLDS ARE QUANTILES AND NOT NUMBERS. There is no pre-registered
realized-variance level that separates a high-volatility session from a low one for an arbitrary instrument, and there is no such number
in the literature either. Terciles of the instrument's own history are the
honest alternative: they are relative by construction and they say so in the
label names.

NO VERDICT. `verdicts` is `[]`. The per-regime pnl_R spread is reported. No
regime-conditioned edge threshold is pre-registered anywhere, and the sample
sizes inside individual regimes are small enough that a hurdle invented here
would be graded noise — `chiruta.engine.plots.bar_chart` hatches any bin under 20 trades
for exactly that reason and those hatches are visible on chart 2.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chiruta.engine.plots import histogram  # noqa: E402

from . import Context, register  # noqa: E402
from . import _realized as R  # noqa: E402
from . import _regime as G  # noqa: E402
from ._conditions import (bin_metrics, build_condition_result,  # noqa: E402
                          category_and_plot, condition_out_dir, now_iso,
                          run_backtest_trades)
from .realized_vol import in_sample_frame  # noqa: E402

#: Efficiency-ratio window, in trading days.
ER_WINDOW = 10
#: Sessions of history before a label is anything but WARMUP. One trading year.
MIN_HISTORY = 252
#: Variance-ratio horizons, in trading days: 2, 4, 8, 16 is the doubling
#: sequence Lo & MacKinlay themselves report across.
VR_HORIZONS = (2, 4, 8, 16)

#: The regime colours, one per label, used by the timeline chart. Named here
#: so the timeline and any later chart cannot disagree about which band is
#: which regime.
REGIME_COLORS = {
    "LOW_VOL_TREND": "#1a7f4b", "LOW_VOL_CHOP": "#8fd3ae",
    "MID_VOL_TREND": "#2471a3", "MID_VOL_CHOP": "#a3c8e8",
    "HIGH_VOL_TREND": "#922b21", "HIGH_VOL_CHOP": "#e6a09a",
    G.WARMUP: "#bdbdbd",
}


def _timeline_chart(labels: pd.DataFrame, rv: pd.Series, path: Path,
                    strategy: str) -> str:
    """Realized volatility over time, coloured by the regime of each session.

    Drawn directly: this is a categorically-coloured scatter over a line, and
    `chiruta.engine.plots` has no primitive for it. Adding one would change
    the frozen engine.
    """
    fig, ax = plt.subplots(figsize=(11.5, 5))
    ann = R.annualized_vol_pct(rv)
    ax.plot(ann.index, ann, color="#999999", linewidth=0.4, zorder=1)
    for name in list(G.REGIME_NAMES) + [G.WARMUP]:
        mask = labels["regime"] == name
        if not mask.any():
            continue
        ax.scatter(ann.index[mask], ann[mask], s=4,
                   color=REGIME_COLORS[name], label=f"{name} ({int(mask.sum())})",
                   zorder=2, edgecolors="none")
    ax.set_title(f"Realized volatility by regime — {strategy} "
                 f"(expanding-window terciles, IS)")
    ax.set_ylabel("annualized volatility (%)")
    ax.set_xlabel("date")
    ax.grid(alpha=0.2, linewidth=0.5)
    ax.legend(fontsize=7, markerscale=2.5, ncol=2)
    ax.margins(x=0.01)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _variance_ratio_chart(rows: list[dict], path: Path, strategy: str) -> str:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    qs = [str(r["q"]) for r in rows]
    vrs = [r["vr"] for r in rows]
    colors = ["#2471a3" if v >= 1 else "#c0392b" for v in vrs]
    bars = ax.bar(qs, vrs, color=colors, edgecolor="black", linewidth=0.5)
    for rect, r in zip(bars, rows):
        ax.annotate(f"z*={r['z_star']:+.2f}",
                    xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=8)
    ax.axhline(1.0, color="black", linewidth=1.0, linestyle="--")
    ax.set_title(f"Variance ratio by horizon — {strategy} (daily log returns, "
                 f"IS)\nabove 1 = trending; below 1 = mean-reverting; "
                 f"|z*| > 1.96 rejects the random walk at 5%")
    ax.set_ylabel("VR(q)")
    ax.set_xlabel("q (trading days)")
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _note(out_dir: Path, ctx: Context, m: dict, vr_rows: list[dict],
          counts: pd.Series) -> dict:
    path = Path(out_dir) / "vol_regime.md"
    vr_table = "\n".join(
        f"| {r['q']} | {r['vr']:.4f} | {r['z_star']:+.3f} | "
        f"{'rejects' if abs(r['z_star']) > 1.96 else 'does not reject'} |"
        for r in vr_rows)
    counts_table = "\n".join(
        f"| {name} | {int(counts.get(name, 0)):,} | "
        + (f"{m['regime_' + name.lower() + '_mean_pnl_r']:+.4f} | "
           f"{m['regime_' + name.lower() + '_count']:,} |"
           if f"regime_{name.lower()}_mean_pnl_r" in m else "n/a | 0 |")
        for name in list(G.REGIME_NAMES) + [G.WARMUP])
    path.write_text(
        f"# {ctx.strategy} — volatility regimes (in-sample)\n\n"
        f"Sessions classified   : {m['regime_n_classified']:,} of "
        f"{m['regime_n_days']:,} "
        f"({m['regime_n_warmup']:,} in the {MIN_HISTORY}-session warm-up)\n"
        f"Efficiency ratio      : {ER_WINDOW}-day window, mean "
        f"{m['regime_er_mean']:.4f}\n"
        f"Trades classified     : {m['regime_n_trades']:,}\n\n"
        "## Sessions and per-trade edge by regime\n\n"
        "| regime | sessions | mean pnl_R | trades |\n|---|---|---|---|\n"
        + counts_table + "\n\n"
        "Regime names are RELATIVE by construction: `HIGH_VOL` means this "
        "session's realized variance was in the top third of everything seen "
        "up to and including it, not that it crossed any absolute level. "
        "There is no pre-registered realized-variance level "
        "that separates a volatile session from a quiet one for an arbitrary "
        "instrument, and there is none in the literature either — terciles of "
        "the instrument's own history are the honest alternative, and the "
        "label names say so.\n\n"
        "`TREND` and `CHOP` split on the median of the Kaufman efficiency "
        "ratio (net move over gross travel across "
        f"{ER_WINDOW} sessions), ranked the same expanding way.\n\n"
        "## Nothing here may see the future\n\n"
        "Every rank is an EXPANDING percentile: today's value against every "
        "session up to and including today, never against the whole sample. "
        "A whole-sample tercile would put the last day of the window into the "
        "definition of what 'high volatility' meant on the first, and every "
        "downstream analysis binning on it would inherit that. A "
        "prefix-invariance test pins the property — classifying the first 250 "
        "sessions alone gives the same 250 labels as classifying all of them.\n"
        "\n"
        "The price of it is stated rather than hidden: expanding ranks are "
        "unstable early, so the first "
        f"{MIN_HISTORY} sessions are labelled `WARMUP` instead of being "
        "absorbed into the middle bucket. 'We have not seen enough history to "
        "say' is a different statement from 'mid volatility'.\n\n"
        "**`regimes.csv` carries `regime_prev`** — the label shifted one "
        "session — which is the column another condition analysis would join "
        "on, so a trade on day t is classified by what was known at the close "
        "of t-1.\n\n"
        "## Variance ratio (Lo & MacKinlay 1988)\n\n"
        "| q | VR(q) | z* | random walk at 5% |\n|---|---|---|---|\n"
        + vr_table + "\n\n"
        "VR above 1 is positive serial correlation (trending); below 1 is "
        "mean reversion. `z*` is the **heteroskedasticity-consistent** "
        "statistic, not the homoskedastic one: daily equity returns are "
        "conditionally heteroskedastic and the homoskedastic statistic would "
        "reject a random walk on volatility clustering alone.\n\n"
        "These are computed on daily close-to-close LOG returns of the RTH "
        "session, over the whole in-sample window at once. They describe the "
        "INSTRUMENT, not the strategy, and they are not conditioned on "
        "regime — a variance ratio inside a volatility tercile would be "
        "computed on a non-contiguous subsample, where the q-period returns "
        "span the gaps.\n\n"
        "## No verdict\n\n"
        "`verdicts` is `[]`. The per-regime pnl_R spread is reported and not "
        "graded: no regime-conditioned edge threshold is pre-registered "
        "anywhere, and several regimes hold few enough trades "
        "that a hurdle invented here would be grading noise. Chart 2 hatches "
        "every bin under 20 trades for that reason.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "volatility regime note"}


@register("vol_regime", category="condition", stage="conditions",
          description="in-sample volatility/trend regime classifier: realized "
                      "variance terciles crossed with the Kaufman efficiency "
                      "ratio, both ranked on EXPANDING windows so a label "
                      "never sees a later session, published as a per-session "
                      "table with a shifted regime_prev column other analyses "
                      "can condition on. Reports mean pnl_R by regime and the "
                      "Lo-MacKinlay variance ratio at q=2,4,8,16. Emits no "
                      "verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    rv = R.realized_variance(frame, R.DEFAULT_SAMPLING_MINUTES)
    ohlc = R.session_ohlc(frame)
    er = G.efficiency_ratio(ohlc["close"], ER_WINDOW)
    labels = G.classify_regimes(rv, er, min_history=MIN_HISTORY)

    daily_log_ret = np.diff(np.log(ohlc["close"].to_numpy(dtype=float)))
    vr_rows = [G.variance_ratio(daily_log_ret, q) for q in VR_HORIZONS]

    condition = pd.DataFrame({"day": labels.index,
                              "regime_prev": labels["regime_prev"].to_numpy()})
    trades = run_backtest_trades(ctx)
    trades = (trades.merge(condition, left_on="Date", right_on="day",
                           how="left").drop(columns="day"))

    counts = labels["regime"].value_counts()
    out_dir = condition_out_dir(ctx, "vol_regime")
    metrics = {
        "regime_n_days": int(len(labels)),
        "regime_n_warmup": int((labels["regime"] == G.WARMUP).sum()),
        "regime_n_classified": int((labels["regime"] != G.WARMUP).sum()),
        "regime_min_history": MIN_HISTORY,
        "regime_er_window": ER_WINDOW,
        "regime_er_mean": float(er.mean()),
        "regime_er_median": float(er.median()),
        "regime_n_trades": int(len(trades)),
    }
    for name in list(G.REGIME_NAMES) + [G.WARMUP]:
        metrics[f"regime_{name.lower()}_days"] = int(counts.get(name, 0))
    for row in vr_rows:
        metrics[f"regime_vr_q{row['q']}"] = float(row["vr"])
        metrics[f"regime_vr_q{row['q']}_z"] = float(row["z_star"])

    title2 = "Mean pnl_R by volatility/trend regime (prev session)"
    agg, bin_path = category_and_plot(
        trades, "regime_prev", list(G.REGIME_NAMES) + [G.WARMUP], out_dir,
        "regime (previous session)", "02_regime_pnl.png",
        f"{title2} — {ctx.strategy}")
    metrics.update(bin_metrics(agg, prefix="regime_"))

    regimes_csv = out_dir / "regimes.csv"
    labels.assign(rv=rv, er=er).to_csv(regimes_csv, index_label="day",
                                       float_format="%.17g")
    vr_csv = out_dir / "variance_ratio.csv"
    pd.DataFrame(vr_rows).to_csv(vr_csv, index=False, float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": regimes_csv.as_posix(),
         "label": "per-session regime table (join on regime_prev)"},
        {"type": "csv", "uri": vr_csv.as_posix(), "label": "variance ratios"},
        _note(out_dir, ctx, metrics, vr_rows, counts),
        {"type": "plot",
         "uri": _timeline_chart(labels, rv, out_dir / "01_regime_timeline.png",
                                ctx.strategy),
         "label": "realized volatility by regime"},
        {"type": "plot", "uri": Path(bin_path).as_posix(), "label": title2},
        {"type": "plot",
         "uri": _variance_ratio_chart(vr_rows, out_dir / "03_variance_ratio.png",
                                      ctx.strategy),
         "label": "variance ratio by horizon"},
        {"type": "plot",
         "uri": Path(histogram(
             er.dropna(),
             f"Kaufman efficiency ratio — {ctx.strategy} "
             f"({ER_WINDOW}-session window, IS)",
             "efficiency ratio (0 = round trip, 1 = straight line)",
             out_dir / "04_efficiency_ratio.png",
             color="#1a7f4b")).as_posix(),
         "label": "efficiency ratio distribution"},
    ]
    return build_condition_result(ctx, "vol_regime", out_dir, metrics,
                                  artifacts, started_at)
