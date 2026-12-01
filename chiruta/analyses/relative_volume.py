"""relative_volume capability: cumulative volume AT A TIME-OF-DAY against the
EXPANDING historical mean at that SAME time-of-day.

THE GAP THIS CLOSES, AND WHAT IS NEW VERSUS chiruta/analyses/volume.py.
`volume.py`
conditions on the PRIOR DAY's TOTAL volume (`dVolume`) and that total against
a 20-session rolling mean (`rvol`) — both are DAILY, SHIFTED-WHOLE-DAY
numbers, and neither says anything about WHEN during the session volume
showed up. This capability compares TODAY's SAME-day, PRE-ENTRY cumulative
volume — summed from the session open through the last bar of the setup
window, the exact slice the engine hands `generate()` before it decides
whether to trade — against the EXPANDING historical mean of cumulative
volume AT THAT SAME INTRADAY POSITION, computed from every PRIOR session
only. It is the intraday-SHAPE sibling of `volume.py`'s daily-TOTAL `rvol`:
where `rvol` asks "was yesterday a big-volume day", this asks "did MORE
volume than usual already trade by the time today's setup window closed".

WHY SAME-DAY IS ALLOWED HERE (the signal_size precedent, not the volume one).
`chiruta/analyses/volume.py`'s docstring records the lookahead hazard: full
DAY volume is not known at entry, so it must be shifted to the prior day.
Cumulative volume THROUGH THE SETUP WINDOW is a different quantity — it is
same-day but LEGITIMATELY known at entry, on exactly the reasoning
`chiruta/analyses/signal_size.py` gives for the opening-range width: the setup
window (`day_data.iloc[:setup_bars]`) completes strictly BEFORE the trade
fires (entry is at bar `setup_bars`'s open), so a sum over those bars alone
is pre-entry information regardless of entry_type — the causal argument
does not depend on the per-archetype formula signal_size restricts on, so
this capability is not restricted to `next_bar_open`.

THE EXPANDING BASELINE NEVER SEES TODAY. The historical mean at intraday
position p is the mean of every PRIOR session's cumulative volume at
position p — an expanding mean over days, per position, SHIFTED one day —
so today's own bars never enter today's own baseline (the same discipline
`chiruta/analyses/_regime.py`'s `_expanding_rank` applies to volatility
terciles).

METHOD SOURCE. Anat R. Admati & Paul Pfleiderer, "A Theory of Intraday
Patterns: Volume and Price Variability", Review of Financial Studies 1(1),
1988, 3-40 (https://academic.oup.com/rfs/article-lookup/doi/10.1093/rfs/1.1.3)
— the theoretical account
of WHY intraday volume concentrates the way it does (strategic timing by
informed and liquidity traders), which is the reason a TIME-OF-DAY-relative
volume comparison is meaningful and not just a coarser version of a daily
one. This module measures the shape empirically; it does not test their
equilibrium model.

CAVEATS. See `analyses._volume_caveats`: SESSION_CAVEAT (session boundaries
are the engine's RTH session, CFD quoting is near-24h) and VOLUME_CAVEAT
(volume may be a tick count on CFD feeds).

IS-only (`stage="conditions"`). NO VERDICT: no relative-volume edge
threshold is pre-registered.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import Context, register  # noqa: E402
from ._conditions import (bin_and_plot, bin_metrics, build_condition_result,  # noqa: E402
                          condition_out_dir, now_iso, run_backtest_trades)
from ._volume_caveats import SESSION_CAVEAT, VOLUME_CAVEAT  # noqa: E402
from .realized_vol import in_sample_frame  # noqa: E402


def session_cum_volume(frame: pd.DataFrame) -> pd.DataFrame:
    """[day, position, cum_volume] — every bar's running same-session volume
    sum, `position` the 0-based bar index from the session open."""
    ordered = frame.sort_values("caldt").copy()
    ordered["position"] = ordered.groupby("day").cumcount()
    ordered["cum_volume"] = (ordered.groupby("day")["volume"]
                             .cumsum().astype(float))
    return ordered[["day", "position", "cum_volume"]].reset_index(drop=True)


def expanding_relative_volume(cum: pd.DataFrame) -> pd.DataFrame:
    """[day, position, cum_volume, hist_mean_cum_volume, relvol].

    `hist_mean_cum_volume` at (day, position) is the mean of every PRIOR
    day's `cum_volume` at that SAME position — an expanding mean over days,
    per position column, shifted one day so today never enters its own
    baseline. `relvol` is `cum_volume / hist_mean_cum_volume`.
    """
    wide = cum.pivot(index="day", columns="position",
                     values="cum_volume").sort_index()
    hist_mean = wide.expanding(min_periods=1).mean().shift(1)
    relvol = wide / hist_mean.where(hist_mean > 0)

    def _long(w: pd.DataFrame, name: str) -> pd.DataFrame:
        return (w.stack(future_stack=True).rename(name)
                .rename_axis(["day", "position"]).reset_index())

    out = (_long(wide, "cum_volume")
           .merge(_long(hist_mean, "hist_mean_cum_volume"),
                  on=["day", "position"])
           .merge(_long(relvol, "relvol"), on=["day", "position"]))
    return out.sort_values(["day", "position"]).reset_index(drop=True)


def entry_relative_volume(expanded: pd.DataFrame,
                          setup_bars: int) -> pd.DataFrame:
    """[day, cum_volume_at_entry, hist_mean_at_entry, relvol_entry] — the
    ONE row per session bound to a trade: position = setup_bars - 1, the
    last bar of the setup window (strictly pre-entry, see the module
    docstring)."""
    if setup_bars < 1:
        raise ValueError(f"setup_bars must be >= 1, got {setup_bars}")
    pos = setup_bars - 1
    sub = expanded.loc[expanded["position"] == pos,
                       ["day", "cum_volume", "hist_mean_cum_volume", "relvol"]]
    return (sub.rename(columns={"cum_volume": "cum_volume_at_entry",
                                "hist_mean_cum_volume": "hist_mean_at_entry",
                                "relvol": "relvol_entry"})
           .sort_values("day").reset_index(drop=True))


def intraday_relvol_profile(expanded: pd.DataFrame) -> pd.DataFrame:
    """[position, mean_relvol, n_days] — the intraday SHAPE: the average
    relative-volume ratio at each position, across every session with a
    defined value there. The diagnostic `volume.py` has no analogue of."""
    g = expanded.dropna(subset=["relvol"]).groupby("position")["relvol"]
    return pd.DataFrame({"position": g.mean().index.to_numpy(),
                         "mean_relvol": g.mean().to_numpy(),
                         "n_days": g.size().to_numpy()}
                        ).sort_values("position").reset_index(drop=True)


def _profile_chart(profile: pd.DataFrame, path: Path, strategy: str) -> str:
    """The intraday relative-volume shape, drawn directly: a line over
    intraday position is not one of chiruta.engine.plots' primitives (bar_chart's
    rotated per-bucket labels do not read at up-to-390-position resolution)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(profile["position"], profile["mean_relvol"], color="#2471a3",
           linewidth=1.0)
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(f"Intraday cumulative-volume ratio vs expanding history — "
                f"{strategy} (IS)")
    ax.set_xlabel("bar position from session open")
    ax.set_ylabel("cum. volume / expanding historical mean at same position")
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "relative_volume.md"
    path.write_text(
        f"# {ctx.strategy} — intraday relative volume (in-sample)\n\n"
        f"Sessions with a defined entry-time value: {m['relvol_n_days']:,}\n"
        f"Setup window (entry position): bar {m['relvol_setup_bars'] - 1} "
        f"(setup_bars={m['relvol_setup_bars']})\n"
        f"Mean relvol at entry: {m['relvol_entry_mean']:+.4f}\n\n"
        "## What is new versus `volume.py`\n\n"
        "`analyses/volume.py` conditions on the PRIOR DAY's TOTAL volume "
        "(shifted whole-day). This compares TODAY's SAME-day, PRE-ENTRY "
        "cumulative volume — summed through the setup window, the exact "
        "slice the engine hands `generate()` before entry — against the "
        "EXPANDING historical mean of cumulative volume at that SAME "
        "intraday position, from every PRIOR session only. It is the "
        "intraday-SHAPE sibling of `volume.py`'s daily-TOTAL `rvol`.\n\n"
        "## Why same-day is allowed here\n\n"
        "The setup window completes strictly before the trade fires (entry "
        "is at bar `setup_bars`'s open), so a sum over those bars alone is "
        "pre-entry information — the same reasoning `analyses/signal_size.py` "
        "applies to the opening-range width, not the reasoning "
        "`analyses/volume.py` had to work around.\n\n"
        f"## Caveats\n\n- {SESSION_CAVEAT}.\n- {VOLUME_CAVEAT}.\n\n"
        "## Method source\n\nAnat R. Admati & Paul Pfleiderer, \"A Theory "
        "of Intraday Patterns: Volume and Price Variability\", *Review of "
        "Financial Studies* 1(1), 1988, 3-40 — the theoretical account of "
        "why intraday volume concentrates the way it does. This module "
        "measures the shape empirically and does not test their "
        "equilibrium model.\n\n"
        "## No verdict\n\n`verdicts` is `[]`. No relative-volume edge "
        "threshold is pre-registered for this capability.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "relative volume note"}


@register("relative_volume", category="condition", stage="conditions",
          description="cumulative volume through the setup window (same-day, "
                      "pre-entry -- the signal_size precedent, not the "
                      "volume.py one) against the EXPANDING historical mean "
                      "of cumulative volume at that SAME intraday "
                      "time-of-day from every PRIOR session -- the "
                      "intraday-SHAPE sibling of volume.py's daily-TOTAL "
                      "prior-day rvol, published as a per-session table, an "
                      "intraday relative-volume-shape profile chart, and "
                      "binned (quintiles/deciles) against mean pnl_R. "
                      "Session boundaries are chiruta/engine/data.py "
                      "(09:30-15:59 ET), applied to 1Min bars only; CFD "
                      "quoting is near-24h, so open/close here are the "
                      "SESSION's, not the day's. Volume is a broker-quoted "
                      "series -- on CFD feeds it may be a tick count, not "
                      "contracts. Cites "
                      "Admati & Pfleiderer 1988, Review of Financial "
                      "Studies 1(1), 3-40. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)

    cum = session_cum_volume(frame)
    expanded = expanding_relative_volume(cum)
    entry = entry_relative_volume(expanded, ctx.config.setup_bars)
    profile = intraday_relvol_profile(expanded)

    trades = run_backtest_trades(ctx)
    trades = (trades.merge(entry[["day", "relvol_entry"]],
                           left_on="Date", right_on="day", how="left")
              .drop(columns="day"))

    out_dir = condition_out_dir(ctx, "relative_volume")
    metrics = {
        "relvol_n_days": int(entry["relvol_entry"].notna().sum()),
        "relvol_setup_bars": int(ctx.config.setup_bars),
        "relvol_entry_mean": float(entry["relvol_entry"].mean()),
        "relvol_entry_median": float(entry["relvol_entry"].median()),
        "relvol_n_trades": int(len(trades)),
    }

    artifacts = []
    for n_bins, filename, title_word in ((5, "01_relvol_quintiles.png",
                                          "Quintile"),
                                         (10, "02_relvol_deciles.png",
                                          "Decile")):
        title = (f"Mean pnl_R by entry-time relative-volume {title_word} — "
                f"{ctx.strategy}")
        agg, path = bin_and_plot(
            trades, "relvol_entry", out_dir,
            f"Relative Volume {title_word} (cum. through setup window)",
            n_bins, filename=filename, title=title)
        metrics.update(bin_metrics(agg, prefix="relvol_entry_"))
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})

    entry_csv = out_dir / "relative_volume_entry.csv"
    entry.to_csv(entry_csv, index=False, float_format="%.17g")
    profile_csv = out_dir / "relative_volume_profile.csv"
    profile.to_csv(profile_csv, index=False, float_format="%.17g")

    artifacts += [
        {"type": "csv", "uri": entry_csv.as_posix(),
         "label": "per-session entry-time relative-volume table"},
        {"type": "csv", "uri": profile_csv.as_posix(),
         "label": "intraday relative-volume shape profile"},
        _note(out_dir, ctx, metrics),
        {"type": "plot",
         "uri": _profile_chart(profile, out_dir / "03_intraday_profile.png",
                               ctx.strategy),
         "label": "intraday relative-volume shape"},
    ]
    return build_condition_result(ctx, "relative_volume", out_dir, metrics,
                                  artifacts, started_at)
