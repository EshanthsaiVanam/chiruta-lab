"""drawdown capability: underwater curve, episode durations, recovery, Ulcer.

THE GAP THIS CLOSES. `chiruta.engine.metrics.max_drawdown` returns a single
MDD scalar; without this capability nothing reports drawdown duration,
recovery or the underwater curve.

WHY DEPTH ALONE IS HALF THE ANSWER. "-18%, recovered in three weeks" and
"-18%, underwater for fourteen months" are the same scalar and different
businesses. For a product whose users face prop-firm rulesets, time underwater
is frequently the binding constraint rather than depth: a prop-firm
simulation evaluates a daily drawdown limit once per closed day, and an account that sits
below its high-water mark for a year fails for reasons a single MDD number
cannot express.

ONE INHERITED SEMANTIC, STATED BECAUSE IT SURPRISES PEOPLE. The running peak
starts at the FIRST observation, so a series that opens by falling is never
below its own peak and has ZERO drawdown. `chiruta.engine.metrics.max_drawdown` returns
0.0 for `[-0.20, 0, 0, ...]`, and so does everything here. That is the frozen
definition's construction (`chiruta/engine/metrics.py`), reproduced rather
than improved on, and it is pinned by a test so a later reader cannot "fix"
this module into disagreeing with the engine. It matters in practice only for a
window whose very first day is a loss with no prior high-water mark, which for
an IS window beginning at inception is exactly the case that can arise.

ANCHORED TO THE FROZEN ENGINE, NOT A SECOND DEFINITION. The underwater curve
is `(nav - peak) / peak` over `np.cumprod(1 + r)` — the identical construction
`chiruta/engine/metrics.py` uses — and a test asserts the curve's minimum
equals `chiruta.engine.metrics.max_drawdown(r)` at `rel=0, abs=0`. A capability
that published a drawdown depth disagreeing with the frozen scalar would be a
second authority, a failure that recurs whenever two definitions coexist.

METHOD SOURCES.
  * Ulcer Index — Peter Martin & Byron McCann, *The Investor's Guide to Fidelity
    Funds* (Wiley, 1989): UI = sqrt(mean(D_i^2)) where D_i is the percentage
    drawdown at observation i. It penalises DEPTH AND DURATION together, which
    is exactly what `max_drawdown` cannot do; a test pins that a long shallow
    drawdown scores worse than a brief equally-deep one, or the statistic adds
    nothing.
  * Pain Index — the mean absolute drawdown, the first-moment sibling of the
    Ulcer Index's second moment. Reported beside it because the pair separates
    "usually a little underwater" from "occasionally a lot".

PLOTTING NOTE. The underwater chart is drawn with matplotlib directly rather
than through `chiruta.engine.plots`, which has no area/underwater primitive.
Adding one would change the frozen engine — a re-pin and a penny gate for a
chart. Five `chiruta/analyses/` modules already draw directly (`_conditions`, `long_short`, `portfolio`, `propfirm`, `streaks`), so
this follows existing practice rather than setting a precedent.

NO VERDICT. `verdicts` is `[]`. No drawdown-duration or Ulcer threshold is
pre-registered; the prop-firm rulesets that DO carry drawdown limits are a
prop-firm simulation's to judge, against its own declared rulesets, and duplicating that judgement here would create a second authority
able to disagree with it.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chiruta.engine.engine import run_backtest  # noqa: E402
from chiruta.engine.metrics import max_drawdown, price2return  # noqa: E402
from chiruta.engine.plots import histogram  # noqa: E402

from . import Context, register  # noqa: E402
from ._conditions import (build_condition_result, condition_out_dir,  # noqa: E402
                          now_iso)


def underwater(returns) -> np.ndarray:
    """The underwater curve: (nav - running peak) / running peak, <= 0.

    Constructed exactly as `chiruta/engine/metrics.py` constructs the series it
    takes the minimum of, so `underwater(r).min() == max_drawdown(r)` holds
    bit-for-bit rather than approximately. NaNs are dropped first, matching
    `chiruta.engine.metrics._clean`.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return np.array([], dtype=float)
    nav = np.cumprod(1 + r)
    peak = np.maximum.accumulate(nav)
    return (nav - peak) / peak


def ulcer_index(returns) -> float:
    """Ulcer Index (Martin & McCann 1989): RMS of the PERCENTAGE drawdown.

    Percentage, not fraction — the published definition is in percent, so a
    10% drawdown contributes 10, not 0.1. Reporting it in fractions would be a
    different number under a named statistic's label.
    """
    uw = underwater(returns)
    if len(uw) == 0:
        return 0.0
    return float(np.sqrt(np.mean((uw * 100.0) ** 2)))


def pain_index(returns) -> float:
    """Mean absolute drawdown, as a fraction (the Ulcer Index's first moment)."""
    uw = underwater(returns)
    return float(np.mean(np.abs(uw))) if len(uw) else 0.0


def drawdown_episodes(returns, dates) -> list[dict]:
    """Every peak-to-recovery episode, in order.

    An episode opens on the first observation strictly below the running peak
    and closes on the first observation that regains it. The final episode may
    be UNRECOVERED; it is marked `recovered=False` with `recovery_date` and
    `recovery_days` set to None rather than to the last date in the sample.

    That distinction is the single most important thing this table says, and
    the alternative — dating a recovery that never happened, or silently
    truncating the episode at the end of the sample — would misreport exactly
    the case a reader most needs to see.

    `peak_date` is the observation at which the high-water mark was last set,
    so the drawdown's own duration is peak -> trough and the recovery's is
    trough -> recovery.
    """
    r = np.asarray(returns, dtype=float)
    keep = ~np.isnan(r)
    r = r[keep]
    dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(dates)[keep]))
    if len(r) == 0:
        return []
    nav = np.cumprod(1 + r)
    peak = np.maximum.accumulate(nav)
    uw = (nav - peak) / peak

    episodes: list[dict] = []
    i, n = 0, len(uw)
    while i < n:
        if uw[i] >= 0:
            i += 1
            continue
        start = i                       # first bar below the peak
        # The peak was last set on the preceding bar (or at inception).
        peak_idx = max(start - 1, 0)
        j = start
        while j < n and uw[j] < 0:
            j += 1
        seg = uw[start:j]
        trough_off = int(np.argmin(seg))
        trough_idx = start + trough_off
        recovered = j < n
        episodes.append({
            "peak_date": dates[peak_idx],
            "trough_date": dates[trough_idx],
            "depth": float(seg[trough_off]),
            "recovery_date": dates[j] if recovered else None,
            "recovered": bool(recovered),
            # Durations in OBSERVATIONS (trading days), not calendar days: the
            # series is a trading-day series and a calendar count would imply a
            # precision the data does not carry over weekends and holidays.
            "decline_days": int(trough_idx - peak_idx),
            "recovery_days": int(j - trough_idx) if recovered else None,
            "total_days": int(j - peak_idx) if recovered else None,
            "underwater_days": int((j if recovered else n) - start),
        })
        i = j
    return episodes


def _underwater_chart(dates, uw: np.ndarray, path: Path, strategy: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    pct = uw * 100.0
    ax.fill_between(dates, pct, 0, color="#c0392b", alpha=0.35, linewidth=0)
    ax.plot(dates, pct, color="#c0392b", linewidth=1.0)
    trough = int(np.argmin(uw))
    ax.axhline(0, color="black", linewidth=1.0)
    ax.annotate(f"max {pct[trough]:.2f}%",
                xy=(dates[trough], pct[trough]),
                xytext=(8, 10), textcoords="offset points",
                fontsize=9, color="#c0392b",
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.8))
    ax.set_title(f"Underwater curve — {strategy} (in-sample)")
    ax.set_ylabel("drawdown from high-water mark (%)")
    ax.set_xlabel("date")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.margins(x=0.01)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _episode_chart(episodes: list[dict], path: Path, strategy: str) -> str:
    """Top-10 episodes: depth (bar height) against underwater duration (label).

    Both axes of the risk at once — the chart the Ulcer Index summarises into
    one number. A depth-only ranking would reorder these bars and hide exactly
    the long shallow episodes that end accounts.
    """
    top = sorted(episodes, key=lambda e: e["depth"])[:10]
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [e["trough_date"].strftime("%Y-%m-%d") for e in top]
    depths = [e["depth"] * 100.0 for e in top]
    bars = ax.bar(range(len(top)), depths, color="#c0392b", alpha=0.85,
                  edgecolor="black", linewidth=0.4)
    for rect, ep in zip(bars, top):
        ax.annotate(f"{ep['underwater_days']}d"
                    + ("" if ep["recovered"] else " (open)"),
                    xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, -12), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_title(f"Deepest drawdown episodes — {strategy} "
                 f"(depth %, label = trading days underwater)")
    ax.set_ylabel("depth (%)")
    ax.axhline(0, color="black", linewidth=1.0)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "drawdown.md"
    worst = ("none" if m["dd_n_episodes"] == 0 else
             f"{m['dd_max_depth'] * 100:.2f}% on {m['dd_max_depth_date']}")
    path.write_text(
        f"# {ctx.strategy} — drawdown analytics (in-sample)\n\n"
        f"Max drawdown             : {worst}\n"
        f"Longest underwater spell : "
        f"{m['dd_longest_underwater_days']:,} trading days\n"
        f"Longest decline          : {m['dd_longest_decline_days']:,} days\n"
        f"Longest recovery         : "
        + (f"{m['dd_longest_recovery_days']:,} days\n"
           if m['dd_longest_recovery_days'] is not None
           else "n/a (no episode has recovered)\n")
        + f"Episodes                 : {m['dd_n_episodes']:,} "
          f"({m['dd_n_unrecovered']} still open at the end of the window)\n"
          f"Time underwater          : {m['dd_time_underwater_pct']:.2f}% "
          f"of {m['dd_n_days']:,} trading days\n"
          f"Ulcer Index              : {m['dd_ulcer_index']:.4f}\n"
          f"Pain Index               : {m['dd_pain_index'] * 100:.4f}%\n\n"
        "## Why duration is reported beside depth\n\n"
        "`-18%` recovered in three weeks and `-18%` underwater for fourteen "
        "months are the same scalar and different businesses. Depth is what "
        "`chiruta.engine.metrics.max_drawdown` returns and it is reproduced here "
        "exactly — the underwater curve's minimum IS that number — but it "
        "cannot express how long capital sat below its high-water mark, which "
        "for a prop-firm account is frequently the binding constraint.\n\n"
        "The **Ulcer Index** (Martin & McCann, *The Investor's Guide to "
        "Fidelity Funds*, Wiley 1989) is the root-mean-square of the "
        "percentage drawdown across every observation, so it rises with depth "
        "AND with time spent underwater. The **Pain Index** is the mean "
        "absolute drawdown — the same series' first moment. Together they "
        "separate 'usually a little underwater' from 'occasionally a lot'.\n\n"
        "Durations are in TRADING DAYS (observations), never calendar days: "
        "the series is a trading-day series, and a calendar count would imply "
        "a precision the data does not carry across weekends and holidays.\n\n"
        "An episode still open at the end of the window is marked "
        "**unrecovered**, with no recovery date. It is never closed at the "
        "last date in the sample — dating a recovery that did not happen "
        "would misreport the one case a drawdown reader most needs to see.\n\n"
        "All windows are IN-SAMPLE. Nothing here reads a bar at or past "
        "`is_end`. This capability emits no verdict: no drawdown-duration or "
        "Ulcer threshold is pre-registered in this repository, and the "
        "prop-firm rulesets that DO carry drawdown limits are a "
        "prop-firm simulation's to judge against its own declared "
        "rulesets.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "drawdown note"}


@register("drawdown", category="validation", stage="sensitivity",
          description="In-sample drawdown analytics: underwater curve, "
                      "per-episode depth / decline / recovery durations, "
                      "unrecovered episodes, time underwater, Ulcer Index and "
                      "Pain Index. Depth is anchored to the frozen "
                      "chiruta.engine.metrics.max_drawdown. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]     # IS-only; stage says so
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy} before is_end "
            f"{is_end.date()}")

    results, _diag = run_backtest(frame, ctx.config, ctx.params, ctx.generate)
    r_full = price2return(results["AUM"].values)
    keep = ~np.isnan(r_full)
    r = r_full[keep]
    dates = pd.to_datetime(results["Date"]).values[keep]
    if len(r) == 0:
        raise ValueError(
            f"no daily returns for {ctx.strategy}: the in-sample backtest "
            "produced fewer than two AUM rows")

    uw = underwater(r)
    episodes = drawdown_episodes(r, dates)
    recovered = [e for e in episodes if e["recovered"]]
    trough = int(np.argmin(uw))

    metrics = {
        # Depth, anchored: this MUST equal chiruta.engine.metrics.max_drawdown.
        "dd_max_depth": float(max_drawdown(r)),
        "dd_underwater_min": float(uw.min()),
        "dd_max_depth_date": str(pd.Timestamp(dates[trough]).date()),
        "dd_n_days": int(len(r)),
        "dd_n_episodes": len(episodes),
        "dd_n_unrecovered": sum(1 for e in episodes if not e["recovered"]),
        "dd_longest_underwater_days": max(
            (e["underwater_days"] for e in episodes), default=0),
        "dd_longest_decline_days": max(
            (e["decline_days"] for e in episodes), default=0),
        "dd_longest_recovery_days": (
            max((e["recovery_days"] for e in recovered)) if recovered else None),
        "dd_time_underwater_pct": float(np.mean(uw < 0) * 100.0),
        "dd_ulcer_index": ulcer_index(r),
        "dd_pain_index": pain_index(r),
        "dd_mean_episode_depth": (
            float(np.mean([e["depth"] for e in episodes])) if episodes else 0.0),
    }

    out_dir = condition_out_dir(ctx, "drawdown")
    uw_csv = out_dir / "underwater.csv"
    pd.DataFrame({"date": pd.to_datetime(dates), "underwater": uw,
                  "nav": np.cumprod(1 + r)}).to_csv(
        uw_csv, index=False, float_format="%.17g")
    ep_csv = out_dir / "episodes.csv"
    pd.DataFrame(episodes, columns=[
        "peak_date", "trough_date", "depth", "recovery_date", "recovered",
        "decline_days", "recovery_days", "total_days", "underwater_days"
    ]).to_csv(ep_csv, index=False, float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": uw_csv.as_posix(),
         "label": "underwater curve"},
        {"type": "csv", "uri": ep_csv.as_posix(),
         "label": "drawdown episodes"},
        _note(out_dir, ctx, metrics),
        {"type": "plot",
         "uri": _underwater_chart(pd.to_datetime(dates), uw,
                                  out_dir / "01_underwater.png", ctx.strategy),
         "label": "underwater curve"},
    ]
    if episodes:
        artifacts.append({
            "type": "plot",
            "uri": _episode_chart(episodes, out_dir / "02_episodes.png",
                                  ctx.strategy),
            "label": "deepest drawdown episodes"})
        artifacts.append({
            "type": "plot",
            "uri": Path(histogram(
                pd.Series([e["depth"] * 100.0 for e in episodes]),
                f"Drawdown episode depths — {ctx.strategy} "
                f"({len(episodes):,} episodes, IS)",
                "episode depth (%)", out_dir / "03_depth_hist.png",
                color="#c0392b")).as_posix(),
            "label": "episode depth distribution"})
    return build_condition_result(ctx, "drawdown", out_dir, metrics, artifacts,
                                  started_at, status="pass",
                                  category="validation")
