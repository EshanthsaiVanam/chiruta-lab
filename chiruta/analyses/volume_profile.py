"""volume_profile capability: volume-at-price built from 1-minute bars, with
each bar's volume spread UNIFORMLY across that bar's own [low, high] range
-- an approximation, stated up front and served with every result.

TICK-APPROXIMATE. This repository has no record of WHERE within a bar's
[low, high] range its volume traded, or in what order -- a 1-minute bar is
already an aggregate of however many ticks/trades occurred that minute
(a tick count on CFD feeds; the equity source likewise has no sub-bar trade
log). The mandatory label served with every result, verbatim:
"TICK-APPROXIMATE: minute bars cannot place volume within a bar."

THE GAP THIS CLOSES. Every other volume capability
(volume, relative_volume, amihud) reduces volume to a SCALAR per session
or per bar. None of them are indexed by PRICE. This is the first
volume-at-price measure: for one session, how much (approximated) volume
traded at each price level, and where the busiest levels were.

THE APPROXIMATION, PRECISELY. Each bar's volume is spread UNIFORMLY across
`N_PRICE_BINS` evenly spaced price bins spanning that SESSION's own
[low, high] range, weighted by the fraction of the bar's own [low, high]
range that overlaps each bin. A bar that traded entirely within one price
bin contributes its whole volume there; a bar spanning several bins splits
its volume proportionally to how much of its own range falls in each. A
degenerate bar (high == low) places its whole volume at that single price.
This is the SAME "spread evenly across the range" assumption every
bar-based Market Profile approximation makes when it has no tick-level
print data -- restated here as the label above, not left implicit.

POINT OF CONTROL (POC): the price bin holding the most (approximated)
volume in a session's profile -- the bin MIDPOINT is reported.

VALUE AREA: the CONTIGUOUS price range capturing at least `VALUE_AREA_PCT`
(70%, the conventional Market Profile figure) of a session's volume, built
by expanding outward from the POC one bin at a time, adding whichever
ADJACENT bin (immediately above the current range, or immediately below
it) holds more volume. THIS IS A STATED SIMPLIFICATION of the classic
Market Profile value-area algorithm, which compares the volume of the next
TWO bins on each side (not one) at every step (Steidlmayer & Koy 1986;
also widely restated in CBOT/CME educational material this repository does
not treat as an independent source). The simplification is disclosed
rather than silently adopted; it can change which single bin is added at
an adjacent-pair boundary but not the 70%-of-volume stopping rule.

HIGH-VOLUME NODES (HVN): interior price bins that are a strict LOCAL
MAXIMUM in the volume-at-price profile -- more (approximated) volume than
both immediate neighbouring bins. Reported as a per-session COUNT. Edge
bins are never counted (no second neighbour to compare against).

METHOD SOURCE. J. Peter Steidlmayer & Kevin Koy, *Markets and Market
Logic*, Porcupine Press, 1986 (fetched 2026-09-01 via
https://books.google.com/books/about/Markets_and_Market_Logic.html?id=Lb9FPQAACAAJ,
title/authors/publisher/year confirmed) -- the founding Market Profile
text: volume-at-price, point of control and value area as trading
concepts.

NO PEER-REVIEWED EDGE EVIDENCE. Market Profile is a TRADE-PRESS
methodology, not a peer-reviewed academic finding -- Steidlmayer & Koy
(1986) is a practitioner book, not a journal article, and we found no
peer-reviewed study establishing a volume-profile-based trading edge.
Stated explicitly here, in the description, and in the served note, so
nobody reads a POC/value-area chart as carrying the same evidentiary
weight as this repository's cited academic capabilities.

CONDITION. `dist_poc_prev` -- the PRIOR session's `log(close/POC)/sigma`
(sigma = that session's own realized volatility, chiruta/analyses/_realized.py),
shifted one session, the same lookahead discipline `vwap.py` applies to
its own VWAP distance -- is the column trades are binned on (quintiles).

CAVEATS. See `chiruta.analyses._volume_caveats.SESSION_CAVEAT` and `VOLUME_CAVEAT`.

IS-only (`stage="conditions"`). NO VERDICT: no volume-profile-based edge
threshold is pre-registered, and see "NO
PEER-REVIEWED EDGE EVIDENCE" above.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import Context, register  # noqa: E402
from . import _realized as R  # noqa: E402
from ._conditions import (bin_and_plot, bin_metrics, build_condition_result,  # noqa: E402
                          condition_out_dir, now_iso, run_backtest_trades)
from ._volume_caveats import (OHLC_BID_CAVEAT, SESSION_CAVEAT,  # noqa: E402
                              VOLUME_CAVEAT)
from .realized_vol import in_sample_frame  # noqa: E402

#: Price bins per session. Not derived from any published figure -- Market
#: Profile is conventionally drawn at a fixed TICK size, which this
#: repository's minute bars do not carry (see the TICK-APPROXIMATE label);
#: a fixed BIN COUNT is this module's own, stated choice.
N_PRICE_BINS = 24

#: The conventional Market Profile value-area target (Steidlmayer & Koy
#: 1986; see the module docstring for the value_area() simplification).
VALUE_AREA_PCT = 0.70

#: Mandatory, verbatim, served in every
#: result's metrics AND in the registered description.
TICK_APPROXIMATE_LABEL = (
    "TICK-APPROXIMATE: minute bars cannot place volume within a bar.")


def price_bin_edges(low: float, high: float, n_bins: int) -> np.ndarray:
    """`n_bins`+1 evenly spaced edges spanning [low, high].

    A degenerate session (high <= low: every bar traded at one price)
    collapses to a single zero-width bin [low, low] -- there is no range to
    subdivide."""
    if high <= low:
        return np.array([low, low], dtype=float)
    return np.linspace(low, high, n_bins + 1)


def bar_volume_at_price(lows: np.ndarray, highs: np.ndarray,
                        volumes: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Spread each bar's volume UNIFORMLY across the price bins its
    [low, high] range overlaps -- the approximation this capability is
    named for: a 1-minute bar has no record of WHERE within its range
    volume traded, so every price in [low, high] is assumed equally likely.

    A degenerate bar (high == low) places its whole volume in the single
    bin containing that price. Bars with non-positive or missing volume
    contribute nothing.
    """
    n_bins = len(edges) - 1
    profile = np.zeros(n_bins, dtype=float)
    if n_bins <= 0:
        return profile
    for lo, hi, v in zip(lows, highs, volumes):
        if not np.isfinite(v) or v <= 0:
            continue
        if hi <= lo:
            idx = int(np.searchsorted(edges, lo, side="right") - 1)
            idx = min(max(idx, 0), n_bins - 1)
            profile[idx] += v
            continue
        span = hi - lo
        overlap_lo = np.maximum(edges[:-1], lo)
        overlap_hi = np.minimum(edges[1:], hi)
        overlap = np.clip(overlap_hi - overlap_lo, 0.0, None)
        profile += (overlap / span) * v
    return profile


def session_volume_profiles(frame: pd.DataFrame,
                            n_bins: int = N_PRICE_BINS) -> dict:
    """{day -> (edges, profile)} -- one volume-at-price array per session,
    built from that session's own [low, high] range. See the module
    docstring for the uniform-spread approximation."""
    out = {}
    for day, block in frame.groupby("day", sort=True):
        low = float(block["low"].min())
        high = float(block["high"].max())
        edges = price_bin_edges(low, high, n_bins)
        profile = bar_volume_at_price(
            block["low"].to_numpy(dtype=float),
            block["high"].to_numpy(dtype=float),
            block["volume"].to_numpy(dtype=float), edges)
        out[day] = (edges, profile)
    return out


def value_area(bin_volumes: np.ndarray,
               target_pct: float = VALUE_AREA_PCT) -> tuple[int, int]:
    """Contiguous value-area bin indices [lo, hi] (inclusive), built by
    expanding outward from the POC one bin at a time -- adding whichever
    ADJACENT bin (above the current range, or below it) holds more volume
    -- until at least `target_pct` of total volume is captured. See the
    module docstring: this is a stated simplification of the classic
    two-bins-at-a-time Market Profile algorithm.

    An all-zero or empty profile returns the whole range (there is no
    volume to concentrate anywhere)."""
    n = len(bin_volumes)
    if n == 0:
        return 0, 0
    total = float(bin_volumes.sum())
    if total <= 0:
        return 0, n - 1
    poc_idx = int(np.argmax(bin_volumes))
    lo = hi = poc_idx
    captured = float(bin_volumes[lo:hi + 1].sum())
    while captured < target_pct * total and (lo > 0 or hi < n - 1):
        vol_below = float(bin_volumes[lo - 1]) if lo > 0 else -1.0
        vol_above = float(bin_volumes[hi + 1]) if hi < n - 1 else -1.0
        if vol_above >= vol_below:
            hi += 1
            captured += float(bin_volumes[hi])
        else:
            lo -= 1
            captured += float(bin_volumes[lo])
    return lo, hi


def high_volume_nodes(profile: np.ndarray) -> list[int]:
    """Indices of INTERIOR strict local maxima: profile[i] greater than
    BOTH neighbours. Edge bins are never nodes (no second neighbour)."""
    return [i for i in range(1, len(profile) - 1)
            if profile[i] > profile[i - 1] and profile[i] > profile[i + 1]]


def profile_summary(edges: np.ndarray, profile: np.ndarray,
                    value_area_pct: float = VALUE_AREA_PCT) -> dict:
    """POC (bin midpoint), value-area bounds/coverage, and HVN count for
    one session's volume-at-price array. NaN/0 on an empty or all-zero
    profile -- a session with no measurable volume has nothing to report,
    which is a different statement from "flat at zero"."""
    total = float(profile.sum())
    if len(profile) == 0 or total <= 0:
        return {"poc": float("nan"), "value_area_low": float("nan"),
                "value_area_high": float("nan"),
                "value_area_pct_actual": float("nan"), "n_hvn": 0}
    mids = (edges[:-1] + edges[1:]) / 2.0
    poc_idx = int(np.argmax(profile))
    lo, hi = value_area(profile, value_area_pct)
    captured = float(profile[lo:hi + 1].sum())
    return {"poc": float(mids[poc_idx]),
            "value_area_low": float(edges[lo]),
            "value_area_high": float(edges[hi + 1]),
            "value_area_pct_actual": captured / total,
            "n_hvn": len(high_volume_nodes(profile))}


def session_profile_table(frame: pd.DataFrame, n_bins: int = N_PRICE_BINS,
                          value_area_pct: float = VALUE_AREA_PCT
                          ) -> pd.DataFrame:
    """[day, n_bins_actual, poc, value_area_low, value_area_high,
    value_area_pct_actual, n_hvn] -- one row per session (`n_bins_actual`
    is the bin count the session actually got; see the comment below)."""
    profiles = session_volume_profiles(frame, n_bins)
    rows = [{"day": day,
             # The bins this session ACTUALLY got. `price_bin_edges`
             # collapses a degenerate session (high <= low) to one
             # zero-width bin, and reporting the configured count for every
             # session would claim 24 where the served profile had 1.
             "n_bins_actual": int(len(edges) - 1),
             **profile_summary(edges, profile, value_area_pct)}
            for day, (edges, profile) in profiles.items()]
    return pd.DataFrame(rows).sort_values("day").reset_index(drop=True)


def poc_distance(poc: pd.Series, close: pd.Series,
                 sigma: pd.Series) -> pd.Series:
    """log(close / poc) / sigma -- dimensionless distance from the
    session's volume-profile POC, in units of that session's own realized
    volatility (sigma = sqrt(realized variance), chiruta/analyses/_realized.py).

    NaN where poc, close or sigma is missing or non-positive: a distance
    normalised by zero (or undefined) volatility is not a number."""
    idx = poc.index
    c = close.reindex(idx)
    s = sigma.reindex(idx)
    safe_poc = poc.where(poc > 0)
    safe_close = c.where(c > 0)
    safe_sigma = s.where(s > 0)
    out = np.log(safe_close / safe_poc) / safe_sigma
    out.name = "dist_poc"
    return out


def _profile_chart(edges: np.ndarray, profile: np.ndarray, poc: float,
                   value_area_low: float, value_area_high: float,
                   path: Path, strategy: str, day) -> str:
    mids = (edges[:-1] + edges[1:]) / 2.0
    widths = edges[1:] - edges[:-1]
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.barh(mids, profile, height=widths * 0.9, color="#2471a3",
           edgecolor="black", linewidth=0.3, align="center")
    if np.isfinite(poc):
        ax.axhline(poc, color="#c0392b", linewidth=1.5, linestyle="--",
                  label=f"POC {poc:.4f}")
    if np.isfinite(value_area_low) and np.isfinite(value_area_high):
        ax.axhspan(value_area_low, value_area_high, color="#f39c12",
                  alpha=0.15,
                  label=f"value area ({VALUE_AREA_PCT:.0%} target)")
    ax.set_title(f"Volume-at-price — {strategy}, session {day} (IS example)\n"
                f"{TICK_APPROXIMATE_LABEL}", fontsize=10)
    ax.set_xlabel("approximated volume (spread uniformly across each "
                 "bar's [low, high])")
    ax.set_ylabel("price")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "volume_profile.md"
    path.write_text(
        f"# {ctx.strategy} — volume-at-price (in-sample)\n\n"
        f"**{TICK_APPROXIMATE_LABEL}**\n\n"
        f"Sessions measured: {m['volume_profile_n_days']:,}\n"
        f"Price bins per session: {m['volume_profile_n_bins_configured']} "
        f"configured; {m['volume_profile_n_degenerate_sessions']:,} "
        f"session(s) collapsed to a single zero-width bin because every bar "
        f"traded at one price\n"
        f"Value area target: {m['volume_profile_value_area_pct_target']:.0%} "
        "(actual mean coverage "
        f"{m['volume_profile_value_area_pct_actual_mean']:.2%})\n"
        f"Mean high-volume-node count per session: "
        f"{m['volume_profile_n_hvn_mean']:.2f}\n\n"
        "## The approximation\n\n"
        "Each bar's volume is spread UNIFORMLY across the price bins its "
        "own [low, high] range overlaps, weighted by the overlap fraction. "
        "This repository has no record of WHERE within a bar's range its "
        "volume traded, or in what order — the label above is served with "
        "every result, not left in a docstring.\n\n"
        "## Point of control and value area\n\n"
        "POC is the bin holding the most (approximated) volume. The value "
        "area is the CONTIGUOUS range capturing at least "
        f"{m['volume_profile_value_area_pct_target']:.0%} of a session's "
        "volume, built by expanding outward from the POC one bin at a "
        "time — a stated SIMPLIFICATION of the classic Market Profile "
        "two-bins-at-a-time algorithm (see `analyses/volume_profile.py` "
        "module docstring).\n\n"
        "## High-volume nodes\n\n"
        "Interior price bins that are a strict local maximum — more "
        "volume than both neighbours — reported as a per-session count.\n\n"
        f"## Caveats\n\n- {SESSION_CAVEAT}.\n- {VOLUME_CAVEAT}.\n"
        f"- {OHLC_BID_CAVEAT}.\n\n"
        "## Method source\n\n"
        "J. Peter Steidlmayer & Kevin Koy, *Markets and Market Logic*, "
        "Porcupine Press, 1986 (fetched 2026-09-01 via "
        "https://books.google.com/books/about/Markets_and_Market_Logic.html"
        "?id=Lb9FPQAACAAJ).\n\n"
        "## No peer-reviewed edge evidence\n\n"
        "Market Profile is a TRADE-PRESS methodology, not a peer-reviewed "
        "academic finding. We found no peer-reviewed study "
        "establishing a volume-profile-based trading edge.\n\n"
        "## No verdict\n\n`verdicts` is `[]`. No volume-profile-based edge "
        "threshold is pre-registered for this capability.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "volume_profile note"}


@register("volume_profile", category="condition", stage="conditions",
          description="volume-at-price built from 1-minute bars, with each "
                      "bar's volume spread UNIFORMLY across its own "
                      "[low, high] range -- an approximation, because "
                      "TICK-APPROXIMATE: minute bars cannot place volume "
                      "within a bar. Reports the point of control (POC, "
                      "the highest-volume price bin), a CONTIGUOUS value "
                      "area capturing >=70% of session volume (a stated "
                      "simplification of the classic Market Profile "
                      "two-bins-at-a-time expansion), and a count of "
                      "high-volume nodes (strict interior local maxima), "
                      "published as a per-session table, an example "
                      "single-session volume-at-price chart, and the "
                      "PRIOR session's distance from POC (in units of "
                      "that session's own realized volatility) binned "
                      "(quintiles) against mean pnl_R. No peer-reviewed "
                      "academic evidence for a volume-profile-based "
                      "trading edge is cited here -- Market Profile "
                      "(Steidlmayer & Koy 1986, Porcupine Press) is a "
                      "trade-press methodology, not a peer-reviewed "
                      "finding. Session boundaries are chiruta/engine/data.py "
                      "(09:30-15:59 ET), applied to 1Min bars only; CFD "
                      "quoting is near-24h, so open/close here are the "
                      "SESSION's, not the day's. Volume is a "
                      "broker-quoted series -- on CFD feeds it may be "
                      "a tick count, not "
                      "contracts. The whole price axis is derived from the "
                      "OHLC columns, so: " + OHLC_BID_CAVEAT + ". Emits no "
                      "verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)

    ohlc = R.session_ohlc(frame)
    rv = R.realized_variance(frame, R.DEFAULT_SAMPLING_MINUTES)
    sigma = rv.pow(0.5)

    table = session_profile_table(frame, N_PRICE_BINS, VALUE_AREA_PCT)
    table = table.set_index("day").sort_index()
    poc = table["poc"]
    dist = poc_distance(poc, ohlc["close"], sigma)
    dist_prev = dist.shift(1)

    condition = pd.DataFrame({"day": dist_prev.index,
                              "dist_poc_prev": dist_prev.to_numpy()})
    trades = run_backtest_trades(ctx)
    trades = (trades.merge(condition, left_on="Date", right_on="day",
                           how="left").drop(columns="day"))

    out_dir = condition_out_dir(ctx, "volume_profile")
    metrics = {
        "volume_profile_n_days": int(table["poc"].notna().sum()),
        "volume_profile_n_bins_configured": N_PRICE_BINS,
        "volume_profile_n_degenerate_sessions": int(
            (table["n_bins_actual"] == 1).sum()),
        "volume_profile_value_area_pct_target": VALUE_AREA_PCT,
        "volume_profile_value_area_pct_actual_mean": float(
            table["value_area_pct_actual"].mean()),
        "volume_profile_value_area_width_mean": float(
            (table["value_area_high"] - table["value_area_low"]).mean()),
        "volume_profile_n_hvn_mean": float(table["n_hvn"].mean()),
        "volume_profile_n_trades": int(len(trades)),
        "volume_profile_approximation_label": TICK_APPROXIMATE_LABEL,
    }

    title = "Mean pnl_R by prior-session volume-profile POC distance quintile"
    agg, bin_path = bin_and_plot(
        trades, "dist_poc_prev", out_dir,
        "POC distance quintile (prior session)", 5,
        filename="02_poc_dist_quintiles.png", title=f"{title} — {ctx.strategy}")
    metrics.update(bin_metrics(agg, prefix="volume_profile_dist_"))

    sessions_csv = out_dir / "volume_profile_sessions.csv"
    (table.assign(dist=dist, dist_prev=dist_prev)
     .reset_index()
     .to_csv(sessions_csv, index=False, float_format="%.17g"))

    example_day = frame["day"].max()
    edges, profile = session_volume_profiles(
        frame[frame["day"] == example_day], N_PRICE_BINS)[example_day]
    mids = (edges[:-1] + edges[1:]) / 2.0
    profile_csv = out_dir / "volume_profile_example_session.csv"
    pd.DataFrame({"bin_low": edges[:-1], "bin_high": edges[1:],
                 "bin_mid": mids, "volume": profile}
                ).to_csv(profile_csv, index=False, float_format="%.17g")
    example_row = table.loc[example_day]

    artifacts = [
        {"type": "csv", "uri": sessions_csv.as_posix(),
         "label": "per-session POC/value-area/HVN table"},
        {"type": "csv", "uri": profile_csv.as_posix(),
         "label": f"example single-session volume-at-price profile "
                  f"({example_day})"},
        _note(out_dir, ctx, metrics),
        {"type": "plot",
         "uri": _profile_chart(
             edges, profile, float(example_row["poc"]),
             float(example_row["value_area_low"]),
             float(example_row["value_area_high"]),
             out_dir / "01_example_profile.png", ctx.strategy, example_day),
         "label": "example single-session volume-at-price profile"},
        {"type": "plot", "uri": Path(bin_path).as_posix(), "label": title},
    ]
    return build_condition_result(ctx, "volume_profile", out_dir, metrics,
                                  artifacts, started_at)
