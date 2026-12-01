"""spread_tod capability: the CSV `spread` column averaged by intraday
time-of-day bin, serving the cheapest and most expensive trading windows as
NUMBERS. Declines by name on any source that carries no `spread` column.

THE GAP THIS CLOSES. Nothing else in `chiruta/analyses/` reads the
`spread` column at all. `spread` exists only on a CSV source that carries
one (typically loaded with --bid-quoted; see `chiruta/data/csv_source.py`):
the per-bar spread in units of SPREAD_POINT price points (0.1 by default),
with `spread == 0` meaning MISSING (emitted as NaN, never a free trade). This capability is the first to make
that column into a served number.

DECLINE, NOT SILENCE. A run against a source with no `spread` column (Alpaca,
SyntheticProvider) has nothing honest to report — fabricating a spread would
be worse than saying nothing. Under this repository's spread-availability
rule, that run DECLINES BY NAME:
`status="declined"` with a `decline` object naming the missing column and the
source that provides it — a status question, never a verdict.

THE INTRADAY PROFILE. `spread_by_time_of_day` buckets bars into fixed
30-minute windows from the session open (`PROFILE_MINUTES`, matching
`chiruta/analyses/_realized.py`'s `time_of_day_profile` convention) and reports the
mean spread per bucket, skipping missing (NaN) bars — never treating a
missing spread as zero cost. The cheapest and most expensive windows are
served as NUMBERS in `metrics`, not just visible on the chart.

THE TRADE-LEVEL CONDITION. Because this is registered `category="condition"`,
it also bins trades: the PRIOR SESSION's mean spread (whole-session mean,
shifted one day — the same shift `chiruta/analyses/volume.py` applies to full-day
volume, for the same reason: today's own spread is not fully known at
entry) against mean pnl_R, in quintiles.

CAVEATS. See `analyses._volume_caveats.SPREAD_CAVEAT` and `SESSION_CAVEAT`.
No academic citation: this capability reports a data column, not a
published estimator (contrast `spread_proxies`, which does).

IS-only (`stage="conditions"`). NO VERDICT.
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
from ._volume_caveats import (SESSION_CAVEAT, SPREAD_CAVEAT,  # noqa: E402
                              has_spread_column)
from .realized_vol import in_sample_frame  # noqa: E402

#: Bucket width, in one-minute bars, for the intraday spread profile —
#: matches `chiruta/analyses/_realized.py`'s `time_of_day_profile` convention.
PROFILE_MINUTES = 30


def spread_by_time_of_day(frame: pd.DataFrame,
                          minutes: int = PROFILE_MINUTES) -> pd.DataFrame:
    """[bucket, bin_start, mean_spread, n] — mean vendor spread by fixed
    intraday window, skipping MISSING (NaN) bars (never treated as zero)."""
    ordered = frame.sort_values("caldt").copy()
    # ELAPSED CLOCK MINUTES FROM THE SESSION OPEN, not the row's position in
    # the day. `cumcount()` assumes every minute is
    # present: one absent bar shifts every LATER bar's ORDINAL position by
    # one, but only shifts a bar into the WRONG BUCKET if that shift moves
    # it across a bucket boundary between the cumcount-based and
    # clock-based bucket assignments (a bar far enough past the boundary
    # lands in the same bucket either way). The
    # reported cheap/expensive windows are wrong for whichever bars DO
    # cross a boundary. The anchor is the same 09:30 the labels below are
    # built from (chiruta/engine/data.py's session open).
    clock = ordered["caldt"].dt
    minutes_from_open = (clock.hour * 60 + clock.minute) - (9 * 60 + 30)
    ordered["bucket"] = (minutes_from_open // minutes).astype(int)
    g = ordered.groupby("bucket")["spread"]
    out = pd.DataFrame({"bucket": g.mean().index.to_numpy(),
                        "mean_spread": g.mean().to_numpy(),
                        "n": g.count().to_numpy()})
    start = pd.Timestamp("1900-01-01 09:30")
    out["bin_start"] = [(start + pd.Timedelta(minutes=int(b) * minutes))
                        .strftime("%H:%M") for b in out["bucket"]]
    return out.sort_values("bucket").reset_index(drop=True)


def session_mean_spread(frame: pd.DataFrame) -> pd.Series:
    """Per-session mean spread, indexed by day (skipping missing bars)."""
    out = frame.groupby("day")["spread"].mean().sort_index()
    out.name = "session_mean_spread"
    return out


def _profile_chart(profile: pd.DataFrame, path: Path, strategy: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(profile["bin_start"], profile["mean_spread"], color="#2471a3",
          edgecolor="black", linewidth=0.4)
    ax.set_title(f"Mean spread by time-of-day — {strategy} (IS, "
                f"{PROFILE_MINUTES}-min bins)")
    ax.set_xlabel("bucket start (session-relative clock time)")
    ax.set_ylabel("mean spread (SPREAD_POINT units)")
    ax.tick_params(axis="x", rotation=60)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _decline(ctx: Context, out_dir: Path, started_at: str) -> dict:
    source = ctx.data_coverage.get("data_source", "<unknown>")
    reason = (
        f"no `spread` column on this run's source (data_source={source!r}); "
        "the spread column is served ONLY by a CSV source that carries "
        "one (see chiruta/data/csv_source.py) -- "
        "declining rather than fabricating one")
    return build_condition_result(
        ctx, "spread_tod", out_dir, metrics={}, artifacts=[],
        started_at=started_at, status="declined",
        decline={"reason": reason, "requested_capability": "spread_tod"})


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "spread_tod.md"
    path.write_text(
        f"# {ctx.strategy} — spread by time-of-day (in-sample)\n\n"
        f"Cheapest window: {m['spread_tod_cheapest_bin_start']} "
        f"(mean {m['spread_tod_cheapest_mean']:.4f})\n"
        f"Most expensive window: {m['spread_tod_most_expensive_bin_start']} "
        f"(mean {m['spread_tod_most_expensive_mean']:.4f})\n\n"
        f"## Caveats\n\n- {SPREAD_CAVEAT}.\n- {SESSION_CAVEAT}.\n\n"
        "## No verdict\n\n`verdicts` is `[]`. No spread-window edge "
        "threshold is pre-registered for this capability.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(), "label": "spread_tod note"}


@register("spread_tod", category="condition", stage="conditions",
          description="the CSV `spread` column (in units of "
                      "SPREAD_POINT price points, 0.1 by default, as the "
                      "file records it per bar; spread==0 means MISSING, emitted as "
                      "NaN and never treated as zero cost) averaged by "
                      "fixed 30-minute intraday bin, serving the cheapest "
                      "and most expensive windows as numbers, plus the "
                      "PRIOR session's mean spread binned (quintiles) "
                      "against mean pnl_R. Session boundaries are "
                      "chiruta/engine/data.py (09:30-15:59 ET), applied to "
                      "1Min bars only; CFD quoting is near-24h, so open/"
                      "close here are the SESSION's, not the day's. The "
                      "spread column exists ONLY on a CSV source that "
                      "carries one (see chiruta/data/csv_source.py) -- a run on "
                      "any other source DECLINES by name (status=declined) "
                      "rather than fabricating one. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    out_dir = condition_out_dir(ctx, "spread_tod")
    frame = in_sample_frame(ctx)

    if not has_spread_column(frame):
        return _decline(ctx, out_dir, started_at)

    profile = spread_by_time_of_day(frame, PROFILE_MINUTES)
    mean_spread = session_mean_spread(frame)
    mean_spread_prev = mean_spread.shift(1)

    condition = pd.DataFrame({"day": mean_spread_prev.index,
                              "session_mean_spread_prev":
                                  mean_spread_prev.to_numpy()})
    trades = run_backtest_trades(ctx)
    trades = (trades.merge(condition, left_on="Date", right_on="day",
                           how="left").drop(columns="day"))

    cheapest = profile.loc[profile["mean_spread"].idxmin()]
    priciest = profile.loc[profile["mean_spread"].idxmax()]
    metrics = {
        "spread_tod_n_buckets": int(len(profile)),
        "spread_tod_cheapest_bin_start": str(cheapest["bin_start"]),
        "spread_tod_cheapest_mean": float(cheapest["mean_spread"]),
        "spread_tod_most_expensive_bin_start": str(priciest["bin_start"]),
        "spread_tod_most_expensive_mean": float(priciest["mean_spread"]),
        "spread_tod_n_trades": int(len(trades)),
    }

    title = "Mean pnl_R by prior-session mean spread quintile"
    agg, bin_path = bin_and_plot(
        trades, "session_mean_spread_prev", out_dir,
        "Prior-session mean spread quintile", 5,
        filename="02_spread_quintiles.png", title=f"{title} — {ctx.strategy}")
    metrics.update(bin_metrics(agg, prefix="spread_tod_"))

    profile_csv = out_dir / "spread_time_of_day.csv"
    profile.to_csv(profile_csv, index=False, float_format="%.17g")
    sessions_csv = out_dir / "spread_sessions.csv"
    pd.DataFrame({"day": mean_spread.index,
                 "session_mean_spread": mean_spread.to_numpy(),
                 "session_mean_spread_prev": mean_spread_prev.to_numpy()}
                ).to_csv(sessions_csv, index=False, float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": profile_csv.as_posix(),
         "label": "intraday spread-by-time-of-day table"},
        {"type": "csv", "uri": sessions_csv.as_posix(),
         "label": "per-session mean spread table"},
        _note(out_dir, ctx, metrics),
        {"type": "plot",
         "uri": _profile_chart(profile, out_dir / "01_spread_profile.png",
                               ctx.strategy),
         "label": "mean spread by time-of-day"},
        {"type": "plot", "uri": Path(bin_path).as_posix(), "label": title},
    ]
    return build_condition_result(ctx, "spread_tod", out_dir, metrics,
                                  artifacts, started_at)
