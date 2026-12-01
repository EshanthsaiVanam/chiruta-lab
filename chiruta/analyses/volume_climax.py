"""volume_climax capability: a rolling z-score of BAR (1-minute) volume,
with CLIMAX (anomalously high) and DRY-UP (anomalously low) flags. Served
with the label `weak academic support (Wyckoff tradition)`.

THE GAP THIS CLOSES. Every other volume capability in this family operates at
SESSION granularity (volume.py's daily total, relative_volume's cumulative
volume through the setup window, amihud's session ILLIQ, volume_profile's
per-session price distribution). None of them ask whether a single BAR's
own volume was anomalous relative to its own recent history. This is the
first bar-level volume-anomaly measure.

THE ROLLING WINDOW IS TRAILING AND STRICTLY BEFORE THE BAR. z_t is built
from the mean and standard deviation of the `ROLLING_WINDOW_BARS` bars
STRICTLY BEFORE bar t -- computed as a trailing rolling window and then
shifted by one bar, so bar t's own volume never enters its own mean or
std. This is not "expanding": a trailing window of fixed length, always
strictly prior. The first `ROLLING_WINDOW_BARS`
bars of the series have no such window and are NaN, not zero.

THE WINDOW CROSSES SESSION BOUNDARIES, DELIBERATELY. z is computed on the
WHOLE in-sample bar sequence in time order, not reset at each session
open -- the same choice `chiruta/analyses/_realized.py`'s `lee_mykland` makes for
its own local-volatility window ("THE LOCAL WINDOW CROSSES SESSION
BOUNDARIES", that module's docstring), for the identical reason: resetting
at the open would leave the first `ROLLING_WINDOW_BARS` bars of every
session unscored, which is disproportionately where an opening-range
volume spike would show up.

THE THRESHOLDS ARE THIS MODULE'S OWN CHOICE, STATED AS SUCH. Wyckoff's
writings describe a volume climax QUALITATIVELY -- "heavy or panicky
selling/buying" near a turning point -- and no numeric z-score threshold
could be found published anywhere in that tradition. `Z_CLIMAX` (2.0
standard deviations above the trailing mean) and `Z_DRYUP` (1.0 standard
deviation below it) are conventional "outlier" cutoffs this module adopts
for lack of a published number, not values transcribed from a source. They
are NOT symmetric on purpose: volume is bounded below at zero and is
right-skewed in practice, so a one-sided-below threshold half the
magnitude of the above-threshold is this module's own judgment call about
where "unusually quiet" starts, not a claim about the distribution's true
skew.

METHOD SOURCE, AND ITS LIMITS. Richard D. Wyckoff's volume-climax
tradition, as documented by Wyckoff Analytics
(https://www.wyckoffanalytics.com/wyckoff-method/, fetched 2026-09-01,
title/attribution confirmed: Richard Demille Wyckoff 1873-1934, an early
20th-century technical-analysis pioneer). That page explicitly describes
itself as training/educational material from a commercial organization
(Wyckoff Associates, LLC), NOT a peer-reviewed academic publication --
confirmed by inspection of the fetched page. No peer-reviewed empirical
study validating a volume-climax trading edge in the Wyckoff sense was
found. Served unchanged wherever this capability's results are served:
"weak academic support (Wyckoff tradition)".

CONDITION. `climax_density` (per session: count of classified bars flagged
CLIMAX, divided by the count of classified bars -- never by the raw bar
count, which would dilute the density with bars this module could not yet
score) and `dryup_density`, each shifted one session, are the columns
trades are binned on (quintiles) -- the same shift discipline every other
capability in this family applies to a same-day-computed series.

CAVEATS. See `analyses._volume_caveats.SESSION_CAVEAT` and `VOLUME_CAVEAT`.

IS-only (`stage="conditions"`). NO VERDICT: no climax/dry-up edge threshold
is pre-registered, and see the thresholds
paragraph above -- they are this module's own choice, not a published one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine.plots import histogram

from . import Context, register
from ._conditions import (bin_and_plot, bin_metrics, build_condition_result,
                          condition_out_dir, now_iso, run_backtest_trades)
from ._volume_caveats import SESSION_CAVEAT, VOLUME_CAVEAT
from .realized_vol import in_sample_frame

#: Trailing bars behind each bar's z-score. This module's own choice (see
#: the module docstring): Wyckoff's writings carry no numeric window.
ROLLING_WINDOW_BARS = 30

#: z-score at or above which a bar is flagged CLIMAX. This module's own
#: choice, not a published Wyckoff number (see the module docstring).
Z_CLIMAX = 2.0
#: z-score at or below which a bar is flagged DRY-UP. This module's own
#: choice, not a published Wyckoff number (see the module docstring).
Z_DRYUP = -1.0

#: Mandatory, served unchanged in every result's metrics AND in the
#: registered description.
WEAK_ACADEMIC_SUPPORT_LABEL = "weak academic support (Wyckoff tradition)"


def rolling_volume_zscore(volume: pd.Series,
                          window: int = ROLLING_WINDOW_BARS) -> pd.Series:
    """z_t = (volume_t - mean_{t-window..t-1}) / std_{t-window..t-1} --
    TRAILING, and computed on history STRICTLY BEFORE bar t.

    The rolling mean/std are computed over the trailing window ENDING at
    bar t (which includes bar t itself, pandas' convention) and then
    `shift(1)`'d, so what actually lands beside bar t is the window
    t-window..t-1 -- bar t's own volume never enters its own denominator.
    NaN for the first `window` bars (no full prior window exists yet) and
    wherever the trailing std is exactly zero (a ratio over undefined
    dispersion is not a number, not zero -- see chiruta/analyses/_regime.py's
    variance_ratio for the same discipline).
    """
    v = pd.Series(volume).astype(float).reset_index(drop=True)
    roll = v.rolling(window, min_periods=window)
    roll_mean = roll.mean().shift(1)
    roll_std = roll.std(ddof=1).shift(1)
    safe_std = roll_std.where(roll_std > 0.0)
    z = (v - roll_mean) / safe_std
    z.index = pd.Series(volume).index
    z.name = "volume_z"
    return z


def climax_dryup_flags(z: pd.Series, z_climax: float = Z_CLIMAX,
                       z_dryup: float = Z_DRYUP) -> pd.DataFrame:
    """[is_climax, is_dryup] boolean flags from a z-score series.

    An undefined (NaN) z -- not enough prior history to classify -- is
    neither: "we have not seen enough history to say" is a different
    statement from "normal volume", and False is the honest form for a
    boolean column that must have some value to be counted.
    """
    is_climax = (z >= z_climax).fillna(False)
    is_dryup = (z <= z_dryup).fillna(False)
    return pd.DataFrame({"is_climax": is_climax, "is_dryup": is_dryup})


def session_climax_summary(day: pd.Series, z: pd.Series,
                           flags: pd.DataFrame) -> pd.DataFrame:
    """[day, n_bars_classified, n_climax, n_dryup, climax_density,
    dryup_density] -- one row per session.

    Density is the classified-bar fraction (climax/dryup count divided by
    the count of bars with a DEFINED z), never the raw bar count -- a
    session with more warm-up bars unscored would otherwise report a
    diluted density that says less about that session and more about where
    it fell in the series.
    """
    work = pd.DataFrame({"day": pd.Series(day).to_numpy(),
                         "classified": z.notna().to_numpy(),
                         # False by construction wherever `classified` is
                         # False (climax_dryup_flags fillna(False)s an
                         # undefined z), so no separate AND is needed here.
                         "is_climax": flags["is_climax"].to_numpy(),
                         "is_dryup": flags["is_dryup"].to_numpy()})
    g = work.groupby("day")
    out = pd.DataFrame({
        "n_bars_classified": g["classified"].sum().astype(int),
        "n_climax": g["is_climax"].sum().astype(int),
        "n_dryup": g["is_dryup"].sum().astype(int),
    })
    safe_n = out["n_bars_classified"].where(out["n_bars_classified"] > 0)
    out["climax_density"] = out["n_climax"] / safe_n
    out["dryup_density"] = out["n_dryup"] / safe_n
    return out.reset_index().sort_values("day").reset_index(drop=True)


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "volume_climax.md"
    path.write_text(
        f"# {ctx.strategy} — bar-level volume climax/dry-up (in-sample)\n\n"
        f"**{WEAK_ACADEMIC_SUPPORT_LABEL}**\n\n"
        f"Rolling window: {m['volume_climax_window']} bars (trailing, "
        "strictly before each bar)\n"
        f"Climax threshold: z >= {m['volume_climax_z_climax']}; dry-up "
        f"threshold: z <= {m['volume_climax_z_dryup']}\n"
        f"Sessions measured: {m['volume_climax_n_days']:,}\n"
        f"Mean climax density (bars flagged / bars classified): "
        f"{m['volume_climax_climax_density_mean']:.4f}\n"
        f"Mean dry-up density: {m['volume_climax_dryup_density_mean']:.4f}\n\n"
        "## What is measured\n\n"
        "A trailing rolling z-score of each bar's own volume against the "
        f"{m['volume_climax_window']} bars STRICTLY BEFORE it (never "
        "including the bar's own volume in its own mean/std). CLIMAX flags "
        "an anomalously high bar; DRY-UP flags an anomalously low one. The "
        "window crosses session boundaries deliberately (the same choice "
        "`analyses/_realized.py`'s Lee-Mykland jump test makes for its own "
        "local window), so the first bars of every session are still "
        "scored.\n\n"
        "## The thresholds are this module's own choice\n\n"
        "Wyckoff's writings describe a volume climax QUALITATIVELY, with "
        "no published numeric z-score threshold. `Z_CLIMAX` (2.0) and "
        "`Z_DRYUP` (-1.0) are conventional outlier cutoffs this module "
        "adopts for lack of a published number, stated here rather than "
        "left implicit.\n\n"
        f"## Caveats\n\n- {SESSION_CAVEAT}.\n- {VOLUME_CAVEAT}.\n\n"
        "## Method source, and its limits\n\n"
        "Richard D. Wyckoff's volume-climax tradition, as documented by "
        "Wyckoff Analytics, https://www.wyckoffanalytics.com/wyckoff-method/ "
        "(fetched 2026-09-01) — a commercial training-organization page, "
        "**not a peer-reviewed academic publication**. We found no "
        "peer-reviewed empirical study validating a volume-climax trading "
        f"edge. **{WEAK_ACADEMIC_SUPPORT_LABEL}**\n\n"
        "## No verdict\n\n`verdicts` is `[]`. No climax/dry-up edge "
        "threshold is pre-registered for this capability.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "volume_climax note"}


@register("volume_climax", category="condition", stage="conditions",
          description="a TRAILING rolling z-score of each 1-minute bar's "
                      "own volume against the ROLLING_WINDOW_BARS (30) "
                      "bars STRICTLY BEFORE it -- shifted so the bar's own "
                      "volume never enters its own mean/std -- flagging "
                      "CLIMAX (z >= 2.0) and DRY-UP (z <= -1.0) bars. "
                      "Thresholds are this module's own choice: Wyckoff's "
                      "writings carry no published numeric threshold. "
                      "Published as a per-session table (bars classified, "
                      "climax/dry-up counts and densities), a z-score "
                      "histogram, and the PRIOR session's climax and "
                      "dry-up densities each binned (quintiles) against "
                      "mean pnl_R. weak academic support (Wyckoff "
                      "tradition): cites Richard D. Wyckoff's "
                      "volume-climax tradition as documented by Wyckoff "
                      "Analytics (a commercial training organization, not "
                      "a peer-reviewed publication) -- no peer-reviewed "
                      "empirical study validating this edge was found. "
                      "Session boundaries are chiruta/engine/data.py "
                      "(09:30-15:59 ET), applied to 1Min bars only; CFD "
                      "quoting is near-24h, so open/close here are the "
                      "SESSION's, not the day's. Volume is a "
                      "broker-quoted series -- on CFD feeds it may be "
                      "a tick count, not "
                      "contracts. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    ordered = frame.sort_values("caldt").reset_index(drop=True)

    z = rolling_volume_zscore(ordered["volume"], ROLLING_WINDOW_BARS)
    flags = climax_dryup_flags(z, Z_CLIMAX, Z_DRYUP)
    session = session_climax_summary(ordered["day"], z, flags)
    session = session.set_index("day").sort_index()
    session["climax_density_prev"] = session["climax_density"].shift(1)
    session["dryup_density_prev"] = session["dryup_density"].shift(1)

    condition = pd.DataFrame({
        "day": session.index,
        "climax_density_prev": session["climax_density_prev"].to_numpy(),
        "dryup_density_prev": session["dryup_density_prev"].to_numpy()})
    trades = run_backtest_trades(ctx)
    trades = (trades.merge(condition, left_on="Date", right_on="day",
                           how="left").drop(columns="day"))

    out_dir = condition_out_dir(ctx, "volume_climax")
    metrics = {
        "volume_climax_window": ROLLING_WINDOW_BARS,
        "volume_climax_z_climax": Z_CLIMAX,
        "volume_climax_z_dryup": Z_DRYUP,
        "volume_climax_n_days": int(len(session)),
        "volume_climax_n_bars_classified": int(z.notna().sum()),
        "volume_climax_n_climax_bars_total": int(flags["is_climax"].sum()),
        "volume_climax_n_dryup_bars_total": int(flags["is_dryup"].sum()),
        "volume_climax_climax_density_mean": float(
            session["climax_density"].mean()),
        "volume_climax_dryup_density_mean": float(
            session["dryup_density"].mean()),
        "volume_climax_n_trades": int(len(trades)),
        "volume_climax_academic_support_label": WEAK_ACADEMIC_SUPPORT_LABEL,
    }

    artifacts = []
    for col, prefix, title_word, filename in (
            ("climax_density_prev", "volume_climax_climax_", "climax",
             "01_climax_density_quintiles.png"),
            ("dryup_density_prev", "volume_climax_dryup_", "dry-up",
             "02_dryup_density_quintiles.png")):
        title = (f"Mean pnl_R by prior-session {title_word} density "
                f"quintile — {ctx.strategy}")
        agg, path = bin_and_plot(
            trades, col, out_dir,
            f"Prior-session {title_word} density quintile", 5,
            filename=filename, title=title)
        metrics.update(bin_metrics(agg, prefix=prefix))
        artifacts.append({"type": "plot", "uri": Path(path).as_posix(),
                          "label": title})

    sessions_csv = out_dir / "volume_climax_sessions.csv"
    session.reset_index().to_csv(sessions_csv, index=False,
                                 float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": sessions_csv.as_posix(),
         "label": "per-session climax/dry-up density table"},
        _note(out_dir, ctx, metrics),
        {"type": "plot",
         "uri": Path(histogram(
             z.dropna(),
             f"Bar volume z-score (trailing {ROLLING_WINDOW_BARS}-bar "
             f"window) — {ctx.strategy} (IS)",
             "z-score", out_dir / "00_zscore_histogram.png",
             color="#8e44ad")).as_posix(),
         "label": "bar volume z-score distribution"},
    ] + artifacts
    return build_condition_result(ctx, "volume_climax", out_dir, metrics,
                                  artifacts, started_at)
