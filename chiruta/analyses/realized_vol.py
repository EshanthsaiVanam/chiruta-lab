"""realized_vol capability: the minute-bar variance panel built from data
every frame already carries.

THE GAP THIS CLOSES. `seasonality.py`/`volatility.py`/`trend.py` cover static
condition-bucket slices, with no intraday time-of-day breakdown, and there
was no reusable realized-volatility or microstructure feature beyond ATR.

WHAT IT COMPUTES, AND WHY EACH PIECE IS HERE.
  * REALIZED VARIANCE at a declared sampling interval, from the 390 one-minute
    bars `chiruta.engine.data.prepare_data` already puts on every frame.
    `chiruta/analyses/volatility.py`'s `realized_vol` column is a 5-day
    rolling standard deviation of daily closes — six numbers per
    observation. This is 78.
  * THE VOLATILITY SIGNATURE PLOT, which is how the sampling interval is
    CHECKED rather than assumed. Whatever shape the run in hand measures —
    textbook decay, flat, or the reverse — is reported as measured.
  * REALIZED SEMIVARIANCE, splitting the day's variance into the part made by
    down-ticks and the part made by up-ticks.
  * THE OVERNIGHT/INTRADAY SPLIT, which says what fraction of the instrument's
    variance is made while the exchange is closed — a fraction no intraday
    strategy can trade and every intraday strategy is exposed to.
  * VOL-OF-VOL and the TIME-OF-DAY profile.

METHOD SOURCES.
  * Torben G. Andersen, Tim Bollerslev, Francis X. Diebold & Paul Labys, "The
    Distribution of Realized Exchange Rate Volatility", JASA 96(453), 2001,
    42-55, and "Modeling and Forecasting Realized Volatility", Econometrica
    71(2), 2003, 579-625 — realized variance and the signature plot.
  * Ole E. Barndorff-Nielsen, Silja Kinnebrock & Neil Shephard, "Measuring
    Downside Risk: Realised Semivariance", in *Volatility and Time Series
    Econometrics: Essays in Honor of Robert F. Engle* (OUP, 2010).
  * Torben G. Andersen & Tim Bollerslev, "Intraday Periodicity and Volatility
    Persistence in Financial Markets", Journal of Empirical Finance 4(2-3),
    1997, 115-158 — the intraday U-shape.

THE SAMPLING INTERVAL IS CHECKED, NOT ASSUMED. The textbook reason
to sample at five minutes is that microstructure noise inflates
higher-frequency realized variance, so the signature plot decays as the
interval widens and five minutes is where it flattens. Not every instrument
shows that decay: a liquid one can show a flat signature, or one-minute mean
RV slightly BELOW five-minute mean RV with a NEGATIVE implied noise-variance
point estimate. The served note describes whatever the run in hand measured.

WHY, AND THE MECHANISM IS NOT THE TEMPTING ONE. It is tempting to say the
bars are "already one-minute AGGREGATES", so the noise has been "averaged
away" before this capability sees anything. THAT IS WRONG.
`chiruta.engine.data.AlpacaProvider.fetch_bars` passes the vendor's OHLCV
through unchanged, and a one-minute bar's `close` is the LAST TRADE PRINT of
that minute — one trade, carrying exactly the noise one trade carries. No
averaging happens anywhere on this path.

What actually decides the shape is an identity: summing k consecutive fine
returns and squaring gives their squares plus twice their within-block
cross-products, so RV(coarse) − RV(fine) is exactly twice the sum of those
cross-products, and the ordering across the grid is decided by intraday return
AUTOCOVARIANCE. What the SIGN of that autocovariance shows is an ABSENCE OF A
SIGNATURE and not an identification of the noise. An OBSERVED autocovariance
is the efficient price's own plus the noise term, and one number CANNOT
SEPARATE two components: a positive efficient autocovariance offsets a
negative bounce, so a positive observed value is consistent with material
noise. Bid-ask bounce produces a strongly NEGATIVE first-order
autocorrelation and would push fine-grid RV ABOVE coarse-grid RV; the run's
own rho(1) and signature are served so a reader can see whether either shows
it. How large a one-tick Roll (1984) bounce is against a one-minute return
depends on the instrument's tick size and price level, which is one more
reason the run measures it rather than assuming it.

The five-minute interval is therefore adopted here for COMPARABILITY (it is
the interval the cited literature is stated at). Whether a given frame
exhibits the bias it protects against is read from the signature table, an
artifact of every run, so a reader can check that rather than believe it.

WHAT IS NOT CLAIMED. A quantitative reconstruction of every point on the
signature curve from the measured autocovariances is NOT claimed: mean RV is
dominated by a small tail of sessions, so wobbles at the intermediate grids
can sit inside the sampling noise of a tail-dominated mean rather than
describe structure. The identity above stands.

WHAT THE MEAN SIGNATURE DOES NOT SHOW. The MEAN and MEDIAN columns can
disagree, the median typically falling as the interval widens. That is the
estimator's own sampling error, not a property of the volatility: at
one-minute sampling each day's RV averages 390 returns and at whole-session
sampling it is a single squared return, so the coarse estimates are dominated
by a few large days. Both columns are in the served table for that reason.

NO VERDICT. `verdicts` is `[]`. No realized-volatility, overnight-share or
vol-of-vol threshold is pre-registered, and inventing one to have something
to judge would be a gate nobody chose. Every number here is reported; none
is graded.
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
from ._conditions import (build_condition_result, condition_out_dir,  # noqa: E402
                          now_iso)

#: Time-of-day bin width for the U-shape chart, in minutes. 30 divides the
#: 390-minute session exactly (13 bins), so no bin is a stub.
PROFILE_MINUTES = 30
#: Rolling window for vol-of-vol, in trading days (one month).
VOLVOL_WINDOW = 22


def in_sample_frame(ctx: Context) -> pd.DataFrame:
    """The frame sliced to `day < is_end`, refusing an empty result.

    Every capability in this family is registered `stage="conditions"`, which
    `chiruta.engine.guards.IS_ONLY_STAGES` declares IS-only. The slice is
    done here rather than trusted to the gate for the reason
    `chiruta/analyses/drawdown.py`
    gives: the gate checks the requested window, and a capability that reads
    `ctx.frame` directly would sail past it.
    """
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy} before is_end "
            f"{is_end.date()}")
    return frame


def _signature_chart(sig: pd.DataFrame, path: Path, strategy: str) -> str:
    """Mean and median RV against sampling interval, in annualized vol points.

    Drawn directly rather than through `chiruta.engine.plots`: no primitive
    draws two series on a log-scaled x axis, and adding one would change the
    hash-frozen engine. Several other analyses modules already draw directly.
    """
    fig, ax = plt.subplots(figsize=(10, 5.5))
    mean_pct = R.annualized_vol_pct(sig["mean_rv"])
    median_pct = R.annualized_vol_pct(sig["median_rv"])
    ax.plot(sig["minutes"], mean_pct, "o-", color="#2471a3", linewidth=1.4,
            label="mean RV (annualized vol %)")
    ax.plot(sig["minutes"], median_pct, "s--", color="#b9770e", linewidth=1.2,
            label="median RV (annualized vol %)")
    ax.axvline(R.DEFAULT_SAMPLING_MINUTES, color="#c0392b", linewidth=1.0,
               linestyle=":")
    ax.annotate(f"{R.DEFAULT_SAMPLING_MINUTES}-minute sampling (chosen)",
                xy=(R.DEFAULT_SAMPLING_MINUTES, float(mean_pct.max())),
                xytext=(6, -12), textcoords="offset points",
                fontsize=8, color="#c0392b")
    ax.set_xscale("log")
    ax.set_xticks(list(sig["minutes"]))
    ax.set_xticklabels([str(m) for m in sig["minutes"]], fontsize=7)
    ax.minorticks_off()
    ax.set_title(f"Volatility signature — {strategy} "
                 f"({int(sig['n_days'].iloc[0]):,} full sessions, IS)")
    ax.set_xlabel("sampling interval (minutes, log scale)")
    ax.set_ylabel("annualized volatility (%)")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _series_chart(rv: pd.Series, path: Path, strategy: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(rv.index, R.annualized_vol_pct(rv), color="#2471a3", linewidth=0.7)
    ax.set_title(f"Realized volatility — {strategy} "
                 f"({R.DEFAULT_SAMPLING_MINUTES}-minute sampling, IS)")
    ax.set_ylabel("annualized volatility (%)")
    ax.set_xlabel("date")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.margins(x=0.01)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _split_chart(overnight_var: float, intraday_var: float, by_year: pd.DataFrame,
                 path: Path, strategy: str) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5),
                                   gridspec_kw={"width_ratios": [1, 2.2]})
    total = overnight_var + intraday_var
    shares = [overnight_var / total * 100.0, intraday_var / total * 100.0]
    ax1.bar(["overnight", "intraday"], shares,
            color=["#8e44ad", "#2471a3"], edgecolor="black", linewidth=0.4)
    for i, v in enumerate(shares):
        ax1.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax1.set_ylabel("share of total daily variance (%)")
    ax1.set_title("whole sample")
    ax1.grid(axis="y", alpha=0.25, linewidth=0.5)

    ax2.bar(by_year.index.astype(str), by_year["overnight_share_pct"],
            color="#8e44ad", edgecolor="black", linewidth=0.4)
    ax2.set_title("overnight share by calendar year")
    ax2.set_ylabel("overnight share (%)")
    ax2.tick_params(axis="x", rotation=45, labelsize=8)
    ax2.grid(axis="y", alpha=0.25, linewidth=0.5)
    fig.suptitle(f"Overnight vs intraday variance — {strategy} (IS)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _volvol_chart(volvol: pd.Series, path: Path, strategy: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 4.0))
    ax.plot(volvol.index, volvol, color="#c0392b", linewidth=0.8)
    ax.set_title(f"Vol-of-vol — {strategy} ({VOLVOL_WINDOW}-day rolling std of "
                 f"daily log changes in realized volatility, annualized, IS)")
    ax.set_ylabel("annualized vol-of-vol")
    ax.set_xlabel("date")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.margins(x=0.01)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _profile_chart(profile: pd.DataFrame, path: Path, strategy: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(profile["bin_start"], profile["variance_share_pct"],
           color="#2471a3", edgecolor="black", linewidth=0.4, alpha=0.85,
           label="share of intraday variance (%)")
    ax.set_ylabel("share of intraday variance (%)")
    ax.set_xlabel(f"{PROFILE_MINUTES}-minute bin (session start)")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    twin = ax.twinx()
    twin.plot(profile["bin_start"], profile["mean_ret_bp"], "o-",
              color="#c0392b", linewidth=1.2, markersize=4,
              label="mean return (bp)")
    twin.axhline(0, color="black", linewidth=0.8)
    twin.set_ylabel("mean return (basis points)")
    lines = ax.get_legend_handles_labels()
    lines2 = twin.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], fontsize=8,
              loc="upper center")
    ax.set_title(f"Time-of-day profile — {strategy} "
                 f"({PROFILE_MINUTES}-minute bins, IS)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


#: The band around 1.0 within which RV(1-minute)/RV(5-minute) is READ AS FLAT
#: by the served note, and the band around 0 within which the one-minute return
#: autocorrelation is read as indistinguishable from zero. These choose WHICH
#: SENTENCE is served and grade nothing: `verdicts` is still `[]`, no threshold
#: is pre-registered, and both measured numbers are printed with their signs
#: whichever branch is taken. They exist so the note has a third, honest branch
#: instead of forcing every run into "decays" or "does not decay".
SIGNATURE_FLAT_BAND = 0.05
AUTOCORR_ZERO_BAND = 0.005


def _signature_reading(m: dict, sig: pd.DataFrame) -> list[str]:
    """The paragraphs of the sampling section that DEPEND ON THIS RUN.

    Every sentence here is generated from `m` and `sig`. Nothing in it may be
    written as a standing fact about the instrument the author happened to run:
    the same module is pointed at other frames, and a frame with a decaying
    signature or a negative one-minute autocorrelation must be described as
    what it is.
    """
    ratio = float(m["rv_1min_over_5min"])
    rho = float(m["rv_1min_autocorr"])
    noise = float(m["rv_implied_noise_variance"])
    noise_line = (
        f"{noise:.3e} per return"
        + ("  — a NEGATIVE point estimate, i.e. not distinguishable from "
           "zero" if noise <= 0 else ""))

    if ratio > 1.0 + SIGNATURE_FLAT_BAND:
        shape = (
            "**On this run's data it DOES decay, in the textbook direction.** The "
            "measured ratio of one-minute to five-minute mean realized "
            f"variance is {ratio:.4f} — the fine grid sits "
            f"{(ratio - 1.0) * 100.0:.1f}% ABOVE the five-minute grid, which "
            "is the inflation five-minute sampling exists to avoid — and "
            "the noise variance implied by the difference between the finest "
            f"and coarsest grids is {noise_line}.")
        adopted = (
            "Five minutes is used here for **comparability** — it is the "
            "interval the cited literature is stated at — **and** because "
            "this run's data shows the fine-grid inflation that interval guards "
            "against. One minute would NOT have given the same answer on this "
            "frame.")
    elif ratio < 1.0 - SIGNATURE_FLAT_BAND:
        shape = (
            "**On this run's data it runs the other way.** The measured ratio of "
            "one-minute to five-minute mean realized variance is "
            f"{ratio:.4f} — the fine grid sits "
            f"{(1.0 - ratio) * 100.0:.1f}% BELOW the five-minute grid, which "
            "is neither the textbook decay nor a flat signature — and the "
            "noise variance implied by the difference between the finest and "
            f"coarsest grids is {noise_line}.")
        adopted = (
            "Five minutes is used here for **comparability** — it is the "
            "interval the cited literature is stated at — and **not** "
            "because this run's data exhibits the bias it guards against: the fine "
            "grid sits below the coarse one, not above it.")
    else:
        shape = (
            "**On this run's data it does not decay.** The measured ratio of "
            "one-minute to five-minute mean realized variance is "
            f"{ratio:.4f}, inside the ±{SIGNATURE_FLAT_BAND:.0%} band "
            "this note reads as flat, and the noise variance implied by the "
            "difference between the finest and coarsest grids is "
            f"{noise_line}.")
        adopted = (
            "Five minutes is therefore used for **comparability** — it is "
            "the interval the cited literature is stated at — and **not** "
            "because this run's data exhibits the bias it guards against. One "
            "minute would have given a nearly identical answer.")

    evidence = (
        "What the **sign** of that autocovariance shows is an **absence of a "
        "signature**, not an identification of the noise: an OBSERVED "
        "autocovariance is the efficient price's own plus the noise term, and "
        "one number **cannot separate** the two. The measured within-session "
        f"one-minute return autocorrelation is **{rho:+.4f}**. Bid-ask bounce "
        "(Roll 1984) produces a strongly NEGATIVE first-order autocorrelation "
        "and would push fine-grid realized variance ABOVE the coarse grid; ")
    if rho > AUTOCORR_ZERO_BAND:
        evidence += ("the sign here is POSITIVE, so bounce is not what this "
                     "grid is showing.")
    elif rho < -AUTOCORR_ZERO_BAND:
        evidence += ("the sign here is NEGATIVE, so this instrument may carry "
                     "some — read the signature table before trusting "
                     "the fine grids.")
    else:
        evidence += (f"the measured value is inside the "
                     f"±{AUTOCORR_ZERO_BAND:.4f} band this note reads as "
                     "INDISTINGUISHABLE FROM ZERO, so its sign is not "
                     "evidence either way and the signature table is the only "
                     "thing to read here.")

    fine = sig[sig["minutes"] == int(sig["minutes"].min())]
    coarse = sig[sig["minutes"] == int(sig["minutes"].max())]
    median_falls = (float(coarse["median_rv"].iloc[0])
                    < float(fine["median_rv"].iloc[0]))
    lo = float(sig["mean_rv"].min())
    mean_span = float(sig["mean_rv"].max()) / lo if lo > 0 else float("nan")
    columns = (
        "Across the grid the **mean** column spans a factor of "
        f"{mean_span:.4f} and the **median** column "
        + ("FALLS as the interval widens" if median_falls
           else "does NOT fall as the interval widens")
        + ". Where the two columns disagree that is the estimator's own "
          "sampling error, not a property of the volatility — at "
          "one-minute sampling each session averages 390 returns and at "
          "whole-session sampling it is one squared return, so the coarse "
          "estimates are dominated by a few large days. Both columns are in "
          "the table for that reason.")

    return [
        shape,
        "",
        "**The mechanism is an identity, not a property of how the bars were "
        "built.** Summing k consecutive fine returns and squaring gives their "
        "squares plus twice their within-block cross-products, so "
        "`RV(coarse) - RV(fine)` is exactly twice the sum of those "
        "cross-products: the ordering across the sampling grid is decided by "
        "intraday return **autocovariance** and by nothing else. There is no "
        "averaging step on the data path to appeal to — a one-minute "
        "bar's close is the **last trade print** of that minute, one trade, "
        "and `chiruta.engine.data.AlpacaProvider.fetch_bars` passes the "
        "vendor's OHLCV "
        "through unchanged.",
        "",
        evidence,
        "",
        adopted + " `signature.csv` is written on every run so this paragraph "
                  "can be checked rather than believed.",
        "",
        columns,
    ]


def _note(out_dir: Path, ctx: Context, m: dict, sig: pd.DataFrame) -> dict:
    path = Path(out_dir) / "realized_vol.md"
    lines = [
        f"# {ctx.strategy} — realized volatility (in-sample)",
        "",
        f"Sampling interval        : {m['rv_sampling_minutes']} minutes "
        f"({int(390 / m['rv_sampling_minutes'])} returns per full session)",
        f"Sessions measured        : {m['rv_n_days']:,} "
        f"({m['rv_n_days_partial']:,} of them partial)",
        f"Mean realized volatility : {m['rv_mean_ann_vol_pct']:.2f}% "
        f"annualized",
        f"Median realized vol      : {m['rv_median_ann_vol_pct']:.2f}% "
        f"annualized",
        f"Downside share of RV     : {m['rv_downside_share_pct']:.2f}% "
        f"(realized semivariance, mean across sessions)",
        f"Overnight share of var   : {m['rv_overnight_share_pct']:.2f}% "
        f"of total daily variance",
        f"Vol-of-vol (mean)        : {m['rv_volvol_mean']:.3f}",
        "",
        "## The sampling interval, and why it is 5 minutes here",
        "",
        "The textbook reason to sample realized variance at five minutes is "
        "that microstructure noise inflates higher-frequency estimates, so "
        "the **volatility signature plot** (Andersen, Bollerslev, Diebold & "
        "Labys) decays as the sampling interval widens and five minutes is "
        "where it flattens.",
        "",
        *_signature_reading(m, sig),
        "",
        "## What the overnight split does and does not say",
        "",
        f"{m['rv_overnight_share_pct']:.2f}% of this instrument's total daily "
        "variance is made between the close and the next open. An intraday "
        "strategy cannot trade that variance and is exposed to none of it "
        "while flat — but a strategy holding overnight is exposed to all of "
        "it, and no capability in this repository models an overnight hold "
        "(the engine is flat at the close by construction).",
        "",
        "The overnight return is measured from the RTH minute grid: "
        "`log(first bar's open / previous session's last bar's close)`. It is "
        "NOT the vendor's daily bar, which may span a different session.",
        "",
        "## Definitions chosen rather than inherited",
        "",
        "**Vol-of-vol** here is the rolling standard deviation of daily LOG "
        f"changes in realized VOLATILITY over {VOLVOL_WINDOW} trading days, "
        "annualized. There is no canonical daily vol-of-vol: the options "
        "literature reads it off the volatility surface, which this "
        "repository has no data for. This is the realized analogue and must "
        "not be read as the option-implied quantity that shares its name.",
        "",
        "**The session price path** starts at the first bar's OPEN and "
        "continues through every bar's CLOSE, so the opening minute's own "
        "move is inside the realized variance and the overnight gap is "
        "outside it.",
        "",
        "All windows are IN-SAMPLE: the frame is sliced `day < is_end` and "
        "nothing here reads a bar at or past it. This capability emits **no "
        "verdict** — no realized-volatility, overnight-share or vol-of-vol "
        "threshold is pre-registered, and inventing one to "
        "have something to grade is exactly what this repository refuses to "
        "do.",
        "",
        "## Volatility signature (mean RV by sampling interval)",
        "",
        "| minutes | returns/day | mean RV | median RV | ann. vol % | "
        "vs 5-min |",
        "|---|---|---|---|---|---|",
    ]
    for _i, row in sig.iterrows():
        lines.append(
            f"| {int(row['minutes'])} | {int(row['n_returns_per_day'])} | "
            f"{row['mean_rv']:.3e} | {row['median_rv']:.3e} | "
            f"{row['ann_vol_pct']:.3f} | {row['rv_over_5min']:.4f} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "realized volatility note"}


@register("realized_vol", category="condition", stage="conditions",
          description="in-sample realized variance from the 1-minute frame at "
                      "a declared sampling interval: the volatility signature "
                      "plot the interval was chosen from, realized "
                      "semivariance, the overnight/intraday variance split, "
                      "vol-of-vol and the time-of-day profile. The sampling "
                      "interval is 5 minutes for COMPARABILITY with the cited "
                      "literature; whether this frame actually shows the "
                      "microstructure inflation that interval guards against "
                      "is MEASURED on every run — the signature table, the "
                      "one-minute/five-minute ratio and the sign of the "
                      "one-minute return autocorrelation are served with the "
                      "result, and the note's language branches on them "
                      "rather than restating an earlier run. Emits no "
                      "verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    minutes = R.DEFAULT_SAMPLING_MINUTES

    rv = R.realized_variance(frame, minutes)
    semi = R.realized_semivariance(frame, minutes)
    ohlc = R.session_ohlc(frame)
    overnight = R.overnight_log_return(ohlc)
    volvol = R.vol_of_vol(rv, VOLVOL_WINDOW)
    sig = R.volatility_signature(frame)
    profile = R.time_of_day_profile(frame, PROFILE_MINUTES)

    rv_1 = float(sig.loc[sig["minutes"] == 1, "mean_rv"].iloc[0])
    rv_coarse = float(sig.loc[sig["minutes"] == R.SESSION_MINUTES,
                              "mean_rv"].iloc[0])
    # Under the standard iid-noise model RV_m carries 2 * n_m * var(u), so the
    # difference between the finest and coarsest grids identifies var(u). A
    # NEGATIVE estimate means the data shows no such inflation, which is a
    # result and not an error — it is reported with its sign.
    n_fine = int(sig.loc[sig["minutes"] == 1, "n_returns_per_day"].iloc[0])
    implied_noise = (rv_1 - rv_coarse) / (2.0 * (n_fine - 1))
    # The sign that decides the signature's shape. Bid-ask bounce (Roll 1984)
    # makes this strongly NEGATIVE; a positive value is direct evidence the
    # fine grid carries no such noise. Measured, never assumed, so the served
    # sentence is about the instrument in hand rather than about any
    # other dataset.
    autocorr_1min = R.within_session_autocorr(frame, 1)

    overnight_var = float(np.nanmean(overnight ** 2))
    intraday_var = float(rv.mean())
    year = pd.Series(rv.index.year, index=rv.index)
    by_year = pd.DataFrame({
        "overnight_var": (overnight ** 2).groupby(year).mean(),
        "intraday_var": rv.groupby(year).mean()})
    by_year["overnight_share_pct"] = (
        by_year["overnight_var"]
        / (by_year["overnight_var"] + by_year["intraday_var"]) * 100.0)

    downside_share = float((semi["rs_neg"] / rv.where(rv > 0)).mean() * 100.0)

    metrics = {
        "rv_sampling_minutes": int(minutes),
        "rv_n_days": int(len(rv)),
        "rv_n_days_partial": int(sig.attrs["n_days_excluded"]),
        "rv_mean": float(rv.mean()),
        "rv_median": float(rv.median()),
        "rv_mean_ann_vol_pct": float(R.annualized_vol_pct(rv.mean())),
        "rv_median_ann_vol_pct": float(R.annualized_vol_pct(rv.median())),
        "rv_max_ann_vol_pct": float(R.annualized_vol_pct(rv.max())),
        "rv_max_date": str(rv.idxmax().date()),
        "rv_1min_over_5min": float(rv_1 / float(
            sig.loc[sig["minutes"] == minutes, "mean_rv"].iloc[0])),
        "rv_implied_noise_variance": float(implied_noise),
        "rv_1min_autocorr": float(autocorr_1min),
        "rv_downside_share_pct": downside_share,
        "rv_semivar_neg_mean": float(semi["rs_neg"].mean()),
        "rv_semivar_pos_mean": float(semi["rs_pos"].mean()),
        "rv_overnight_var_mean": overnight_var,
        "rv_intraday_var_mean": intraday_var,
        "rv_overnight_share_pct": float(
            overnight_var / (overnight_var + intraday_var) * 100.0),
        "rv_volvol_mean": float(volvol.mean()),
        "rv_volvol_max": float(volvol.max()),
        "rv_first_bin_variance_share_pct": float(
            profile["variance_share_pct"].iloc[0]),
        "rv_last_bin_variance_share_pct": float(
            profile["variance_share_pct"].iloc[-1]),
        "rv_quietest_bin": str(
            profile.loc[profile["variance_share_pct"].idxmin(), "bin_start"]),
    }

    out_dir = condition_out_dir(ctx, "realized_vol")
    daily = pd.DataFrame({
        "day": rv.index, "rv": rv.to_numpy(),
        "rs_neg": semi["rs_neg"].to_numpy(), "rs_pos": semi["rs_pos"].to_numpy(),
        "overnight_ret": overnight.reindex(rv.index).to_numpy(),
        "volvol": volvol.reindex(rv.index).to_numpy(),
        "ann_vol_pct": R.annualized_vol_pct(rv).to_numpy(),
    })
    daily_csv = out_dir / "daily_realized.csv"
    daily.to_csv(daily_csv, index=False, float_format="%.17g")
    sig_csv = out_dir / "signature.csv"
    sig.to_csv(sig_csv, index=False, float_format="%.17g")
    profile_csv = out_dir / "time_of_day.csv"
    profile.to_csv(profile_csv, index=False, float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": daily_csv.as_posix(),
         "label": "daily realized variance panel"},
        {"type": "csv", "uri": sig_csv.as_posix(),
         "label": "volatility signature"},
        {"type": "csv", "uri": profile_csv.as_posix(),
         "label": "time-of-day profile"},
        _note(out_dir, ctx, metrics, sig),
        {"type": "plot",
         "uri": _signature_chart(sig, out_dir / "01_signature.png",
                                 ctx.strategy),
         "label": "volatility signature plot"},
        {"type": "plot",
         "uri": _series_chart(rv, out_dir / "02_realized_vol.png",
                              ctx.strategy),
         "label": "realized volatility series"},
        {"type": "plot",
         "uri": Path(histogram(
             (semi["rs_neg"] / rv.where(rv > 0)).dropna() * 100.0,
             f"Downside share of realized variance — {ctx.strategy} "
             f"(realized semivariance, {minutes}-minute sampling, IS)",
             "RS-minus as % of RV", out_dir / "03_downside_share.png",
             color="#8e44ad")).as_posix(),
         "label": "downside share of realized variance"},
        {"type": "plot",
         "uri": _split_chart(overnight_var, intraday_var, by_year,
                             out_dir / "04_overnight_split.png", ctx.strategy),
         "label": "overnight vs intraday variance"},
        {"type": "plot",
         "uri": _volvol_chart(volvol.dropna(), out_dir / "05_volvol.png",
                              ctx.strategy),
         "label": "vol-of-vol"},
        {"type": "plot",
         "uri": _profile_chart(profile, out_dir / "06_time_of_day.png",
                               ctx.strategy),
         "label": "time-of-day profile"},
    ]
    return build_condition_result(ctx, "realized_vol", out_dir, metrics,
                                  artifacts, started_at)
