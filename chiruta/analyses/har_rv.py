"""har_rv capability: a HAR-RV forecast and the honest out-of-sample QLIKE
comparison against a random walk.

THE GAP THIS CLOSES. Signal-decay curves are absent and regime analysis is
partial; otherwise no capability in this repository forecasts anything. Every existing analysis
describes what happened; this one makes a prediction and then reports whether
it was any good against a benchmark a reader could have used for free.

METHOD SOURCES.
  * Fulvio Corsi, "A Simple Approximate Long-Memory Model of Realized
    Volatility", Journal of Financial Econometrics 7(2), 2009, 174-196.
  * Andrew J. Patton, "Volatility Forecast Comparison Using Imperfect
    Volatility Proxies", Journal of Econometrics 160(1), 2011, 246-256 —
    QLIKE, one of the two loss functions that rank volatility forecasts
    consistently when the target is a noisy proxy, which realized variance is.
  * Francis X. Diebold & Roberto S. Mariano, JBES 13(3), 1995, 253-263, with
    the HAC variance of Whitney K. Newey & Kenneth D. West, Econometrica
    55(3), 1987, 703-708.

WHAT "OUT OF SAMPLE" MEANS HERE, AND WHAT IT DOES NOT. The expanding-window
loop lives entirely inside the strategy's IN-SAMPLE window. Its folds are out
of sample with respect to each fit and IN sample with respect to this
repository's IS/OOS split — the identical distinction
`chiruta/analyses/walk_forward.py` draws for its own folds, and for the same reason. NOTHING
HERE IS A SECOND OOS RESULT and nothing here reads a bar at or past `is_end`.

THE RESULT IS REPORTED WHICHEVER WAY IT COMES OUT. The random walk — tomorrow's
realized variance equals today's — is a hard benchmark, because realized
variance is extremely persistent. This capability was written on the assumption
that HAR may lose to it. If it does, the served note's first line says so in
those words, the metric `har_beats_rw` is `false`, and the run's `status` is
still `pass`: the capability ran correctly and produced a negative research
finding, which are two different things and are never conflated here.

TWO REPAIRS THAT ARE COUNTED RATHER THAN HIDDEN.
  (1) The regression is in LEVELS, as Corsi published it, so a fitted HAR can
      forecast a negative variance, which QLIKE cannot take. Such a forecast is
      floored at the smallest positive realized variance in its own training
      window. THE FLOOR CAN ONLY HELP THE MODEL BEING REPAIRED, so the number
      of repairs is a served metric (`har_n_floored`) and appears in the note.
      The random walk never needs it: its forecast is a past realized variance
      and is positive by construction.
  (2) The Diebold-Mariano bandwidth is a judgement — the conventional
      floor(4*(T/100)^(2/9)) — and the statistic is read as a normal deviate.
      Both are approximations and the note names them as approximations.

NO VERDICT. `verdicts` is `[]`. No QLIKE ratio or Diebold-Mariano threshold is
pre-registered. Emitting "PASS: HAR beat the benchmark" against
a hurdle invented at the moment of reporting is precisely the move this
repository exists to refuse.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import Context, register  # noqa: E402
from . import _harrv as HAR  # noqa: E402
from . import _realized as R  # noqa: E402
from ._conditions import (build_condition_result, condition_out_dir,  # noqa: E402
                          now_iso)
from .realized_vol import in_sample_frame  # noqa: E402

#: Observations in the first training window. One trading year, which is the
#: smallest window that contains a plausible range of volatility regimes and
#: still leaves most of a typical IS window as out-of-fold evaluation.
MIN_TRAIN = 250


def _forecast_chart(out: pd.DataFrame, path: Path, strategy: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    days = pd.to_datetime(out["forecast_for"])
    ax.plot(days, R.annualized_vol_pct(out["actual"]), color="#666666",
            linewidth=0.6, label="realized (annualized vol %)")
    ax.plot(days, R.annualized_vol_pct(out["har"]), color="#2471a3",
            linewidth=0.9, label="HAR-RV forecast")
    ax.plot(days, R.annualized_vol_pct(out["rw"]), color="#c0392b",
            linewidth=0.6, alpha=0.7, label="random-walk benchmark")
    ax.set_title(f"One-step realized-volatility forecasts — {strategy} "
                 f"(expanding window, out of fold, IS)")
    ax.set_ylabel("annualized volatility (%)")
    ax.set_xlabel("date")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(fontsize=8)
    ax.margins(x=0.01)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _cumulative_loss_chart(out: pd.DataFrame, d: np.ndarray, path: Path,
                           strategy: str) -> str:
    """Cumulative QLIKE(HAR) - QLIKE(random walk).

    BELOW ZERO IS HAR WINNING. The sign convention is written on the chart
    itself, because a reader who guesses it backwards reads the finding as its
    opposite — and this chart is the one a reader looks at first.
    """
    fig, ax = plt.subplots(figsize=(11, 4.4))
    days = pd.to_datetime(out["forecast_for"])
    cum = np.cumsum(d)
    ax.fill_between(days, cum, 0, where=cum <= 0, color="#2471a3", alpha=0.35,
                    linewidth=0)
    ax.fill_between(days, cum, 0, where=cum > 0, color="#c0392b", alpha=0.35,
                    linewidth=0)
    ax.plot(days, cum, color="black", linewidth=0.8)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_title(f"Cumulative QLIKE(HAR) - QLIKE(random walk) — {strategy}\n"
                 f"below zero = HAR is losing less; above zero = HAR is worse")
    ax.set_ylabel("cumulative loss difference")
    ax.set_xlabel("date")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.margins(x=0.01)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _coefficient_chart(beta: np.ndarray, path: Path, strategy: str) -> str:
    labels = ["intercept", "daily (t)", "weekly (t-4..t)", "monthly (t-21..t)"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    colors = ["#c0392b" if v < 0 else "#2471a3" for v in beta]
    bars = ax.bar(labels, beta, color=colors, edgecolor="black", linewidth=0.5)
    for rect, v in zip(bars, beta):
        ax.annotate(f"{v:.4g}",
                    xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, 3 if v >= 0 else -12),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_title(f"HAR-RV coefficients on the final training window — "
                 f"{strategy} (IS)")
    ax.set_ylabel("coefficient")
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return Path(path).as_posix()


def _headline(m: dict) -> str:
    """The first line of the note. Written to be unmissable in both
    directions, because a losing forecast is the result this capability is
    most likely to produce and the one most easily buried."""
    ratio = m["har_qlike_ratio"]
    if m["har_beats_rw"]:
        return (f"**HAR-RV beat the random-walk benchmark** on out-of-fold "
                f"QLIKE: {m['har_qlike']:.5f} against {m['har_qlike_rw']:.5f}, "
                f"a ratio of {ratio:.4f} over {m['har_n_forecasts']:,} "
                f"one-step forecasts.")
    return (f"**HAR-RV DID NOT BEAT the random-walk benchmark.** Out-of-fold "
            f"mean QLIKE was {m['har_qlike']:.5f} against the random walk's "
            f"{m['har_qlike_rw']:.5f} — a ratio of {ratio:.4f}, i.e. "
            f"{(ratio - 1) * 100:.2f}% WORSE — over "
            f"{m['har_n_forecasts']:,} one-step forecasts. Tomorrow's realized "
            f"variance equals today's is a hard benchmark and it won here.")


def _dm_line(m: dict) -> str:
    """The Diebold-Mariano line of the note.

    AN ABSENT STATISTIC IS REPORTED AS ABSENT. `_harrv.diebold_mariano`
    returns `(nan, nan, lag)` when the loss differential has no usable
    long-run variance — two forecasts that made literally the same errors
    are not distinguishable at any confidence. NaN compares false against
    every bound, so `p > 0.05` would send that non-result to the `else`
    branch and print "p = nan" under a sentence claiming significance at 5%.
    Finiteness is therefore checked FIRST, and only a finite p is compared
    with 0.05.
    """
    stat = float(m["har_dm_stat"])
    p_value = float(m["har_dm_p_value"])
    lag = m["har_dm_lag"]
    if not (np.isfinite(stat) and np.isfinite(p_value)):
        return ("Diebold-Mariano statistic : UNAVAILABLE (Newey-West lag "
                f"{lag}) — the loss differential has no usable long-run "
                "variance, which is what two forecasts that made the same "
                "errors look like. There is no statistic, and therefore no "
                "significance to report at any level.")
    dm_reading = (
        "the difference is not distinguishable from zero at any conventional "
        "level" if p_value > 0.05 else
        ("the difference is statistically distinguishable from zero at the 5% "
         "level, under the approximations named below"))
    return (f"Diebold-Mariano statistic : {stat:+.4f} "
            f"(p = {p_value:.4f}, Newey-West lag "
            f"{lag}) — NEGATIVE favours HAR; {dm_reading}.")


def _note(out_dir: Path, ctx: Context, m: dict) -> dict:
    path = Path(out_dir) / "har_rv.md"
    path.write_text(
        f"# {ctx.strategy} — HAR-RV forecast vs random walk (in-sample folds)"
        f"\n\n{_headline(m)}\n\n"
        f"{_dm_line(m)}\n"
        f"Forecasts                 : {m['har_n_forecasts']:,}, expanding "
        f"window, first fit on {MIN_TRAIN:,} observations\n"
        f"Floored HAR forecasts     : {m['har_n_floored']:,}\n"
        f"Final coefficients        : intercept {m['har_beta_const']:.6g}, "
        f"daily {m['har_beta_daily']:.4f}, weekly {m['har_beta_weekly']:.4f}, "
        f"monthly {m['har_beta_monthly']:.4f}\n\n"
        "## What 'out of sample' means here\n\n"
        "The expanding-window loop lives **entirely inside the strategy's "
        "in-sample window**. Each fold is out of sample with respect to its "
        "own fit and *in* sample with respect to this repository's IS/OOS "
        "split — the same distinction `chiruta/analyses/walk_forward.py` draws for "
        "its folds. **This is not a second OOS result**, and nothing here "
        "reads a bar at or past `is_end`.\n\n"
        "Fold *i* is fitted on feature rows 0..i-1, whose targets are "
        "realized variances through the fold's `trained_through` date, and "
        "predicts the next day. No fitted parameter has seen the day it "
        "forecasts; a perturbation test asserts it by changing one late day "
        "and requiring every earlier forecast to be bit-identical.\n\n"
        "## The loss function, and why it is not squared error\n\n"
        "QLIKE (Patton 2011) is `a/f - ln(a/f) - 1`. It is scale-free, it is "
        "one of the two losses that rank volatility forecasts **consistently** "
        "when the target is observed through a noisy proxy — and realized "
        "variance is a noisy proxy — and it punishes **under**-forecasting "
        "harder than over-forecasting, which is the mistake that hurts a risk "
        "user. Halving a forecast costs 0.3069; doubling it costs 0.1931.\n\n"
        "## Two repairs, counted rather than hidden\n\n"
        f"1. The regression is in **levels**, as published, so a fitted HAR "
        f"can forecast a negative variance and QLIKE cannot take one. Such a "
        f"forecast is floored at the smallest positive realized variance in "
        f"its own training window. **That floor can only ever help HAR** — the "
        f"random walk never needs it — so the count is reported here: "
        f"{m['har_n_floored']:,} of {m['har_n_forecasts']:,} forecasts "
        f"({m['har_floored_pct']:.2f}%).\n"
        "2. The Diebold-Mariano bandwidth is a **judgement**: the conventional "
        "`floor(4*(T/100)^(2/9))` Newey-West lag, applied to a loss "
        "differential that is strongly serially correlated. The statistic is "
        "then read as a normal deviate. Both are approximations, and the "
        "p-value above should be read as one.\n\n"
        "## No verdict\n\n"
        "`verdicts` is `[]`. No QLIKE ratio or Diebold-Mariano threshold is "
        "pre-registered. Emitting a PASS against a hurdle "
        "invented at the moment of reporting would make the number worse than "
        "useless. The numbers are here; the judgement is the reader's.\n",
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "HAR-RV forecast note"}


@register("har_rv", category="condition", stage="conditions",
          description="HAR-RV one-step realized-variance forecasts (Corsi "
                      "2009) compared out-of-fold against a random-walk "
                      "benchmark on QLIKE (Patton 2011) with a "
                      "Diebold-Mariano test. The folds are inside the "
                      "IS window and are NOT a second OOS result. The "
                      "comparison is served whichever way it comes out, and a "
                      "losing forecast is a 'pass' run with a negative "
                      "finding. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    frame = in_sample_frame(ctx)
    rv = R.realized_variance(frame, R.DEFAULT_SAMPLING_MINUTES)
    rv = rv[rv > 0]
    if len(rv) < MIN_TRAIN + max(HAR.HAR_LAGS) + 2:
        raise ValueError(
            f"{len(rv):,} in-sample sessions with positive realized variance "
            f"is not enough for a HAR fitted on {MIN_TRAIN:,} observations "
            f"with a {max(HAR.HAR_LAGS)}-day lag — widen the in-sample window")

    out = HAR.out_of_sample_forecasts(rv, min_train=MIN_TRAIN)
    losses = HAR.compare_losses(out)
    loss_har = HAR.qlike(out["actual"].to_numpy(), out["har"].to_numpy())
    loss_rw = HAR.qlike(out["actual"].to_numpy(), out["rw"].to_numpy())

    feats = HAR.har_features(rv).dropna()
    beta = HAR.fit_ols(feats[list(HAR.FEATURE_COLUMNS)].to_numpy(),
                       feats["target"].to_numpy())

    metrics = {
        "har_n_forecasts": losses["n_forecasts"],
        "har_min_train": MIN_TRAIN,
        "har_qlike": losses["qlike_har"],
        "har_qlike_rw": losses["qlike_rw"],
        "har_qlike_ratio": losses["qlike_ratio_har_over_rw"],
        "har_beats_rw": losses["har_beats_rw"],
        "har_dm_stat": losses["dm_stat"],
        "har_dm_p_value": losses["dm_p_value"],
        "har_dm_lag": losses["dm_lag"],
        "har_n_floored": losses["n_har_floored"],
        "har_floored_pct": float(losses["n_har_floored"]
                                 / losses["n_forecasts"] * 100.0),
        "har_beta_const": float(beta[0]),
        "har_beta_daily": float(beta[1]),
        "har_beta_weekly": float(beta[2]),
        "har_beta_monthly": float(beta[3]),
        "har_r2_in_sample": float(
            np.corrcoef(feats["target"],
                        beta[0] + feats[list(HAR.FEATURE_COLUMNS)]
                        .to_numpy() @ beta[1:])[0, 1] ** 2),
    }

    out_dir = condition_out_dir(ctx, "har_rv")
    forecasts = out.assign(qlike_har=loss_har, qlike_rw=loss_rw,
                           qlike_diff=loss_har - loss_rw)
    csv = out_dir / "forecasts.csv"
    forecasts.to_csv(csv, index=False, float_format="%.17g")

    artifacts = [
        {"type": "csv", "uri": csv.as_posix(),
         "label": "out-of-fold forecasts and per-day QLIKE"},
        _note(out_dir, ctx, metrics),
        {"type": "plot",
         "uri": _forecast_chart(out, out_dir / "01_forecasts.png",
                                ctx.strategy),
         "label": "forecasts vs realized"},
        {"type": "plot",
         "uri": _cumulative_loss_chart(out, loss_har - loss_rw,
                                       out_dir / "02_cumulative_qlike.png",
                                       ctx.strategy),
         "label": "cumulative QLIKE difference (below zero = HAR winning)"},
        {"type": "plot",
         "uri": _coefficient_chart(beta, out_dir / "03_coefficients.png",
                                   ctx.strategy),
         "label": "HAR coefficients"},
    ]
    return build_condition_result(ctx, "har_rv", out_dir, metrics, artifacts,
                                  started_at)
