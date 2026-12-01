"""var_cvar capability: historical and Cornish-Fisher VaR / CVaR on the daily
R-multiple series, with the expansion's domain of validity checked rather than
assumed.

THE GAP THIS CLOSES. `chiruta/analyses/distribution.py` shows the pnl_R
distribution and its best/worst days; `chiruta/analyses/montecarlo.py`
bootstraps whole paths. What
neither reports is the standard tail statistics a risk conversation is
conducted in: the loss exceeded on 1 day in 20 and 1 day in 100, and the
average loss on the days that are worse than that.

METHOD SOURCES.
  * Historical VaR / CVaR -- the empirical quantile of the loss distribution,
    and the mean of exactly the worst `1 - level` of the probability MASS
    beyond it. On a discrete sample that mass is `n(1 - level)` observations'
    worth and rarely a whole number of them, so the observation straddling the
    boundary is weighted by the fraction of it the mass reaches. Averaging
    every observation TIED at the cutoff instead is a different statistic: on
    a daily R series, whose cutoff is usually exactly zero, it sweeps in every
    flat day and reports a small fraction of the real shortfall. CVaR (also
    Expected Shortfall) is
    reported beside VaR because VaR is NOT SUBADDITIVE and CVaR is: Artzner,
    Delbaen, Eber & Heath, "Coherent Measures of Risk", *Mathematical Finance*
    9(3):203-228, 1999. Two books' VaRs do not add up, so a VaR is not a risk
    budget; a CVaR can be treated as one. That difference decides how the
    number may be USED, so it is served, not filed here.
  * Cornish-Fisher expansion -- E. A. Cornish & R. A. Fisher, "Moments and
    Cumulants in the Specification of Distributions", *Revue de l'Institut
    International de Statistique* 5:307-320, 1937. The standard fourth-order
    form adjusts the normal quantile for skew `S` and excess kurtosis `K`:

        z_cf = z + (z^2 - 1)S/6 + (z^3 - 3z)K/24 - (2z^3 - 5z)S^2/36

    and modified VaR is `-(mu + z_cf * sigma)` at the level's `z`. Favier &
    Galais (2004) popularised it for hedge-fund returns; Boudt, Peterson &
    Croux (2008) use it for portfolio risk.

THE EXPANSION'S LIMITS, WHICH ARE THE REASON THIS MODULE IS CAREFUL.
Cornish-Fisher is a POLYNOMIAL IN z, not a distribution. Past moderate skew
and kurtosis the map `z -> z_cf` stops being increasing, and a quantile
function that is not monotone assigns a WORSE loss to a LESS extreme
probability -- the 99% figure comes back smaller than the 95% one, or the
adjustment reverses inside the tail. The domain of validity is bounded and
small; Maillard, "A User's Guide to the Cornish-Fisher Expansion" (2012),
maps it. A daily trading series with a large point mass at zero and fat tails
frequently sits outside it.

WHERE THIS MODULE DRAWS THE LINE, EXPLICITLY. The expansion is considered OUT
OF RANGE when `z -> z_cf` is not strictly increasing across `z` in [-4, 4],
evaluated on a fine grid. That test is used rather than a published
skew/kurtosis box because it is the property that actually matters, measured
directly, at the moments in hand. OUT OF RANGE, the modified VaR is NOT
COMPUTED: the row carries `None`, the reported number falls back to the
historical estimate, and the row and the note both name the estimator that
produced the number served. A modified VaR from a non-monotone quantile
function would be a confident answer from a function that has stopped being
one.

UNITS: R-MULTIPLES, NOT ACCOUNT RETURNS. The series is `pnl_R`, the same one
`chiruta/propfirm` sweeps, so a VaR here is "this many R" and scales with
whatever risk fraction is chosen -- at 1% of equity per R, a 4R VaR is a 4%
day. This differs deliberately from `montecarlo`, which bootstraps AUM
returns; mixing the two units under one word is a quiet substitution that
produces confident wrong numbers.

FLAT DAYS ARE INCLUDED, AND SAID SO. A daily R series is mostly zeros for many
strategies. If fewer than 5% of days are active, the 95% quantile IS zero and
this module reports zero -- the honest answer -- rather than quietly switching
to the quantile of active days, which is a different statistic under the same
name. Both are served: the all-days figure is the headline and the
active-days figure sits beside it, labelled.

WHICH WINDOW IT READS. The combined in-sample + out-of-sample series when an
`oos` stage exists, and the IN-SAMPLE series alone when it does not -- the
posture `chiruta/analyses/sharpe_ci.py`, `distribution` and `drawdown` take. An
empirical quantile and a fourth-order moment fit do not require OUT-OF-SAMPLE
observations specifically; more observations sharpen a tail estimate, and
which side of `is_end` they came from enters neither formula. A recorded `oos`
belonging to a DIFFERENT spec still refuses. The window and its observation
count are SERVED at the top of the note and in metrics. See
`chiruta/analyses/_series_window.py`.

NO VERDICT. `verdicts` is `[]`. No VaR or CVaR threshold is pre-registered.
The prop-firm daily-loss limits are the nearest thing to one and they are
written on EQUITY including floating P/L, which this series is not (see
`chiruta/propfirm/rules.py`); judging a closed-day VaR against them
would be a verdict on a comparison that does not hold.
"""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import Context, register  # noqa: E402
from ._conditions import (build_condition_result, condition_out_dir,  # noqa: E402
                          now_iso)
from ._series_window import pnl_R_window, window_sentence  # noqa: E402

#: Confidence levels reported. 95% and 99% are the conventional pair; 99.5%
#: is not added, because at a few thousand daily observations its empirical
#: quantile rests on a handful of points and would read as more precise than
#: the data can support.
LEVELS = (0.95, 0.99)

#: The z range the monotonicity of the Cornish-Fisher map is checked over.
#: +-4 sigma comfortably contains every level reported here and the region a
#: reader would extrapolate into.
_Z_GRID = np.linspace(-4.0, 4.0, 801)


def normal_z(p: float) -> float:
    """The standard normal quantile at `p`, from the standard library.

    `statistics.NormalDist` from the standard library; scipy (a pinned
    dependency) would give the same quantile.
    """
    return NormalDist().inv_cdf(p)


# ---------------------------------------------------------------------------
# Historical
# ---------------------------------------------------------------------------

def historical_var(series, level: float) -> float:
    """Empirical VaR at `level`, reported as a POSITIVE LOSS.

    The `(1 - level)` quantile of the return distribution, negated. Positive
    means loss, which is the convention every published definition uses: "a
    95% VaR of 4.2R" means losing 4.2R. A gain at that quantile (possible for
    a strongly positive series) gives a NEGATIVE VaR, and it is reported as
    such rather than floored at zero -- a floor would hide the one case where
    the answer is "the 5% worst day is still a profit".

    Linear interpolation between order statistics (numpy's default), stated
    because the choice of quantile estimator moves the number at small n and
    a reader comparing against another tool needs to know which one this is.
    """
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return 0.0
    return float(-np.quantile(x, 1.0 - level))


def historical_cvar(series, level: float) -> float:
    """Expected Shortfall at `level`: the mean of exactly the worst
    `1 - level` of the probability mass, as a positive loss.

    THE DEFINITION IS A MASS, NOT A SET OF ROWS. For a discrete empirical
    distribution the worst `(1 - level)` mass is `m = n(1 - level)`
    observations' worth. That is generally NOT a whole number of days, and the
    observation straddling the boundary enters with the FRACTION of it the
    mass reaches — `ES = -(sum of the k worst + (m - k) * x_(k+1)) / m` with
    `k = floor(m)`.

    WHY THE OBVIOUS IMPLEMENTATION IS WRONG. Selecting `x <= quantile` and
    averaging looks like the same thing and is not, because ties at the cutoff
    all come in at full weight. A daily R series is mostly zeros, so the
    cutoff IS zero for most strategies at 95% and the selection swallows every
    flat day: for 100 days with four -1R losses and 96 zeros it averages all
    100 and reports 0.04R, where the worst 5% is four losses plus one zero and
    its Expected Shortfall is 0.8R. Twenty times too small, under a name the
    module elsewhere claims is coherent and subadditive — which the tied-set
    average is not.

    Fractional weighting also removes the reason the old code needed an
    empty-tail guard: `m > 0` whenever `n >= 1` and `level < 1`, so the mean
    is always over positive mass and never a nan.
    """
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return 0.0
    mass = n * (1.0 - level)
    if mass <= 0:
        return float(-np.min(x))
    ordered = np.sort(x)
    whole = int(np.floor(mass))
    total = float(ordered[:whole].sum())
    frac = mass - whole
    if frac > 0 and whole < n:
        total += frac * float(ordered[whole])
    return float(-(total / mass))


# ---------------------------------------------------------------------------
# Cornish-Fisher
# ---------------------------------------------------------------------------

def cornish_fisher_z(z: float, skew: float, excess_kurtosis: float) -> float:
    """Cornish & Fisher (1937), fourth order.

        z + (z^2 - 1)S/6 + (z^3 - 3z)K/24 - (2z^3 - 5z)S^2/36

    With S = K = 0 it is the identity, which is the sanity check a reader
    should be able to run in their head.
    """
    s, k = float(skew), float(excess_kurtosis)
    return float(z
                 + (z ** 2 - 1) * s / 6.0
                 + (z ** 3 - 3 * z) * k / 24.0
                 - (2 * z ** 3 - 5 * z) * s ** 2 / 36.0)


def cornish_fisher_in_domain(skew: float, excess_kurtosis: float) -> bool:
    """Is `z -> z_cf` strictly increasing across the evaluated z range?

    THE line this module draws, and it is drawn on the property that matters
    rather than on a published skew/kurtosis box: a quantile function must be
    monotone, and where this one is not, every number derived from it is
    unusable regardless of which box the moments fall in. Checked on a fine
    grid over [-4, 4] sigma, which contains every level reported here.
    """
    cf = np.array([cornish_fisher_z(float(z), skew, excess_kurtosis)
                   for z in _Z_GRID])
    return bool(np.all(np.diff(cf) > 0))


def sample_moments(series) -> tuple[float, float, float, float]:
    """(mean, std, skew, excess kurtosis) -- population moments, computed here
    rather than imported for the same undeclared-dependency reason as
    `normal_z`."""
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return 0.0, 0.0, 0.0, 0.0
    mu = float(x.mean())
    centred = x - mu
    m2 = float((centred ** 2).mean())
    if m2 == 0:
        return mu, 0.0, 0.0, 0.0
    m3 = float((centred ** 3).mean())
    m4 = float((centred ** 4).mean())
    return (mu, float(np.sqrt(m2)), m3 / (m2 ** 1.5), m4 / (m2 ** 2) - 3.0)


def cornish_fisher_var(series, level: float):
    """Modified VaR as a positive loss, or None when out of range.

    None and not a number: the caller must decide what to serve instead and
    must say what it did. A silent fallback inside this function would put a
    historical estimate under a Cornish-Fisher label.
    """
    mu, sigma, skew, kurt = sample_moments(series)
    if sigma == 0:
        return None
    if not cornish_fisher_in_domain(skew, kurt):
        return None
    z = normal_z(1.0 - level)
    return float(-(mu + cornish_fisher_z(z, skew, kurt) * sigma))


def tail_estimates(series) -> list[dict]:
    """One row per level: both estimators, the domain flag, and — named — the
    estimator behind the number actually reported.

    MONOTONICITY AND COMPUTABILITY ARE TWO FACTS AND GET TWO FIELDS.
    `cf_in_domain` is the monotonicity of `z -> z_cf`, which depends only on
    the moments and, for a zero-variance series, is TRUE — the map is the
    identity. `cf_computable` says whether a modified VaR exists at all, which
    for a zero-variance series is FALSE, because there is no sigma to scale
    `z_cf` by. Reading one flag for both facts made the served note say the
    expansion was "in range ... computed and reported" about a series where
    nothing was computed. `cf_unavailable_reason` names which of the two, and
    every label downstream reads it rather than inferring from a None.
    """
    _mu, sigma, skew, kurt = sample_moments(series)
    in_domain = cornish_fisher_in_domain(skew, kurt)
    computable = bool(sigma > 0)
    if not computable:
        reason = "zero_variance"
    elif not in_domain:
        reason = "not_monotone"
    else:
        reason = None
    rows = []
    for level in LEVELS:
        hist_var = historical_var(series, level)
        cf_var = cornish_fisher_var(series, level)
        rows.append({
            "level": level,
            "historical_var": hist_var,
            "historical_cvar": historical_cvar(series, level),
            "cornish_fisher_var": cf_var,
            "cf_in_domain": in_domain,
            "cf_computable": computable,
            "cf_unavailable_reason": reason,
            "reported_var": hist_var if cf_var is None else cf_var,
            "reported_estimator": ("historical" if cf_var is None
                                   else "cornish_fisher"),
            "skew": skew,
            "excess_kurtosis": kurt,
        })
    return rows


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------

def _chart(series: np.ndarray, rows: list[dict], path: Path,
           strategy: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 5))
    active = series[series != 0]
    ax.hist(active, bins=60, color="#4a6fa5", alpha=0.8, edgecolor="black",
            linewidth=0.3)
    colors = {0.95: "#c0392b", 0.99: "#7d3c98"}
    for row in rows:
        loss = row["reported_var"]
        ax.axvline(-loss, color=colors.get(row["level"], "black"),
                   linestyle="--", linewidth=1.4,
                   label=f"{row['level'] * 100:g}% VaR "
                         f"{loss:.2f}R ({row['reported_estimator']})")
        ax.axvline(-row["historical_cvar"],
                   color=colors.get(row["level"], "black"),
                   linestyle=":", linewidth=1.2,
                   label=f"{row['level'] * 100:g}% CVaR "
                         f"{row['historical_cvar']:.2f}R")
    ax.set_xlabel("daily R-multiple (active days shown; VaR computed on all "
                  "days)")
    ax.set_ylabel("days")
    ax.set_title(f"Tail risk — {strategy}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return Path(path).as_posix()


def _note(out_dir: Path, strategy: str, rows: list[dict], active_rows: list,
          n_active: int, win) -> dict:
    reason = rows[0]["cf_unavailable_reason"]
    n_days = win.n_days
    lines = [
        f"# {strategy} — Value at Risk and Conditional VaR\n",
        window_sentence(win) + f" {n_active:,} of those days "
        f"({n_active / n_days * 100:.1f}%) are active. All figures are in "
        "**R-multiples** and are **positive losses**.\n",
        "| Level | Historical VaR | Historical CVaR | Cornish-Fisher VaR | "
        "Reported | Estimator |",
        "|---|---|---|---|---|---|"]
    cell = {"zero_variance": "unavailable (zero variance)",
            "not_monotone": "out of range"}
    for row in rows:
        cf = (cell[row["cf_unavailable_reason"]]
              if row["cornish_fisher_var"] is None
              else f"{row['cornish_fisher_var']:.3f}R")
        lines.append(
            f"| {row['level'] * 100:g}% | {row['historical_var']:.3f}R "
            f"| {row['historical_cvar']:.3f}R | {cf} "
            f"| {row['reported_var']:.3f}R | {row['reported_estimator']} |")
    lines += [
        "",
        "### Active days only, beside it\n",
        "| Level | Historical VaR | Historical CVaR |",
        "|---|---|---|"]
    for row in active_rows:
        lines.append(f"| {row['level'] * 100:g}% "
                     f"| {row['historical_var']:.3f}R "
                     f"| {row['historical_cvar']:.3f}R |")
    lines += [
        "",
        "The headline table includes **flat days**, because a VaR is a "
        "statement about a day and most days are flat. Where fewer than "
        f"{100 - LEVELS[0] * 100:g}% of days are active the 95% quantile is "
        "exactly zero, and zero is then the honest answer — quietly switching "
        "to the quantile of active days would be a different statistic under "
        "the same name, so it is reported separately instead.",
        "",
        "## Units are R, not account returns\n",
        "The series is `pnl_R`, the same one `chiruta/propfirm` sweeps. A "
        "VaR here is *this many R* and scales with the risk fraction chosen: "
        "at 1% of equity per R, a 4R VaR is a 4% day. `chiruta/analyses/montecarlo.py` "
        "works in AUM returns; the two must not be compared without "
        "converting.",
        "",
        "## Cornish-Fisher, and where it stops working\n",
        "The Cornish-Fisher expansion (Cornish & Fisher, 1937) adjusts the "
        "normal quantile for skew and excess kurtosis:",
        "",
        "> `z_cf = z + (z² − 1)S/6 + (z³ − 3z)K/24 − (2z³ − 5z)S²/36`",
        "",
        f"Measured here: skew **{rows[0]['skew']:+.3f}**, excess kurtosis "
        f"**{rows[0]['excess_kurtosis']:+.3f}**.",
        "",
        "**It is a polynomial in z, not a distribution.** Past moderate skew "
        "and kurtosis the map `z → z_cf` stops being increasing, and a "
        "quantile function that is not monotone assigns a worse loss to a less "
        "extreme probability — the 99% figure can come back smaller than the "
        "95% one. The domain of validity is bounded and small (Maillard, *A "
        "User's Guide to the Cornish-Fisher Expansion*, 2012), and a daily "
        "trading series with fat tails and a point mass at zero frequently "
        "sits outside it.",
        "",
        "**Where this capability draws the line:** the expansion is treated as "
        "**out of range** when `z → z_cf` is not strictly increasing across z "
        "in [−4, +4], evaluated on a fine grid. That is the property that "
        "actually matters, measured directly at the moments in hand, rather "
        "than a published skew/kurtosis box.",
        "",
        ("**On this series the modified VaR is UNAVAILABLE: the series has "
         "zero variance.** That is neither in range nor out of it. The "
         "monotonicity test passes — with no skew and no excess kurtosis the "
         "map `z → z_cf` is the identity, which is strictly increasing — but "
         "there is no standard deviation to scale it by, so no modified VaR "
         "exists to report. Monotonicity and computability are separate facts "
         "and are served as separate fields (`cf_in_domain`, "
         "`cf_computable`), with `cf_unavailable_reason` naming which one "
         "withheld the number. The reported figure is the historical "
         "estimate and the table says so in the Estimator column."
         if reason == "zero_variance" else
         "**On this series the expansion is out of range.** No modified VaR "
         "is computed; the reported figure is the historical estimate and the "
         "table says so in the Estimator column."
         if reason == "not_monotone" else
         "**On this series the expansion is in range** — the map is strictly "
         "increasing across the checked interval, and the series has the "
         "variance the expansion needs — so the modified VaR is computed and "
         "reported. Being in range is not the same as being right: it means "
         "the expansion has not broken, not that a fourth-order moment fit "
         "describes these tails."),
        "",
        "## VaR is not a risk budget; CVaR can be\n",
        "VaR is **not subadditive**: the VaR of two books combined can exceed "
        "the sum of their VaRs, so VaRs do not add and one cannot be "
        "apportioned. CVaR (Expected Shortfall) is coherent and does add "
        "(Artzner, Delbaen, Eber & Heath, *Coherent Measures of Risk*, 1999). "
        "That difference decides how each number may be used, which is why "
        "both are here and why the CVaR is never dropped as \"the same thing, "
        "further out\".",
        "",
        "The CVaR here is the mean of exactly the worst **1 − level of the "
        "probability mass** — `n(1 − level)` observations' worth, with the "
        "observation straddling the boundary weighted by the fraction of it "
        "the mass reaches. It is *not* the mean of every day tied at the VaR "
        "cutoff: on a daily R series the 95% cutoff is usually exactly zero, "
        "so that selection takes in every flat day and reports a small "
        "fraction of the real shortfall under a coherent measure's name.",
        "",
        "## No verdict\n",
        "`verdicts` is `[]`. No VaR or CVaR threshold is pre-registered. "
        "The prop-firm daily-loss limits are the nearest thing "
        "to one, and they are written on EQUITY including floating P/L while "
        "this series is closed daily P&L — judging one against the other would "
        "be a verdict on a comparison that does not hold.",
        ""]
    path = Path(out_dir) / "var_cvar.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "VaR / CVaR with the expansion's domain"}


def _level_key(level: float) -> str:
    return f"{level * 100:g}".replace(".", "_")


@register("var_cvar", category="validation", stage="montecarlo",
          description="Historical and Cornish-Fisher (1937) Value at Risk and "
                      "Conditional VaR on the daily R-multiple series, at 95% "
                      "and 99%. The expansion's domain of validity is checked "
                      "by monotonicity rather than assumed, and out of range "
                      "the modified VaR is withheld and the historical "
                      "estimate served under its own name. Emits no verdicts.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    win = pnl_R_window(ctx)
    pnl_R = win.pnl_R
    active = pnl_R[pnl_R != 0]

    rows = tail_estimates(pnl_R)
    active_rows = tail_estimates(active) if len(active) >= 3 else []

    out_dir = condition_out_dir(ctx, "var_cvar")
    csv_path = out_dir / "tail_estimates.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics = {
        **win.metrics(),
        "n_active_days": int(len(active)),
        "var_units": "R",
        # Two facts, two flags: `cf_in_domain` is the monotonicity of
        # `z -> z_cf` (TRUE for a zero-variance series, whose map is the
        # identity) and `cf_computable` is whether a modified VaR exists at
        # all (FALSE there, for want of a sigma). The reason names which.
        "cf_in_domain": bool(rows[0]["cf_in_domain"]),
        "cf_computable": bool(rows[0]["cf_computable"]),
        "cf_unavailable_reason": rows[0]["cf_unavailable_reason"],
        "skew": float(rows[0]["skew"]),
        "excess_kurtosis": float(rows[0]["excess_kurtosis"]),
    }
    for row in rows:
        key = _level_key(row["level"])
        metrics[f"historical_var_{key}"] = float(row["historical_var"])
        metrics[f"historical_cvar_{key}"] = float(row["historical_cvar"])
        metrics[f"cornish_fisher_var_{key}"] = (
            None if row["cornish_fisher_var"] is None
            else float(row["cornish_fisher_var"]))
        metrics[f"reported_var_{key}"] = float(row["reported_var"])
        metrics[f"reported_estimator_{key}"] = row["reported_estimator"]
    for row in active_rows:
        key = _level_key(row["level"])
        metrics[f"active_days_var_{key}"] = float(row["historical_var"])
        metrics[f"active_days_cvar_{key}"] = float(row["historical_cvar"])

    artifacts = [
        {"type": "csv", "uri": csv_path.as_posix(),
         "label": "VaR / CVaR by level and estimator"},
        _note(out_dir, ctx.strategy, rows, active_rows, len(active), win),
        {"type": "plot",
         "uri": _chart(pnl_R, rows, out_dir / "01_tail.png", ctx.strategy),
         "label": "daily R distribution with VaR and CVaR"},
    ]
    return build_condition_result(ctx, "var_cvar", out_dir, metrics, artifacts,
                                  started_at, status="pass",
                                  category="validation")
