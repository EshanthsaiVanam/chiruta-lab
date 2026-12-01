"""Plot library — matplotlib Agg, styling ported from an earlier standalone
implementation.

Functions: histogram, bar_chart + qcut binning, equity curve, MC fan + MC
histogram, scatter+OLS (a standard OLS fit via numpy). Every function takes
an explicit output path, saves at dpi=150, closes its figure, and returns
the path.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

logger = logging.getLogger(__name__)

BLUE = "#2980b9"
RED = "#c0392b"


def _save(fig, path: Path | str) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved: %s", path)
    return str(path)


# -- histogram -----------------------------------------------------------------
def histogram(series: pd.Series, title: str, xlabel: str, path: Path | str,
              color: str = BLUE, bins: int = 50) -> str:
    series = pd.Series(series).dropna()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(series, bins=bins, color=color, edgecolor="black",
            linewidth=0.4, alpha=0.85)
    ax.axvline(0, color="black", linewidth=1.0)
    ax.axvline(series.mean(), color="#e74c3c", linewidth=1.2,
               linestyle="--", label=f"Mean: {series.mean():.3f}")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=9)
    stats_text = (f"n={len(series):,}  mean={series.mean():.3f}  "
                  f"median={series.median():.3f}  std={series.std():.3f}\n"
                  f"min={series.min():.3f}  max={series.max():.3f}")
    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            fontsize=8, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))
    return _save(fig, path)


# -- quantile-bin bar chart -----------------------------------------------------
def quantile_bins(df: pd.DataFrame, x_col: str, y_col: str,
                  n_bins: int) -> pd.DataFrame:
    """qcut x into n_bins, aggregate mean(y) + count — the original pattern."""
    if n_bins == 10:
        labels = [f"D{i}" for i in range(1, 11)]
    else:
        labels = [f"Q{i}" for i in range(1, n_bins + 1)]
        labels[0] += "\n(low)"
        labels[-1] += "\n(high)"
    work = df.dropna(subset=[x_col, y_col]).copy()
    work["bucket"] = pd.qcut(work[x_col], n_bins, labels=labels)
    return (work.groupby("bucket", observed=True)[y_col]
            .agg(mean_y="mean", count="count")
            .reset_index())


def bar_chart(df_agg: pd.DataFrame, x_col: str, y_col: str, count_col: str,
              title: str, xlabel: str, ylabel: str, path: Path | str,
              low_n: int = 20) -> str:
    df_agg = df_agg.copy()
    df_agg["hatch"] = df_agg[count_col] < low_n
    df_agg[x_col] = df_agg[x_col].astype(str)

    fig, ax = plt.subplots(figsize=(max(8, len(df_agg) * 1.1), 5))
    colors = [RED if v < 0 else BLUE for v in df_agg[y_col]]
    bars = ax.bar(range(len(df_agg)), df_agg[y_col].values,
                  color=colors, edgecolor="black", linewidth=0.5)

    for bar_obj, hatch_flag in zip(bars, df_agg["hatch"].values):
        if hatch_flag:
            bar_obj.set_hatch("///")

    y_range = abs(df_agg[y_col].max() - df_agg[y_col].min())
    offset = y_range * 0.02 if y_range > 0 else 0.01
    for bar_obj, n in zip(bars, df_agg[count_col].values):
        y_pos = bar_obj.get_height()
        va = "bottom" if y_pos >= 0 else "top"
        ax.text(bar_obj.get_x() + bar_obj.get_width() / 2,
                y_pos + (offset if y_pos >= 0 else -offset),
                f"n={n}", ha="center", va=va, fontsize=8)

    ax.set_xticks(range(len(df_agg)))
    ax.set_xticklabels(df_agg[x_col].values, rotation=45, ha="right", fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    legend_elements = [Patch(facecolor="grey", hatch="///", edgecolor="black",
                             label=f"n < {low_n}")]
    ax.legend(handles=legend_elements, fontsize=8, loc="best")
    return _save(fig, path)


def quantile_bar(df: pd.DataFrame, x_col: str, y_col: str, n_bins: int,
                 title: str, xlabel: str, ylabel: str, path: Path | str,
                 low_n: int = 20) -> str:
    """Convenience: quantile_bins + bar_chart (quartile/quintile/decile)."""
    agg = quantile_bins(df, x_col, y_col, n_bins)
    return bar_chart(agg, "bucket", "mean_y", "count",
                     title, xlabel, ylabel, path, low_n=low_n)


# -- scatter with OLS fit (a standard OLS fit) ---------------------------------
@dataclass(frozen=True)
class OLSFit:
    """What `scatter_ols` DREW — returned so no caller has to re-derive it.

    If the three numbers existed only for the width of one function, a
    capability wanting to report them would have to compute them a SECOND
    time with nothing binding the reported fit to the drawn one.

    `slope`, `intercept` and `r2` are None when the input cannot support them
    (see `degenerate`). None is the honest form: a nan r2 or an exact 1.0000
    that reaches result.json is a value that joins, compares, serializes and
    gets believed.
    """

    path: str
    slope: float | None
    intercept: float | None
    r2: float | None
    n: int
    #: None, or one of _DEGENERATE reasons below.
    degenerate: str | None = None


#: Inputs on which a least-squares line is not a finding. Reproduced on numpy
#: 2.1.3, not inferred: constant x makes polyfit
#: emit RankWarning and corrcoef divide by zero (measured `slope 0.125,
#: intercept 0.125, r2 nan`); two points fit exactly by construction
#: (measured on x=[1,2], y=[3,7]: r2 = 0.9999999999999998, rendered `1.0000`).
_DEGENERATE = ("insufficient_points", "constant_x", "exact_fit_two_points")


def _degenerate_reason(xm: np.ndarray) -> str | None:
    """Ordered: no-fit-at-all before exact-fit. Two identical x values are
    `constant_x`, which is the stronger statement of the two."""
    if xm.size < 2:
        return "insufficient_points"
    if np.ptp(xm) == 0.0:
        return "constant_x"
    if xm.size == 2:
        return "exact_fit_two_points"
    return None


def _fit_annotation(slope, intercept, r2, reason: str | None, n: int) -> str:
    """The chart text, built from the SAME values the caller is handed."""
    if reason is None:
        return f"y = {slope:.3f}x + {intercept:.3f}   R² = {r2:.4f}"
    if reason == "exact_fit_two_points":
        return (f"y = {slope:.3f}x + {intercept:.3f}   "
                "exact fit on 2 points — R² not reported")
    if reason == "constant_x":
        return f"no fit: x is constant (n = {n})"
    return f"no fit: fewer than 2 usable points (n = {n})"


def scatter_ols(x, y, title: str, xlabel: str, ylabel: str,
                path: Path | str, color: str = BLUE,
                alpha: float = 0.25) -> OLSFit:
    """Scatter with an OLS fit; returns the fit that was drawn.

    The ordinary path's math is a standard OLS fit — polyfit for the
    line, corrcoef squared for r2, the same `:.3f`/`:.4f` annotation. What is
    new is that the numbers leave the function, and that degenerate inputs
    report their reason instead of a meaningless number. It never raises on a
    degenerate input: refusing would put irreversible policy inside the frozen
    engine, and an exploration whose events are legitimately degenerate should
    still get its chart.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    xm, ym = x[mask], y[mask]
    n = int(xm.size)
    reason = _degenerate_reason(xm)
    slope = intercept = r2 = None
    if reason is None:
        slope, intercept = np.polyfit(xm, ym, 1)
        r2 = np.corrcoef(xm, ym)[0, 1] ** 2
    elif reason == "exact_fit_two_points":
        slope, intercept = np.polyfit(xm, ym, 1)
    eq_text = _fit_annotation(slope, intercept, r2, reason, n)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(xm, ym, s=8, alpha=alpha, color=color, edgecolors="none")
    if slope is not None:
        xs = np.linspace(xm.min(), xm.max(), 100)
        ax.plot(xs, slope * xs + intercept, color=RED, linewidth=1.5)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.text(0.98, 0.97, eq_text, transform=ax.transAxes, fontsize=9,
            va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    return OLSFit(path=_save(fig, path), slope=slope, intercept=intercept,
                  r2=r2, n=n, degenerate=reason)


# -- equity curve --------------------------------------------------------------
def equity_curve(str_df: pd.DataFrame, strategy_name: str, ticker: str,
                 path: Path | str) -> str:
    fig, ax = plt.subplots(figsize=(12, 7))
    df_plot = str_df.copy().set_index("Date")
    weekly = df_plot["AUM"].resample("W").last().dropna()
    ax.plot(weekly.index, weekly.values, "r-", linewidth=2, label="Equity")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.get_xticklabels(), rotation=90)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=None))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.grid(True, linestyle=":")
    ax.set_title(f"{strategy_name} -- {ticker}", fontsize=12)
    ax.legend(loc="upper left")
    return _save(fig, path)


# -- Monte Carlo fan -----------------------------------------------------------
def mc_fan(aum_paths: np.ndarray, observed_aum: np.ndarray, path: Path | str,
           title: str = "Monte Carlo — Equity Curve Distribution",
           subtitle: str = "", rng: np.random.Generator | None = None) -> str:
    n_sim, T = aum_paths.shape
    idx = np.arange(T)
    rng = rng if rng is not None else np.random.default_rng(0)

    p5 = np.percentile(aum_paths, 5, axis=0)
    p50 = np.percentile(aum_paths, 50, axis=0)
    p95 = np.percentile(aum_paths, 95, axis=0)

    fig, ax = plt.subplots(figsize=(12, 7))
    sample_idx = rng.choice(n_sim, size=min(500, n_sim), replace=False)
    for i in sample_idx:
        ax.plot(idx, aum_paths[i], color="grey", alpha=0.03, linewidth=0.4)

    ax.plot(idx, p5, color="steelblue", linewidth=1.5, linestyle="--", label="5th pct")
    ax.plot(idx, p50, color="orange", linewidth=2.0, label="Median")
    ax.plot(idx, p95, color="steelblue", linewidth=1.5, linestyle="--", label="95th pct")
    ax.plot(idx, observed_aum[1:T + 1], color="red", linewidth=2.0, label="Observed")
    ax.fill_between(idx, p5, p95, color="steelblue", alpha=0.08)

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.set_xlabel("Trading Days")
    full_title = f"{title} ({n_sim:,} paths)"
    if subtitle:
        full_title += f"\n{subtitle}"
    ax.set_title(full_title, fontsize=12)
    ax.legend(loc="upper left")
    ax.grid(True, linestyle=":")
    return _save(fig, path)


# -- Monte Carlo metric histogram ----------------------------------------------
def mc_histogram(values, observed: float, title: str, xlabel: str,
                 path: Path | str) -> str:
    values = np.asarray(values, dtype=float)
    p5 = np.percentile(values, 5)
    p95 = np.percentile(values, 95)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(values, bins=80, color="steelblue", alpha=0.7, edgecolor="none")
    ax.axvline(observed, color="red", linewidth=2, label=f"Observed: {observed:.3f}")
    ax.axvline(p5, color="navy", linewidth=1.5, linestyle="--", label=f"p5: {p5:.3f}")
    ax.axvline(p95, color="darkblue", linewidth=1.5, linestyle="--", label=f"p95: {p95:.3f}")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(True, linestyle=":")
    return _save(fig, path)
