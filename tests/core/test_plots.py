"""Plot smoke tests: every function writes a non-empty PNG to a temp dir.

`scatter_ols` is the one function here with assertions beyond "a PNG landed":
it RETURNS the fit it drew, so the reported numbers and
the drawn ones are bound rather than independently computed.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from chiruta.engine.plots import (
    bar_chart,
    equity_curve,
    histogram,
    mc_fan,
    mc_histogram,
    quantile_bar,
    quantile_bins,
    scatter_ols,
)

RNG = np.random.default_rng(42)


def _assert_png(path):
    from pathlib import Path
    p = Path(path)
    assert p.exists() and p.stat().st_size > 0


def test_histogram_smoke(tmp_path):
    series = pd.Series(RNG.normal(0.2, 1.0, 300))
    _assert_png(histogram(series, "PnL distribution", "pnl_R",
                          tmp_path / "hist.png"))


@pytest.mark.parametrize("n_bins", [4, 5, 10])
def test_quantile_bar_smoke(tmp_path, n_bins):
    df = pd.DataFrame({"x": RNG.normal(20, 5, 200),
                       "y": RNG.normal(0.1, 1.0, 200)})
    agg = quantile_bins(df, "x", "y", n_bins)
    assert len(agg) == n_bins
    assert agg["count"].sum() == 200
    _assert_png(quantile_bar(df, "x", "y", n_bins, f"{n_bins}-bin chart",
                             "x bucket", "mean y", tmp_path / f"q{n_bins}.png"))


def test_bar_chart_hatches_low_n_smoke(tmp_path):
    agg = pd.DataFrame({"bucket": ["Q1", "Q2"], "mean_y": [0.5, -0.3],
                        "count": [5, 100]})
    _assert_png(bar_chart(agg, "bucket", "mean_y", "count", "t", "x", "y",
                          tmp_path / "bars.png", low_n=20))


def test_scatter_ols_smoke(tmp_path):
    x = RNG.normal(0, 1, 250)
    y = 2.0 * x + RNG.normal(0, 0.5, 250)
    y[0] = np.nan  # NaN handling
    _assert_png(scatter_ols(x, y, "relationship", "x", "y",
                            tmp_path / "scatter.png").path)


def _capture_drawn(monkeypatch):
    """What the function actually DREW: annotation strings and plotted lines.

    The reported-vs-drawn gap is the defect this return value closes: e.g. an
    annotation from a pooled fit over a chart drawing two per-direction lines. Reading the returned
    record against the figure is the only assertion that can see that.
    """
    from matplotlib.axes import Axes
    drawn = {"text": [], "lines": []}
    real_text, real_plot = Axes.text, Axes.plot

    def text(self, x, y, s, *args, **kwargs):
        drawn["text"].append(s)
        return real_text(self, x, y, s, *args, **kwargs)

    def plot(self, *args, **kwargs):
        drawn["lines"].append(args)
        return real_plot(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "text", text)
    monkeypatch.setattr(Axes, "plot", plot)
    return drawn


def test_scatter_ols_returns_the_fit_it_drew(tmp_path, monkeypatch):
    drawn = _capture_drawn(monkeypatch)
    x = RNG.normal(0, 1, 250)
    y = 2.0 * x + RNG.normal(0, 0.5, 250)
    y[0] = np.nan
    fit = scatter_ols(x, y, "relationship", "x", "y", tmp_path / "s.png")

    _assert_png(fit.path)
    assert fit.n == 249 and fit.degenerate is None
    # The LINE: every drawn point is on y = slope*x + intercept, exactly.
    xs, ys = drawn["lines"][0][0], drawn["lines"][0][1]
    assert np.array_equal(ys, fit.slope * np.asarray(xs) + fit.intercept)
    # The ANNOTATION: formatted from the same record, not recomputed.
    annotation = drawn["text"][0]
    assert f"{fit.slope:.3f}" in annotation
    assert f"{fit.intercept:.3f}" in annotation
    assert f"{fit.r2:.4f}" in annotation


def test_constant_x_reports_no_fit_and_says_why(tmp_path, monkeypatch):
    """Measured on numpy 2.1.3 when this was designed: polyfit emits
    RankWarning, corrcoef divides by a zero denominator, and the chart was
    annotated `R² = nan` beside a slope and intercept that mean nothing."""
    drawn = _capture_drawn(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = scatter_ols(np.ones(50), RNG.normal(0, 1, 50),
                          "flat", "x", "y", tmp_path / "flat.png")
    assert not [w for w in caught
                if issubclass(w.category, np.exceptions.RankWarning)]
    assert fit.degenerate == "constant_x"
    assert fit.slope is None and fit.intercept is None and fit.r2 is None
    annotation = drawn["text"][0]
    assert "nan" not in annotation.lower() and "R²" not in annotation
    assert "constant" in annotation.lower()
    _assert_png(fit.path)


def test_two_points_do_not_report_r2(tmp_path, monkeypatch):
    """Measured on x=[1,2], y=[3,7]: r2 = 0.9999999999999998, which the
    `:.4f` format renders as `1.0000` — a value that looks like a finding and
    is exact by construction."""
    drawn = _capture_drawn(monkeypatch)
    fit = scatter_ols(np.array([1.0, 2.0]), np.array([3.0, 7.0]),
                      "two", "x", "y", tmp_path / "two.png")
    assert fit.degenerate == "exact_fit_two_points"
    assert fit.r2 is None
    assert fit.slope == pytest.approx(4.0)
    assert fit.intercept == pytest.approx(-1.0)
    annotation = drawn["text"][0]
    assert "1.0000" not in annotation and "exact" in annotation.lower()
    _assert_png(fit.path)


@pytest.mark.parametrize("n", [0, 1])
def test_fewer_than_two_points_reports_no_fit(tmp_path, monkeypatch, n):
    """UNREACHABLE from production today — the relationship capability guards
    with `len(usable) >= 2`. It is guarded anyway because THIS DIFF creates
    the hazard: a caller adapting to the new return type could reasonably drop
    that guard on the assumption that scatter_ols now handles its own
    degeneracy, and the alternative is an uncaught crash inside the frozen engine.
    """
    drawn = _capture_drawn(monkeypatch)
    fit = scatter_ols(np.arange(n, dtype=float), np.arange(n, dtype=float),
                      "few", "x", "y", tmp_path / f"few{n}.png")
    assert fit.degenerate == "insufficient_points"
    assert fit.n == n
    assert fit.slope is None and fit.intercept is None and fit.r2 is None
    assert "nan" not in drawn["text"][0].lower()
    _assert_png(fit.path)


def test_equity_curve_smoke(tmp_path):
    dates = pd.date_range("2026-01-05", periods=90, freq="B")
    aum = 25000 * np.cumprod(1 + RNG.normal(0.0005, 0.01, 90))
    str_df = pd.DataFrame({"Date": dates, "AUM": aum})
    _assert_png(equity_curve(str_df, "ORB", "SYN", tmp_path / "equity.png"))


def test_mc_fan_and_histogram_smoke(tmp_path):
    sims = RNG.normal(0.0005, 0.01, size=(40, 60))
    aum_paths = 25000 * np.cumprod(1 + sims, axis=1)
    observed = 25000 * np.cumprod(1 + np.append(0, RNG.normal(0.0005, 0.01, 60)))
    _assert_png(mc_fan(aum_paths, observed, tmp_path / "fan.png",
                       subtitle="test block_size=5",
                       rng=np.random.default_rng(1)))
    _assert_png(mc_histogram(aum_paths[:, -1], observed[-1],
                             "Final AUM", "$", tmp_path / "mc_hist.png"))
