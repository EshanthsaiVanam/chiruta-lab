"""HAR-RV and the loss machinery a forecast claim needs. Not a capability
(underscore prefix: skipped by analyses.discover()).

METHOD SOURCES.
  * Fulvio Corsi, "A Simple Approximate Long-Memory Model of Realized
    Volatility", Journal of Financial Econometrics 7(2), 2009, 174-196. The
    heterogeneous autoregressive model: tomorrow's realized variance regressed
    on today's, on the mean of the last week's, and on the mean of the last
    month's — three horizons standing in for three classes of market
    participant, which reproduces long memory without a long-memory model.
  * Andrew J. Patton, "Volatility Forecast Comparison Using Imperfect
    Volatility Proxies", Journal of Econometrics 160(1), 2011, 246-256. QLIKE
    is one of the two loss functions that rank volatility forecasts
    CONSISTENTLY when the target is observed through a noisy proxy — which
    realized variance is. Mean squared error on variances is the other; QLIKE
    is used here because it is scale-free and because it punishes
    UNDER-forecasting harder, which is the mistake that hurts a risk user.
  * Francis X. Diebold & Roberto S. Mariano, "Comparing Predictive Accuracy",
    Journal of Business & Economic Statistics 13(3), 1995, 253-263, with the
    heteroskedasticity- and autocorrelation-consistent variance of Whitney K.
    Newey & Kenneth D. West, "A Simple, Positive Semi-Definite,
    Heteroskedasticity and Autocorrelation Consistent Covariance Matrix",
    Econometrica 55(3), 1987, 703-708.

THE BENCHMARK IS THE POINT. A HAR fitted and evaluated on the same sample will
always look impressive. The only claim worth serving is an OUT-OF-SAMPLE one
against a benchmark a reader would otherwise have used for free, and for daily
realized variance that benchmark is the RANDOM WALK: tomorrow's RV equals
today's. It is a hard benchmark — RV is extremely persistent — and this module
is written on the assumption that HAR may well lose. If it does, that is the
finding, and `chiruta/analyses/har_rv.py` serves it in those words.

WHAT "OUT OF SAMPLE" MEANS HERE, AND WHAT IT DOES NOT. The expanding-window
loop is strictly inside the strategy's IN-SAMPLE window. Its folds are out of
sample with respect to each fit and IN sample with respect to the repository's
IS/OOS split — exactly the distinction a walk-forward analysis draws for its
own folds. Nothing here is a second OOS result and nothing here touches a
bar at or past `is_end`.

TWO REPAIRS THAT MUST BE COUNTED RATHER THAN HIDDEN.
  (1) The regression is in LEVELS, as published, so a fitted HAR can forecast
      a NEGATIVE variance. QLIKE cannot take one. Such a forecast is floored at
      the smallest positive realized variance in its own training window, the
      floor is recorded per row, and the count is served — because the floor
      can only ever HELP the model being repaired, and a comparison that
      repaired one side silently would be rigged.
  (2) The Diebold-Mariano bandwidth is a JUDGEMENT. The loss differential of
      two nested volatility forecasts is strongly serially correlated, the
      Newey-West lag is chosen by the conventional floor(4*(T/100)^(2/9))
      rule, and the resulting statistic is read as a normal deviate. Both of
      those are approximations; the served output says so.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

#: Corsi's three horizons, in trading days: daily, weekly, monthly.
HAR_LAGS = (1, 5, 22)
FEATURE_COLUMNS = ("rv_d", "rv_w", "rv_m")


def har_features(rv: pd.Series) -> pd.DataFrame:
    """[rv_d, rv_w, rv_m, target] indexed by day (Corsi 2009).

    Every feature is a BACKWARD mean ending on the row's own day, and `target`
    is the NEXT day's realized variance. The row dated t therefore says: given
    everything known at the close of t, what is RV on t+1.

    `min_periods` equals the window, so a partial weekly or monthly mean is
    NaN rather than a mean of however many days happen to exist — a
    five-day average computed from two days is a different quantity wearing
    the same column name.
    """
    rv = rv.sort_index()
    daily, weekly, monthly = HAR_LAGS
    return pd.DataFrame({
        "rv_d": rv.rolling(daily, min_periods=daily).mean(),
        "rv_w": rv.rolling(weekly, min_periods=weekly).mean(),
        "rv_m": rv.rolling(monthly, min_periods=monthly).mean(),
        "target": rv.shift(-1),
    })


def fit_ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares with an intercept; returns [const, b1, b2, ...].

    `lstsq` rather than a normal-equation inverse: the three HAR regressors
    are heavily collinear by construction (each contains the one before it),
    and the normal equations are the numerically worse way to solve exactly
    that problem.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    design = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return beta


def qlike(actual, forecast) -> np.ndarray:
    """QLIKE = a/f - ln(a/f) - 1 (Patton 2011). Zero only at a = f.

    Refuses a non-positive forecast rather than returning inf or nan: a
    volatility model that predicted zero variance has not made a bad forecast,
    it has made no forecast, and averaging an inf into a mean loss would
    destroy the comparison silently.
    """
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    if np.any(f <= 0):
        raise ValueError(
            f"QLIKE requires a strictly positive forecast; got "
            f"{int(np.sum(f <= 0))} non-positive of {len(f)}")
    if np.any(a <= 0):
        raise ValueError(
            f"QLIKE requires a strictly positive actual; got "
            f"{int(np.sum(a <= 0))} non-positive of {len(a)}")
    ratio = a / f
    return ratio - np.log(ratio) - 1.0


def newey_west_lag(n: int) -> int:
    """floor(4 * (n/100)^(2/9)) — the conventional automatic bandwidth."""
    return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def diebold_mariano(d, lag: int | None = None) -> tuple[float, float, int]:
    """(statistic, two-sided normal p-value, lag) for a loss differential.

    `d` is loss(model A) - loss(model B), so a NEGATIVE statistic favours A.
    The long-run variance is Newey-West with a Bartlett kernel; EVERY
    autocovariance uses the same 1/T normalization — gamma_0 divides by T
    rather than T-1, and gamma_j divides by T rather than T-j — which is both
    the estimator the DM statistic is conventionally reported with and the
    condition under which the Bartlett-weighted sum is positive semi-definite.
    A per-lag 1/(T-j) breaks that guarantee and can drive the long-run variance
    to zero or below, which this function then has to report as no statistic.

    The bandwidth is capped at T-1: a lag with no overlapping products to
    average contributes nothing but an empty mean.

    A differential with no sample variance has no statistic: (nan, nan) rather
    than an infinity, because two forecasts that made literally the same errors
    are not distinguishable at any confidence.
    """
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 2:
        return float("nan"), float("nan"), 0
    if lag is None:
        lag = newey_west_lag(n)
    lag = max(0, min(int(lag), n - 1))
    dev = d - d.mean()
    gamma0 = float(np.mean(dev ** 2))
    if gamma0 <= 0:
        return float("nan"), float("nan"), int(lag)
    lrv = gamma0
    for j in range(1, int(lag) + 1):
        gamma_j = float(np.sum(dev[j:] * dev[:-j]) / n)
        lrv += 2.0 * (1.0 - j / (lag + 1.0)) * gamma_j
    if lrv <= 0:
        return float("nan"), float("nan"), int(lag)
    stat = float(d.mean() / math.sqrt(lrv / n))
    p = float(math.erfc(abs(stat) / math.sqrt(2.0)))
    return stat, p, int(lag)


def out_of_sample_forecasts(rv: pd.Series, min_train: int = 250
                            ) -> pd.DataFrame:
    """Expanding-window one-step HAR forecasts beside the random-walk benchmark.

    One row per forecast, with columns:
      trained_through  the last day whose RV entered the fit
      forecast_for     the day being forecast (always trained_through + 1 in
                       the series' own calendar)
      actual           realized variance on forecast_for
      har              the HAR forecast, after the floor
      rw               the random-walk forecast: RV on trained_through
      har_floored      whether the floor was applied to this row
      n_train          the number of fitted observations behind it

    THE LOOP IS THE CLAIM. Fold i fits on feature rows 0..i-1, whose targets
    are realized variances through `trained_through`, and predicts the target
    of row i. No fitted parameter has ever seen the day it is used to forecast;
    a perturbation test in tests/analyses/test_harrv.py asserts that by
    changing one late day and requiring every earlier forecast to be
    bit-identical.
    """
    feats = har_features(rv).dropna()
    if min_train <= max(HAR_LAGS):
        raise ValueError(
            f"min_train must exceed the {max(HAR_LAGS)}-day monthly lag, got "
            f"{min_train}: a shorter window fits three collinear regressors "
            "on fewer observations than one of them averages")
    if len(feats) <= min_train:
        raise ValueError(
            f"{len(feats):,} usable HAR rows is not more than min_train="
            f"{min_train:,} — no out-of-sample fold can be formed")

    x_all = feats[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    y_all = feats["target"].to_numpy(dtype=float)
    days = feats.index

    rows = []
    for i in range(min_train, len(feats)):
        beta = fit_ols(x_all[:i], y_all[:i])
        raw = float(beta[0] + beta[1:] @ x_all[i])
        floor = float(np.min(y_all[:i][y_all[:i] > 0]))
        floored = raw <= 0.0
        rows.append({
            "trained_through": days[i],
            "forecast_for": rv.index[rv.index.get_loc(days[i]) + 1],
            "actual": y_all[i],
            "har": floor if floored else raw,
            "har_raw": raw,
            "rw": float(x_all[i][0]),          # rv_d IS today's realized variance
            "har_floored": floored,
            "n_train": i,
        })
    out = pd.DataFrame(rows)
    out["har_floored"] = out["har_floored"].astype(bool)
    return out


def compare_losses(out: pd.DataFrame) -> dict:
    """Mean QLIKE for both models, their ratio, and the DM test between them.

    `dm_stat` is NEGATIVE when HAR loses less than the random walk. The sign
    convention is stated here and repeated wherever the number is rendered,
    because a reader who guesses it backwards reads the honest result as its
    opposite.
    """
    actual = out["actual"].to_numpy(dtype=float)
    loss_har = qlike(actual, out["har"].to_numpy(dtype=float))
    loss_rw = qlike(actual, out["rw"].to_numpy(dtype=float))
    stat, p, lag = diebold_mariano(loss_har - loss_rw)
    return {
        "n_forecasts": int(len(out)),
        "qlike_har": float(np.mean(loss_har)),
        "qlike_rw": float(np.mean(loss_rw)),
        "qlike_ratio_har_over_rw": float(np.mean(loss_har) / np.mean(loss_rw)),
        "har_beats_rw": bool(np.mean(loss_har) < np.mean(loss_rw)),
        "dm_stat": stat,
        "dm_p_value": p,
        "dm_lag": lag,
        "n_har_floored": int(out["har_floored"].sum()),
    }
