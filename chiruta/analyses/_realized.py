"""Realized-volatility math on the prepared 1-minute frame. Not a capability
(underscore prefix: skipped by chiruta.analyses.discover()).

WHAT THIS IS FOR. `chiruta/analyses/volatility.py` bins trades on a 5-day rolling
standard deviation of DAILY closes — one number per day, built from six closes.
Everything here is built from the 390 one-minute bars the frame already
carries, which `chiruta.engine.data.prepare_data` hands every capability and which no
capability had ever read as a volatility panel. That is the whole distance
between "realized volatility" as the term is used in this repository today and
as it is used in the literature cited below.

METHOD SOURCES.
  * Realized variance and the 5-minute sampling convention — Torben G.
    Andersen, Tim Bollerslev, Francis X. Diebold & Paul Labys, "The
    Distribution of Realized Exchange Rate Volatility", JASA 96(453), 2001,
    42-55; and "Modeling and Forecasting Realized Volatility", Econometrica
    71(2), 2003, 579-625. The volatility SIGNATURE plot — mean RV against
    sampling interval — is their diagnostic for the bias microstructure noise
    puts into high-frequency RV; `volatility_signature` reproduces it so the
    default 5-minute interval can be checked on your own data rather than
    adopted by reputation.
  * Realized semivariance — Ole E. Barndorff-Nielsen, Silja Kinnebrock &
    Neil Shephard, "Measuring Downside Risk: Realised Semivariance", in
    *Volatility and Time Series Econometrics: Essays in Honor of Robert F.
    Engle* (OUP, 2010). RS-minus + RS-plus = RV by construction, and a test
    pins that rather than trusting it.
  * Bipower variation — Ole E. Barndorff-Nielsen & Neil Shephard, "Power and
    Bipower Variation with Stochastic Volatility and Jumps", Journal of
    Financial Econometrics 2(1), 2004, 1-37; and "Econometrics of Testing for
    Jumps in Financial Economics Using Bipower Variation", JFE 4(1), 2006,
    1-30. The finite-sample factor n/(n-1) is theirs.
  * The jump test — Suzanne S. Lee & Per A. Mykland, "Jumps in Financial
    Markets: A New Nonparametric Test and Jump Dynamics", Review of Financial
    Studies 21(6), 2008, 2535-2563. Window lengths from their Table 1.
  * Intraday periodicity — Torben G. Andersen & Tim Bollerslev, "Intraday
    Periodicity and Volatility Persistence in Financial Markets", Journal of
    Empirical Finance 4(2-3), 1997, 115-158; the robustness argument for a
    median-based (rather than mean-based) periodicity estimate is Kris Boudt,
    Christophe Croux & Sebastien Laurent, "Robust Estimation of Intraweek
    Periodicity in Volatility and Jump Detection", Journal of Empirical
    Finance 18(2), 2011, 353-367.

ONE ANNUALIZATION, AND IT IS NOT SPELLED HERE. `annualize_variance` multiplies
by `chiruta.engine.metrics.TRADING_DAYS`. Writing `252` in this package would create a
second constant able to disagree with the frozen one that every Sharpe in the
repository is already denominated in; a test pins the anchor exactly.

THE PRICE PATH, STATED BECAUSE IT IS A CHOICE. A session's path is the first
bar's OPEN followed by every bar's CLOSE, so the opening minute's own move is
inside the session and the overnight gap is outside it. The alternative —
starting at the first bar's close — silently discards the single most
informative minute of the US session. The overnight gap is measured
separately (`overnight_log_return`) and never folded into RV, which is what
makes the intraday/overnight split in `chiruta/analyses/realized_vol.py` a real
decomposition rather than a re-labelling.

WHAT DECIDES THE SHAPE OF THE SIGNATURE, as algebra rather than as a story.
Summing k consecutive fine returns and squaring gives the sum of their squares
PLUS twice their within-block cross-products, so

    RV(coarse) − RV(fine) = 2 × (sum of within-block cross-products)

and the ordering of the signature across the sampling grid is decided by
intraday return AUTOCOVARIANCE and by nothing else. THERE IS NO AVERAGING STEP
ANYWHERE ON THIS PATH TO APPEAL TO: `chiruta.engine.data.AlpacaProvider.fetch_bars`
passes the vendor's OHLCV through unchanged, and a one-minute bar's `close` is
the LAST TRADE PRINT of that minute — a single trade, carrying whatever noise a
single trade carries, not a time- or volume-weighted mean. Explaining a flat
signature as bar aggregation having "averaged the noise away" would be wrong:
that mechanism does not exist in this data path.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from chiruta.engine.metrics import TRADING_DAYS

#: One US regular-trading-hours session, in one-minute bars (09:30..15:59).
#: Both data sources this repository serves are RTH-only minute grids
#: (chiruta.engine.data.AlpacaProvider; the CSV provider in
#: chiruta/data/csv_source.py serves the same RTH minutes), so this is a property of the served data, not an assumption
#: about exchanges in general. A session with any other bar count is EXCLUDED
#: from the signature plot and counted, never silently resampled.
SESSION_MINUTES = 390

#: Sampling intervals for the volatility signature: the exact divisors of a
#: full session. Exact divisors only, so every interval partitions the session
#: with no stub bar — a stub would put a different number of returns into the
#: coarse grids and the comparison the plot exists to make would be confounded
#: by that rather than by microstructure noise.
SIGNATURE_GRID = (1, 2, 3, 5, 6, 10, 13, 15, 26, 30, 39, 65, 78, 130, 195, 390)

#: The sampling interval every capability in this family uses: the 5-minute
#: convention of Andersen, Bollerslev, Diebold & Labys; re-check it on
#: your own data with `volatility_signature`. Named once so the six
#: capabilities cannot drift into two conventions.
DEFAULT_SAMPLING_MINUTES = 5

#: E|Z| for a standard normal — the constant both bipower variation and the
#: Lee-Mykland statistic are scaled by.
MU_1 = math.sqrt(2.0 / math.pi)

#: The local-window length K by sampling frequency, used by `lee_mykland`.
#:
#: PROVENANCE, STATED HONESTLY BECAUSE IT COULD NOT BE VERIFIED. These values
#: were transcribed as Lee & Mykland's (2008) Table 1 recommendations. THEY
#: HAVE NOT BEEN CHECKED AGAINST THE PRIMARY SOURCE — the paper is not in
#: this repository and no secondary source available here was authoritative
#: enough to confirm a specific table cell.
#:
#: WHAT IS ODD ABOUT THEM, said plainly rather than smoothed over: K falls
#: 270 -> 156 -> 78 across 1-, 5- and 15-minute sampling and then RISES to 110
#: at 30 minutes. That non-monotonicity is the shape a transcription error
#: produces AND a shape a real table can legitimately have, and nothing here
#: can distinguish the two.
#:
#: THE VALUES ARE THEREFORE LEFT EXACTLY AS THEY ARE. Adjusting them to look
#: monotonic would replace an unverified published constant with an invented
#: one, which is strictly worse: the first is a citation this repository cannot
#: yet check, the second is a number nobody ever published. What is done
#: instead is to MEASURE the consequence — `chiruta/analyses/jump_risk.py` sweeps K and
#: serves the detection count at each, so a reader can see how much the
#: unverified constant actually moves the answer on their own data.
LM_WINDOW = {1: 270, 5: 156, 15: 78, 30: 110}

#: The one-line disclosure every consumer of LM_WINDOW must serve. Spelled once
#: so the capability description, the served note and this module cannot drift
#: into three different accounts of the same uncertainty.
LM_WINDOW_PROVENANCE = (
    "the local-window length K is transcribed as Lee & Mykland (2008) Table 1 "
    "and is UNVERIFIED against the primary source by this repository; the "
    "sensitivity sweep beside the result is what stands in for that check")

#: The K values `jump_risk` sweeps, so the cost of the unverified constant is a
#: measured number rather than an unknown. Spans the whole range LM_WINDOW
#: contains, so the sweep brackets any plausible transcription of it.
LM_WINDOW_SWEEP = (78, 110, 156, 270)


def annualize_variance(daily_variance):
    """Daily variance -> annual variance, at the frozen trading-day count."""
    return daily_variance * TRADING_DAYS


def annualized_vol_pct(daily_variance):
    """Daily variance -> annualized volatility in PERCENT (the units a
    volatility signature plot is read in)."""
    return np.sqrt(annualize_variance(daily_variance)) * 100.0


def log_returns(prices) -> np.ndarray:
    """Successive log returns of a price path."""
    p = np.asarray(prices, dtype=float)
    if len(p) < 2:
        return np.empty(0, dtype=float)
    return np.diff(np.log(p))


def session_path(day_frame: pd.DataFrame) -> np.ndarray:
    """One session's price path: first bar OPEN, then every bar CLOSE."""
    ordered = day_frame.sort_values("caldt")
    return np.concatenate(([float(ordered["open"].iloc[0])],
                           ordered["close"].to_numpy(dtype=float)))


def session_paths(frame: pd.DataFrame) -> dict:
    """{day -> price path}, sorted once. Every statistic here reuses this."""
    ordered = frame.sort_values("caldt")
    out = {}
    for day, block in ordered.groupby("day", sort=True):
        out[day] = np.concatenate(([float(block["open"].iloc[0])],
                                   block["close"].to_numpy(dtype=float)))
    return out


def sample_indices(n_bars: int, minutes: int) -> list[int]:
    """Grid indices into a price path of n_bars+1 prices.

    0, m, 2m, ... and THEN the final price if the grid does not land on it.
    The stub matters: without it a ragged session's last move is silently
    dropped, which biases RV down on exactly the short and late-open sessions
    the coverage scalars already flag as irregular.
    """
    if minutes < 1:
        raise ValueError(f"sampling interval must be >= 1 minute, got {minutes}")
    idx = list(range(0, n_bars + 1, minutes))
    if not idx or idx[-1] != n_bars:
        idx.append(n_bars)
    return idx


def sampled_returns(path: np.ndarray, minutes: int) -> np.ndarray:
    """Log returns of a path sampled every `minutes` bars (plus the stub)."""
    idx = sample_indices(len(path) - 1, minutes)
    return log_returns(path[idx])


def returns_panel(frame: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """[day, position, ret] — every sampled intraday log return, in time order.

    `position` is the return's index WITHIN its session, counted from the open,
    which is what the intraday periodicity factor is estimated over. Overnight
    returns are absent by construction: the panel never spans a session
    boundary.
    """
    rows = []
    for day, path in session_paths(frame).items():
        r = sampled_returns(path, minutes)
        if len(r) == 0:
            continue
        rows.append(pd.DataFrame({"day": day,
                                  "position": np.arange(len(r)),
                                  "ret": r}))
    if not rows:
        return pd.DataFrame(columns=["day", "position", "ret"])
    return pd.concat(rows, ignore_index=True)


def realized_variance(frame: pd.DataFrame,
                      minutes: int = DEFAULT_SAMPLING_MINUTES) -> pd.Series:
    """RV_t = sum of squared sampled intraday log returns (ABDL 2001, 2003)."""
    out = {day: float(np.sum(sampled_returns(path, minutes) ** 2))
           for day, path in session_paths(frame).items()}
    return pd.Series(out, name=f"rv_{minutes}min").sort_index()


def realized_semivariance(frame: pd.DataFrame,
                          minutes: int = DEFAULT_SAMPLING_MINUTES
                          ) -> pd.DataFrame:
    """RS-minus / RS-plus (Barndorff-Nielsen, Kinnebrock & Shephard 2010).

    A zero return contributes to NEITHER half, which is why the two sum to RV:
    r^2 * 1{r<0} + r^2 * 1{r>0} = r^2 for every r including zero.
    """
    rows = {}
    for day, path in session_paths(frame).items():
        r = sampled_returns(path, minutes)
        rows[day] = (float(np.sum(r[r < 0] ** 2)), float(np.sum(r[r > 0] ** 2)))
    frame_out = pd.DataFrame.from_dict(rows, orient="index",
                                       columns=["rs_neg", "rs_pos"])
    return frame_out.sort_index()


def bipower_variation(frame: pd.DataFrame,
                      minutes: int = DEFAULT_SAMPLING_MINUTES) -> pd.Series:
    """BV_t = mu1^-2 * (n/(n-1)) * sum |r_i| |r_{i-1}| (BNS 2004, 2006).

    The n/(n-1) factor is the finite-sample correction BNS state; at the
    5-minute grid n is 78 and the factor is 1.3%, which is not negligible next
    to the jump component it is subtracted from.

    Days with fewer than two sampled returns get NaN, not zero: a bipower
    variation cannot be formed from one return, and zero would read as "no
    continuous variation" — the opposite of "not measurable".
    """
    out = {}
    for day, path in session_paths(frame).items():
        r = np.abs(sampled_returns(path, minutes))
        n = len(r)
        if n < 2:
            out[day] = float("nan")
            continue
        out[day] = float((1.0 / MU_1 ** 2) * (n / (n - 1))
                         * np.sum(r[1:] * r[:-1]))
    return pd.Series(out, name=f"bv_{minutes}min").sort_index()


def jump_component(rv: pd.Series, bv: pd.Series) -> pd.DataFrame:
    """[jump, jump_share] with the jump truncated at zero (BNS 2006).

    BV is a noisy estimator of the continuous variation, so RV - BV is
    negative on plenty of jump-free days; the published measure truncates,
    and the truncation is why `jump_share` can never be read as an unbiased
    proportion. It is reported beside the untruncated difference so a reader
    can see how often the truncation bound.
    """
    raw = rv - bv
    jump = raw.clip(lower=0.0)
    share = (jump / rv).where(rv > 0)
    return pd.DataFrame({"rv": rv, "bv": bv, "jump_raw": raw,
                         "jump": jump, "jump_share": share})


def within_session_autocorr(frame: pd.DataFrame, minutes: int = 1,
                            lag: int = 1) -> float:
    """Lag-`lag` autocorrelation of sampled returns, WITHIN sessions only.

    THE DIAGNOSTIC THE SIGNATURE PLOT'S SHAPE ACTUALLY TURNS ON. The identity
    in the module docstring says RV(coarse) − RV(fine) is twice the sum of
    within-block cross-products, so what decides whether a signature slopes up
    or down is the SIGN of this number. Bid-ask bounce (Roll 1984) makes it
    strongly NEGATIVE; a positive value is direct evidence that the fine grid
    carries no such noise.

    Pairs never span a session boundary: the overnight gap is not a return in
    this panel and an autocorrelation computed across it would be measuring the
    close-to-open jump. Computed pooled across sessions around one global mean,
    which is the estimator the diagnostic is conventionally reported with.
    """
    panel = returns_panel(frame, minutes)
    if panel.empty:
        raise ValueError("no sampled returns: cannot measure autocorrelation")
    a, b = [], []
    for _day, block in panel.groupby("day", sort=True):
        r = block.sort_values("position")["ret"].to_numpy(dtype=float)
        if len(r) > lag:
            a.append(r[lag:])
            b.append(r[:-lag])
    if not a:
        raise ValueError(
            f"no session has more than {lag} sampled return(s) at "
            f"{minutes}-minute sampling")
    x = np.concatenate(a)
    y = np.concatenate(b)
    both = np.concatenate([x, y])
    mean = float(both.mean())
    var = float(np.mean((both - mean) ** 2))
    if var <= np.finfo(float).eps * max(float(np.mean(both ** 2)),
                                        np.finfo(float).tiny):
        return float("nan")
    return float(np.mean((x - mean) * (y - mean)) / var)


def volatility_signature(frame: pd.DataFrame, grid=SIGNATURE_GRID,
                         full_session_bars: int = SESSION_MINUTES
                         ) -> pd.DataFrame:
    """Mean RV by sampling interval, over FULL sessions only (ABDL).

    Partial sessions are excluded and the count is carried in
    `.attrs["n_days_excluded"]`. Mixing them in would let the coarse grids
    average a different day population than the fine ones, and the plot's
    whole content is the comparison ACROSS grids.
    """
    paths = {day: path for day, path in session_paths(frame).items()
             if len(path) - 1 == full_session_bars}
    excluded = frame["day"].nunique() - len(paths)
    if not paths:
        raise ValueError(
            f"no full {full_session_bars}-bar session in the frame "
            f"({frame['day'].nunique():,} days seen) — the volatility "
            "signature has nothing to compare across sampling grids")
    rows = []
    for minutes in grid:
        rv = np.array([np.sum(sampled_returns(p, minutes) ** 2)
                       for p in paths.values()])
        rows.append({"minutes": int(minutes),
                     "n_returns_per_day": full_session_bars // minutes,
                     "mean_rv": float(np.mean(rv)),
                     "median_rv": float(np.median(rv)),
                     "ann_vol_pct": float(annualized_vol_pct(np.mean(rv))),
                     "n_days": int(len(rv))})
    out = pd.DataFrame(rows)
    base = float(out.loc[out["minutes"] == DEFAULT_SAMPLING_MINUTES,
                         "mean_rv"].iloc[0])
    out["rv_over_5min"] = out["mean_rv"] / base
    out.attrs["n_days_excluded"] = int(excluded)
    out.attrs["full_session_bars"] = int(full_session_bars)
    return out


def intraday_periodicity(frame: pd.DataFrame,
                         minutes: int = DEFAULT_SAMPLING_MINUTES,
                         min_days: int = 10) -> pd.Series:
    """The time-of-day volatility factor f_j, indexed by intraday position.

    MEDIAN absolute return per position, normalised so mean(f^2) = 1. Median
    rather than mean on Boudt, Croux & Laurent's (2011) argument: a
    periodicity factor estimated with a non-robust scale is inflated by the
    very jumps the factor is used to detect, so a mean-based factor makes the
    jump test less able to see the jumps that contaminated it.

    THE ESTIMATE IS IN-SAMPLE. f_j is computed over the same days the test is
    then applied to, so the adjustment is not out-of-sample and a day that
    contributed to the factor is being judged partly against itself. This is
    the standard practice in the cited literature and it is a real limitation,
    stated wherever the jump numbers are served.
    """
    panel = returns_panel(frame, minutes)
    if panel.empty:
        raise ValueError("no sampled returns: cannot estimate periodicity")
    grouped = panel.assign(abs_ret=panel["ret"].abs()).groupby("position")
    med = grouped["abs_ret"].median()
    counts = grouped["abs_ret"].size()
    med = med[counts >= min_days]
    if med.empty or float(np.mean(med.values ** 2)) <= 0:
        raise ValueError(
            f"no intraday position observed on at least {min_days} days — "
            "the periodicity factor would be estimated from single sessions")
    factor = med / math.sqrt(float(np.mean(med.values ** 2)))
    factor.name = "periodicity"
    return factor


def _gumbel_constants(n: int) -> tuple[float, float]:
    """C_n and S_n from Lee & Mykland (2008), equations (8)-(9)."""
    ln_n = math.log(n)
    root = math.sqrt(2.0 * ln_n)
    c_n = (root / MU_1
           - (math.log(math.pi) + math.log(ln_n)) / (2.0 * MU_1 * root))
    s_n = 1.0 / (MU_1 * root)
    return c_n, s_n


def lee_mykland(frame: pd.DataFrame,
                minutes: int = DEFAULT_SAMPLING_MINUTES,
                window: int | None = None, alpha: float = 0.01,
                deseasonalize: bool = True) -> pd.DataFrame:
    """The Lee-Mykland (2008) jump test, seasonally adjusted by default.

    Returns [day, position, ret, sigma, statistic, xi, is_jump] for every
    return that has a local volatility estimate behind it.

    THE SEASONAL ADJUSTMENT IS NOT OPTIONAL IN PRACTICE. The US session's
    volatility is several times higher in its first minutes than at midday
    (Andersen & Bollerslev 1997), and the test compares a return to a LOCAL
    volatility estimated from the K preceding returns — which, for a return
    near the open, are mostly the previous session's quiet close. Without the
    adjustment the opening bins are flagged as jumps because they are opening
    bins. `deseasonalize=False` exists so a test can demonstrate exactly that
    and is not a supported way to run the capability.

    THE LOCAL WINDOW CROSSES SESSION BOUNDARIES. The return series is intraday
    returns concatenated in time order with the overnight gap removed, so the
    K-return window behind an early return reaches into the prior session.
    That is what the cited implementation does; the alternative — restarting
    the estimator each morning — leaves the first K returns of every session
    untested, which is where the jumps are.
    """
    if window is None:
        if minutes not in LM_WINDOW:
            raise ValueError(
                f"no local window is recorded for {minutes}-minute sampling "
                f"(LM_WINDOW covers {sorted(LM_WINDOW)}, and see its "
                "provenance note — those values are themselves unverified "
                "against the primary source); pass `window` explicitly and "
                "say where the number came from")
        window = LM_WINDOW[minutes]
    panel = returns_panel(frame, minutes)
    if len(panel) <= window:
        raise ValueError(
            f"{len(panel):,} sampled returns is not more than the "
            f"{window}-return local window — no statistic can be formed")

    if deseasonalize:
        factor = intraday_periodicity(frame, minutes)
        f = panel["position"].map(factor).fillna(1.0).to_numpy(dtype=float)
    else:
        f = np.ones(len(panel), dtype=float)
    r = panel["ret"].to_numpy(dtype=float) / f

    # sigma_i^2 = (1/(K-2)) * sum_{j=i-K+2}^{i-1} |r_j| |r_{j-1}|   (LM eq. 7)
    prod = np.abs(r[1:]) * np.abs(r[:-1])          # prod[k] pairs r[k+1], r[k]
    csum = np.concatenate(([0.0], np.cumsum(prod)))
    n = len(r)
    sigma = np.full(n, np.nan)
    for i in range(window - 1, n):
        # csum[i-1] - csum[i-K+1] is prod[i-K+1 .. i-2], which is exactly the
        # K-2 products |r_j||r_{j-1}| for j = i-K+2 .. i-1: strictly BEFORE r_i.
        # Including prod[i-1] (= |r_i||r_{i-1}|) would let the return under test
        # inflate its own denominator and suppress its own statistic.
        total = csum[i - 1] - csum[i - window + 1]
        sigma[i] = math.sqrt(total / (window - 2))

    stat = np.divide(r, sigma, out=np.full(n, np.nan), where=sigma > 0)
    tested = ~np.isnan(stat)
    c_n, s_n = _gumbel_constants(max(int(tested.sum()), 2))
    xi = (np.abs(stat) - c_n) / s_n
    beta_star = -math.log(-math.log(1.0 - alpha))

    out = panel.copy()
    out["sigma"] = sigma
    out["statistic"] = stat
    out["xi"] = xi
    out["is_jump"] = tested & (xi > beta_star)
    out.attrs["window"] = int(window)
    out.attrs["alpha"] = float(alpha)
    out.attrs["beta_star"] = float(beta_star)
    out.attrs["c_n"] = float(c_n)
    out.attrs["s_n"] = float(s_n)
    out.attrs["deseasonalized"] = bool(deseasonalize)
    out.attrs["n_tested"] = int(tested.sum())
    return out


def session_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    """[open, high, low, close] per day, from the MINUTE BARS.

    Deliberately not the frame's daily columns. `dOpen` comes from a separate
    1D fetch whose session definition is the vendor's, and every other
    statistic in this family is built from the RTH minute grid; a range
    estimator fed a daily bar that includes pre-market would be measuring a
    different session from the realized variance it is compared against. One
    price basis, stated, is worth more than a marginally wider range.
    """
    ordered = frame.sort_values("caldt")
    out = ordered.groupby("day").agg(open=("open", "first"),
                                     high=("high", "max"),
                                     low=("low", "min"),
                                     close=("close", "last"),
                                     n_bars=("close", "size"))
    return out.sort_index()


def overnight_log_return(ohlc: pd.DataFrame) -> pd.Series:
    """log(open_t / close_{t-1}) — NaN on the first session, which has no
    predecessor and must never be given one."""
    out = np.log(ohlc["open"] / ohlc["close"].shift(1))
    out.name = "overnight"
    return out


def vol_of_vol(rv: pd.Series, window: int = 22) -> pd.Series:
    """Rolling standard deviation of DAILY LOG CHANGES in realized volatility,
    annualized.

    A DEFINITION CHOSEN, NOT INHERITED. There is no single canonical daily
    vol-of-vol: the options literature reads it off the volatility surface,
    which this repository has no data for. This is the realized analogue —
    the volatility of log realized VOLATILITY (not variance), which is the
    scale the HAR literature works in because log RV is roughly Gaussian while
    RV is not. Stated wherever the number is served, so nobody reads it as
    the option-implied quantity of the same name.
    """
    log_vol = np.log(np.sqrt(rv.where(rv > 0)))
    return (log_vol.diff().rolling(window, min_periods=window).std(ddof=1)
            * math.sqrt(TRADING_DAYS)).rename(f"volvol_{window}d")


def time_of_day_profile(frame: pd.DataFrame,
                        minutes: int = 30) -> pd.DataFrame:
    """Return and volatility by intraday bin — the U-shape, as a table.

    Both halves are reported because they answer different questions: the mean
    RETURN says where the drift is and is almost always indistinguishable from
    zero; the mean SQUARED return says where the risk is and is not.
    """
    panel = returns_panel(frame, minutes)
    if panel.empty:
        raise ValueError("no sampled returns: cannot build a time-of-day table")
    grouped = panel.groupby("position")["ret"]
    out = pd.DataFrame({
        "mean_ret_bp": grouped.mean() * 1e4,
        "mean_abs_ret_bp": grouped.apply(lambda s: s.abs().mean()) * 1e4,
        "mean_sq_ret": grouped.apply(lambda s: float(np.mean(s ** 2))),
        "n": grouped.size(),
    })
    out["variance_share_pct"] = (out["mean_sq_ret"] * out["n"]
                                 / float((panel["ret"] ** 2).sum())
                                 * 100.0)
    start = pd.Timestamp("1900-01-01 09:30")
    out["bin_start"] = [(start + pd.Timedelta(minutes=int(p) * minutes)).strftime("%H:%M")
                        for p in out.index]
    return out.reset_index()
