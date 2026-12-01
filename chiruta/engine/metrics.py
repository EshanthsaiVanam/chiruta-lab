"""Performance metrics — math ported EXACTLY from an earlier standalone
implementation.

Functions: summary_statistics / monthly_performance_table / price2return,
bootstrap Sharpe CI (an algebraically identical variant with a different op
order exists; the form here is the standard), block_bootstrap /
compute_path_metrics (RUIN_THRESHOLD is a parameter with an unchanged
default).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _clean(returns) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    return r[~np.isnan(r)]


# -- price2return (copy exactly) ----------------------------------------------
def price2return(price, n: int = 1) -> np.ndarray:
    price = np.array(price)
    T = len(price)
    y = np.full_like(price, np.nan, dtype=float)
    if T > n:
        y[n:] = price[n:] / price[:T - n] - 1
    return y


# -- scalar helpers: exactly the summary_statistics expressions ---------------
def sharpe_ratio(returns) -> float:
    r = _clean(returns)
    s = np.std(r, ddof=0)
    return float(np.mean(r) / s * np.sqrt(TRADING_DAYS)) if s > 0 else 0.0


def cagr(returns) -> float:
    r = _clean(returns)
    total_return = np.prod(1 + r) - 1
    num_years = len(r) / TRADING_DAYS
    return float((1 + total_return) ** (1 / num_years) - 1) if num_years > 0 else 0.0


def max_drawdown(returns) -> float:
    r = _clean(returns)
    if len(r) == 0:
        return 0.0
    nav = np.cumprod(1 + r)
    peak = np.maximum.accumulate(nav)
    return float(np.min((nav - peak) / peak))


# -- summary_statistics (copy exactly) ----------------------------------------
def summary_statistics(dailyReturns) -> pd.DataFrame:
    tradingDays = 252
    dailyReturns = np.array(dailyReturns)
    dailyReturns = dailyReturns[~np.isnan(dailyReturns)]
    totalReturn = np.prod(1 + dailyReturns) - 1
    numYears = len(dailyReturns) / tradingDays
    CAGR = (1 + totalReturn)**(1/numYears) - 1 if numYears > 0 else 0
    volatility = np.std(dailyReturns, ddof=0) * np.sqrt(tradingDays)
    sharpeRatio = (np.mean(dailyReturns) / np.std(dailyReturns, ddof=0)
                   * np.sqrt(tradingDays)) if np.std(dailyReturns, ddof=0) > 0 else 0
    nav = np.cumprod(1 + dailyReturns)
    peak = np.maximum.accumulate(nav)
    drawdown = (nav - peak) / peak
    MDD = np.min(drawdown)
    win_days = np.sum(dailyReturns > 0)
    loss_days = np.sum(dailyReturns < 0)
    total_trading = win_days + loss_days
    win_rate = (win_days / total_trading * 100) if total_trading > 0 else 0
    metrics = ["Total Return (%)", "CAGR (%)", "Volatility (%)",
               "Sharpe Ratio", "Max Drawdown (%)", "Win Rate (%)",
               "Win Days", "Loss Days"]
    values = [f"{totalReturn*100:.4f}", f"{CAGR*100:.4f}",
              f"{volatility*100:.4f}", f"{sharpeRatio:.6f}",
              f"{MDD*100:.4f}", f"{win_rate:.2f}",
              f"{win_days}", f"{loss_days}"]
    return pd.DataFrame({'Metric': metrics, 'Value': values})


# -- monthly_performance_table (copy exactly) ---------------------------------
def monthly_performance_table(returns, dates) -> pd.DataFrame:
    returns_series = pd.Series(returns, index=pd.DatetimeIndex(dates))
    returns_series = returns_series[~np.isnan(returns_series)]
    df = pd.DataFrame({'return': returns_series,
                       'year': returns_series.index.year,
                       'month': returns_series.index.month})
    monthly_returns = (df.groupby(['year', 'month'])['return']
                       .apply(lambda x: np.prod(1 + x) - 1)
                       .reset_index())
    pivot_table = monthly_returns.pivot(index='year', columns='month',
                                        values='return')
    pivot_table['Year Total'] = pivot_table.apply(
        lambda row: np.prod(1 + row.dropna()) - 1
        if not row.dropna().empty else np.nan, axis=1)
    formatted = pivot_table.apply(
        lambda col: col.map(
            lambda x: f"{x*100:.2f}%" if not pd.isna(x) else ""))
    month_names = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
                   7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'}
    return formatted.rename(columns=month_names)


# -- bootstrap Sharpe CI -------------------------------------------------------
def bootstrap_sharpe_ci(returns, n_resamples: int = 1000, ci: float = 0.95,
                        seed: int = 42) -> tuple[float, float, float]:
    """Return (point_sharpe, ci_low, ci_high) via iid resampling."""
    r = _clean(returns)
    rng = np.random.default_rng(seed)
    sharpes = []
    for _ in range(n_resamples):
        sample = rng.choice(r, size=len(r), replace=True)
        sr = (np.mean(sample) / np.std(sample, ddof=0)
              * np.sqrt(TRADING_DAYS)) if np.std(sample, ddof=0) > 0 else 0
        sharpes.append(sr)
    lo = float(np.percentile(sharpes, (1 - ci) / 2 * 100))
    hi = float(np.percentile(sharpes, (1 - (1 - ci) / 2) * 100))
    return sharpe_ratio(r), lo, hi


# -- block_bootstrap -----------------------------------------------------------
def block_bootstrap(returns, n_sim: int, block_size: int,
                    rng: np.random.Generator) -> np.ndarray:
    """Returns array of shape (n_sim, T) — resampled return sequences."""
    T = len(returns)
    n_blocks = math.ceil(T / block_size)
    max_start = T - block_size
    sims = np.empty((n_sim, T), dtype=np.float64)
    for i in range(n_sim):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        blocks = [returns[s:s + block_size] for s in starts]
        resampled = np.concatenate(blocks)[:T]
        sims[i] = resampled
    return sims


# -- compute_path_metrics (copy exactly; RUIN_THRESHOLD -> parameter) ----------
def compute_path_metrics(sim_returns: np.ndarray, aum_0: float,
                         ruin_threshold: float = 0.50) -> dict:
    """Given (n_sim, T) return array, compute per-path metrics."""
    n_sim, T = sim_returns.shape
    n_years = T / 252

    growth = 1 + sim_returns
    cum_prod = np.cumprod(growth, axis=1)
    aum_paths = aum_0 * cum_prod

    final_aum = aum_paths[:, -1]
    total_ret = final_aum / aum_0 - 1
    cagr_paths = (1 + total_ret) ** (1 / n_years) - 1

    mean_r = np.mean(sim_returns, axis=1)
    std_r = np.std(sim_returns, axis=1, ddof=0)
    sharpe = np.where(std_r > 0, mean_r / std_r * np.sqrt(252), 0)

    peak = np.maximum.accumulate(cum_prod, axis=1)
    dd = (cum_prod - peak) / peak
    mdd = np.min(dd, axis=1)

    ruin = np.any(aum_paths < aum_0 * ruin_threshold, axis=1)

    return {
        'aum_paths': aum_paths,
        'final_aum': final_aum,
        'cagr': cagr_paths,
        'sharpe': sharpe,
        'mdd': mdd,
        'ruin': ruin,
    }
