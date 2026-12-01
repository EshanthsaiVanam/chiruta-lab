"""ONE definition of the parameter grid and the trial-return matrix.

Underscore prefix: not auto-registered by `analyses.discover()`.

WHY THIS IS SHARED. `walk_forward` and `dsr_pbo` both
need "the set of parameter configurations a researcher would have tried", and
they need the SAME one — walk_forward re-optimizes over it, and dsr_pbo deflates
by its size. Two definitions would let the Deflated Sharpe Ratio be corrected
for a trial count that no capability actually ran, which is a worse defect than
not computing it at all: it would look like a multiple-testing correction while
correcting for the wrong multiplicity.

WHAT THE PARAMETER IS, AND WHY THERE IS ONLY ONE.
`setup_bars`. That choice is inherited, not invented: the `sensitivity` capability
already treats `setup_bars` as THE swept parameter, via
`dataclasses.replace(ctx.config, setup_bars=v)`, and records why the spec's own
`params.or_candles` is not swept — "the spec's params.or_candles is inert — the
signal reads the engine-sliced window" (its module docstring).
`EngineConfig` has no other knob that changes the SIGNAL rather than the costs
(`_ENGINE_KEYS` in `chiruta/engine/engine.py` is a closed six), and commission is a
cost sweep, not a parameter a researcher optimizes.

So the trial space here is ONE-DIMENSIONAL and small. That is stated plainly
rather than dressed up, because it directly bounds what `dsr_pbo` can claim:
see the trial-count honesty note in that module, which is its load-bearing
caveat.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from chiruta.engine.engine import EngineConfig, run_backtest
from chiruta.engine.metrics import price2return

#: setup_bars sweep half-width. base-4..base+4, clamped at >= 1, so a base of 5
#: yields 9 configurations. Wider than sensitivity.py's +/-2 (which asks a
#: different question — are the IMMEDIATE neighbours stable) because a
#: walk-forward needs a plausible search space to select within, and a deflation
#: needs a trial count that reflects a real search.
GRID_RADIUS = 4

#: The entry type this grid is defined for. `sensitivity`
#: records the reason it is the only one: "stop_trigger strategies have no
#: setup_bars analog in v1". For stop_trigger, `setup_bars` selects which bar's
#: open the signal may read, so sweeping it changes the CONTRACT
#: rather than tuning a parameter.
SUPPORTED_ENTRY_TYPE = "next_bar_open"

#: Proportional multipliers `param_sweep` applies to a
#: declared `spec.params` value — 0.5x .. 1.5x the base, base itself included
#: so the reported base-value row is a real evaluated point and not an
#: interpolation. Distinct from `GRID_RADIUS` above: that radius is an
#: additive offset meaningful for `setup_bars`, a bar COUNT with a natural
#: unit of 1; a signal parameter such as a Sharpe multiplier or an RSI
#: threshold has no such natural unit, so the grid here is defined
#: PROPORTIONALLY to whatever base the spec declares, added beside
#: `param_grid` rather than folded into it — `param_grid`/`trial_matrix`
#: remain the setup_bars-only producers `dsr_pbo`/`walk_forward` already
#: read, unchanged by this addition (their outputs stay byte-identical).
SIGNAL_PARAM_MULTIPLIERS = (0.5, 0.75, 1.0, 1.25, 1.5)


def signal_param_grid(base: float,
                      multipliers=SIGNAL_PARAM_MULTIPLIERS) -> list:
    """Proportional sweep around one declared `spec.params` value.

    `base * m` for each `m` in `multipliers`, deduplicated and sorted. If
    `base` is an `int` (a period, a count) every candidate is rounded back to
    `int` before dedup, so e.g. a base of 2 collapses some multipliers onto
    the same integer rather than producing a fractional "period" nothing
    downstream can use — a smaller, honestly-reported trial count rather than
    an invented one. `base` a `float` (a multiplier, a threshold) keeps full
    precision.

    Raises on `base == 0`: every multiplier maps 0 to 0, which is a single
    point wearing a five-point grid's name.
    """
    if isinstance(base, bool) or not isinstance(base, (int, float)):
        raise ValueError(
            f"signal_param_grid needs an int or float base, got "
            f"{type(base).__name__}")
    if base == 0:
        raise ValueError(
            "signal_param_grid needs a nonzero base value: every "
            "multiplier maps 0 to 0, collapsing the grid to one point")
    values = {base * m for m in multipliers}
    if isinstance(base, int):
        values = {int(round(v)) for v in values}
    return sorted(values)


def param_grid(base: int, radius: int = GRID_RADIUS) -> list[int]:
    """setup_bars values base-radius..base+radius, clamped >= 1, sorted unique.

    Clamped rather than shifted: a base of 2 yields [1..6], not [1..9]. The grid
    is what a researcher could plausibly have tried around this base, and
    inventing extra high values to keep the count constant would inflate the
    trial count `dsr_pbo` deflates by — which is exactly the number that must
    not be inflated.
    """
    return sorted({max(1, v) for v in range(base - radius, base + radius + 1)})


def config_for(config: EngineConfig, setup_bars: int) -> EngineConfig:
    """The engine config for one grid point. `dataclasses.replace`, exactly as
    `sensitivity` does it — the engine loop is never
    reimplemented, only reconfigured."""
    return dataclasses.replace(config, setup_bars=setup_bars)


def run_config(frame: pd.DataFrame, config: EngineConfig, params: dict,
               generate) -> pd.DataFrame:
    """One frozen-engine run. Thin by design: every caller must
    go through the same call so no capability can quietly differ."""
    results, _diag = run_backtest(frame, config, params, generate)
    return results


def daily_returns(results: pd.DataFrame) -> np.ndarray:
    """Daily returns from an engine result's AUM column, NaNs dropped.

    `price2return` over AUM — the same derivation `backtest`
    uses for the Sharpe it publishes and `sharpe_ci` uses for the
    interval it publishes. One definition of "the return series", so numbers
    from different capabilities are comparable.

    The leading NaN that `price2return` leaves is dropped here, which is also
    what `chiruta.engine.metrics._clean` does before any of the frozen estimators run.
    """
    r = price2return(results["AUM"].values)
    return r[~np.isnan(r)]


def slice_days(frame: pd.DataFrame, start: pd.Timestamp,
               end: pd.Timestamp) -> pd.DataFrame:
    """Rows whose `day` falls in the CLOSED interval [start, end].

    Closed, not half-open, because both ends come from an actual day in the
    frame rather than from a spec date. A half-open slice here would silently
    drop the last day of every fold.
    """
    return frame[(frame["day"] >= start) & (frame["day"] <= end)]


def trial_matrix(frame: pd.DataFrame, config: EngineConfig, params: dict,
                 generate, grid: list[int]) -> pd.DataFrame:
    """The (T days x N configs) matrix of daily returns.

    Columns are labelled by `setup_bars`; the index is the Date of each daily
    return. This is the matrix CSCV consumes (`dsr_pbo`) and the
    population whose per-column Sharpe dispersion `V[SR]` the Deflated Sharpe
    Ratio needs.

    Every column is a SEPARATE full engine run over the same days, so a column
    is a real backtest and not a re-weighting of one. Columns are joined on Date
    with an inner join: different `setup_bars` can skip different days
    (the engine skips a day with too few bars for the setup window),
    and a matrix with NaN holes is not something CSCV can rank.
    """
    series: dict[int, pd.Series] = {}
    for value in grid:
        results = run_config(frame, config_for(config, value), params, generate)
        r = price2return(results["AUM"].values)
        idx = pd.to_datetime(results["Date"])
        series[value] = pd.Series(r, index=idx).dropna()
    matrix = pd.DataFrame(series).dropna(how="any")
    if matrix.empty:
        raise ValueError(
            "trial matrix is empty: no day survived the inner join across "
            f"{len(grid)} configurations. The grid spans setup_bars "
            f"{min(grid)}..{max(grid)} and the widest of those may exceed the "
            "bars available on every day in the window.")
    return matrix
