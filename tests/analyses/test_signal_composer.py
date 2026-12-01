"""The production signal composer must BE the engine's own composed path.

WHY THIS FILE IS THE DELIVERABLE, not a formality.
`guards.lookahead_audit` needs a `signal_fn` that is the SAME composed path
the engine runs (slice at setup_n, build ctx, call generate). Outside the
engine, that composer is a copy, and the fidelity risk is that a copy drifts
from what the engine actually does.

chiruta/analyses/_signal_fn.py is that copy. This file is what stops it being
a liability: the composer is not asserted to match chiruta/engine/engine.py in
a comment — it is EXECUTED against the frozen engine's own recorded decisions,
day by day, over a real window, and a drift in either direction fails here.

The binding runs through the engine's OWN resolver (the engine module's private
_resolve_next_bar_open / _resolve_stop_trigger, selected the way the engine
selects it) rather than comparing raw signal tuples, because the claim being
bound is "this composer drives the same trade the engine took", and the
resolver is part of that path. Reaching into a private engine name is
deliberate: the alternative is a second copy of the resolver selection, which
is the very defect this file exists to prevent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chiruta.analyses._signal_fn import make_signal_fn
from chiruta.engine.engine import (EngineConfig, _resolve_next_bar_open,
                         _resolve_stop_trigger, run_backtest)


def _frame(n_days: int = 12, bars: int = 30, seed: int = 7) -> pd.DataFrame:
    """A prepared-shaped frame: the 11 columns chiruta/analyses/__init__.py names.

    Built here rather than fetched so this test needs no cache and no network;
    the equivalence being checked is between two code paths over ONE frame, and
    the frame's realism is irrelevant to it.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2024-01-02") + pd.Timedelta(days=d)
        base = 100.0 + d
        d_open = base
        for b in range(bars):
            o = base + rng.normal(0, 0.3)
            c = o + rng.normal(0, 0.3)
            rows.append({
                "caldt": day + pd.Timedelta(minutes=570 + b),
                "open": o, "high": max(o, c) + abs(rng.normal(0, 0.1)),
                "low": min(o, c) - abs(rng.normal(0, 0.1)), "close": c,
                "volume": float(rng.integers(1000, 5000)),
                "day": day, "dOpen": d_open,
                "ATR": 1.5 + 0.01 * d, "prev_close": base - 0.5,
                "prev_day_ret": 0.001 * ((d % 5) - 2),
            })
    return pd.DataFrame(rows)


def _orb_generate(setup_bars, daily_ctx, params):
    """chiruta/examples/orb_demo/signal.py's generate, inlined (next_bar_open shape)."""
    ohlc = setup_bars[["open", "high", "low", "close"]].to_numpy()
    side = int(np.sign(ohlc[-1, 3] - ohlc[0, 0]))
    if side == 1:
        stop_level = np.min(ohlc[:, 2])
    elif side == -1:
        stop_level = np.max(ohlc[:, 1])
    else:
        return 0, None, None
    return side, stop_level, params.get("target_R")


def _atr_generate(setup_bars, daily_ctx, params):
    """A stop_trigger-shaped signal that CONSUMES daily_ctx.

    Deliberately reads ATR and split_adj: a composer that built daily_ctx
    wrongly (forgot the split_adj multiplication on ATR, say) would still pass
    a test whose signal ignored daily_ctx entirely. This one cannot.

    SHAPE, read from the signal contract in chiruta/engine/engine.py, not
    guessed: a stop_trigger generate returns a LIST of
    (side, entry_level_price, stop_level_price, target_R) candidates — the
    engine's `_resolve_stop_trigger` does `list(sig or [])` and subscripts each
    element. An earlier draft of this fixture returned a bare 4-tuple and the
    resolver raised TypeError; the fixture was wrong, not the composer.
    """
    last_open = float(setup_bars["open"].iloc[-1])
    atr = daily_ctx["ATR"]
    if not np.isfinite(atr) or atr <= 0:
        return []
    band = params.get("band_pct", 0.3) / 100.0
    long_trigger = last_open * (1 + band)
    return [(1, long_trigger, long_trigger - atr, params.get("target_R"))]


def _config(**kw) -> EngineConfig:
    base = dict(setup_bars=5, risk=0.01, max_lev=4.0, aum_0=25000.0,
                commission=0.0005, atr_period=14, entry_type="next_bar_open",
                stop_fill="gap_aware", daily_adjustment="raw")
    base.update(kw)
    return EngineConfig(**base)


# ---------------------------------------------------------------------------
# THE BINDING TEST
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entry_type,stop_fill,generate,params", [
    ("next_bar_open", "gap_aware", _orb_generate, {}),
    ("next_bar_open", "gap_aware", _orb_generate, {"target_R": 2.0}),
    ("stop_trigger", "exact", _atr_generate, {"band_pct": 0.3}),
])
def test_composer_reproduces_the_engines_own_decision_every_day(
        entry_type, stop_fill, generate, params):
    """For EVERY day the engine evaluated, the composed path must resolve to
    the same side the engine recorded.

    This is the anti-drift binding. If chiruta/analyses/_signal_fn.py stops
    matching chiruta/engine/engine.py — a missing split_adj, a wrong slice bound, a
    daily_ctx key renamed — the sides diverge on some day and this fails.
    """
    frame = _frame()
    config = _config(entry_type=entry_type, stop_fill=stop_fill)
    results, _diag = run_backtest(frame, config, params, generate)

    signal_fn = make_signal_fn(generate, params, config.setup_bars)
    resolve = (_resolve_next_bar_open if entry_type == "next_bar_open"
               else _resolve_stop_trigger)

    engine_side = dict(zip(pd.to_datetime(results["Date"]), results["side"]))
    day_groups = dict(tuple(frame.groupby(frame["day"].dt.date)))

    # THE FIRST DAY IS NEVER EVALUATED. The engine loop is
    # `for t in range(1, len(days))` — day 0 only seeds AUM, so its
    # `side` stays the initialised 0 no matter what the signal would have said.
    # Comparing against it would assert that the composer agrees with a
    # decision the engine never made (e.g. "composed side -1, engine
    # recorded 0" on the first day).
    first_day = min(engine_side)

    compared = 0
    for date, recorded in engine_side.items():
        if date == first_day:
            continue
        group = day_groups.get(date.date())
        if group is None:
            continue
        day_data = group.sort_values("caldt").reset_index(drop=True)
        # The engine's own skip guards (chiruta/engine/engine.py). A day it
        # skipped has no decision to compare against.
        if len(day_data) < 2:
            continue
        ohlc = day_data[["open", "high", "low", "close"]].values
        d_open = day_data["dOpen"].iloc[0]
        if pd.isna(d_open) or d_open <= 0 or len(ohlc) <= config.setup_bars:
            continue

        sig = signal_fn(day_data)
        entry_info = resolve(sig, ohlc, config.setup_bars)
        composed_side = 0 if entry_info is None else entry_info[0]
        assert composed_side == recorded, (
            f"composer diverged from the engine on {date.date()}: composed "
            f"side {composed_side}, engine recorded {recorded}")
        compared += 1

    # Trade-count disclosure rule: this claim's own count. A binding test that silently compared
    # zero days would pass while binding nothing.
    assert compared >= 8, f"only {compared} days compared — too few to bind"


def test_the_composer_multiplies_atr_by_split_adj_as_the_engine_does():
    """The engine passes ATR * split_adj, never bare ATR.

    Pinned separately from the equivalence test above because it is the one
    daily_ctx field with arithmetic in it, and a composer that dropped the
    multiplication would agree with the engine on any frame where
    split_adj == 1.0 — which is every frame whose dOpen equals its first bar
    open, i.e. the easy case a fixture naturally produces.
    """
    frame = _frame(n_days=3)
    # Force split_adj != 1: dOpen half the first bar's open => split_adj == 2.
    day = frame["day"].iloc[0]
    mask = frame["day"] == day
    first_open = float(frame.loc[mask, "open"].iloc[0])
    frame.loc[mask, "dOpen"] = first_open / 2.0

    seen = {}

    def spy(setup_bars, daily_ctx, params):
        seen.update(daily_ctx)
        return 0, None, None

    day_data = (frame[mask].sort_values("caldt").reset_index(drop=True))
    make_signal_fn(spy, {}, 5)(day_data)

    assert seen["split_adj"] == pytest.approx(2.0)
    assert seen["ATR"] == pytest.approx(float(day_data["ATR"].iloc[0]) * 2.0)
    assert seen["dOpen"] == pytest.approx(first_open / 2.0)


def test_daily_ctx_carries_exactly_the_engines_five_keys():
    """The engine builds a five-key daily_ctx dict. A composer that added a
    sixth would hand signals a field the engine never provides — code that
    then works under audit and fails in a real backtest."""
    frame = _frame(n_days=2)
    seen = {}

    def spy(setup_bars, daily_ctx, params):
        seen["keys"] = set(daily_ctx)
        return 0, None, None

    day = frame["day"].iloc[0]
    day_data = frame[frame["day"] == day].sort_values("caldt").reset_index(drop=True)
    make_signal_fn(spy, {}, 5)(day_data)
    assert seen["keys"] == {"dOpen", "split_adj", "ATR", "prev_close",
                            "prev_day_ret"}


def test_missing_optional_columns_become_nan_not_keyerror():
    """The engine guards each of ATR/prev_close/prev_day_ret with
    an `if col in day_data` and substitutes np.nan. A composer that indexed
    them directly would raise on a frame the engine runs fine."""
    frame = _frame(n_days=2).drop(columns=["ATR", "prev_close", "prev_day_ret"])
    seen = {}

    def spy(setup_bars, daily_ctx, params):
        seen.update(daily_ctx)
        return 0, None, None

    day = frame["day"].iloc[0]
    day_data = frame[frame["day"] == day].sort_values("caldt").reset_index(drop=True)
    make_signal_fn(spy, {}, 5)(day_data)
    for key in ("ATR", "prev_close", "prev_day_ret"):
        assert np.isnan(seen[key]), f"{key} should be NaN when absent"


def test_the_slice_handed_to_generate_is_exactly_setup_bars_rows():
    """The engine slices day_data.iloc[:setup_bars]. Off by one here
    is a lookahead bug that no perturbation audit would catch, because the
    audit uses this same composer — it would perturb the wrong boundary."""
    frame = _frame(n_days=2)
    seen = {}

    def spy(setup_bars, daily_ctx, params):
        seen["n"] = len(setup_bars)
        seen["last_caldt"] = setup_bars["caldt"].iloc[-1]
        return 0, None, None

    day = frame["day"].iloc[0]
    day_data = frame[frame["day"] == day].sort_values("caldt").reset_index(drop=True)
    make_signal_fn(spy, {}, 5)(day_data)
    assert seen["n"] == 5
    assert seen["last_caldt"] == day_data["caldt"].iloc[4]
