"""THE production signal composer — the one `signal_fn` a capability may build.

WHAT THIS IS FOR.
`chiruta.engine.guards.lookahead_audit` cannot be wired up without a
`signal_fn`: every other parameter it needs is available inside
`chiruta/analyses/`, but its docstring requires `signal_fn` to be *"the SAME
composed path the engine runs (slice at setup_n, build ctx, call generate)"*,
and the engine exposes no such callable. Any composer outside the engine is
therefore a copy of the engine's day-loop code, and the fidelity risk is that
the copy drifts from what the engine actually does.

This module IS that copy. It is not defended by care, by review, or by
this docstring — it is defended by
`tests/analyses/test_signal_composer.py::test_composer_reproduces_the_engines_own_decision_every_day`,
which runs the frozen engine over a window and asserts that this composer,
pushed through the engine's own resolver, reproduces the side the engine
recorded on EVERY day the engine evaluated. A divergence in either direction
fails that test. That is the only reason a copy is acceptable, and if
that test is ever deleted or weakened this module becomes a liability again.

WHY A COPY AT ALL, RATHER THAN CALLING THE ENGINE.
The composition lives inside `run_backtest`'s day loop
(`chiruta/engine/engine.py`) as straight-line code, not as a callable. There
is no function in the frozen engine that takes a day and returns a signal, and
creating one would be an engine change, requiring a re-pin of the engine hash
and a penny-exact reproduction check. So the
choice is: duplicate it under test, or leave `lookahead_audit` unwired
forever. This module takes the first, with the test as the price.

WHAT IS DELIBERATELY NOT HERE.
No sizing, no resolver, no exit simulation, no skip guards. The audit perturbs
data past the setup boundary and asks whether the SIGNAL changed; everything
downstream of `generate` is the engine's business and reproducing it here would
be a second, larger copy with no test demanding it. Callers that need the
engine's skip guards apply them themselves — `chiruta/analyses/lookahead.py` does, and
says which lines it mirrors.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

#: The five keys the engine puts in `daily_ctx`, in that order.
#: Named as a constant so a reader can compare this module against the engine
#: without running it, and so the composer's test can assert the set exactly.
DAILY_CTX_KEYS = ("dOpen", "split_adj", "ATR", "prev_close", "prev_day_ret")

#: The three `daily_ctx` fields the engine reads off the frame CONDITIONALLY,
#: substituting NaN when the column is absent.
#: A prepared frame always carries them; a hand-built one may not, and the
#: engine tolerates that, so this composer must too.
_OPTIONAL_COLS = ("ATR", "prev_close", "prev_day_ret")


def build_daily_ctx(day_data: pd.DataFrame) -> dict:
    """The engine's `daily_ctx` for one day, byte-for-byte in construction.

    Mirrors the engine's day loop (`chiruta/engine/engine.py`):

        ohlc      = day_data[["open","high","low","close"]].values
        d_open    = day_data["dOpen"].iloc[0]
        split_adj = ohlc[0, 0] / d_open
        daily_ctx = {dOpen, split_adj, ATR * split_adj, prev_close,
                     prev_day_ret}

    NOTE the one piece of arithmetic, because it is the piece a careless copy
    drops: **ATR is multiplied by `split_adj`** and the other two daily fields
    are not. On any frame whose `dOpen` equals its first bar's open — which is
    most fixtures — `split_adj` is 1.0 and a composer that dropped the
    multiplication would agree with the engine anyway. That is why the test
    suite forces `split_adj == 2.0` rather than trusting a natural fixture.

    `day_data` must already be sorted by `caldt` and index-reset, exactly as
    the engine does before reading `.iloc[0]`. This function does
    NOT re-sort: sorting here would paper over a caller that handed the rows in
    a different order than the engine sees them, and that silence is the whole
    failure mode this module exists to avoid.
    """
    ohlc = day_data[["open", "high", "low", "close"]].values
    d_open = day_data["dOpen"].iloc[0]
    split_adj = ohlc[0, 0] / d_open
    return {
        "dOpen": d_open,
        "split_adj": split_adj,
        "ATR": (day_data["ATR"].iloc[0] * split_adj
                if "ATR" in day_data else np.nan),
        "prev_close": (day_data["prev_close"].iloc[0]
                       if "prev_close" in day_data else np.nan),
        "prev_day_ret": (day_data["prev_day_ret"].iloc[0]
                         if "prev_day_ret" in day_data else np.nan),
    }


def make_signal_fn(generate: Callable, params: dict,
                   setup_bars: int) -> Callable[[pd.DataFrame], Any]:
    """Return `signal_fn(day_data)` — the composed path `lookahead_audit` wants.

    The returned callable performs exactly the engine's signal call:

        sig = generate(day_data.iloc[:config.setup_bars], daily_ctx, params)

    PURITY IS THE CALLER'S CONTRACT, NOT THIS FUNCTION'S GIFT.
    `chiruta.engine.guards.lookahead_audit` warns that a memoizing wrapper keyed on day
    identity defeats any perturbation audit. This closure adds no cache of its
    own — it holds only `generate`, `params` and `setup_bars`, and calls
    `generate` afresh on every invocation — so it cannot introduce that defect.
    It equally cannot cure a `generate` that memoizes internally; that remains
    the signal author's obligation, to be checked before the strategy is
    locked.

    `params` is passed through by reference, as the engine passes it. A
    `generate` that mutated it would be impure and would already be a defect;
    copying here would hide that rather than fix it.
    """
    if setup_bars < 1:
        raise ValueError(
            f"setup_bars must be >= 1, got {setup_bars} — a 0-bar setup window "
            "would hand generate() an empty frame, which is not a case the "
            "engine can produce (the engine skips the day instead)")

    def signal_fn(day_data: pd.DataFrame):
        daily_ctx = build_daily_ctx(day_data)
        return generate(day_data.iloc[:setup_bars], daily_ctx, params)

    return signal_fn
