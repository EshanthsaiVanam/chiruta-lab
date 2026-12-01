"""The variance_premium capability's own math and its served language.

The end-to-end contract for this capability lives in `test_vol_capabilities`
with the rest of the family. What is pinned HERE is the two things that file
cannot see: the arithmetic of the conditioning column on a session index with
a hole in it, and the honesty of the words the capability serves about WHICH
underlyings its two terms describe.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import pytest

from chiruta.analyses import discover
from chiruta.analyses import variance_premium as VP


def _vix_frame(days, closes) -> pd.DataFrame:
    """A 1D VIX bar frame in the engine's BAR_COLUMNS shape."""
    return pd.DataFrame({
        "caldt": [pd.Timestamp(d) for d in days],
        "open": list(closes), "high": list(closes),
        "low": list(closes), "close": list(closes),
        "volume": [0] * len(closes),
    })


# -- the conditioning column --------------------------------------------------

def test_the_prior_day_spread_is_the_previous_session_not_the_previous_value():
    """A missing VIX close must produce NaN, never a stale premium.

    Monday/Tuesday/Wednesday sessions with a VIX close on Monday and Wednesday
    only. Shifting a `dropna()`-compacted frame means "previous AVAILABLE
    observation", so Wednesday would inherit MONDAY's premium — two sessions
    old — and the trade binned on it would be binned on a number that was
    never the prior session's. Shifted on the full realized-variance session
    index, Tuesday carries Monday's premium and Wednesday carries NaN, because
    Tuesday has none.
    """
    days = pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-07"])
    rv = pd.Series([1.0e-4, 2.0e-4, 3.0e-4], index=days)
    vix = _vix_frame(["2026-01-05", "2026-01-07"], [20.0, 30.0])

    sessions = VP.variance_spread_series(vix, rv)
    monday_spread = float(sessions["spread"].iloc[0])
    assert math.isfinite(monday_spread)
    assert math.isnan(float(sessions["spread"].iloc[1]))

    condition = VP.prior_session_spread(sessions)
    assert list(condition["day"]) == list(days)
    assert math.isnan(float(condition["vspread_prev"].iloc[0]))
    assert float(condition["vspread_prev"].iloc[1]) == pytest.approx(
        monday_spread, rel=1e-12)
    assert math.isnan(float(condition["vspread_prev"].iloc[2]))


# -- what the capability CLAIMS its two terms are -----------------------------

def test_the_registered_description_names_the_cross_underlying_basis():
    """The implied side is ALWAYS the VIX, which Cboe defines on
    S&P 500 options; the realized side is whatever instrument `ctx.frame`
    carries. Discovery must say so, because subtracting one instrument's
    realized variance from another's option-implied variance is a cross-market
    SPREAD and not that instrument's variance risk premium.
    """
    text = discover()["variance_premium"].description.lower()
    assert "s&p 500" in text
    assert "cross-market" in text or "cross-underlying" in text
    # the caveats already pinned by test_vol_capabilities must survive
    assert "quarterly" in text and "extrapolation" in text


def test_the_served_note_names_both_underlyings_and_calls_it_a_spread(tmp_path):
    """The note is where a reader meets the numbers, so it carries the basis.

    The registered description is asserted elsewhere; this pins the served
    note at the current metric names.
    """
    m = {
        "vspread_implied_underlying": VP.IMPLIED_UNDERLYING,
        "vspread_realized_symbol": "SYN",
        "vspread_n_days": 1762, "vspread_mean_iv": 0.04316,
        "vspread_mean_rv_ann": 0.03162, "vspread_mean": 0.01154,
        "vspread_median": 0.01101, "vspread_positive_pct": 85.36,
        "vspread_corr_iv_rv": 0.798, "vspread_spread_pnl_r": 0.0602,
    }
    VP._note(tmp_path, SimpleNamespace(strategy="SYN"), m)
    text = (tmp_path / "variance_premium.md").read_text(encoding="utf-8")
    assert "cross-market variance spread" in text
    assert "S&P 500 (SPX) options" in text
    assert "SYN" in text
    assert "one-session proxy" in text
    assert "not a variance risk premium" in text


