"""The four range volatility estimators, pinned by hand-computed constants.

The estimators are algebraically simple, which makes them easy to write down
WRONG in a way that still produces a plausible-looking series — a dropped
`2*ln2 - 1`, a swapped high and open, a Yang-Zhang weight computed from the
wrong n. Every test here therefore fixes a NUMBER, not a shape, and several
fix a number that is exactly zero for a structural reason no typo reproduces.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from chiruta.analyses import _rangevol as RV


def bar(o, h, l, c) -> pd.DataFrame:
    return pd.DataFrame({"open": [o], "high": [h], "low": [l], "close": [c]},
                        index=pd.DatetimeIndex(["2026-01-05"]))


# -- Parkinson (1980) ---------------------------------------------------------

def test_parkinson_is_one_when_the_log_range_squared_is_four_ln_two():
    """CLOSED FORM by construction: sigma^2 = (ln(H/L))^2 / (4 ln 2), so a bar
    with ln(H/L) = 2*sqrt(ln 2) has Parkinson variance exactly 1."""
    low = 100.0
    high = low * math.exp(2 * math.sqrt(math.log(2)))
    assert RV.parkinson(bar(low, high, low, high)).iloc[0] == pytest.approx(
        1.0, rel=1e-12)


def test_parkinson_is_zero_for_a_bar_with_no_range():
    assert RV.parkinson(bar(100.0, 100.0, 100.0, 100.0)).iloc[0] == 0.0


# -- Garman-Klass (1980) ------------------------------------------------------

def test_garman_klass_carries_the_open_to_close_term_with_its_published_weight():
    """HARD-CODED: ln(H/L) = 2 and ln(C/O) = 1 give
    0.5*2^2 - (2 ln2 - 1)*1^2 = 1.6137056388801094.

    The number is written out rather than re-derived so that dropping the
    `2 ln 2 - 1` weight (the single most plausible transcription error in this
    estimator) cannot be absorbed by the test re-deriving it too.
    """
    o = 100.0
    c = o * math.exp(1.0)
    low = 90.0
    high = low * math.exp(2.0)
    got = RV.garman_klass(bar(o, high, low, c)).iloc[0]
    assert got == pytest.approx(1.6137056388801094, rel=1e-12)


def test_garman_klass_reduces_to_half_the_squared_log_range_when_o_equals_c():
    o = c = 100.0
    low, high = 90.0, 90.0 * math.exp(1.0)
    assert RV.garman_klass(bar(o, high, low, c)).iloc[0] == pytest.approx(
        0.5, rel=1e-12)


# -- Rogers-Satchell (1991) ---------------------------------------------------

def test_rogers_satchell_is_exactly_zero_on_a_pure_trend_bar():
    """THE PROPERTY THE ESTIMATOR EXISTS FOR, and it is exactly zero.

    A bar that opens at its low and closes at its high is all drift and no
    diffusion. RS = ln(H/C)ln(H/O) + ln(L/C)ln(L/O), and with O=L and C=H both
    products carry a zero factor. Parkinson and Garman-Klass, which assume
    zero drift, report a LARGE variance for the same bar — asserted here at
    their hand-computed values, because "RS is zero" alone would also pass if
    `rogers_satchell` returned zero unconditionally.

    Both control numbers are (ln 1.2)^2 = 0.0332443... scaled: Parkinson by
    1/(4 ln 2) and Garman-Klass by (0.5 - (2 ln 2 - 1)).
    """
    o = low = 100.0
    c = high = 120.0
    b = bar(o, high, low, c)
    assert RV.rogers_satchell(b).iloc[0] == 0.0
    assert RV.parkinson(b).iloc[0] == pytest.approx(0.011989210590497535,
                                                    rel=1e-12)
    assert RV.garman_klass(b).iloc[0] == pytest.approx(0.0037797062060203404,
                                                       rel=1e-12)


def test_rogers_satchell_is_zero_for_a_flat_bar():
    assert RV.rogers_satchell(bar(100.0, 100.0, 100.0, 100.0)).iloc[0] == 0.0


def test_rogers_satchell_is_positive_when_the_bar_traded_both_sides():
    b = bar(100.0, 105.0, 95.0, 100.0)
    assert RV.rogers_satchell(b).iloc[0] > 0.0


# -- Yang-Zhang (2000) --------------------------------------------------------

def test_the_yang_zhang_weight_is_the_published_function_of_the_window():
    """HARD-CODED: k = 0.34 / (1.34 + (n+1)/(n-1)) at n=10 is
    0.13269731136166524."""
    assert RV.yang_zhang_k(10) == pytest.approx(0.13269731136166524, rel=1e-15)


def test_yang_zhang_parts_are_the_published_components_on_a_hand_panel():
    """HARD-CODED, and the oracle touches no helper of the module under test.

    `_hand_panel()` is built by EXPONENTIATING the log increments listed in
    `_HAND_*` below, so all three components are known in closed form before
    any code runs. At window=3 the only full window is the last session, over
    sessions 1..3:

      v_overnight = var([0.01, 0.03, 0.02], ddof=1)
                  = ((-0.01)^2 + (0.01)^2 + 0^2) / 2 = 1e-4
      v_open_close = var([0.02, -0.02, 0.06], ddof=1)
                   = (0^2 + (-0.04)^2 + (0.04)^2) / 2 = 1.6e-3
      v_rs = mean of Rogers-Satchell over sessions 1..3. Writing
             h = ln(H/O), l = ln(L/O), b = ln(C/O), the published
             RS = ln(H/C)ln(H/O) + ln(L/C)ln(L/O) is h^2 + l^2 - b(h + l):
               t1: 0.04^2 + (-0.02)^2 - 0.02(0.02)     = 0.0016
               t2: 0.02^2 + (-0.04)^2 - (-0.02)(-0.02) = 0.0016
               t3: 0.08^2 + (-0.01)^2 - 0.06(0.07)     = 0.0023
             mean = 0.0055 / 3 = 0.0018333333333333333

    THE POINT: v_overnight and v_open_close differ by a factor of 16 on this
    panel, so an implementation that swaps the two columns fails here. The
    rebuild-from-parts check below cannot catch that swap, because it feeds
    the same swapped columns to both sides of its own comparison.
    """
    parts = RV.yang_zhang_parts(_hand_panel(), window=3)
    assert parts["v_overnight"].iloc[-1] == pytest.approx(1e-4, rel=1e-12)
    assert parts["v_open_close"].iloc[-1] == pytest.approx(1.6e-3, rel=1e-12)
    assert parts["v_rs"].iloc[-1] == pytest.approx(0.0018333333333333333,
                                                   rel=1e-12)
    # No partial-window number may wear the estimator's name. The overnight
    # column is NaN for three sessions rather than two, because ln(O_0/C_-1)
    # does not exist and so the first FULL window of three overnight returns
    # does not close until the last session.
    assert parts["v_overnight"].iloc[:3].isna().all()
    assert parts["v_open_close"].iloc[:2].isna().all()
    assert parts["v_rs"].iloc[:2].isna().all()


def test_yang_zhang_is_the_hand_computed_total_at_the_published_weight():
    """HARD-CODED end to end, from the same hand panel and no module helper.

    k = 0.34 / (1.34 + (3+1)/(3-1)) = 0.34 / 3.34 = 0.10179640718562875, so

      YZ = 1e-4 + 0.10179640718562875 * 1.6e-3
              + 0.89820359281437125 * 0.0018333333333333333
         = 0.0019095808383233531

    Written out rather than re-derived. Swapping the overnight and
    open-to-close components gives 0.00325688622754491 instead, a 70% error
    this number catches and the rebuild-from-parts identity does not.
    """
    got = RV.yang_zhang(_hand_panel(), window=3)
    assert got.iloc[-1] == pytest.approx(0.0019095808383233531, rel=1e-12)
    assert got.iloc[:3].isna().all()


def test_yang_zhang_total_is_wired_to_the_parts_it_reports():
    """WIRING ONLY, and deliberately kept as one: this is not an oracle.

    What it establishes: `yang_zhang` combines the SAME columns that
    `yang_zhang_parts` publishes, at the weight `yang_zhang_k` returns, on a
    long random panel rather than the four-session hand panel.

    What it does NOT establish: that those columns or that weight implement
    Yang & Zhang (2000). Every quantity on both sides comes from the module
    under test, so any error shared between the split and the total cancels
    exactly. The two hand-computed tests above are what pin the numbers.
    """
    ohlc = _panel(seed=2, n=60)
    parts = RV.yang_zhang_parts(ohlc, window=20)
    k = RV.yang_zhang_k(20)
    rebuilt = parts["v_overnight"] + k * parts["v_open_close"] + (1 - k) * parts["v_rs"]
    got = RV.yang_zhang(ohlc, window=20)
    assert got.dropna().to_numpy() == pytest.approx(
        rebuilt.dropna().to_numpy(), rel=1e-12, abs=0)


def test_yang_zhang_is_the_only_estimator_that_sees_the_overnight_gap():
    """Two panels with IDENTICAL intraday bars and different overnight gaps.

    Parkinson, Garman-Klass and Rogers-Satchell are all within-bar statistics
    of price RATIOS, so scaling a whole bar leaves them invariant in exact
    arithmetic; the 1e-9 tolerance is float noise in `log`, measured at
    2.8e-12 relative on this panel, and is not a claim about the estimators.
    Yang-Zhang must move, or its overnight term is not wired.
    """
    base = _panel(seed=4, n=60)
    gapped = base.copy()
    # Scale every session's whole bar by its own random factor: the intraday
    # shape (H/O, L/O, C/O) is preserved exactly and only the close-to-open
    # gap moves. A MONOTONE ramp would not do — it adds a CONSTANT to every
    # overnight log return, and a constant does not move a rolling variance,
    # so this test would pass against a Yang-Zhang with no overnight
    # term at all.
    scale = np.exp(np.random.default_rng(99).normal(0.0, 0.02, len(gapped)))
    for col in ("open", "high", "low", "close"):
        gapped[col] = gapped[col].to_numpy() * scale

    for fn in (RV.parkinson, RV.garman_klass, RV.rogers_satchell):
        assert fn(base).to_numpy() == pytest.approx(
            fn(gapped).to_numpy(), rel=1e-9, abs=0), fn.__name__
    a = RV.yang_zhang(base, window=20).dropna()
    b = RV.yang_zhang(gapped, window=20).dropna()
    assert not np.allclose(a.to_numpy(), b.to_numpy())


def test_every_estimator_returns_one_value_per_session():
    ohlc = _panel(seed=6, n=40)
    for fn in (RV.parkinson, RV.garman_klass, RV.rogers_satchell):
        assert list(fn(ohlc).index) == list(ohlc.index)
    assert list(RV.yang_zhang(ohlc, window=10).index) == list(ohlc.index)


def test_a_window_of_one_has_no_yang_zhang_weight():
    """(n+1)/(n-1) is undefined at n=1 and the refusal says so rather than
    dividing by zero and returning inf."""
    with pytest.raises(ValueError, match="window"):
        RV.yang_zhang_k(1)


# -- panel helpers ------------------------------------------------------------

#: Log increments of the HAND PANEL, chosen so that every Yang-Zhang component
#: is known in closed form. Index 0 only seeds the previous close; the rolling
#: window of 3 covers sessions 1..3.
_HAND_OVERNIGHT = (None, 0.01, 0.03, 0.02)      # ln(O_t / C_{t-1})
_HAND_OPEN_CLOSE = (0.00, 0.02, -0.02, 0.06)    # ln(C_t / O_t)
_HAND_HIGH = (0.01, 0.04, 0.02, 0.08)           # ln(H_t / O_t)
_HAND_LOW = (-0.01, -0.02, -0.04, -0.01)        # ln(L_t / O_t)


def _hand_panel() -> pd.DataFrame:
    """Four sessions built by exponentiating `_HAND_*`, opening at 100.

    Every bar satisfies L <= min(O, C) <= max(O, C) <= H, so this is a legal
    OHLC panel and not a degenerate one. The float round trip through `exp`
    and `log` costs about 1e-16 relative, which is why the tests that consume
    it assert at rel=1e-12 rather than exactly.
    """
    o, h, low, c = [], [], [], []
    prev_close = 100.0
    for t in range(len(_HAND_OPEN_CLOSE)):
        open_ = 100.0 if t == 0 else prev_close * math.exp(_HAND_OVERNIGHT[t])
        close = open_ * math.exp(_HAND_OPEN_CLOSE[t])
        o.append(open_)
        h.append(open_ * math.exp(_HAND_HIGH[t]))
        low.append(open_ * math.exp(_HAND_LOW[t]))
        c.append(close)
        prev_close = close
    return pd.DataFrame(
        {"open": o, "high": h, "low": low, "close": c},
        index=pd.date_range("2026-01-05", periods=len(o), freq="B"))



def _panel(seed: int, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.cumprod(1 + rng.normal(0, 0.01, n))
    open_ = np.concatenate(([100.0], close[:-1] * (1 + rng.normal(0, 0.003,
                                                                 n - 1))))
    spread = np.abs(rng.normal(0, 0.008, n)) * close
    return pd.DataFrame({
        "open": open_,
        "high": np.maximum(open_, close) + spread,
        "low": np.minimum(open_, close) - spread,
        "close": close,
    }, index=pd.date_range("2026-01-05", periods=n, freq="B"))
