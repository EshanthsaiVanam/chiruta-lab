"""The realized-volatility math, pinned before any capability consumes it.

Every assertion here is either a CLOSED FORM (a number derived by hand from
the published definition, hard-coded, so the test cannot be satisfied by
re-deriving it from the code under test) or an ANCHOR to a definition the
repository already owns in the frozen `chiruta/engine/`.

The statistical properties that only hold in expectation (bipower ~ realized
variance on a jump-free Gaussian path) are asserted on a SEEDED path with a
stated tolerance, and are labelled as such — an unlabelled statistical
assertion is the kind that gets tightened until it is flaky or loosened until
it is vacuous.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from chiruta.analyses import _realized as R
from chiruta.engine.metrics import TRADING_DAYS, price2return


# -- frame construction -------------------------------------------------------

def frame_from_paths(paths: dict[str, list[float]]) -> pd.DataFrame:
    """A prepared-shape minute frame from {day: [open, close_1, ..., close_n]}.

    The first element is the day's first bar OPEN and every later element is a
    bar CLOSE, which is exactly the price path `_realized.session_path`
    reconstructs. high/low are set to the bar's own max/min so the frame is
    internally consistent for the range estimators too.
    """
    rows = []
    for day, path in paths.items():
        opens = np.asarray(path[:-1], dtype=float)
        closes = np.asarray(path[1:], dtype=float)
        stamps = pd.date_range(
            pd.Timestamp(day) + pd.Timedelta(hours=9, minutes=30),
            periods=len(closes), freq="min")
        rows.append(pd.DataFrame({
            "caldt": stamps,
            "open": opens,
            "high": np.maximum(opens, closes),
            "low": np.minimum(opens, closes),
            "close": closes,
            "volume": 1_000,
            "day": pd.Timestamp(day),
        }))
    return pd.concat(rows, ignore_index=True)


def constant_move_path(n: int, c: float, start: float = 100.0,
                       alternate: bool = True) -> list[float]:
    """A path whose every one-minute LOG return has absolute value exactly c."""
    out = [start]
    for i in range(n):
        step = c if (not alternate or i % 2 == 0) else -c
        out.append(out[-1] * math.exp(step))
    return out


# -- the price path -----------------------------------------------------------

def test_the_session_path_opens_at_the_first_bar_open_and_then_is_closes():
    frame = frame_from_paths({"2026-01-05": [100.0, 101.0, 102.0, 103.0]})
    path = R.session_path(frame[frame["day"] == pd.Timestamp("2026-01-05")])
    assert path.tolist() == [100.0, 101.0, 102.0, 103.0]


def test_the_path_has_one_more_price_than_the_day_has_bars():
    frame = frame_from_paths({"2026-01-05": [100.0, 101.0, 102.0, 103.0]})
    day = frame[frame["day"] == pd.Timestamp("2026-01-05")]
    assert len(R.session_path(day)) == len(day) + 1


# -- realized variance --------------------------------------------------------

def test_realized_variance_at_one_minute_is_the_sum_of_squared_log_returns():
    """Closed form, hard-coded: three +1% log steps give 3 x 0.01^2."""
    step = 0.01
    frame = frame_from_paths(
        {"2026-01-05": constant_move_path(3, step, alternate=False)})
    rv = R.realized_variance(frame, minutes=1)
    assert rv.loc[pd.Timestamp("2026-01-05")] == pytest.approx(
        3 * step ** 2, rel=1e-12)


def test_sampling_at_the_whole_session_leaves_one_open_to_close_return():
    """At m = the number of bars, RV is the squared open-to-close log return."""
    frame = frame_from_paths(
        {"2026-01-05": constant_move_path(4, 0.01, alternate=False)})
    rv = R.realized_variance(frame, minutes=4)
    assert rv.loc[pd.Timestamp("2026-01-05")] == pytest.approx(
        (4 * 0.01) ** 2, rel=1e-12)


def test_a_ragged_session_keeps_its_last_price_in_the_sampling_grid():
    """5 bars sampled every 2 minutes: the grid is 0,2,4 plus the stub to 5.

    Without the stub the last bar's move would be silently discarded, which is
    a downward bias in RV on exactly the short/late-open sessions the coverage
    scalars already flag.
    """
    frame = frame_from_paths(
        {"2026-01-05": constant_move_path(5, 0.01, alternate=False)})
    rv = R.realized_variance(frame, minutes=2)
    # 0->2, 2->4 are 2% each; 4->5 is the 1% stub.
    assert rv.loc[pd.Timestamp("2026-01-05")] == pytest.approx(
        0.02 ** 2 + 0.02 ** 2 + 0.01 ** 2, rel=1e-12)


def test_log_returns_agree_with_the_frozen_price2return():
    """ANCHOR. `chiruta.engine.metrics.price2return` is SIMPLE returns and everything
    here is LOG returns — deliberately different quantities, bound by
    log1p so the two can never silently drift into disagreement."""
    prices = np.array([100.0, 101.5, 99.25, 103.0])
    mine = R.log_returns(prices)
    theirs = np.log1p(price2return(prices)[1:])
    assert mine == pytest.approx(theirs, rel=1e-12, abs=0)


def test_annualization_is_the_frozen_trading_day_count():
    """ANCHOR, exact. Nothing in this package may spell 252 for itself."""
    assert R.annualize_variance(0.25) == 0.25 * TRADING_DAYS


# -- semivariance (Barndorff-Nielsen, Kinnebrock & Shephard 2010) -------------

def test_the_two_semivariances_sum_to_realized_variance():
    frame = frame_from_paths({"2026-01-05": constant_move_path(8, 0.004)})
    rv = R.realized_variance(frame, minutes=1)
    semi = R.realized_semivariance(frame, minutes=1)
    total = semi["rs_neg"] + semi["rs_pos"]
    assert total.loc[pd.Timestamp("2026-01-05")] == pytest.approx(
        rv.loc[pd.Timestamp("2026-01-05")], rel=1e-12)


def test_the_downside_half_is_not_the_upside_half():
    """Sign discrimination, closed form: one -3% move and two +1% moves."""
    path = [100.0]
    for step in (-0.03, 0.01, 0.01):
        path.append(path[-1] * math.exp(step))
    frame = frame_from_paths({"2026-01-05": path})
    semi = R.realized_semivariance(frame, minutes=1)
    day = pd.Timestamp("2026-01-05")
    assert semi.loc[day, "rs_neg"] == pytest.approx(0.03 ** 2, rel=1e-12)
    assert semi.loc[day, "rs_pos"] == pytest.approx(2 * 0.01 ** 2, rel=1e-12)


# -- bipower variation (Barndorff-Nielsen & Shephard 2004) --------------------

def test_bipower_over_realized_variance_is_pi_over_two_on_a_constant_path():
    """CLOSED FORM, and it is NOT 1 — that is the point.

    With the finite-sample correction n/(n-1), a path whose every absolute
    return equals c gives BV = (pi/2) * n * c^2 against RV = n * c^2, so the
    ratio is pi/2 exactly. mu1^-2 = pi/2 is calibrated for GAUSSIAN absolute
    returns; a path with no dispersion in |r| is the maximal-BV case, so a
    test asserting BV ~ RV here would be asserting the wrong thing.
    """
    n, c = 10, 0.004
    frame = frame_from_paths({"2026-01-05": constant_move_path(n, c)})
    day = pd.Timestamp("2026-01-05")
    rv = R.realized_variance(frame, minutes=1).loc[day]
    bv = R.bipower_variation(frame, minutes=1).loc[day]
    assert bv / rv == pytest.approx(math.pi / 2, rel=1e-12)


def test_bipower_tracks_realized_variance_on_a_seeded_gaussian_day():
    """STATISTICAL, seeded, tolerance stated: 390 iid Gaussian minutes."""
    rng = np.random.default_rng(7)
    steps = rng.normal(0.0, 0.0006, 390)
    path = [100.0]
    for s in steps:
        path.append(path[-1] * math.exp(s))
    frame = frame_from_paths({"2026-01-05": path})
    day = pd.Timestamp("2026-01-05")
    rv = R.realized_variance(frame, minutes=1).loc[day]
    bv = R.bipower_variation(frame, minutes=1).loc[day]
    assert bv / rv == pytest.approx(1.0, rel=0.15)


def test_one_large_jump_lifts_realized_variance_far_more_than_bipower():
    """The whole reason bipower exists, as a ratio test rather than a feeling."""
    rng = np.random.default_rng(11)
    steps = rng.normal(0.0, 0.0006, 390)
    quiet = [100.0]
    for s in steps:
        quiet.append(quiet[-1] * math.exp(s))
    jumped = list(quiet)
    for i in range(200, len(jumped)):          # a +4% jump at bar 200
        jumped[i] *= math.exp(0.04)
    day = pd.Timestamp("2026-01-05")
    quiet_frame = frame_from_paths({"2026-01-05": quiet})
    jump_frame = frame_from_paths({"2026-01-05": jumped})
    rv_q = R.realized_variance(quiet_frame, 1).loc[day]
    bv_q = R.bipower_variation(quiet_frame, 1).loc[day]
    rv_j = R.realized_variance(jump_frame, 1).loc[day]
    bv_j = R.bipower_variation(jump_frame, 1).loc[day]
    assert rv_j - rv_q == pytest.approx(0.04 ** 2, rel=0.05)
    assert (bv_j - bv_q) < 0.25 * (rv_j - rv_q)


# -- the volatility signature -------------------------------------------------

def test_the_signature_grid_is_exact_divisors_of_a_full_session():
    assert R.SESSION_MINUTES == 390
    assert all(R.SESSION_MINUTES % m == 0 for m in R.SIGNATURE_GRID)
    assert R.SIGNATURE_GRID[0] == 1


def test_the_signature_reports_only_full_sessions_and_counts_the_dropped():
    """A partial session cannot be sampled on the same grid as a full one, so
    it is EXCLUDED and the exclusion is a reported number, not a silence."""
    full = constant_move_path(R.SESSION_MINUTES, 0.0002)
    short = constant_move_path(100, 0.0002)
    frame = frame_from_paths({"2026-01-05": full, "2026-01-06": short})
    sig = R.volatility_signature(frame)
    assert set(sig["n_days"]) == {1}
    assert int(sig.attrs["n_days_excluded"]) == 1


def test_the_signature_of_a_pure_drift_path_rises_with_the_sampling_interval():
    """The noiseless benchmark the real signature is read against.

    Microstructure noise makes RV FALL as the interval widens. A pure
    constant-drift path does the opposite — squared drift accumulates
    superlinearly — so a signature that merely 'slopes' proves nothing until
    the direction is fixed by a case with no noise in it at all.
    """
    path = constant_move_path(R.SESSION_MINUTES, 0.0002, alternate=False)
    sig = R.volatility_signature(frame_from_paths({"2026-01-05": path}))
    one = float(sig.loc[sig["minutes"] == 1, "mean_rv"].iloc[0])
    coarse = float(sig.loc[sig["minutes"] == 390, "mean_rv"].iloc[0])
    assert one < coarse


# -- the autocorrelation diagnostic -------------------------------------------

def test_the_autocorrelation_of_an_alternating_path_is_minus_one():
    """CLOSED FORM. Returns +c, -c, +c, ... have lag-1 autocorrelation of
    exactly -1 around a zero mean — the extreme of the bid-ask-bounce sign the
    signature plot's shape turns on."""
    frame = frame_from_paths({"2026-01-05": constant_move_path(200, 0.001)})
    assert R.within_session_autocorr(frame, 1) == pytest.approx(-1.0,
                                                                abs=1e-9)


def test_a_constant_step_path_has_no_autocorrelation_to_report():
    """NaN, NOT +1.0.

    A path whose every log return is exactly +c has ZERO variance in its
    returns, so the lag-1 autocorrelation is 0/0 — undefined, not +1. The
    relative zero-variance guard returns NaN, which is the same lesson
    `chiruta/analyses/drawdown.py` records about an opening decline.
    """
    frame = frame_from_paths(
        {"2026-01-05": constant_move_path(200, 0.001, alternate=False)})
    assert math.isnan(R.within_session_autocorr(frame, 1))


def _signed_path(signs, c: float, start: float = 100.0) -> list[float]:
    out = [start]
    for sign in signs:
        out.append(out[-1] * math.exp(sign * c))
    return out


def test_the_autocorrelation_never_pairs_across_a_session_boundary():
    """THE PROPERTY THAT MAKES IT A MICROSTRUCTURE DIAGNOSTIC AND NOT A GAP
    MEASUREMENT.

    Two sessions of perfectly alternating returns, arranged so that day one
    ENDS on -c and day two BEGINS on -c. Every within-session pair has product
    -c^2, so the answer is exactly -1. A concatenated implementation would add
    ONE cross-boundary pair of product +c^2 and land at -97/99 = -0.9798 --
    close enough to look right in a loose assertion, which is why the tolerance
    here is 1e-9 and the wrong answer is written down.
    """
    n = 50
    day_one = [1 if i % 2 == 0 else -1 for i in range(n)]      # ends on -1
    day_two = [-1 if i % 2 == 0 else 1 for i in range(n)]      # begins on -1
    frame = frame_from_paths({
        "2026-01-05": _signed_path(day_one, 0.001, start=100.0),
        "2026-01-06": _signed_path(day_two, 0.001, start=10.0),
    })
    assert R.within_session_autocorr(frame, 1) == pytest.approx(-1.0, abs=1e-9)
    assert R.within_session_autocorr(frame, 1) != pytest.approx(-97 / 99,
                                                                abs=1e-6)


def test_a_flat_session_has_no_autocorrelation_to_report():
    frame = frame_from_paths({"2026-01-05": [100.0] * 20})
    assert math.isnan(R.within_session_autocorr(frame, 1))


# -- intraday periodicity -----------------------------------------------------

def _panel(n_days: int, per_day: int, seed: int, scale=None) -> dict:
    rng = np.random.default_rng(seed)
    paths = {}
    for d in range(n_days):
        day = (pd.Timestamp("2026-01-05")
               + pd.offsets.BDay(d)).strftime("%Y-%m-%d")
        sd = np.full(per_day, 0.0004) if scale is None else scale
        steps = rng.normal(0, 1, per_day) * sd
        p = [100.0]
        for s in steps:
            p.append(p[-1] * math.exp(s))
        paths[day] = p
    return paths


def test_the_periodicity_factor_is_variance_normalised():
    factor = R.intraday_periodicity(frame_from_paths(_panel(20, 60, seed=3)),
                                    minutes=5)
    assert float(np.mean(factor.values ** 2)) == pytest.approx(1.0, rel=1e-12)


def test_the_periodicity_factor_finds_a_u_shape_that_is_really_there():
    """Loud first and last bins, quiet middle: the factor must order them."""
    scale = np.full(60, 0.0002)
    scale[:5] = 0.0020
    scale[-5:] = 0.0015
    factor = R.intraday_periodicity(
        frame_from_paths(_panel(30, 60, seed=5, scale=scale)), minutes=5)
    assert factor.iloc[0] > factor.iloc[len(factor) // 2]
    assert factor.iloc[-1] > factor.iloc[len(factor) // 2]


# -- Lee & Mykland (2008) -----------------------------------------------------

def test_lee_mykland_flags_an_injected_jump():
    paths = _panel(40, 78, seed=13)
    target = list(paths)[30]
    path = paths[target]
    for i in range(40, len(path)):
        path[i] *= math.exp(0.05)               # a 5% jump mid-session
    frame = frame_from_paths(paths)
    flags = R.lee_mykland(frame, minutes=1, window=60, alpha=0.01)
    hit = flags[flags["is_jump"]]
    assert len(hit) >= 1
    assert pd.Timestamp(target) in set(hit["day"])


def test_lee_mykland_flags_nothing_on_a_quiet_seeded_panel():
    frame = frame_from_paths(_panel(40, 78, seed=17))
    flags = R.lee_mykland(frame, minutes=1, window=60, alpha=0.001)
    assert not flags["is_jump"].any()


def test_the_seasonal_adjustment_changes_which_bars_are_flagged():
    """THE ADJUSTMENT IS LOAD-BEARING, not decoration.

    A panel whose opening bins are ten times as volatile as the rest, with no
    jump anywhere. Unadjusted, the loud opening bins masquerade as jumps.
    Adjusted, they do not. If this ever passes with the adjustment disabled,
    the adjustment is doing nothing and the citation is false.
    """
    per_day = 78
    scale = np.full(per_day, 0.0003)
    scale[:6] = 0.0030
    frame = frame_from_paths(_panel(45, per_day, seed=23, scale=scale))
    adjusted = R.lee_mykland(frame, minutes=1, window=60, alpha=0.01,
                             deseasonalize=True)
    raw = R.lee_mykland(frame, minutes=1, window=60, alpha=0.01,
                        deseasonalize=False)
    assert int(raw["is_jump"].sum()) > int(adjusted["is_jump"].sum())


def test_the_local_volatility_window_excludes_the_return_under_test():
    """LM eq. (7): sigma_i^2 averages the K-2 products STRICTLY BEFORE r_i.

    A return that enters its own local volatility estimate suppresses its own
    statistic — the bigger the jump, the bigger the denominator it is divided
    by. Closed form: six one-minute returns, the first five of magnitude c and
    the sixth 100c, with K=5. Every window of K-2 = 3 consecutive
    |r_j||r_{j-1}| products ending at r_{i-1} is 3c^2, so sigma_i = c for both
    tested returns and the jump return's statistic is exactly 100. The first
    statistic exists at i = K-1, not at i = K.
    """
    c = 0.001
    path = [100.0]
    for step in (c, c, c, c, c, 100.0 * c):
        path.append(path[-1] * math.exp(step))
    flags = R.lee_mykland(frame_from_paths({"2026-01-05": path}),
                          minutes=1, window=5, deseasonalize=False)
    sigma = flags["sigma"].to_numpy(dtype=float)
    assert math.isfinite(sigma[4])
    assert sigma[4] == pytest.approx(c, rel=1e-9)
    assert sigma[5] == pytest.approx(c, rel=1e-9)
    assert float(flags["statistic"].iloc[5]) == pytest.approx(100.0, rel=1e-9)


# -- overnight / intraday -----------------------------------------------------

def test_the_overnight_return_spans_the_session_boundary_only():
    frame = frame_from_paths({
        "2026-01-05": [100.0, 100.0, 110.0],       # closes at 110
        "2026-01-06": [121.0, 121.0, 121.0],       # opens at 121
    })
    ohlc = R.session_ohlc(frame)
    overnight = R.overnight_log_return(ohlc)
    assert math.isnan(overnight.iloc[0])
    assert overnight.iloc[1] == pytest.approx(math.log(121.0 / 110.0),
                                              rel=1e-12)


def test_session_ohlc_is_built_from_the_minute_bars_not_the_daily_feed():
    frame = frame_from_paths({"2026-01-05": [100.0, 105.0, 95.0, 99.0]})
    ohlc = R.session_ohlc(frame)
    row = ohlc.loc[pd.Timestamp("2026-01-05")]
    assert (row["open"], row["close"]) == (100.0, 99.0)
    assert row["high"] == 105.0 and row["low"] == 95.0
