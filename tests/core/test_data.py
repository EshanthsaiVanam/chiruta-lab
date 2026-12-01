"""Data layer: cache round-trip, incremental append, feature-shift correctness."""
import numpy as np
import pandas as pd
import pytest

from chiruta.engine.data import BarCache, SyntheticProvider, get_bars, prepare_data

START = "2026-01-05"          # Monday
END_SHORT = "2026-01-08"      # covers Jan 5-7
END_FULL = "2026-01-13"       # covers Jan 5-9 + Jan 12 (10th/11th = weekend)


class CountingProvider:
    """Wraps a provider, recording every fetch call. Same name => same cache key."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self.calls = []

    def fetch_bars(self, symbol, timeframe, start_date, end_date, adjustment="raw"):
        self.calls.append((symbol, timeframe, start_date, end_date, adjustment))
        return self.inner.fetch_bars(symbol, timeframe, start_date, end_date, adjustment)


@pytest.fixture
def cache(tmp_path):
    return BarCache(root=tmp_path / "cache")


@pytest.fixture
def provider():
    return CountingProvider(SyntheticProvider(seed=42))


def test_cache_round_trip(cache, provider):
    first = get_bars(provider, "SYN", "1Min", START, END_FULL, "raw", cache=cache)
    assert len(provider.calls) == 1
    assert not first.empty

    second = get_bars(provider, "SYN", "1Min", START, END_FULL, "raw", cache=cache)
    assert len(provider.calls) == 1, "second identical request must be served from cache"
    pd.testing.assert_frame_equal(first, second)

    inner = get_bars(provider, "SYN", "1Min", "2026-01-06", "2026-01-08", "raw",
                     cache=cache)
    assert len(provider.calls) == 1, "sub-range of cached coverage must not refetch"
    assert inner["caldt"].dt.date.astype(str).isin(["2026-01-06", "2026-01-07"]).all()


def test_incremental_append_raw_intraday(cache, provider):
    first = get_bars(provider, "SYN", "1Min", START, END_SHORT, "raw", cache=cache)
    extended = get_bars(provider, "SYN", "1Min", START, END_FULL, "raw", cache=cache)

    assert len(provider.calls) == 2
    _, _, fetch_start, fetch_end, _ = provider.calls[1]
    assert fetch_start == END_SHORT, "incremental update must fetch from cached end only"
    assert fetch_end == END_FULL

    # Append-only: the originally cached rows are byte-identical afterwards.
    pd.testing.assert_frame_equal(extended.iloc[: len(first)].reset_index(drop=True),
                                  first)
    assert not extended["caldt"].duplicated().any()

    # Incremental result identical to a single fresh full-range fetch.
    fresh = get_bars(SyntheticProvider(seed=42), "SYN", "1Min", START, END_FULL, "raw")
    pd.testing.assert_frame_equal(extended, fresh)


def test_full_refresh_for_adjusted_daily(cache, provider):
    get_bars(provider, "SYN", "1D", START, END_SHORT, "all", cache=cache)
    get_bars(provider, "SYN", "1D", START, END_FULL, "all", cache=cache)

    assert len(provider.calls) == 2
    _, _, fetch_start, fetch_end, adjustment = provider.calls[1]
    assert fetch_start == START, "adjusted daily must full-refresh, never append"
    assert fetch_end == END_FULL
    assert adjustment == "all"


def test_cache_keyed_by_adjustment_and_timeframe(cache, provider):
    p_raw = cache.path_for(provider.name, "SYN", "1Min", "raw")
    p_all = cache.path_for(provider.name, "SYN", "1D", "all")
    assert p_raw != p_all
    assert provider.name in str(p_raw)


# -- the read-set ledger ------------------------------------------------------

def test_get_bars_records_the_cache_path_it_resolved(cache, provider):
    """RECORD, not reconstruct. `data_hash` used to sweep every parquet in the
    cache because the data layer did not record which files a run read; the
    ledger is that record, kept beside its producer so nothing has to
    hand-copy `path_for` plus the timeframes `prepare_data` hardcodes."""
    assert cache.reads == ()
    get_bars(provider, "SYN", "1Min", START, END_SHORT, "raw", cache=cache)
    path = cache.path_for(provider.name, "SYN", "1Min", "raw")
    assert cache.reads == (path,)

    get_bars(provider, "SYN", "1Min", START, END_SHORT, "raw", cache=cache)
    get_bars(provider, "SYN", "1Min", START, END_FULL, "raw", cache=cache)
    assert cache.reads == (path,), \
        "cache hit, append and full refresh are one file, recorded once"


def test_reset_reads_scopes_the_ledger_to_one_run(cache, provider):
    """One cache object can serve two runs in a process — the coverage tests
    share one deliberately — so the ledger is scoped by its consumer."""
    get_bars(provider, "SYN", "1Min", START, END_SHORT, "raw", cache=cache)
    cache.reset_reads()
    assert cache.reads == ()
    get_bars(provider, "SYN", "1D", START, END_SHORT, "raw", cache=cache)
    assert cache.reads == (cache.path_for(provider.name, "SYN", "1D", "raw"),)


def test_prepare_data_records_both_timeframes(cache, provider):
    prepare_data("SYN", START, END_FULL, provider, cache=cache, atr_period=3,
                 daily_adjustment="all")
    assert set(cache.reads) == {
        cache.path_for(provider.name, "SYN", "1Min", "raw"),
        cache.path_for(provider.name, "SYN", "1D", "all"),
    }


def test_no_cache_leaves_no_ledger(cache, provider):
    """The cacheless path (SyntheticProvider runs) reads no file at all."""
    get_bars(provider, "SYN", "1Min", START, END_SHORT, "raw", cache=None)
    assert cache.reads == ()


def test_feature_shift_correctness(cache, provider):
    atr_period = 3
    p = prepare_data("SYN", START, END_FULL, provider, cache=cache,
                     atr_period=atr_period)

    daily = SyntheticProvider(seed=42).fetch_bars("SYN", "1D", START, END_FULL, "all")
    daily = daily.reset_index(drop=True)

    # Independently computed expectations, indexed by day position t.
    prev_close_expected = daily["close"].shift(1)
    prev_day_ret_expected = daily["close"].pct_change(1).shift(1)
    hc = (daily["high"] - daily["close"].shift(1)).abs()
    lc = (daily["close"].shift(1) - daily["low"]).abs()
    hl = (daily["high"] - daily["low"]).abs()
    tr = pd.concat([hc, lc, hl], axis=1).max(axis=1)
    # Warm-up is min_periods=period, so ATR is NaN until a
    # full window exists; shift(1) pushes first valid value to day t=period.
    atr_expected = tr.rolling(window=atr_period, min_periods=atr_period).mean().shift(1)

    days = daily["caldt"].dt.date.tolist()
    for t, day in enumerate(days):
        rows = p[p["day"].dt.date == day]
        assert not rows.empty
        nan_until = {"prev_close": 1, "prev_day_ret": 2, "ATR": atr_period}
        for col, expected in (
            ("prev_close", prev_close_expected[t]),
            ("prev_day_ret", prev_day_ret_expected[t]),
            ("ATR", atr_expected[t]),
        ):
            got = rows[col].to_numpy()
            if t < nan_until[col]:
                assert np.isnan(got).all(), f"{col} must be NaN on day {t}"
            else:
                assert np.allclose(got, expected), (
                    f"{col} on day {t} must equal value derived from day t-1")

    # prev_close on day t IS the raw close of day t-1 — the headline guarantee.
    day1_rows = p[p["day"].dt.date == days[1]]
    assert np.allclose(day1_rows["prev_close"].to_numpy(), daily["close"].iloc[0])


def test_daily_adjustment_knob_reaches_provider(cache, provider):
    prepare_data("SYN", START, END_FULL, provider, cache=cache,
                 daily_adjustment="raw")
    daily_calls = [c for c in provider.calls if c[1] == "1D"]
    assert daily_calls and daily_calls[0][4] == "raw"
    with pytest.raises(ValueError):
        prepare_data("SYN", START, END_FULL, provider, cache=cache,
                     daily_adjustment="split")
