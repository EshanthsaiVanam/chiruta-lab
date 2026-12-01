"""Data adapters, offline: the CSV provider, the in-memory provider and the
Yahoo JSON parser. Each test plants the defect the adapter must handle."""
import json

import numpy as np
import pandas as pd
import pytest

from chiruta.data.csv_source import (CSVBarProvider, drop_incomplete_sessions,
                                     to_et_session)
from chiruta.data.frame_provider import FrameProvider
from chiruta.data.yahoo import YahooDailyProvider, parse_chart_json


def _write_csv(path, days=("2024-01-08", "2024-01-09"), spread=None, drop_last_of=None):
    rows = []
    for d in days:
        et = pd.date_range(f"{d} 09:30", f"{d} 15:59", freq="min", tz="America/New_York")
        if d == drop_last_of:
            et = et[:-1]
        for i, ts in enumerate(et):
            rows.append({"timestamp": ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "open": 100 + i * 0.01, "high": 100.1 + i * 0.01, "low": 99.9 + i * 0.01,
                         "close": 100.05 + i * 0.01, "volume": 10,
                         **({"spread": spread(i)} if spread else {})})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_csv_converts_utc_to_et_session_and_drops_incomplete_days(tmp_path):
    f = tmp_path / "x.csv"
    _write_csv(f, drop_last_of="2024-01-09")
    p = CSVBarProvider(f, "X")
    bars = p.fetch_bars("X", "1Min", "2024-01-01", "2024-02-01")
    assert bars["caldt"].min() == pd.Timestamp("2024-01-08 09:30")
    assert bars["caldt"].dt.normalize().nunique() == 1           # the short day is gone
    assert p.coverage["data_incomplete_sessions_dropped"] == 1
    daily = p.fetch_bars("X", "1D", "2024-01-01", "2024-02-01")
    assert len(daily) == 1 and daily["open"].iloc[0] == bars["open"].iloc[0]


def test_csv_missing_spread_is_refused_above_the_declared_tolerance(tmp_path):
    f = tmp_path / "s.csv"
    _write_csv(f, spread=lambda i: 0 if i % 10 == 0 else 2)       # 10% recorded as 0
    with pytest.raises(ValueError, match="MISSING"):
        CSVBarProvider(f, "X", max_missing_spread_pct=5.0).fetch_bars("X", "1Min", "2024-01-01", "2024-02-01")
    ok = CSVBarProvider(f, "X", max_missing_spread_pct=15.0, bid_quoted=True)
    bars = ok.fetch_bars("X", "1Min", "2024-01-01", "2024-02-01")
    assert bars["spread"].isna().mean() == pytest.approx(0.1, abs=0.01)
    assert ok.bid_quoted


def test_csv_refuses_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        to_et_session(pd.DataFrame({"timestamp": [], "open": []}))


def test_csv_naive_timestamps_use_the_declared_timezone(tmp_path):
    f = tmp_path / "n.csv"
    pd.DataFrame({"timestamp": ["2024-01-08 09:30:00"], "open": [1.0], "high": [1.0],
                  "low": [1.0], "close": [1.0], "volume": [1]}).to_csv(f, index=False)
    raw = pd.read_csv(f)
    assert len(to_et_session(raw, source_tz="America/New_York")) == 1
    assert len(to_et_session(raw, source_tz="UTC")) == 0          # 04:30 ET: outside the session


def test_frame_provider_slices_and_aggregates():
    caldt = pd.date_range("2024-01-08 09:30", periods=390, freq="min")
    df = pd.DataFrame({"caldt": caldt, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 1})
    p = FrameProvider(df, "Z")
    assert len(p.fetch_bars("Z", "1Min", "2024-01-08", "2024-01-09")) == 390
    d = p.fetch_bars("Z", "1D", "2024-01-08", "2024-01-09")
    assert d["volume"].iloc[0] == 390 and d["high"].iloc[0] == 2.0
    with pytest.raises(ValueError):
        p.fetch_bars("OTHER", "1Min", "2024-01-08", "2024-01-09")


def _chart(ts, o, c, adj):
    return {"chart": {"error": None, "result": [{
        "meta": {"exchangeTimezoneName": "America/New_York"}, "timestamp": ts,
        "indicators": {"quote": [{"open": o, "high": [None if x is None else x + 1 for x in o],
                                  "low": [None if x is None else x - 1 for x in o],
                                  "close": c, "volume": [100, None, 300]}],
                       "adjclose": [{"adjclose": adj}]}}]}}


def test_yahoo_parser_dates_nulls_and_adjustment():
    ts = [1704724200, 1704810600, 1704897000]          # 2024-01-08/09/10 14:30 UTC
    payload = _chart(ts, [10.0, None, 12.0], [11.0, None, 13.0], [5.5, None, 6.5])
    raw = parse_chart_json(payload)
    assert list(raw["caldt"].dt.strftime("%Y-%m-%d")) == ["2024-01-08", "2024-01-10"]
    adj = parse_chart_json(json.loads(json.dumps(payload)), adjusted=True)
    assert adj["close"].tolist() == pytest.approx([5.5, 6.5])
    assert adj["open"].iloc[0] == pytest.approx(10.0 * 0.5)


def test_yahoo_parser_raises_on_an_error_payload():
    with pytest.raises(ValueError):
        parse_chart_json({"chart": {"error": {"code": "Not Found"}, "result": None}})


def test_yahoo_provider_refuses_minute_bars():
    with pytest.raises(ValueError):
        YahooDailyProvider().fetch_bars("SPY", "1Min", "2024-01-01", "2024-02-01")
