"""Yahoo Finance daily bars (free, unofficial).

Yahoo's chart endpoint is not a documented public API: it can change or rate
limit without notice, and its terms of use apply to you. Use it for daily
studies and cross-checks; prefer a licensed source for anything you rely on.
Nothing is cached or redistributed by this module.

`parse_chart_json` is a pure function (tested offline); `fetch_daily` does the
HTTP call; `YahooDailyProvider` adapts it to the engine's provider interface
for daily (`1D`) bars only.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd

from chiruta.engine.data import BAR_COLUMNS

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
USER_AGENT = "chiruta-research/0.1"


def _epoch(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def parse_chart_json(payload: dict, adjusted: bool = False) -> pd.DataFrame:
    """Yahoo chart JSON -> daily bars with `caldt` (tz-naive exchange date),
    open/high/low/close/volume, plus `adj_close` when present. With
    `adjusted=True`, OHLC are scaled by adj_close / close (split and dividend
    adjusted)."""
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"Yahoo returned an error: {chart['error']}")
    result = (chart.get("result") or [None])[0]
    if not result or not result.get("timestamp"):
        return pd.DataFrame(columns=[*BAR_COLUMNS, "adj_close"])
    tz = result.get("meta", {}).get("exchangeTimezoneName", "America/New_York")
    q = result["indicators"]["quote"][0]
    df = pd.DataFrame({
        "caldt": pd.to_datetime(result["timestamp"], unit="s", utc=True)
                   .tz_convert(tz).normalize().tz_localize(None),
        "open": q["open"], "high": q["high"], "low": q["low"],
        "close": q["close"], "volume": q["volume"],
    })
    adj = (result["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    if adj is not None:
        df["adj_close"] = adj
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    df["volume"] = df["volume"].fillna(0).astype("int64")
    if adjusted:
        if "adj_close" not in df:
            raise ValueError("no adjclose in the payload; cannot adjust")
        f = df["adj_close"] / df["close"]
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * f
    return df


def fetch_daily(symbol: str, start: str, end: str, adjusted: bool = False,
                session=None, retries: int = 2) -> pd.DataFrame:
    """Daily bars for [start, end) (ISO dates)."""
    import requests
    s = session or requests.Session()
    params = {"period1": _epoch(start), "period2": _epoch(end), "interval": "1d",
              "events": "div,split", "includeAdjustedClose": "true"}
    last = None
    for attempt in range(retries + 1):
        r = s.get(CHART_URL.format(symbol=symbol), params=params,
                  headers={"User-Agent": USER_AGENT}, timeout=30)
        if r.status_code in (401, 403):
            raise PermissionError(f"Yahoo refused the request (HTTP {r.status_code}); stopping")
        if r.status_code == 200:
            df = parse_chart_json(r.json(), adjusted)
            return df[(df["caldt"] >= pd.Timestamp(start)) & (df["caldt"] < pd.Timestamp(end))]
        last = r.status_code
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Yahoo request failed (HTTP {last})")


class YahooDailyProvider:
    """Engine provider for DAILY bars only (`1D`). Minute bars are refused."""

    name = "yahoo"

    def __init__(self, adjusted: bool = False, session=None) -> None:
        self.adjusted = adjusted
        self._session = session

    def fetch_bars(self, symbol: str, timeframe: str, start_date: str,
                   end_date: str, adjustment: str = "raw") -> pd.DataFrame:
        if timeframe != "1D":
            raise ValueError("YahooDailyProvider serves daily bars only (timeframe '1D')")
        df = fetch_daily(symbol, start_date, end_date,
                         adjusted=self.adjusted or adjustment == "all", session=self._session)
        return df[list(BAR_COLUMNS)]
