"""CBOE VIX daily-history transport. Not a capability
(underscore prefix: skipped by chiruta.analyses.discover()).

Replaces the original implementation's yfinance fetch: same underlying index values
(yfinance mirrors CBOE closes) via the official CBOE history CSV, using the
already-pinned requests dependency. Fetched through chiruta.engine.data.get_bars /
BarCache so the cached parquet (cache/cboe/VIX_1D_raw.parquet) is covered by
data_hash.
"""
from __future__ import annotations

import io

import pandas as pd
import requests

from chiruta.engine.data import BAR_COLUMNS

VIX_HISTORY_URL = ("https://cdn.cboe.com/api/global/us_indices/"
                   "daily_prices/VIX_History.csv")


def parse_vix_csv(text: str) -> pd.DataFrame:
    """Parse CBOE VIX_History.csv text into a BAR_COLUMNS frame.

    Pure function (no I/O) so tests need no mocking. The CSV has
    DATE,OPEN,HIGH,LOW,CLOSE columns and no volume; volume is emitted as 0.
    """
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = {"date", "open", "high", "low", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"CBOE VIX CSV missing columns: {sorted(missing)}")
    out = pd.DataFrame({
        "caldt": pd.to_datetime(df["date"]),
        "open": df["open"].astype(float),
        "high": df["high"].astype(float),
        "low": df["low"].astype(float),
        "close": df["close"].astype(float),
        "volume": pd.Series(0, index=df.index, dtype="int64"),
    }).sort_values("caldt").reset_index(drop=True)
    return out[BAR_COLUMNS]


class VixProvider:
    """Official CBOE VIX history; implements chiruta.engine.data.DataProvider
    structurally (name attr + fetch_bars)."""

    name = "cboe"

    def fetch_bars(self, symbol: str, timeframe: str, start_date: str,
                   end_date: str, adjustment: str = "raw") -> pd.DataFrame:
        if symbol != "VIX":
            raise ValueError(f"VixProvider serves only 'VIX', got {symbol!r}")
        if timeframe != "1D":
            raise ValueError(
                f"VixProvider serves only 1D bars, got {timeframe!r}")
        # adjustment is accepted and ignored: VIX is an index (no
        # splits/dividends) — same stance as SyntheticProvider.
        resp = requests.get(VIX_HISTORY_URL, timeout=30)
        resp.raise_for_status()
        bars = parse_vix_csv(resp.text)
        # Return only [start, end): get_bars records the REQUESTED range as
        # cache coverage, so returning full history would desync the parquet
        # contents from the cache metadata.
        mask = ((bars["caldt"] >= pd.Timestamp(start_date))
                & (bars["caldt"] < pd.Timestamp(end_date)))
        return bars.loc[mask].reset_index(drop=True)
