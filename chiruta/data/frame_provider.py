"""In-memory provider: serve minute bars you already hold as a DataFrame.

Implements the engine's `DataProvider` interface structurally. Useful for
synthetic or planted data (see `chiruta.guards.planted`) and for data you
loaded yourself. The frame needs `caldt` (tz-naive US/Eastern bar open time),
`open`, `high`, `low`, `close`, `volume`.
"""
from __future__ import annotations

import pandas as pd

from chiruta.engine.data import BAR_COLUMNS


class FrameProvider:
    name = "frame"

    def __init__(self, minute_bars: pd.DataFrame, symbol: str) -> None:
        missing = [c for c in BAR_COLUMNS if c not in minute_bars.columns]
        if missing:
            raise ValueError(f"minute_bars missing columns: {missing}")
        self._bars = (minute_bars[list(BAR_COLUMNS)]
                      .sort_values("caldt").reset_index(drop=True))
        self.symbol = symbol

    def fetch_bars(self, symbol: str, timeframe: str, start_date: str,
                   end_date: str, adjustment: str = "raw") -> pd.DataFrame:
        if symbol != self.symbol:
            raise ValueError(f"FrameProvider serves only {self.symbol!r}, got {symbol!r}")
        if timeframe not in ("1Min", "1D"):
            raise ValueError(f"FrameProvider supports 1Min/1D, got {timeframe!r}")
        caldt = self._bars["caldt"]
        window = self._bars[(caldt >= pd.Timestamp(start_date))
                            & (caldt < pd.Timestamp(end_date))].reset_index(drop=True)
        if timeframe == "1Min":
            return window.copy()
        if window.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)
        daily = window.groupby(window["caldt"].dt.normalize()).agg(
            open=("open", "first"), high=("high", "max"), low=("low", "min"),
            close=("close", "last"), volume=("volume", "sum"),
        ).reset_index(names="caldt")
        return daily[list(BAR_COLUMNS)]
