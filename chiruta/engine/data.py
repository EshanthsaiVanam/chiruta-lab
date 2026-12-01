"""Data layer: providers, parquet cache, and merged intraday frame.

Ported from an earlier standalone implementation (fetch_bars, calculate_atr,
prepare_data).
Its conventions are preserved EXACTLY:
  - daily bars: adjustment='all' (split+dividend adjusted)
  - intraday bars: raw; ET session filter 9:30-15:59 applied to 1Min only
  - caldt: tz-naive US/Eastern timestamps
  - date range convention: [start, end) in ET days (end date excluded)
  - all daily features are shifted one day (no lookahead)
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, time as time_type
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import pytz
import requests

logger = logging.getLogger(__name__)

BAR_COLUMNS = ["caldt", "open", "high", "low", "close", "volume"]

_EASTERN = pytz.timezone("America/New_York")
_MARKET_OPEN = time_type(9, 30)
_MARKET_CLOSE = time_type(15, 59)


class DataProvider(Protocol):
    """Anything that can produce standardized OHLCV bars."""

    name: str

    def fetch_bars(
        self, symbol: str, timeframe: str, start_date: str, end_date: str,
        adjustment: str = "raw",
    ) -> pd.DataFrame: ...


def _empty_bars() -> pd.DataFrame:
    return pd.DataFrame(columns=BAR_COLUMNS)


class AlpacaProvider:
    """Alpaca v2 stock bars; logic ported verbatim from the original."""

    name = "alpaca"
    _URL = "https://data.alpaca.markets/v2/stocks/bars"

    def __init__(self, api_key_id: str, api_secret_key: str) -> None:
        if not api_key_id or not api_secret_key:
            raise ValueError(
                "AlpacaProvider requires ALPACA_API_KEY_ID and "
                "ALPACA_API_SECRET_KEY (load them from the environment)"
            )
        self._headers = {
            "APCA-API-KEY-ID": api_key_id,
            "APCA-API-SECRET-KEY": api_secret_key,
        }

    def fetch_bars(
        self, symbol: str, timeframe: str, start_date: str, end_date: str,
        adjustment: str = "raw",
    ) -> pd.DataFrame:
        utc = pytz.utc
        params = {
            "symbols": symbol,
            "timeframe": timeframe,
            "start": datetime.strptime(start_date, "%Y-%m-%d").isoformat() + "Z",
            "end": datetime.strptime(end_date, "%Y-%m-%d").isoformat() + "Z",
            "limit": 10000,
            "adjustment": adjustment,
            "feed": "sip",
        }
        data_list = []
        page = 0
        while True:
            response = requests.get(self._URL, headers=self._headers, params=params)
            if response.status_code != 200:
                logger.error("Alpaca error %s: %s", response.status_code, response.text)
                break
            data = response.json()
            bars = data.get("bars", {})
            entries = bars.get(symbol, []) if isinstance(bars, dict) else bars
            for entry in entries:
                try:
                    utc_time = datetime.fromisoformat(
                        entry["t"].rstrip("Z")).replace(tzinfo=utc)
                    et = utc_time.astimezone(_EASTERN)
                    if timeframe == "1Min":
                        if not (_MARKET_OPEN <= et.time() <= _MARKET_CLOSE):
                            continue
                    data_list.append({
                        "caldt": et.replace(tzinfo=None),
                        "open": entry["o"],
                        "high": entry["h"],
                        "low": entry["l"],
                        "close": entry["c"],
                        "volume": entry["v"],
                    })
                except Exception:
                    continue
            next_token = data.get("next_page_token")
            if not next_token:
                break
            params["page_token"] = next_token
            page += 1
            if page % 10 == 0:
                logger.info("  %s bars so far...", f"{len(data_list):,}")
            time.sleep(0.3)
        df = pd.DataFrame(data_list)
        if df.empty:
            logger.warning("no data returned for %s %s", symbol, timeframe)
            return _empty_bars()
        return df


class SyntheticProvider:
    """Seeded random-walk minute bars for offline tests.

    Bars depend only on (seed, symbol, calendar day), so any sub-range fetch
    yields byte-identical bars — required for incremental-append cache tests.
    1D bars are the aggregation of that day's 1Min session bars, so daily
    close(t-1) is consistent with the intraday stream. adjustment is accepted
    and ignored (synthetic prices have no splits/dividends).
    """

    name = "synthetic"

    def __init__(self, seed: int = 0) -> None:
        self._seed = seed

    def _day_rng(self, symbol: str, day: pd.Timestamp) -> np.random.Generator:
        key = f"{self._seed}:{symbol}:{day.date().isoformat()}".encode()
        digest = hashlib.sha256(key).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "big"))

    def _day_minutes(self, symbol: str, day: pd.Timestamp) -> pd.DataFrame:
        rng = self._day_rng(symbol, day)
        base = 100.0 + (day.toordinal() % 250) * 0.1
        rets = rng.normal(0.0, 0.0005, 390)
        closes = base * np.cumprod(1.0 + rets)
        opens = np.concatenate(([base], closes[:-1]))
        spread = np.abs(rng.normal(0.0, 0.02, 390))
        minutes = pd.date_range(
            day + pd.Timedelta(hours=9, minutes=30), periods=390, freq="min")
        return pd.DataFrame({
            "caldt": minutes,
            "open": opens,
            "high": np.maximum(opens, closes) + spread,
            "low": np.minimum(opens, closes) - spread,
            "close": closes,
            "volume": rng.integers(1_000, 50_000, 390).astype("int64"),
        })

    def fetch_bars(
        self, symbol: str, timeframe: str, start_date: str, end_date: str,
        adjustment: str = "raw",
    ) -> pd.DataFrame:
        if timeframe not in ("1Min", "1D"):
            raise ValueError(f"SyntheticProvider supports 1Min/1D, got {timeframe!r}")
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        days = pd.bdate_range(start, end - pd.Timedelta(days=1))
        frames = [self._day_minutes(symbol, day) for day in days]
        if not frames:
            return _empty_bars()
        minutes = pd.concat(frames, ignore_index=True)
        if timeframe == "1Min":
            return minutes
        daily = minutes.groupby(minutes["caldt"].dt.normalize()).agg(
            open=("open", "first"), high=("high", "max"),
            low=("low", "min"), close=("close", "last"), volume=("volume", "sum"),
        ).reset_index(names="caldt")
        return daily[BAR_COLUMNS]


class BarCache:
    """Parquet cache keyed by provider+symbol+timeframe+adjustment.

    Raw bars update append-only (immutable history); adjusted bars always
    full-refresh, because a new split/dividend rewrites the whole series.
    A .meta.json sidecar records the date range the cache covers.

    It also carries the RUN'S READ LEDGER. Without it `data_hash` would have
    to sweep every parquet present in the cache, because the data layer would
    not know which files a run read: a strategy's provenance would move when
    unrelated instruments' parquets moved. The alternative to recording it
    here is reconstructing the list in `analyses` from `path_for` plus the
    timeframes `prepare_data` hardcodes — a predicate hand-copied from its
    producer, which would then sit inside the value the OOS lock's provenance
    chain is denominated in. The ledger is deliberately a RECORD OF WHAT WAS
    RESOLVED, not a claim about what pandas read out of those files.
    """

    def __init__(self, root: Path | str = Path("data/cache")) -> None:
        self.root = Path(root)
        # An insertion-ordered set: one file read three ways is one entry.
        self._reads: dict[Path, None] = {}

    @property
    def reads(self) -> tuple[Path, ...]:
        """The files resolved since the last reset, in first-touch order."""
        return tuple(self._reads)

    def note_read(self, path: Path) -> None:
        """Record a resolved file. Called by whatever touched it, so there is
        exactly one definition of the read set and it lives with its
        producer — `get_bars` for parquets, `analyses._coverage` for the
        coverage sidecar it reads or writes beside them."""
        self._reads[Path(path)] = None

    def reset_reads(self) -> None:
        """Scope the ledger to one run. One cache object can serve two
        contexts in a process, and the second must not inherit the first's
        reads."""
        self._reads = {}

    def path_for(self, provider: str, symbol: str, timeframe: str,
                 adjustment: str) -> Path:
        return self.root / provider / f"{symbol}_{timeframe}_{adjustment}.parquet"

    @staticmethod
    def _meta_path(path: Path) -> Path:
        return path.with_suffix(".meta.json")

    def load(self, path: Path) -> tuple[pd.DataFrame, dict] | None:
        if not path.exists() or not self._meta_path(path).exists():
            return None
        try:
            df = pd.read_parquet(path)
            meta = json.loads(self._meta_path(path).read_text(encoding="utf-8"))
            return df, meta
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("cache unreadable at %s (%s); refetching", path, exc)
            return None

    def save(self, path: Path, df: pd.DataFrame, start: str, end: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        meta = {"start": start, "end": end}
        self._meta_path(path).write_text(json.dumps(meta), encoding="utf-8")


def _slice_bars(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Original range convention: [start, end) in ET days."""
    caldt = pd.to_datetime(df["caldt"])
    mask = (caldt >= pd.Timestamp(start)) & (caldt < pd.Timestamp(end))
    return df.loc[mask].sort_values("caldt").reset_index(drop=True)


def get_bars(
    provider: DataProvider, symbol: str, timeframe: str,
    start_date: str, end_date: str, adjustment: str = "raw",
    cache: BarCache | None = None,
) -> pd.DataFrame:
    """Fetch bars through the cache (if given), preserving provider semantics."""
    if cache is None:
        return _slice_bars(
            provider.fetch_bars(symbol, timeframe, start_date, end_date, adjustment),
            start_date, end_date)

    path = cache.path_for(provider.name, symbol, timeframe, adjustment)
    # Recorded once, before the branch: every path below (hit, incremental
    # append, full refresh) serves this run's bars out of this one file.
    cache.note_read(path)
    cached = cache.load(path)

    if cached is not None:
        df, meta = cached
        if start_date >= meta["start"] and end_date <= meta["end"]:
            return _slice_bars(df, start_date, end_date)
        if adjustment == "raw" and start_date >= meta["start"]:
            fresh = provider.fetch_bars(symbol, timeframe, meta["end"], end_date,
                                        adjustment)
            if not df.empty and not fresh.empty:
                fresh = fresh[pd.to_datetime(fresh["caldt"])
                              > pd.to_datetime(df["caldt"]).max()]
            merged = (pd.concat([df, fresh], ignore_index=True)
                      .sort_values("caldt").reset_index(drop=True))
            cache.save(path, merged, meta["start"], end_date)
            return _slice_bars(merged, start_date, end_date)
        # Adjusted series, or a start before cached coverage: full refresh.
        start_date_full = min(start_date, meta["start"])
        end_date_full = max(end_date, meta["end"])
    else:
        start_date_full, end_date_full = start_date, end_date

    full = provider.fetch_bars(symbol, timeframe, start_date_full, end_date_full,
                               adjustment)
    full = full.sort_values("caldt").reset_index(drop=True)
    cache.save(path, full, start_date_full, end_date_full)
    return _slice_bars(full, start_date, end_date)


# -- calculate_atr (warm-up standardized) -------------------------------------
def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df = df.copy()
    df["prev_close"] = df["dClose"].shift(1)
    df["HC"] = abs(df["dHigh"] - df["prev_close"])
    df["LC"] = abs(df["prev_close"] - df["dLow"])
    df["HL"] = abs(df["dHigh"] - df["dLow"])
    df["TR"] = df[["HC", "LC", "HL"]].max(axis=1)
    # min_periods=period: an honest warm-up (no ATR until `period` bars
    # exist). Signals that never consume ATR are unaffected.
    df["ATR"] = df["TR"].rolling(window=period, min_periods=period).mean()
    df["ATR"] = df["ATR"].shift(1)  # mandatory — never remove
    df.drop(["prev_close", "HC", "LC", "HL", "TR"], axis=1, inplace=True)
    return df


def prepare_data(
    symbol: str, start_date: str, end_date: str,
    provider: DataProvider, cache: BarCache | None = None,
    atr_period: int = 14, daily_adjustment: str = "all",
) -> pd.DataFrame:
    """Merged intraday frame with SHIFTED daily features (exact).

    Daily features carried onto every intraday bar of day t use only data
    through day t-1: ATR (14, shifted inside calculate_atr), prev_close
    (dClose of t-1), prev_day_ret (t-1 close over t-2 close, minus 1).
    """
    logger.info("Fetching 1Min bars for %s...", symbol)
    intraday = get_bars(provider, symbol, "1Min", start_date, end_date,
                        adjustment="raw", cache=cache)
    if intraday.empty:
        raise ValueError(f"No intraday data for {symbol}")

    logger.info("Fetching 1D bars for %s...", symbol)
    # Default daily = split+dividend adjusted, intraday = raw; split_adj in
    # the backtest bridges the two price bases. daily_adjustment='raw' keeps
    # daily bars unadjusted too.
    if daily_adjustment not in ("all", "raw"):
        raise ValueError(f"daily_adjustment must be 'all' or 'raw', got {daily_adjustment!r}")
    daily_raw = get_bars(provider, symbol, "1D", start_date, end_date,
                         adjustment=daily_adjustment, cache=cache)
    if daily_raw.empty:
        raise ValueError(f"No daily data for {symbol}")

    daily = daily_raw.copy()
    daily["day"] = pd.to_datetime(daily["caldt"]).dt.date.astype(str)
    daily = daily.rename(columns={
        "open": "dOpen", "high": "dHigh", "low": "dLow", "close": "dClose",
    })
    daily = calculate_atr(daily, period=atr_period)
    # Shifted daily features — all use only data through day t-1 (no lookahead)
    daily["prev_close"] = daily["dClose"].shift(1)
    daily["prev_day_ret"] = daily["dClose"].pct_change(1).shift(1)
    daily_merged = daily[["day", "dOpen", "ATR", "prev_close", "prev_day_ret"]].copy()

    intraday = intraday.copy()
    intraday["day"] = pd.to_datetime(intraday["caldt"]).dt.date.astype(str)
    p = pd.merge(intraday, daily_merged, on="day", how="left")
    p["caldt"] = pd.to_datetime(p["caldt"])
    p["day"] = pd.to_datetime(p["day"])

    logger.info("Data ready: %s bars, %s trading days",
                f"{len(p):,}", p["day"].nunique())
    return p
