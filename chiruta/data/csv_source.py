"""File-backed minute-bar provider for any vendor that can export a CSV.

Implements the engine's `DataProvider` interface structurally (a `name`
attribute plus `fetch_bars`), so a run can read your own data without any
network access.

Expected file (header row required, any column order):

    timestamp,open,high,low,close,volume[,spread]

* `timestamp` is the bar's OPEN time. Its timezone is `source_tz` (default
  UTC); a timestamp that already carries an offset is converted from that
  offset instead. Bars are converted to tz-naive US/Eastern, the engine's
  clock.
* `spread`, when present, is the cost of crossing the market on that bar in
  units of `chiruta.engine.execution.SPREAD_POINT` price points. A spread of
  0 is read as "not recorded" (missing), never as "free to trade".
* Only weekday bars inside the session [session_open, session_close] are
  kept, and a day whose last bar is not `session_close` is dropped as an
  incomplete session (both timeframes, so the daily series aggregates exactly
  the days the minute series serves).

Set `bid_quoted=True` for a CFD feed whose OHLC are bid prices. The run then
refuses unless the strategy declares `engine.spread_model` (see
`chiruta.analyses._spread_guard`).
"""
from __future__ import annotations

import hashlib
import logging
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

from chiruta.engine.data import BAR_COLUMNS

logger = logging.getLogger(__name__)

ET = "America/New_York"
REQUIRED_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")
SPREAD_COLUMNS = [*BAR_COLUMNS, "spread"]
DEFAULT_SESSION_OPEN = time(9, 30)
DEFAULT_SESSION_CLOSE = time(15, 59)
HASH_CHUNK_BYTES = 1 << 20


# ---------------------------------------------------------------------------
# Pure transforms (no I/O)
# ---------------------------------------------------------------------------

def to_et_session(raw: pd.DataFrame, source_tz: str = "UTC",
                  session_open: time = DEFAULT_SESSION_OPEN,
                  session_close: time = DEFAULT_SESSION_CLOSE) -> pd.DataFrame:
    """Raw CSV rows -> session-filtered, tz-naive ET bars, sorted by time."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"bar CSV missing columns: {missing}")
    stamps = pd.to_datetime(raw["timestamp"], utc=False)
    if getattr(stamps.dt, "tz", None) is None:
        stamps = stamps.dt.tz_localize(source_tz)
    et = stamps.dt.tz_convert(ET).dt.tz_localize(None)
    tod = et.dt.time
    keep = (tod >= session_open) & (tod <= session_close) & (et.dt.weekday < 5)
    sub = raw.loc[keep]
    out = pd.DataFrame({
        "caldt": et.loc[keep],
        "open": sub["open"].astype(float),
        "high": sub["high"].astype(float),
        "low": sub["low"].astype(float),
        "close": sub["close"].astype(float),
        "volume": sub["volume"].astype("int64"),
    })
    columns = list(BAR_COLUMNS)
    if "spread" in raw.columns:
        spread = sub["spread"].astype(float)
        out["spread"] = spread.where(spread != 0, np.nan)
        columns = SPREAD_COLUMNS
    return out.sort_values("caldt").reset_index(drop=True)[columns]


def aggregate_daily(rth: pd.DataFrame) -> pd.DataFrame:
    """1D bars aggregated from the SAME session minutes (never a vendor daily
    bar), so the engine's split adjustment (first minute open / daily open)
    is exactly 1.0."""
    if rth.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    daily = rth.groupby(rth["caldt"].dt.normalize()).agg(
        open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"), volume=("volume", "sum"),
    ).reset_index(names="caldt")
    return daily[BAR_COLUMNS]


def drop_incomplete_sessions(rth: pd.DataFrame,
                             session_close: time = DEFAULT_SESSION_CLOSE
                             ) -> tuple[pd.DataFrame, int]:
    """Keep only days whose last bar is `session_close`.

    Returns (kept, number of days dropped). Run after `slice_window`, so the
    count describes the requested window.
    """
    if rth.empty:
        return rth, 0
    day = rth["caldt"].dt.normalize()
    complete = rth.groupby(day)["caldt"].transform("max").dt.time == session_close
    dropped = int(day[~complete].nunique())
    return rth.loc[complete].reset_index(drop=True), dropped


def slice_window(bars: pd.DataFrame, start_date: str,
                 end_date: str) -> pd.DataFrame:
    """[start, end) in ET days. A provider must return only the requested
    range: the bar cache records the REQUESTED range as its coverage."""
    caldt = pd.to_datetime(bars["caldt"])
    mask = (caldt >= pd.Timestamp(start_date)) & (caldt < pd.Timestamp(end_date))
    return bars.loc[mask].reset_index(drop=True)


def missing_spread_pct(window: pd.DataFrame) -> float:
    """Percentage of bars whose spread is missing (0 in the file)."""
    if window.empty or "spread" not in window.columns:
        return 0.0
    return float(window["spread"].isna().mean() * 100.0)


def worst_year_missing_spread(window: pd.DataFrame) -> tuple[int | None, float]:
    """(year, pct) of the worst year in the window, for refusal messages."""
    if window.empty or "spread" not in window.columns:
        return None, 0.0
    by_year = (window.assign(_y=window["caldt"].dt.year)
               .groupby("_y")["spread"].apply(lambda s: s.isna().mean() * 100.0))
    return int(by_year.idxmax()), float(by_year.max())


def late_open_pct(window: pd.DataFrame,
                  session_open: time = DEFAULT_SESSION_OPEN) -> float:
    """Percentage of days whose first bar is not at `session_open`
    (measured, never gated)."""
    if window.empty:
        return 0.0
    first = window.groupby(window["caldt"].dt.normalize())["caldt"].min()
    return float((first.dt.time != session_open).mean() * 100.0)


def count_session_rows(rth: pd.DataFrame, start_date: str, end_date: str,
                       session_close: time = DEFAULT_SESSION_CLOSE) -> int:
    """Independent row count for a window, applying the same session filter
    the provider serves (so it counts what a cache should hold)."""
    kept, _ = drop_incomplete_sessions(slice_window(rth, start_date, end_date),
                                       session_close)
    return int(len(kept))


def verify_cache_completeness(parquet_path: Path | str,
                              expected_rows: int) -> None:
    """Raise unless the cached parquet holds exactly `expected_rows` rows."""
    actual = int(len(pd.read_parquet(parquet_path)))
    if actual != expected_rows:
        raise ValueError(
            f"cache completeness check FAILED for {Path(parquet_path).as_posix()}: "
            f"parquet holds {actual:,} rows, the source yields {expected_rows:,} "
            "for the same window. Do not trust results from this cache: delete "
            "the file and refetch.")


def digest_csv(path: Path | str) -> tuple[str, int]:
    """(sha256 hex, size in bytes) of the file's raw bytes, read in chunks."""
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def coverage_stats(window: pd.DataFrame, source: str,
                   max_missing_spread_pct: float,
                   incomplete_sessions_dropped: int = 0,
                   csv_sha256: str | None = None,
                   csv_bytes: int | None = None,
                   csv_path: str | None = None,
                   source_tz: str = "UTC") -> dict:
    """Flat scalars describing the served window; merged into every run's
    metrics so the declared tolerance and the measured value are both visible."""
    scalars = {
        "data_source": source,
        "data_csv_sha256": csv_sha256,
        "data_csv_bytes": csv_bytes,
        "data_csv_path": csv_path,
        "data_csv_tz": source_tz,
        "data_rth_rows": int(len(window)),
        "data_rth_days": int(window["caldt"].dt.normalize().nunique())
                         if not window.empty else 0,
        "data_incomplete_sessions_dropped": int(incomplete_sessions_dropped),
        "data_late_open_pct": round(late_open_pct(window), 4),
        "data_late_open_tolerance": None,
    }
    if "spread" in window.columns:
        scalars["data_missing_spread_pct"] = round(missing_spread_pct(window), 4)
        scalars["data_missing_spread_tolerance"] = float(max_missing_spread_pct)
    return scalars


def read_bar_csv(path: Path | str) -> pd.DataFrame:
    """Read the CSV as stored (no transforms)."""
    return pd.read_csv(path, float_precision="round_trip")


def load_session_bars(path: Path | str, source_tz: str = "UTC") -> pd.DataFrame:
    """Read + convert in one call (used by the cache-completeness check)."""
    return to_et_session(read_bar_csv(path), source_tz)


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------

class CSVBarProvider:
    """File-backed provider for one symbol's minute bars.

    `max_missing_spread_pct` is the caller's DECLARED tolerance for missing
    spread over the requested window. The default 0.0 refuses on any missing
    spread, so a tolerance has to be stated deliberately.
    """

    name = "csv"

    def __init__(self, csv_path: Path | str, symbol: str,
                 source_tz: str = "UTC", max_missing_spread_pct: float = 0.0,
                 bid_quoted: bool = False) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path_as_given = str(csv_path)
        self.symbol = symbol
        self.source_tz = source_tz
        self.max_missing_spread_pct = float(max_missing_spread_pct)
        self.bid_quoted = bool(bid_quoted)
        self._rth: pd.DataFrame | None = None
        self._csv_digest: tuple[str, int] | None = None
        self._coverage: dict = {}

    @property
    def coverage(self) -> dict:
        """Coverage of the 1Min window last served ({} before any 1Min
        fetch). Only the 1Min fetch writes it; the 1D series is derived."""
        return dict(self._coverage)

    def _load(self) -> pd.DataFrame:
        if self._rth is None:
            if not self.csv_path.exists():
                raise FileNotFoundError(f"bar CSV not found: {self.csv_path}")
            self._csv_digest = digest_csv(self.csv_path)
            self._rth = load_session_bars(self.csv_path, self.source_tz)
            logger.info("Parsed %s: %s session bars", self.csv_path,
                        f"{len(self._rth):,}")
        return self._rth

    def check_missing_spread(self, window: pd.DataFrame, start_date: str,
                             end_date: str) -> None:
        """Refuse a window whose missing-spread share exceeds the declared
        tolerance. Public so a cache-served run applies the same refusal."""
        if "spread" not in window.columns:
            return
        pct = missing_spread_pct(window)
        if pct <= self.max_missing_spread_pct:
            return
        year, worst = worst_year_missing_spread(window)
        raise ValueError(
            f"CSVBarProvider refuses [{start_date}, {end_date}): spread is "
            f"MISSING on {pct:.2f}% of session bars, above the declared "
            f"tolerance of {self.max_missing_spread_pct:.2f}%. Worst year: "
            f"{year} at {worst:.2f}%. A missing spread is not a zero spread. "
            "Narrow the window or pass an explicit max_missing_spread_pct.")

    def fetch_bars(self, symbol: str, timeframe: str, start_date: str,
                   end_date: str, adjustment: str = "raw") -> pd.DataFrame:
        if symbol != self.symbol:
            raise ValueError(
                f"CSVBarProvider serves only {self.symbol!r}, got {symbol!r}")
        if timeframe not in ("1Min", "1D"):
            raise ValueError(f"CSVBarProvider supports 1Min/1D, got {timeframe!r}")
        # `adjustment` is accepted and ignored: the file is served as stored.
        window, dropped = drop_incomplete_sessions(
            slice_window(self._load(), start_date, end_date))
        if timeframe == "1D":
            return aggregate_daily(window)
        self.check_missing_spread(window, start_date, end_date)
        sha, size = self._csv_digest
        self._coverage = coverage_stats(
            window, f"{self.name}:{self.symbol}", self.max_missing_spread_pct,
            incomplete_sessions_dropped=dropped, csv_sha256=sha, csv_bytes=size,
            csv_path=self.csv_path_as_given, source_tz=self.source_tz)
        return window
