"""Holdout guard: the held-back period is cut off until it is opened, and
every look at it is counted.

* `cut_window(df, end)` drops every row at or after `end` (call it right
  after loading data during the study phase).
* `assert_before(df, end)` refuses a frame that already contains such rows.
* `HoldoutLog` records each look in a Markdown table (`holdout_log.md`).
  The first look needs no reason; every later look needs one, and is marked
  as contaminated, because you have now seen the held-back data.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


class HoldoutError(RuntimeError):
    """A holdout rule was broken."""


def _times(df: pd.DataFrame, col: str | None) -> pd.Series:
    s = pd.to_datetime(pd.Series(df.index) if col is None else df[col])
    if s.isna().any():
        raise HoldoutError(f"{int(s.isna().sum())} row(s) have no valid timestamp; "
                           "the holdout cut cannot vouch for them")
    tz = getattr(s.dt, "tz", None)
    return s.dt.tz_convert("UTC").dt.tz_localize(None) if tz is not None else s


def cut_window(df: pd.DataFrame, end: str, col: str | None = None) -> pd.DataFrame:
    """Rows strictly before `end` (a date, UTC if the data is tz-aware)."""
    keep = (_times(df, col) < pd.Timestamp(end)).to_numpy()
    return df[keep]


def assert_before(df: pd.DataFrame, end: str, col: str | None = None) -> None:
    n = int((_times(df, col) >= pd.Timestamp(end)).sum())
    if n:
        raise HoldoutError(f"{n} row(s) at or after the holdout start {end}; "
                           "cut the frame before computing anything")


class HoldoutLog:
    HEADER = ("| # | when (UTC) | variant | reason | contaminated |\n"
              "|---|---|---|---|---|\n")

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def looks(self) -> int:
        if not self.path.exists():
            return 0
        rows = [l for l in self.path.read_text(encoding="utf-8").splitlines()
                if l.startswith("| ") and l[2:3].isdigit()]
        return len(rows)

    def record(self, variant: str, reason: str = "") -> int:
        """Record a look; returns its number. A second or later look without
        a written reason is refused."""
        n = self.looks() + 1
        if n > 1 and not reason.strip():
            raise HoldoutError(
                f"this would be holdout look #{n}. A second look needs a written "
                "reason, and everything after it is contaminated.")
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("# Holdout looks\n\n" + self.HEADER, encoding="utf-8")
        when = datetime.now(timezone.utc).isoformat(timespec="seconds")
        safe = reason.replace("|", "/").replace("\n", " ").replace("\r", " ")
        variant = variant.replace("|", "/").replace("\n", " ").replace("\r", " ")
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(f"| {n} | {when} | {variant} | {safe or 'first look'} | "
                     f"{'yes' if n > 1 else 'no'} |\n")
        return n
