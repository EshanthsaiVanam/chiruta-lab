"""Write a small example CSV in the format the CSV adapter reads.

    chiruta example-csv [--symbol DEMO]          (or: python examples/make_example_csv.py)
                                    [--symbol DEMO] [--start 2021-11-01]
                                        [--end 2023-07-04] [--out data/DEMO_1min.csv]

Columns: timestamp (UTC, ISO 8601), open, high, low, close, volume.
The bars are seeded synthetic minute bars with no edge: use the file to
check the CSV path end to end, never to judge a strategy.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chiruta.guards.planted import synthetic_minute_bars  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="DEMO")
    ap.add_argument("--start", default="2021-11-01")
    ap.add_argument("--end", default="2023-07-04")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/DEMO_1min.csv")
    a = ap.parse_args(argv)
    bars = synthetic_minute_bars(a.start, a.end, seed=a.seed)
    utc = bars["caldt"].dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bars.assign(timestamp=utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ"))[
        ["timestamp", "open", "high", "low", "close", "volume"]].to_csv(out, index=False)
    print(f"wrote {len(bars):,} bars for {a.symbol} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
