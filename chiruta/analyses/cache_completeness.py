"""cache_completeness capability: the cached parquet against an independent
count of the source file it was built from.

The mechanical form of a simple rule: any real-data run that CREATES or
EXTENDS a cache file must verify completeness by an independent count before
its results are trusted. The rule exists because `AlpacaProvider.fetch_bars` caches whatever it
collected when a page fails, recording REQUESTED coverage as ACHIEVED
coverage; the absence is then invisible to `data_hash`, which faithfully
covers a file that is wrong. A file-backed source cannot lose pages, but it
can be truncated, swapped, or half-written, and the same blindness applies.

Two verdicts, both automatic (IDs defined in docs/CHECK_IDS.md):

* **PL11b** — row parity. The source is re-parsed and counted with the
  provider's own `count_rth_rows`, then compared to the cached parquet by
  `verify_cache_completeness`. Both timeframes: the 1Min series and the 1D
  series aggregated from the same sessions.
* **PL11c** — source identity. The file at the recorded `data_csv_path` is
  re-hashed and compared to the `data_csv_sha256` the fetch recorded. Answers
  a question row counts cannot: the same number of rows from a different file
  is not the same data.

Both are `na` when coverage carries no `data_csv_path` — a provider whose data
arrives over the network has no source file to verify, and `na` says exactly
that rather than manufacturing a pass.

This capability can read the source file's identity from `Context` only
because coverage survives a cache hit (chiruta/analyses/_coverage.py).
Without that, every run of this check would be served from cache and find
nothing to check.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from . import Context, register
from ._coverage import SERVED_ADJUSTMENT, SERVED_TIMEFRAME
from chiruta.data.csv_source import (count_session_rows as count_rth_rows,
                                     digest_csv, drop_incomplete_sessions,
                                     load_session_bars, slice_window,
                                     verify_cache_completeness)

NA_DETAIL = ("Coverage carries no data_csv_path: this run's data did not come "
             "from a source file, so there is nothing to count against or to "
             "re-hash. Unverifiable by construction, not verified-and-clean.")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cached_paths(ctx: Context, source: str) -> tuple[Path, Path] | None:
    """(1Min, 1D) parquet paths for the source this run read, if a cache
    was used. `data_source` is '<provider>:<symbol>'."""
    if ctx.cache_root is None or ":" not in source:
        return None
    provider, symbol = source.split(":", 1)
    root = Path(ctx.cache_root) / provider
    return (root / f"{symbol}_{SERVED_TIMEFRAME}_{SERVED_ADJUSTMENT}.parquet",
            root / f"{symbol}_1D_{SERVED_ADJUSTMENT}.parquet")


def _parity_verdict(ctx: Context, csv_path: Path,
                    source: str) -> tuple[str, str, dict]:
    """(verdict, detail, metrics) for PL11b — counted, never assumed."""
    paths = _cached_paths(ctx, source)
    if paths is None:
        return ("na", "No parquet cache was used by this run, so there is no "
                      "cached file to count against.", {})
    minute_path, daily_path = paths
    start, end = ctx.spec["dates"]["start"], ctx.spec["dates"]["end"]
    rth = load_session_bars(csv_path,
                            ctx.data_coverage.get("data_csv_tz") or "UTC")
    expected_rows = count_rth_rows(rth, start, end)
    window, _dropped = drop_incomplete_sessions(slice_window(rth, start, end))
    expected_days = int(window["caldt"].dt.normalize().nunique()
                        if not window.empty else 0)
    metrics = {"cache_expected_rows": expected_rows,
               "cache_expected_days": expected_days}
    try:
        verify_cache_completeness(minute_path, expected_rows)
        verify_cache_completeness(daily_path, expected_days)
    except (ValueError, OSError) as exc:
        return ("fail", f"{exc}", metrics)
    return ("pass",
            f"Cached parquet holds exactly the {expected_rows:,} RTH rows and "
            f"{expected_days:,} complete sessions the source yields for "
            f"[{start}, {end}) — counted independently from "
            f"{csv_path.as_posix()}, not read back from the cache's own "
            "metadata.", metrics)


def _identity_verdict(csv_path: Path,
                      recorded_sha: str | None) -> tuple[str, str, dict]:
    """(verdict, detail, metrics) for PL11c — same bytes, or say so."""
    if not csv_path.exists():
        return ("fail",
                f"The source file recorded for this run is no longer at "
                f"{csv_path.as_posix()}, so its identity cannot be confirmed. "
                "The cache may be correct, but nothing here can show it.", {})
    sha, size = digest_csv(csv_path)
    metrics = {"csv_sha256_now": sha, "csv_bytes_now": size,
               "csv_sha256_recorded": recorded_sha}
    if recorded_sha is None:
        return ("fail",
                "Coverage records a source path but no data_csv_sha256, so "
                "there is nothing to compare this file against. The parquet "
                "predates source-file provenance; refetch to establish it.",
                metrics)
    if sha == recorded_sha:
        return ("pass",
                f"Source file still hashes to the sha256 recorded when the "
                f"cache was filled ({sha[:16]}...): the rows counted above "
                "came from the same bytes.", metrics)
    return ("fail",
            f"Source file at {csv_path.as_posix()} now hashes to {sha[:16]}..."
            f" but the cache was filled from {recorded_sha[:16]}.... The row "
            "count may still match — the same number of rows from a different "
            "file is not the same data. Refetch before trusting any result on "
            "this cache.", metrics)


@register("cache_completeness", category="validation", stage="data",
          description="Cached parquet vs an independent count of the source "
                      "file, plus that file's identity: "
                      "row parity and sha256 parity, both "
                      "checked rather than assumed.")
def run(ctx: Context) -> dict:
    started_at = _now_iso()
    source = str(ctx.data_coverage.get("data_source") or "")
    recorded_path = ctx.data_coverage.get("data_csv_path")
    recorded_sha = ctx.data_coverage.get("data_csv_sha256")

    if not recorded_path:
        parity, parity_detail, parity_metrics = "na", NA_DETAIL, {}
        identity, identity_detail, identity_metrics = "na", NA_DETAIL, {}
    else:
        csv_path = Path(recorded_path)
        identity, identity_detail, identity_metrics = _identity_verdict(
            csv_path, recorded_sha)
        if csv_path.exists():
            parity, parity_detail, parity_metrics = _parity_verdict(
                ctx, csv_path, source)
        else:
            parity, parity_metrics = "fail", {}
            parity_detail = (
                f"Cannot count: no file at {csv_path.as_posix()} (the path "
                "this run's coverage records as its source).")

    outdir = (Path(ctx.results_root) / ctx.strategy / "cache_completeness"
              / ctx.timestamp)
    outdir.mkdir(parents=True, exist_ok=True)
    result_path = outdir / "result.json"
    result = {
        "contract": "run_result.v1",
        "schema_version": 1,
        "capability": "cache_completeness",
        "category": "validation",
        "strategy": ctx.strategy,
        "status": "fail" if "fail" in (parity, identity) else "pass",
        "metrics": {
            **parity_metrics, **identity_metrics,
            # Data coverage last: provenance wins a key collision (backtest.py).
            **dict(ctx.data_coverage),
        },
        "verdicts": [
            {"item": "PL11b", "verdict": parity, "source": "auto",
             "detail": parity_detail},
            {"item": "PL11c", "verdict": identity, "source": "auto",
             "detail": identity_detail},
        ],
        "artifacts": [
            {"type": "json", "uri": result_path.as_posix(), "label": "RunResult"},
        ],
        "engine_sha": ctx.engine_sha,
        "spec_hash": ctx.spec_hash,
        "data_hash": ctx.data_hash,
        "timestamps": {"started_at": started_at, "finished_at": _now_iso()},
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
