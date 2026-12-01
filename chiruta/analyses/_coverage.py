"""Served-window coverage: the same facts whether the data came from the
provider or from the cache. Not a capability (underscore prefix: skipped by
analyses.discover()).

The defect this exists to close: `get_bars` returns from the parquet cache
without calling the provider (chiruta/engine/data.py), so `provider.coverage` — written only by a 1Min
`fetch_bars` — stays `{}` on a warm run. Everything the provider had to say
vanished: the source name, the declared tolerance, the CSV identity. The
`setup_contiguity` gate then looked up a tolerance for the empty source name
and got the fail-closed 0.0%, gating a sparse grid against a number the
pre-registration does not state.

The rule this module implements: **coverage describes the SERVED WINDOW**, not
the fetch. That single change makes cold and warm runs report identical facts
and fixes a second, quieter case for free — on an incremental append
the provider is called with the appended TAIL, so
fetch-time coverage described a slice the run was not served.

Three-way split, decided by whether the provider speaks at all:

* no `coverage` attribute (Alpaca, CBOE, Synthetic) -> `{}`. Silence is the
  honest answer; nothing is fabricated for a provider with nothing to say.
* has `coverage`, was called -> recompute the window facts from the frame,
  keep the declarations, persist the result beside the parquet.
* has `coverage`, was BYPASSED by the cache -> restore from the sidecar, and
  REFUSE if it is missing or disagrees with the frame in hand. A provider that
  speaks must never be silently reduced to silence — that is the whole bug.

The sidecar is never trusted, only checked: every warm run recomputes the
window-derived scalars and reconciles. What survives a reconcile is therefore
only what nothing can recompute — the incomplete-session count and the source
file's identity.

The sidecar IS covered by `data_hash`: this module records it into the
cache's read ledger wherever it touches it, because it carries `data_source`,
and `data_source` keys the contiguity gate's tolerance
(`chiruta/analyses/contiguity.py`). A file that decides which tolerance a hard
lock gate runs against belongs inside the hash that claims to describe the
run's data; a `data_hash` that globbed only `*.parquet` would let a
hand-edited sidecar change a gate without changing the hash.
"""
from __future__ import annotations

import json
from datetime import time
from pathlib import Path

import pandas as pd

from chiruta.engine.data import BarCache

#: Regular-session open used by the late-open proxy below (US cash session).
RTH_OPEN = time(9, 30)


def missing_spread_pct(window: pd.DataFrame) -> float:
    """Percentage of bars whose spread is missing."""
    if window.empty:
        return 0.0
    return float(window["spread"].isna().mean() * 100.0)


def late_open_pct(window: pd.DataFrame) -> float:
    """Percentage of days whose FIRST session bar is not at RTH_OPEN.

    Measured, never gated. This is only a PROXY for the defect that matters:
    `setup_bars` indexes rows, so a day that opens on time but is missing a
    bar inside the setup window still yields a full-length "opening range"
    spanning more clock minutes.
    """
    if window.empty:
        return 0.0
    first = window.groupby(window["caldt"].dt.normalize())["caldt"].min()
    return float((first.dt.time != RTH_OPEN).mean() * 100.0)

#: prepare_data always fetches intraday bars as 1Min/raw (chiruta/engine/data.py).
SERVED_TIMEFRAME, SERVED_ADJUSTMENT = "1Min", "raw"


class CoverageError(ValueError):
    """Coverage could not be established for a provider that reports it."""


def sidecar_path(cache: BarCache, provider_name: str, symbol: str) -> Path:
    """`<symbol>_1Min_raw.coverage.json`, beside the parquet it describes.

    Derived through `BarCache.path_for` rather than rebuilt, so the cache
    layout stays owned by one place — the same reason `_meta_path` exists
    in chiruta/engine/data.py.
    """
    return cache.path_for(provider_name, symbol, SERVED_TIMEFRAME,
                          SERVED_ADJUSTMENT).with_suffix(".coverage.json")


def served_window_scalars(frame: pd.DataFrame) -> dict:
    """The coverage facts recomputable from the frame the run was served.

    Reuses the provider's own measurement functions so a recomputed value is
    the SAME function of the SAME rows the provider would have applied —
    reimplementing them here would be a second definition free to drift.
    Rounding matches `coverage_stats` exactly; cold and warm runs must produce
    equal dicts, not merely close ones.
    """
    if frame.empty:
        scalars = {"data_rth_rows": 0, "data_rth_days": 0,
                   "data_late_open_pct": 0.0}
    else:
        scalars = {
            "data_rth_rows": int(len(frame)),
            "data_rth_days": int(frame["caldt"].dt.normalize().nunique()),
            "data_late_open_pct": round(late_open_pct(frame), 4),
        }
    # Only a source that carries per-bar spread can speak to missing spread.
    if "spread" in frame.columns:
        scalars["data_missing_spread_pct"] = round(missing_spread_pct(frame), 4)
    return scalars


def write_sidecar(path: Path, coverage: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(coverage, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def read_sidecar(path: Path) -> dict | None:
    """Parsed sidecar, or None if absent. An unreadable one RAISES.

    Fail closed on corruption, never fall through to "no coverage": a corrupt
    provenance artifact must refuse, because treating it as absent silently
    downgrades the run to the case this module exists to prevent.
    """
    if not path.exists():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CoverageError(
            f"coverage sidecar unreadable at {path.as_posix()}: {exc}. "
            "Refusing rather than treating it as absent — delete the cached "
            "parquet and re-run to refetch (a deliberate cache "
            "mutation).") from exc
    if not isinstance(loaded, dict):
        raise CoverageError(
            f"coverage sidecar at {path.as_posix()} is not an object")
    return loaded


def reconcile(loaded: dict, recomputed: dict, path: Path) -> None:
    """Refuse unless the sidecar agrees with the frame actually served."""
    mismatched = {key: (loaded.get(key), value)
                  for key, value in recomputed.items()
                  if loaded.get(key) != value}
    if not mismatched:
        return
    detail = "; ".join(f"{key}: sidecar {was!r}, frame {now!r}"
                       for key, (was, now) in sorted(mismatched.items()))
    raise CoverageError(
        f"coverage sidecar at {path.as_posix()} does not describe the data "
        f"this run was served ({detail}). The cache moved underneath the "
        "sidecar, so its remaining facts — the incomplete-session count and "
        "the source file's identity — cannot be trusted either. Delete the "
        "cached parquet and re-run to refetch (a deliberate cache "
        "mutation).")


def resolve_coverage(provider, frame: pd.DataFrame, cache: BarCache | None,
                     symbol: str) -> dict:
    """Coverage for the window this run was SERVED. See the module docstring."""
    if not hasattr(provider, "coverage"):
        return {}                       # provider does not speak: stay silent

    fetched = dict(getattr(provider, "coverage", None) or {})
    served = served_window_scalars(frame)
    path = (None if cache is None
            else sidecar_path(cache, provider.name, symbol))

    if fetched:
        coverage = {**fetched, **served}   # the served window wins
        if fetched.get("data_rth_rows") != served["data_rth_rows"]:
            # An incremental append: the fetch covered the tail, so its
            # drop count does not describe this window and nothing can
            # recompute it (dropped days are absent by construction).
            coverage["data_incomplete_sessions_dropped"] = None
        if path is not None:
            write_sidecar(path, coverage)
            cache.note_read(path)
        return coverage

    # The provider speaks but was never called: the cache served everything.
    if path is None:
        raise CoverageError(
            f"{provider.name!r} reports coverage but was not called and there "
            "is no cache to restore it from. Refusing: a run with no coverage "
            "cannot state its data source, and a gate would then look up a "
            "tolerance for an unnamed source.")
    loaded = read_sidecar(path)
    if loaded is None:
        raise CoverageError(
            f"no coverage sidecar at {path.as_posix()}, but {provider.name!r} "
            "reports coverage and was served entirely from cache. The parquet "
            "predates this mechanism or was written without it, so this run "
            "cannot say which source file it came from or what tolerance was "
            "declared for it. Delete the cached parquet and re-run to refetch "
            "(a deliberate cache mutation).")
    reconcile(loaded, served, path)
    cache.note_read(path)
    coverage = {**loaded, **served}
    # The DECLARED tolerance belongs to THIS run's caller, not to whoever
    # filled the cache: --max-missing-spread is an argument, not a property of
    # the data. Taking the live value is what makes the re-check below mean
    # anything on a warm run.
    declared = getattr(provider, "max_missing_spread_pct", None)
    if declared is not None:
        coverage["data_missing_spread_tolerance"] = float(declared)
    return coverage


def enforce_declared_tolerances(provider, frame: pd.DataFrame, coverage: dict,
                                start_date: str, end_date: str) -> None:
    """Re-apply the provider's own window refusals to a cache-served run.

    A provider's `check_missing_spread` (e.g. the CSV provider's in
    chiruta/data/csv_source.py) lives inside `fetch_bars`, so a
    warm run skipped it entirely: a run declaring a TIGHTER tolerance than the
    run that filled the cache was served without objection. The provider's own
    method is called here — not a copy of its logic — so a warm refusal and a
    cold one are the same message. A caller must not be able to tell which
    path refused, or they become two rules.

    Idempotent on a cold run — the fetch already applied the same check to the
    same rows, so reaching here means it passed. Skipped entirely when the
    provider has no such check, or when the frame carries no spread column.
    """
    check = getattr(provider, "check_missing_spread", None)
    if check is None or "spread" not in frame.columns or not coverage:
        return
    check(frame, start_date, end_date)
