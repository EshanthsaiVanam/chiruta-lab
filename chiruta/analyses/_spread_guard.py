"""Refusal for a CFD run whose spec never declares `engine.spread_model`.

WHY THIS EXISTS. `chiruta/engine/execution.py` reads
`engine_raw.get("spread_model", "bid_only")`, so a spec that says nothing runs
bid_only: every fill on the bid, no spread paid. On an equity or synthetic
source that silence is the reference path and is harmless. On a bid-quoted
CFD source it is not: such a feed's OHLC are BID prices and its per-bar
`spread` column is the cost of crossing (see chiruta/data/csv_source.py), so
the silent default prices trading as FREE and nothing in the result says it
did. This module makes that silence a refusal. The engine is hash-frozen, so
the default cannot move there; this module refuses the one combination where
the default is a hazard.

WHY THE RAW DOCUMENT, NOT `EngineConfig.ext`. The parsed `Extensions` cannot
tell an explicit `bid_only` from the default: both become
`Extensions(spread_model="bid_only")` — or `ext is None` when no extension key
at all is present. The question this guard asks is "did the author SAY?", and
only the presence of the key in the raw `engine` section answers it. An
explicit `spread_model: bid_only` remains legal: the author has said the run
is cost-free on purpose.

WHY THE PROVIDER. Which source a run reads is decided by the provider the
caller built, not by the spec: `spec.symbol` maps to no source anywhere in the
package (no producer of such a mapping exists). A provider declares itself
bid-quoted by carrying `bid_quoted = True`, and its `name` is the identity
the source already carries into `data_source` (e.g. "csv:MYSYM") and the
BarCache key, so both are read from that producer, not re-typed here.

WHY A GuardError. `chiruta/analyses/_multitrade.py` and
`chiruta/analyses/_lineage.py` are the precedent: a
`chiruta.engine.guards.GuardError` subclass is what callers already render as
a refusal rather than an error (the CLI prints it and exits 1). No new
rendering path is added.

WHERE IT IS CALLED. Once, in `analyses.make_context`, beside `verify_parent`:
it is the one function every run path shares, and it fires BEFORE any bar is
fetched or cached.

NOT GUARDED: install (promotion). Promotion has no provider, and with no
symbol-to-source producer the only way to call an installed spec "CFD" would be
a hand-kept symbol list — a claim that nothing could check.
"""
from __future__ import annotations

from chiruta.engine import guards

#: A provider whose OHLC are bid quotes (CFD feeds) declares it by carrying
#: `bid_quoted = True`. Every other provider is treated as not bid-quoted.
BID_QUOTED_ATTR = "bid_quoted"


class UndeclaredSpreadModelError(guards.GuardError):
    """A CFD run refused because the spec never declared a spread model.

    Subclasses guards.GuardError so the existing handlers render it as a
    refusal rather than an error — see the module docstring.
    """


# The guard is run-time only: an existing spec without the key is refused on
# a CFD source rather than edited.
_REFUSAL = (
    "{name} is refused: this run reads the {source} CFD source, whose prices "
    "are bid quotes, and strategy.yaml declares no `engine.spread_model`. "
    "Undeclared, the engine falls back to bid_only and fills every trade on "
    "the bid with no spread paid, so a CFD run without a declared spread "
    "model would price trading as free. Declare `spread_model: bid_ask` in "
    "the `engine` section to charge the recorded spread, or declare "
    "`spread_model: bid_only` explicitly if a cost-free run is what you "
    "intend."
)


def is_cfd_source(provider) -> bool:
    """True iff `provider` declares that it serves bid-quoted (CFD) bars."""
    return bool(getattr(provider, BID_QUOTED_ATTR, False))


def refuse_if_cfd_without_spread_model(spec_name: str, engine_raw: dict,
                                       provider) -> None:
    """Raise `UndeclaredSpreadModelError` for a CFD run with no declared
    `engine.spread_model`. A no-op for every other source, and for any CFD
    spec that declares the key (either value; the engine validates the
    value)."""
    if not is_cfd_source(provider):
        return
    if "spread_model" in engine_raw:
        return
    raise UndeclaredSpreadModelError(
        _REFUSAL.format(name=spec_name, source=provider.name))
