"""Refusal for specs that declare multi-trade days.

WHY THIS EXISTS. Seven places in `chiruta/analyses/` compute a trade count
from the engine's `in_trade` column, which stays a 0/1 PER-DAY flag ("the day
had at least one trade"). For a spec that declares `one_trade_per_day: false`
with `max_trades_per_day`, every one of those numbers is a count of TRADING
DAYS served under a trade label, so those capabilities REFUSE such a spec
rather than serve the wrong label.

WHY A GuardError. `chiruta/analyses/_lineage.ParentLineageError` is the
precedent: subclassing `chiruta.engine.guards.GuardError` puts the refusal on
the channel callers already treat as a refusal (reported as refused, with the
reason in full, rather than as a crash with a traceback). A plain
`ValueError` would be reported as an error, labelling a deliberate refusal as
a malfunction. The engine is not touched to obtain any of this.

WHAT THIS IS NOT. It is not a claim that the seven capabilities are
"unsupported" for multi-trade specs in general. Only the count is known to be
wrong; each refusal message says so, and says what would fix it (reading the
engine's own per-day `n_trades_day` column, which
`chiruta/engine/execution.py` writes whenever the cap is > 1).

DEFAULT BEHAVIOUR DOES NOT MOVE. With neither multi-trade key
(`one_trade_per_day: false`, `max_trades_per_day`) declared,
`chiruta.engine.execution.build_extensions` returns None, `EngineConfig.ext` is
None, and
`declares_multi_trade` is False — so `refuse_if_multi_trade` is a no-op and
every existing spec produces byte-identical output.
"""
from __future__ import annotations

from chiruta.engine import guards


class MultiTradeUnsupportedError(guards.GuardError):
    """A capability that counts TRADING DAYS refuses a multi-trade-day spec.

    Subclasses guards.GuardError so existing callers report it as a refusal
    rather than an error — see the module docstring.
    """


def declares_multi_trade(config) -> bool:
    """True iff this spec opted into multi-trade days.

    Read from `EngineConfig.ext`, which `chiruta.engine.engine.build_config`
    fills with
    `chiruta.engine.execution.build_extensions(engine_raw, entry_type)` — the
    object the
    engine itself built from the `engine` section. strategy.yaml is NOT
    re-parsed here: deriving a second answer from the document the producer
    already read is how two answers start disagreeing.

    The `> 1` clause is copied exactly from `chiruta.engine.execution.extended`
    so the two cannot drift into disagreeing about what a multi-trade spec is.
    """
    ext = config.ext
    return ext is not None and ext.max_trades_per_day > 1


_REFUSAL = (
    "{site} refuses this spec because the trade count it would serve is "
    "wrong. strategy.yaml declares `one_trade_per_day: false` with "
    "`max_trades_per_day: {cap}`, so one day may hold up to {cap} "
    "trades, and {what}. `in_trade` is a 0/1 per-day flag: it records that a "
    "day had at least one trade, never how many. So what {site} measures "
    "there is TRADING DAYS, not trades, and serving it under a trade label "
    "would be false for this spec. This refuses THAT COUNT; it is not a "
    "claim that {site} is unsupported in general, and nothing else about it "
    "is known to be wrong. The refusal stands until the count is read from "
    "the engine's own per-day `n_trades_day` column. Remove "
    "`one_trade_per_day: false` and `max_trades_per_day` to run this "
    "capability on the standard one-trade-per-day model."
)


def refuse_if_multi_trade(config, site: str, what: str) -> None:
    """Raise `MultiTradeUnsupportedError` when `config` declares the
    multi-trade keys (`max_trades_per_day`).

    ONE LINE AT EACH CALL SITE, deliberately: it may later be decided that
    the two helper sites (`_conditions.combined_n_trades`,
    `_series_window.pnl_R_window`) should refuse in their four calling
    capabilities instead, and that reversal must be a move of this call, not a
    rewrite.

    `site` names who is refusing; `what` is that site's own one-clause
    description of the number it would have served. Both are passed by the
    call site rather than looked up here — a table of sites kept in this
    module would be a hand-maintained census of callers, which is the claim
    shape `_conditions.build_condition_result`'s docstring warns drifts
    silently.
    """
    if declares_multi_trade(config):
        raise MultiTradeUnsupportedError(_REFUSAL.format(
            site=site, cap=config.ext.max_trades_per_day, what=what))
