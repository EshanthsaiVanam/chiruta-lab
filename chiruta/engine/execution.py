"""Declared engine extensions (A1-A6), kept OUT of the reference path.

`chiruta/engine/engine.py` is the reference implementation: one trade per
day, bid-only fills, flat at the close. Every extension here is declared by an
optional key in strategy.yaml's `engine` section and is OFF when the key is
absent. With no extension key present, `build_extensions` returns None, every
selector below hands back the reference object it was given, and the engine
runs byte-for-byte the code it ran before this module existed.

`chiruta/engine/engine.py` calls in here with as small a footprint as
possible, so the reference lines around the call sites stay unchanged.

The codes, one line each:
  A1 — spread at fill (`spread_model`).
  A2 — several trades per day (`one_trade_per_day: false`,
       `max_trades_per_day`).
  A3 — partial exits (`partials`).
  A4 — overnight holds (`hold_overnight`, `max_hold_sessions`).
  A5 — pending orders (`pending_orders`, stop_trigger specs only).
  A6 — intraday equity (`track_intraday_equity`).

A1 — SPREAD AT FILL, `engine.spread_model: bid_only | bid_ask`.
OHLC are BID prices; ask = bid + spread * SPREAD_POINT, where `spread` is the
per-bar column of a CSV loaded with --bid-quoted (a bar AVERAGE, in units of
SPREAD_POINT price points, 0.1 by default). Under `bid_ask`:
  * buy legs trigger and fill on the ask, sell legs on the bid;
  * a market-priced buy (next_bar_open long entry, a short's gap-through or
    EOD exit) pays the fill bar's own spread in its price;
  * a price-ordered buy (a buy stop entry, a short's stop or target) fills AT
    ITS ORDER PRICE, which is an ask quote — the spread acts through the
    trigger (ask high/low), and nothing is added to the fill;
  * setup/opening-range levels stay bid-derived: the signal sees bid bars;
  * a bar with no recorded spread (NaN) is quoted at bid; when that bar is a
    trade's crossing-leg fill bar, the trade is counted in
    `trades_filled_without_spread`;
  * a recorded spread of zero or less is used as recorded (a zero spread
    fills at bid) but is a data defect on a quoted market, so it is counted
    separately: `trades_filled_at_nonpositive_spread` for crossing-leg fill
    bars, `entry_scans_over_nonpositive_spread` for buy-entry scans. Neither
    count changes any fill or P&L.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

#: One `spread` column unit in price points (0.1 by default). Defined here
#: because the engine cannot import from the analyses layer.
SPREAD_POINT = 0.1

SPREAD_MODELS = ("bid_only", "bid_ask")
#: Optional engine-section keys this module owns. Absent = reference path.
EXTENSION_KEYS = ("spread_model", "max_trades_per_day", "partials",
                  "hold_overnight", "max_hold_sessions", "pending_orders",
                  "track_intraday_equity")

_OHLC = ["open", "high", "low", "close"]


class EngineConfigError(ValueError):
    """strategy.yaml omits or mis-states a knob the engine needs."""


@dataclass(frozen=True)
class Extensions:
    spread_model: str = "bid_only"
    max_trades_per_day: int = 1
    #: A3: ((at_R, fraction), ...), ascending at_R; () = none.
    partials: tuple = ()
    #: A4: carry past the session close, up to N sessions.
    hold_overnight: bool = False
    max_hold_sessions: int = 1
    #: A5: stop_trigger candidates may carry "stop" | "limit".
    pending_orders: bool = False
    #: A6: store per-day floating-equity low/high water marks.
    track_intraday_equity: bool = False


def build_extensions(engine_raw: dict,
                     entry_type: str | None = None) -> Extensions | None:
    """None when no extension key is declared (the reference path)."""
    if not any(key in engine_raw for key in EXTENSION_KEYS):
        return None
    model = engine_raw.get("spread_model", "bid_only")
    if model not in SPREAD_MODELS:
        raise EngineConfigError(
            f"spread_model must be one of {SPREAD_MODELS} (got {model!r})")
    return Extensions(spread_model=model,
                      max_trades_per_day=_max_trades(engine_raw),
                      partials=_partials(engine_raw),
                      **_overnight(engine_raw),
                      pending_orders=_pending(engine_raw, entry_type),
                      track_intraday_equity=_tracking(engine_raw))


def _tracking(engine_raw: dict) -> bool:
    """A6: `track_intraday_equity: true` when declared."""
    if "track_intraday_equity" not in engine_raw:
        return False
    if engine_raw["track_intraday_equity"] is not True:
        raise EngineConfigError(
            "track_intraday_equity must be true when declared (got "
            f"{engine_raw['track_intraday_equity']!r})")
    return True


def _pending(engine_raw: dict, entry_type: str | None) -> bool:
    """A5: `pending_orders: true`, stop_trigger specs only."""
    if "pending_orders" not in engine_raw:
        return False
    if entry_type != "stop_trigger":
        raise EngineConfigError(
            "pending_orders applies to entry_type stop_trigger only (got "
            f"{entry_type!r}): a next_bar_open entry is a market order")
    if engine_raw["pending_orders"] is not True:
        raise EngineConfigError(
            "pending_orders must be true when declared (got "
            f"{engine_raw['pending_orders']!r}); omit it for stop-only "
            "candidates")
    return True


def _overnight(engine_raw: dict) -> dict:
    """A4: `hold_overnight: true` with `max_hold_sessions >= 2`,
    together or not at all; not combinable with A3 partials."""
    if "hold_overnight" not in engine_raw and "max_hold_sessions" not in engine_raw:
        return {}
    cap = engine_raw.get("max_hold_sessions")
    if engine_raw.get("hold_overnight") is not True or isinstance(cap, bool) \
            or not isinstance(cap, int) or cap < 2:
        raise EngineConfigError(
            "hold_overnight: true and max_hold_sessions (an integer >= 2, "
            "counting the entry session) are declared together; got "
            f"hold_overnight={engine_raw.get('hold_overnight')!r}, "
            f"max_hold_sessions={cap!r}")
    if "partials" in engine_raw:
        raise EngineConfigError(
            "hold_overnight cannot be combined with partials: carrying a "
            "scaled-out position across sessions is not built")
    return {"hold_overnight": True, "max_hold_sessions": cap}


def _partials(engine_raw: dict) -> tuple:
    """A3: a non-empty list of {at_R, fraction}; at_R > 0 and
    strictly ascending, each fraction in (0, 1), fractions summing below 1
    so a runner always remains."""
    if "partials" not in engine_raw:
        return ()
    raw = engine_raw["partials"]
    rule = ("partials must be a non-empty list of {at_R, fraction} with at_R "
            "> 0 strictly ascending, each fraction in (0, 1), and fractions "
            "summing below 1 so a runner remains")
    if not isinstance(raw, list) or not raw:
        raise EngineConfigError(f"{rule} (got {raw!r})")
    legs = []
    for leg in raw:
        if (not isinstance(leg, dict) or set(leg) != {"at_R", "fraction"}
                or any(isinstance(leg[k], bool)
                       or not isinstance(leg[k], (int, float))
                       for k in leg)):
            raise EngineConfigError(f"{rule} (got {raw!r})")
        legs.append((float(leg["at_R"]), float(leg["fraction"])))
    at_r = [a for a, _ in legs]
    fractions = [f for _, f in legs]
    if (at_r[0] <= 0 or any(b <= a for a, b in zip(at_r, at_r[1:]))
            or any(not 0 < f < 1 for f in fractions) or sum(fractions) >= 1):
        raise EngineConfigError(f"{rule} (got {raw!r})")
    return tuple(legs)


def _max_trades(engine_raw: dict) -> int:
    """A2: `one_trade_per_day: false` and `max_trades_per_day`
    are declared together or not at all."""
    if "max_trades_per_day" not in engine_raw:
        return 1
    cap = engine_raw["max_trades_per_day"]
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 2:
        raise EngineConfigError(
            f"max_trades_per_day must be an integer >= 2 (got {cap!r}); "
            "omit it for the standard one trade per day")
    if engine_raw.get("one_trade_per_day") is not False:
        raise EngineConfigError(
            "max_trades_per_day is declared, so one_trade_per_day must be "
            "false; the two keys state the same rule and must agree")
    return cap


def _bid_ask(config) -> bool:
    ext = config.ext
    return ext is not None and ext.spread_model == "bid_ask"


def extended(config) -> bool:
    """True when the day must run through `run_day` instead of the
    reference lines of `run_backtest`."""
    ext = config.ext
    return _bid_ask(config) or (ext is not None and (
        ext.max_trades_per_day > 1 or bool(ext.partials) or ext.hold_overnight
        or ext.pending_orders or ext.track_intraday_equity))


def _tracks(config) -> bool:
    return config.ext is not None and config.ext.track_intraday_equity


def _holds(config) -> bool:
    return config.ext is not None and config.ext.hold_overnight


def diag_keys(config) -> dict:
    """Extra diagnostics, present only when an extension key is declared."""
    if config.ext is None:
        return {}
    keys = {"spread_model": config.ext.spread_model,
            "trades_filled_without_spread": 0,
            "entry_scans_over_missing_spread": 0,
            "trades_filled_at_nonpositive_spread": 0,
            "entry_scans_over_nonpositive_spread": 0}
    if config.ext.partials:
        keys.update({"n_partial_fills": 0, "partial_leg_R": []})
    if config.ext.hold_overnight:
        keys.update({"n_overnight_holds": 0, "n_entries_blocked_by_carry": 0})
    if config.ext.track_intraday_equity:
        keys["equity_marks_without_spread"] = 0
    return keys


def day_matrix(day_data: pd.DataFrame, config) -> np.ndarray:
    """The day's bar matrix. Reference: exactly OHLC. bid_ask: OHLC + spread
    as a fifth column (NaN kept, so a missing spread stays visible)."""
    if _bid_ask(config):
        return day_data[_OHLC + ["spread"]].values
    return day_data[_OHLC].values


def _nonpositive(spread) -> bool:
    """A recorded (not NaN) spread of zero or less: counted, never changed."""
    return not pd.isna(spread) and float(spread) <= 0


def _scan_has_nonpositive(spreads: np.ndarray) -> bool:
    """Any recorded spread <= 0 among scanned bars (NaN compares False)."""
    return bool((spreads.astype(float) <= 0).any())


def _spread_price(matrix: np.ndarray) -> np.ndarray:
    """Per-bar spread in price units; NaN (not recorded) quotes at bid."""
    return np.nan_to_num(matrix[:, 4].astype(float), nan=0.0) * SPREAD_POINT


def _ask(matrix: np.ndarray) -> np.ndarray:
    """OHLC shifted onto the ask."""
    return matrix[:, :4] + _spread_price(matrix)[:, None]


def select_resolver(config, frame: pd.DataFrame, diag: dict,
                    reference: Callable) -> Callable:
    """The entry resolver for this run. Returns `reference` itself unless the
    spec runs bid_ask. The bid_ask refusal lives here: it runs once, before
    the day loop — after the data fetch, before any simulated day."""
    if not _bid_ask(config):
        if config.ext is not None and config.ext.pending_orders:
            return lambda sig, ohlc, setup_n: _resolve_pending(
                sig, ohlc, setup_n, False, diag)
        return reference
    if "spread" not in frame.columns:
        raise EngineConfigError(
            "engine.spread_model is 'bid_ask' but this data carries no "
            "per-bar 'spread' column, so there is no ask to fill buy legs "
            "at. Refused before any simulated day rather than run bid_only "
            "under a bid_ask label. Use a source that records spread, or "
            "declare spread_model: bid_only.")
    if config.ext.pending_orders:
        return lambda sig, ohlc, setup_n: _resolve_pending(
            sig, ohlc, setup_n, True, diag)
    if config.entry_type == "next_bar_open":
        return lambda sig, ohlc, setup_n: _resolve_nbo(reference, sig, ohlc,
                                                       setup_n)
    return lambda sig, ohlc, setup_n: _resolve_st(reference, sig, ohlc,
                                                  setup_n, diag)


def _resolve_nbo(reference: Callable, sig: Any, ohlc: np.ndarray, setup_n: int):
    """next_bar_open: a long buys the entry bar's ASK open, a short sells its
    bid open. The reference resolver runs unchanged — on the ask matrix for a
    long — so the fixed stop-fraction op order is kept with the fill price."""
    info = reference(sig, ohlc, setup_n)
    if info is None or info[0] != 1:
        return info
    return reference(sig, _ask(ohlc), setup_n)


def _resolve_st(reference: Callable, sig: Any, ohlc: np.ndarray, setup_n: int,
                diag: dict):
    """stop_trigger: a buy candidate triggers on the ASK high, a sell candidate
    on the raw bid low; both fill at the order price (the reference fill).
    The reference scan reads only high (buys) and low (sells), so it runs on
    a matrix whose high is the ask high and whose low is the bid low.

    A bar with no recorded spread is scanned at bid. When a
    BUY candidate was tested on such a bar at or before the bar that decided
    the day (the trigger bar, or every scanned bar when nothing triggered),
    the day is counted in `entry_scans_over_missing_spread`: whether the trade
    exists could differ, not only its cost.
    The count is per SCAN: the day's first scan, plus each A2 re-entry scan,
    since each decides whether one more trade exists."""
    trigger = ohlc[:, :4].astype(float).copy()
    trigger[:, 1] = ohlc[:, 1] + _spread_price(ohlc)
    info = reference(sig, trigger, setup_n)
    if any(cand[0] == 1 for cand in (sig or [])):
        last = info[2] if info is not None else len(ohlc) - 1
        if np.isnan(ohlc[setup_n - 1:last + 1, 4].astype(float)).any():
            diag["entry_scans_over_missing_spread"] += 1
        if _scan_has_nonpositive(ohlc[setup_n - 1:last + 1, 4]):
            diag["entry_scans_over_nonpositive_spread"] += 1
    return info


def run_day(results: pd.DataFrame, diag: dict, t: int, prev_aum: float,
            entry_info: tuple, ohlc: np.ndarray, config, simulate: Callable,
            resolve: Callable, sig: Any) -> None:
    """One extended trading day, from the first resolved entry to the row.

    Sizing, the commission round trip and the pnl_R denominator are the
    reference formulas (`chiruta/engine/engine.py`), unchanged, applied per
    trade. A1 changes only which quote each leg sees: a long's exits are
    sells and run the reference exit on the bid matrix; a short's exits are
    buys and, under bid_ask, run the SAME reference exit on the ask matrix.

    A2: after a stopped or target exit, and while the day's count
    is under `max_trades_per_day`, the SAME signal output is resolved again
    over the bars after the exit bar. Every trade is sized from start-of-day
    AUM (`prev_aum`), so the day's pnl_R is the sum of its trades' R.
    """
    if _holds(config) and diag.get("_open_position") is not None:
        # A4: a session that begins with a carried position takes no new
        # entry; the carried position is managed over the whole session.
        diag["n_entries_blocked_by_carry"] += 1
        _carry_session(results, diag, t, prev_aum, ohlc, config)
        return
    carry_ok = _holds(config) and t < len(results) - 1
    cap = config.ext.max_trades_per_day
    trades, info, offset = [], entry_info, 0
    while info is not None and len(trades) < cap:
        trade = _one_trade(info, offset, ohlc, prev_aum, config, simulate, diag,
                           carry_ok)
        if trade is None:
            break
        trades.append(trade)
        if trade["exit_kind"] in ("eod", "carried"):
            break
        info, offset = _reentry(resolve, sig, ohlc, trade["exit_bar"], config)
    if not trades:
        results.loc[t, "pnl_R"] = 0
        results.loc[t, "AUM"] = prev_aum
        diag["n_skipped"] += 1
        if _tracks(config):
            _write_equity(results, t, [prev_aum], [prev_aum])
        return
    _write_day(results, diag, t, prev_aum, trades, config)
    if _tracks(config):
        close = np.full(len(ohlc), float(prev_aum))
        adverse = close.copy()
        for trade in trades:
            c, a = _trade_equity(ohlc, config, diag, trade["side"],
                                 trade["entry"], trade["shares"],
                                 trade["entry_bar"], trade["fills"])
            close, adverse = close + c, adverse + a
        _write_equity(results, t, close, adverse)


def _one_trade(info: tuple, offset: int, ohlc: np.ndarray, prev_aum: float,
               config, simulate: Callable, diag: dict,
               carry_ok: bool = False) -> dict | None:
    """Size, simulate and cost one trade. None when it cannot be sized."""
    side, entry, entry_idx, stop, stop_price, target_r = info
    entry_bar = offset + entry_idx
    shares = math.floor(min(
        prev_aum * config.risk / (entry * stop),
        config.max_lev * prev_aum / entry,
    ))
    post = ohlc[entry_bar:, :]
    if shares <= 0 or len(post) == 0:
        return None
    quotes = _ask(post) if side == -1 and _bid_ask(config) else post[:, :4]
    if config.ext.partials:
        fills = _scale_out(quotes, side, entry, stop, stop_price, target_r,
                           shares, config.ext.partials,
                           config.stop_fill == "gap_aware")
    else:
        pnl_per_share, exit_kind, exit_idx = simulate(
            quotes, side, entry, stop, stop_price, target_r)
        fills = [("runner", shares, pnl_per_share, exit_idx, exit_kind)]
    if carry_ok and fills[-1][4] == "eod":
        return _open_overnight(info, entry_bar, shares, fills[0][2], post,
                               config, diag)
    spread_cost = None
    if _bid_ask(config):
        # Each crossing (buy) leg pays its own fill bar's spread: a long's
        # one entry; each of a short's exit fills.
        buys = ([(shares, 0)] if side == 1
                else [(n, bar) for _, n, _, bar, _ in fills])
        spreads = [post[bar, 4] for _, bar in buys]
        if any(pd.isna(x) for x in spreads):
            diag["trades_filled_without_spread"] += 1
        if any(_nonpositive(x) for x in spreads):
            diag["trades_filled_at_nonpositive_spread"] += 1
        spread_cost = sum(n * (0.0 if pd.isna(x) else float(x)) * SPREAD_POINT
                          for (n, _), x in zip(buys, spreads))
    pnl = 0.0
    for _, n, pnl_per_share, _, _ in fills:
        pnl = pnl + n * pnl_per_share
    last = fills[-1]
    return {"side": side, "entry": entry, "shares": shares,
            "pnl": (shares * fills[0][2] if len(fills) == 1 else pnl)
                   - shares * config.commission * 2,
            "exit_kind": last[4], "exit_bar": entry_bar + max(f[3] for f in fills),
            "spread_cost": spread_cost, "fills": fills, "entry_bar": entry_bar}


def _scale_out(quotes: np.ndarray, side: int, entry: float, stop: float,
               stop_price: float, target_r, shares: int, partials: tuple,
               gap_aware: bool) -> list:
    """A3: walk the post-entry bars for a scaled-out position.

    Per bar, in this order: the STOP (all remaining shares, partial legs
    included — the stop wins any bar it shares with a level); then each
    unfilled partial level; then the runner's target. Levels and the target
    use the reference target formula at their own R; fills are the reference
    ones (exact: the level; gap_aware: the open when it is beyond the level).
    With no partials this reproduces the reference exits' result.
    Returns [(label, shares, pnl_per_share, bar_idx, kind), ...].
    """
    def level(r):
        return entry * (1 + r * stop) if side == 1 else entry * (1 - r * stop)

    def beyond(px, o):
        if not gap_aware:
            return px
        return max(px, o) if side == 1 else min(px, o)

    open_legs = [(f"partial_{k + 1}", level(r), math.floor(shares * f))
                 for k, (r, f) in enumerate(partials)]
    open_legs = [leg for leg in open_legs if leg[2] > 0]
    runner = shares - sum(n for _, _, n in open_legs)
    target = (level(target_r) if target_r is not None
              else (float("inf") if side == 1 else 0.0))
    fills = []

    def pnl(px):
        return px - entry if side == 1 else entry - px

    for i, (o, h, lo, _c) in enumerate(quotes[:, :4]):
        if (lo <= stop_price) if side == 1 else (h >= stop_price):
            px = (min(stop_price, o) if side == 1 else max(stop_price, o)) \
                if gap_aware else stop_price
            for label, _, n in open_legs:
                fills.append((label, n, pnl(px), i, "stopped"))
            fills.append(("runner", runner, pnl(px), i, "stopped"))
            return fills
        for leg in list(open_legs):
            label, px, n = leg
            if (h > px) if side == 1 else (lo < px):
                fills.append((label, n, pnl(beyond(px, o)), i, "partial"))
                open_legs.remove(leg)
        if (h > target) if side == 1 else (lo < target):
            px = beyond(target, o)
            for label, _, n in open_legs:
                fills.append((label, n, pnl(px), i, "target"))
            fills.append(("runner", runner, pnl(px), i, "target"))
            return fills
    last = len(quotes) - 1
    px = quotes[last, 3]
    for label, _, n in open_legs:
        fills.append((label, n, pnl(px), last, "eod"))
    fills.append(("runner", runner, pnl(px), last, "eod"))
    return fills


def _reentry(resolve: Callable, sig: Any, ohlc: np.ndarray, exit_bar: int,
             config) -> tuple:
    """(entry_info, offset) of the next entry after `exit_bar`, or (None, 0).

    Scanning starts at the bar AFTER the exit bar: no same-bar re-entry,
    because a bar's internal order of touches is unknown. The resolver is the
    one this run selected (reference, or A1's bid_ask wrapper), called on the
    remaining bars with a one-bar "setup" so its own index arithmetic is
    unchanged; `offset` maps its bar index back to the day.
    """
    start = exit_bar + 1
    if start >= len(ohlc):
        return None, 0
    if config.entry_type == "next_bar_open":
        info = resolve(sig, ohlc[start - 1:], 1)
        if info is None:
            return None, 0
        side, entry = info[0], info[1]
        level = sig[1]
        if (side == 1 and not level < entry) or (side == -1 and not level > entry):
            return None, 0      # the signal's stop level is no longer a stop
        return info, start - 1
    return resolve(sig, ohlc[start:], 1), start


def _write_day(results: pd.DataFrame, diag: dict, t: int, prev_aum: float,
               trades: list, config) -> None:
    day_pnl = 0.0
    for trade in trades:
        day_pnl = day_pnl + trade["pnl"]
        diag["n_long" if trade["side"] == 1 else "n_short"] += 1
        if trade["exit_kind"] == "carried":
            diag["_open_position"] = trade["position"]
            diag["n_overnight_holds"] += 1
            continue
        diag[f"n_{trade['exit_kind']}"] += 1
        if config.ext.partials:
            _record_legs(diag, t, prev_aum, trade, config)
    first = trades[0]
    results.loc[t, "AUM"] = prev_aum + day_pnl
    results.loc[t, "pnl_R"] = day_pnl / (config.risk * prev_aum)
    results.loc[t, "side"] = first["side"]
    results.loc[t, "in_trade"] = 1
    results.loc[t, "shares"] = first["shares"]
    results.loc[t, "margin_pct"] = max(
        (tr["shares"] * tr["entry"]) / (prev_aum * config.max_lev) * 100
        for tr in trades)
    if _bid_ask(config):
        if "fill_bar_spread_cost" not in results.columns:
            results["fill_bar_spread_cost"] = 0.0
        results.loc[t, "fill_bar_spread_cost"] = sum(
            tr["spread_cost"] for tr in trades)
    if config.ext.max_trades_per_day > 1:
        if "n_trades_day" not in results.columns:
            results["n_trades_day"] = 0
        results.loc[t, "n_trades_day"] = len(trades)


def _record_legs(diag: dict, t: int, prev_aum: float, trade: dict,
                 config) -> None:
    """A3 R attribution: each fill's R net of its own round-trip commission,
    over the same denominator as pnl_R, so the legs sum to the trade's R."""
    for label, n, pnl_per_share, _bar, kind in trade["fills"]:
        if kind == "partial":
            diag["n_partial_fills"] += 1
        diag["partial_leg_R"].append({
            "t": t, "leg": label, "shares": n, "kind": kind,
            "R": n * (pnl_per_share - 2 * config.commission)
                 / (config.risk * prev_aum)})


# ---------------------------------------------------------------------------
# A4 — overnight holds
# ---------------------------------------------------------------------------

def _open_overnight(info: tuple, entry_bar: int, shares: int, eod_pps: float,
                    post: np.ndarray, config, diag: dict) -> dict:
    """The trade reached its session's last bar and is carried. Its session
    P&L is the mark at that close (the EOD exit price the reference would
    have used: bid for a long, ask under bid_ask for a short), with the
    commission round trip deferred to the session it closes. A long's entry
    leg is its crossing leg and pays its spread now; a short's buy is later."""
    side, entry, _idx, stop, stop_price, target_r = info
    spread_cost = None
    if _bid_ask(config):
        spread_cost = 0.0
        if side == 1:
            s = post[0, 4]
            if _nonpositive(s):
                diag["trades_filled_at_nonpositive_spread"] += 1
            if pd.isna(s):
                diag["trades_filled_without_spread"] += 1
            else:
                spread_cost = shares * float(s) * SPREAD_POINT
    position = {"side": side, "entry": entry, "shares": shares, "stop": stop,
                "stop_price": stop_price, "target_r": target_r,
                "mark_pps": eod_pps, "sessions": 1}
    return {"side": side, "entry": entry, "shares": shares,
            "pnl": shares * eod_pps, "exit_kind": "carried",
            "exit_bar": entry_bar + len(post) - 1, "spread_cost": spread_cost,
            "fills": [], "position": position, "entry_bar": entry_bar}


def carry(config, results: pd.DataFrame, diag: dict, t: int, prev_aum: float,
          day_frame) -> bool:
    """The engine's `_skip` hook. False (and nothing touched) unless an A4
    position is open; otherwise the session is spent managing it."""
    if not _holds(config) or diag.get("_open_position") is None:
        if _tracks(config):              # A6: a flat session stays at its
            _write_equity(results, t, [prev_aum], [prev_aum])   # start value
        return False
    ohlc = None
    if day_frame is not None and len(day_frame):
        ohlc = day_matrix(day_frame.sort_values("caldt").reset_index(drop=True),
                          config)
    _carry_session(results, diag, t, prev_aum, ohlc, config)
    return True


def _carry_session(results: pd.DataFrame, diag: dict, t: int, prev_aum: float,
                   ohlc, config) -> None:
    """One session of a carried position.

    The first bar is walked GAP-AWARE whatever the spec's stop_fill (a
    stop or target resting overnight fills at the open when the open is
    beyond it); later bars use the spec's own fill rule. The position closes
    at this session's EOD when it has now been held `max_hold_sessions`
    sessions, or when this is the last session of the window the engine was
    given — so no position outlives the frame, and none crosses the IS/OOS
    split. The row carries the session's marked-to-market P&L.
    """
    pos = diag["_open_position"]
    side, shares = pos["side"], pos["shares"]
    last_session = t == len(results) - 1
    closing = last_session or pos["sessions"] + 1 >= config.ext.max_hold_sessions
    if "carried_position" not in results.columns:
        results["carried_position"] = 0
    results.loc[t, "carried_position"] = side
    if ohlc is None or len(ohlc) == 0:          # no bars: nothing to mark
        fill = ("runner", shares, pos["mark_pps"], None, "eod")
    else:
        quotes = _ask(ohlc) if side == -1 and _bid_ask(config) else ohlc[:, :4]
        args = (side, pos["entry"], pos["stop"], pos["stop_price"],
                pos["target_r"], shares, ())
        fill = _scale_out(quotes[:1], *args, True)[0]
        if fill[4] == "eod" and len(quotes) > 1:
            label, n, pps, idx, kind = _scale_out(
                quotes[1:], *args, config.stop_fill == "gap_aware")[0]
            fill = (label, n, pps, idx + 1, kind)
    _label, _n, pps, bar, kind = fill
    session_pnl = shares * (pps - pos["mark_pps"])
    if kind == "eod" and not closing:
        diag["_open_position"] = {**pos, "mark_pps": pps,
                                  "sessions": pos["sessions"] + 1}
        diag["n_overnight_holds"] += 1
    else:
        session_pnl = session_pnl - shares * config.commission * 2
        del diag["_open_position"]
        diag[f"n_{kind}"] += 1
        if _bid_ask(config) and side == -1 and bar is not None:
            s = ohlc[bar, 4]
            if pd.isna(s):
                diag["trades_filled_without_spread"] += 1
            if _nonpositive(s):
                diag["trades_filled_at_nonpositive_spread"] += 1
            if "fill_bar_spread_cost" not in results.columns:
                results["fill_bar_spread_cost"] = 0.0
            results.loc[t, "fill_bar_spread_cost"] = (
                0.0 if pd.isna(s) else shares * float(s) * SPREAD_POINT)
    results.loc[t, "AUM"] = prev_aum + session_pnl
    results.loc[t, "pnl_R"] = session_pnl / (config.risk * prev_aum)
    if _tracks(config):
        if ohlc is None or len(ohlc) == 0:
            level = prev_aum - shares * config.commission * 2
            _write_equity(results, t, [level], [level])
        else:
            fills = [] if kind == "eod" and not closing else [fill]
            c, a = _trade_equity(ohlc, config, diag, side, pos["entry"],
                                 shares, 0, fills, base=pos["mark_pps"])
            _write_equity(results, t, prev_aum + c, prev_aum + a)


# ---------------------------------------------------------------------------
# A5 — pending-order entries
# ---------------------------------------------------------------------------

ORDER_KINDS = ("stop", "limit")


def _order_fills(side: int, kind: str, level: float, high: float, low: float,
                 ask_shift: float) -> bool:
    """THE entry trigger test for a pending order on one bar. Buy legs see
    the ask (bid + ask_shift; ask_shift is 0 under bid_only or on a bar with
    no recorded spread), sell legs the raw bid. A stop fills on a TOUCH (the
    reference stop_trigger rule); a limit only on strict PENETRATION."""
    if side == 1:
        return (high + ask_shift >= level) if kind == "stop" \
            else (low + ask_shift < level)
    return (low <= level) if kind == "stop" else (high > level)


def _resolve_pending(sig: Any, ohlc: np.ndarray, setup_n: int, bid_ask: bool,
                     diag: dict):
    """stop_trigger resolution with "stop" | "limit" candidates. Same shape
    and rules as the reference: scan from the last setup bar, fill at the
    order price, two candidates filled on one bar is ambiguous (no trade),
    the rest are cancelled once one fills (OCO), and orders expire at EOD.
    A 4-tuple candidate is a stop."""
    candidates = []
    for cand in list(sig or []):
        kind = cand[4] if len(cand) > 4 else "stop"
        if kind not in ORDER_KINDS:
            raise EngineConfigError(
                f"pending order kind must be one of {ORDER_KINDS} (got "
                f"{kind!r}) in candidate {cand!r}")
        candidates.append((cand[0], cand[1], cand[2], cand[3], kind))
    if not candidates:
        return None
    shift = (_spread_price(ohlc) if bid_ask
             else np.zeros(len(ohlc), dtype=float))
    info, decided = None, len(ohlc) - 1
    for i in range(setup_n - 1, len(ohlc)):
        hits = [c for c in candidates
                if _order_fills(c[0], c[4], c[1], ohlc[i, 1], ohlc[i, 2],
                                shift[i])]
        if len(hits) > 1:
            decided = i
            break
        if hits:
            side, entry, stop_level, target_r, _kind = hits[0]
            stop = abs(entry - stop_level) / entry
            decided = i
            if not (np.isnan(stop) or stop <= 0):
                info = (side, entry, i, stop, stop_level, target_r)
            break
    if bid_ask and any(c[0] == 1 for c in candidates):
        if np.isnan(ohlc[setup_n - 1:decided + 1, 4].astype(float)).any():
            diag["entry_scans_over_missing_spread"] += 1
        if _scan_has_nonpositive(ohlc[setup_n - 1:decided + 1, 4]):
            diag["entry_scans_over_nonpositive_spread"] += 1
    return info


# ---------------------------------------------------------------------------
# A6 — intraday equity
# ---------------------------------------------------------------------------

EQUITY_COLUMNS = ("min_intraday_equity", "max_intraday_equity",
                  "min_intraday_equity_adverse")


def _mark_pps(ohlc: np.ndarray, side: int, entry: float, config):
    """Per-bar (close mark, adverse mark, bar quoted without spread) in P&L
    per share. The mark is the LIQUIDATION quote: a long sells at the bid, a
    short buys at the ask — under bid_ask the ask is bid + spread, and a
    short is never marked at the bid (an error some event-driven
    backtesters make).
    Under bid_only no ask exists; a short is marked at the same bid-quoted
    close its fills use. Adverse = the bar's worst liquidation quote: a
    long's bid low, a short's ask high."""
    bid = ohlc[:, :4].astype(float)
    none = np.zeros(len(ohlc), dtype=bool)
    if side == 1:
        return bid[:, 3] - entry, bid[:, 2] - entry, none
    if _bid_ask(config):
        raw = ohlc[:, 4].astype(float)
        shift = np.nan_to_num(raw, nan=0.0) * SPREAD_POINT
        return (entry - (bid[:, 3] + shift), entry - (bid[:, 1] + shift),
                np.isnan(raw))
    return entry - bid[:, 3], entry - bid[:, 1], none


def _trade_equity(ohlc: np.ndarray, config, diag: dict, side: int,
                  entry: float, shares: int, entry_bar: int, fills: list,
                  base: float = 0.0):
    """One trade's contribution to the day's floating equity, per bar.

    close[b]  = realized fills at or before b + outstanding shares at b's
                close marked at the close quote, minus the trade's whole
                round-trip commission (a liquidation value, so at the exit
                bar it equals the trade's booked P&L exactly);
    adverse[b]= realized fills BEFORE b + the shares outstanding at b's START
                marked at b's worst quote, minus the same commission. On a
                stop bar this can sit below the stop fill: conservative for
                a breach test, stated rather than hidden.
    `base` is the per-share P&L already booked at the previous close (an A4
    carried session); 0 otherwise.
    """
    cpps, apps, unquoted = _mark_pps(ohlc, side, entry, config)
    length = len(ohlc)
    close, adverse = np.zeros(length), np.zeros(length)
    comm = shares * config.commission * 2
    for b in range(entry_bar, length):
        done = [f for f in fills if entry_bar + f[3] <= b]
        before = [f for f in fills if entry_bar + f[3] < b]
        out_end = shares - sum(f[1] for f in done)
        out_start = shares - sum(f[1] for f in before)
        close[b] = (sum(f[1] * (f[2] - base) for f in done)
                    + out_end * (cpps[b] - base) - comm)
        adverse[b] = (sum(f[1] * (f[2] - base) for f in before)
                      + out_start * (apps[b] - base) - comm)
        if out_start > 0 and unquoted[b]:
            diag["equity_marks_without_spread"] += 1
    return close, adverse


def _write_equity(results: pd.DataFrame, t: int, close, adverse) -> None:
    for col in EQUITY_COLUMNS:
        if col not in results.columns:
            results[col] = np.nan
    results.loc[t, "min_intraday_equity"] = float(np.min(close))
    results.loc[t, "max_intraday_equity"] = float(np.max(close))
    results.loc[t, "min_intraday_equity_adverse"] = float(np.min(adverse))
