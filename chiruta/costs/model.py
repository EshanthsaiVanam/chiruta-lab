"""Trading-cost framework: spread, commission, slippage, tick rounding and
overnight financing (swap).

Nothing here ships a number for any broker or instrument: every cost is an
argument you supply from YOUR broker's published schedule. Defaults are zero,
so a model you forgot to fill in costs nothing -- and `describe()` says so in
writing, so a cost-free run is never silent. The one exception is swap: the
long and short swap rates default to None ("not declared"), and a trade held
over a rollover with an undeclared rate is REFUSED rather than charged zero.
Set the rate from your broker, or set 0.0 explicitly where financing is truly
zero.

Conventions
-----------
* side = +1 long, -1 short. Costs are positive numbers that reduce P&L.
* Prices are in quote currency per unit; `point_value` converts a one-unit
  price move into money (1 for shares, the contract multiplier for futures).
* Spread is the FULL bid-ask spread; each fill pays half of it.
* Slippage is per side and always adverse.
* Tick rounding is adverse: buys round up, sells round down.
* Swap is charged per rollover night held, in basis points of entry notional
  per night; `triple_weekday` (0 = Monday) charges three nights on that
  weekday's rollover (the usual FX/CFD convention is Wednesday, weekday 2, to
  cover the weekend). Set `triple_weekday=None` for instruments that charge
  each calendar night instead, and give `charge_weekends=True`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import pandas as pd


@dataclass(frozen=True)
class CostModel:
    spread: float = 0.0                 # full spread, price units
    spread_bp: float = 0.0              # full spread, bp of mid (added to `spread`)
    commission_per_unit: float = 0.0    # money per share/contract per side
    commission_bp: float = 0.0          # bp of notional per side
    commission_min: float = 0.0         # minimum commission per order (per side)
    slippage_ticks: float = 0.0         # per side, adverse
    slippage_bp: float = 0.0            # per side, adverse, bp of mid
    tick_size: float | None = None      # None = no rounding
    point_value: float = 1.0
    swap_long_bp: float | None = None   # bp of entry notional per night, long; None = not declared
    swap_short_bp: float | None = None  # bp of entry notional per night, short; None = not declared
    rollover_hour: int = 17             # local hour the swap is booked
    triple_weekday: int | None = 2      # weekday whose rollover counts 3 nights
    charge_weekends: bool = False       # count Sat/Sun rollovers too

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"{f.name} must be finite")
        for name in ("spread", "spread_bp", "commission_per_unit", "commission_bp",
                     "commission_min", "slippage_ticks", "slippage_bp"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0 (costs are positive)")
        if self.slippage_ticks and not self.tick_size:
            raise ValueError("slippage_ticks needs tick_size")
        if self.tick_size is not None and self.tick_size <= 0:
            raise ValueError("tick_size must be positive")
        if self.point_value <= 0:
            raise ValueError("point_value must be positive")
        if not 0 <= self.rollover_hour <= 23:
            raise ValueError("rollover_hour must be 0-23")
        if self.triple_weekday is not None and not 0 <= self.triple_weekday <= 6:
            raise ValueError("triple_weekday must be 0 (Monday) - 6 (Sunday) or None")

    def scaled(self, k: float) -> "CostModel":
        """Every cost multiplied by k (swaps included), for 1x / 1.5x / 2x
        cost-stress screens. Tick size and conventions are unchanged."""
        if k < 0:
            raise ValueError("k must be >= 0")
        return replace(self, spread=self.spread * k, spread_bp=self.spread_bp * k,
                       commission_per_unit=self.commission_per_unit * k,
                       commission_bp=self.commission_bp * k,
                       commission_min=self.commission_min * k,
                       slippage_ticks=self.slippage_ticks * k,
                       slippage_bp=self.slippage_bp * k,
                       swap_long_bp=None if self.swap_long_bp is None else self.swap_long_bp * k,
                       swap_short_bp=None if self.swap_short_bp is None else self.swap_short_bp * k)

    def describe(self) -> str:
        parts = [f"{f.name}={getattr(self, f.name)}" for f in fields(self)
                 if getattr(self, f.name) != f.default]
        return "CostModel(" + (", ".join(parts) if parts else
                               "ALL COSTS ZERO -- this run prices trading as free") + ")"


def round_to_tick(price: float, tick: float | None, buying: bool) -> float:
    """Adverse rounding: a buy rounds UP to the tick grid, a sell rounds DOWN."""
    if not tick:
        return float(price)
    n = price / tick
    n = math.ceil(n - 1e-9) if buying else math.floor(n + 1e-9)
    return round(n * tick, 12)


def fill_price(mid: float, buying: bool, m: CostModel,
               bar_spread: float | None = None) -> float:
    """Price actually paid/received: mid +/- half spread +/- slippage, then
    adverse tick rounding. `bar_spread` (full spread, price units) replaces
    the fixed `spread` when the data carries a per-bar spread."""
    half = 0.5 * ((m.spread if bar_spread is None else bar_spread) + mid * m.spread_bp / 1e4)
    slip = (m.slippage_ticks * (m.tick_size or 0.0)) + mid * m.slippage_bp / 1e4
    px = mid + (half + slip if buying else -(half + slip))
    return round_to_tick(px, m.tick_size, buying)


def commission(price: float, qty: float, m: CostModel) -> float:
    """Commission for ONE side of a trade of `qty` units at `price`."""
    raw = abs(qty) * m.commission_per_unit + abs(qty) * price * m.point_value * m.commission_bp / 1e4
    return max(raw, m.commission_min) if qty else 0.0


def rollover_nights(entry: pd.Timestamp, exit: pd.Timestamp, m: CostModel) -> int:
    """Swap nights charged between entry and exit (rollovers strictly after
    entry and at or before exit)."""
    entry, exit = pd.Timestamp(entry), pd.Timestamp(exit)
    if exit <= entry:
        return 0
    first = entry.normalize() + pd.Timedelta(hours=m.rollover_hour)
    if first <= entry:
        first += pd.Timedelta(days=1)
    nights = 0
    t = first
    while t <= exit:
        wd = t.weekday()
        if wd < 5 or m.charge_weekends:
            nights += 3 if (m.triple_weekday is not None and wd == m.triple_weekday) else 1
        t += pd.Timedelta(days=1)
    return nights


@dataclass(frozen=True)
class TradeCosts:
    gross: float
    entry_fill: float
    exit_fill: float
    spread_and_slippage: float
    commission: float
    swap: float
    net: float
    nights: int

    @property
    def total_cost(self) -> float:
        return self.spread_and_slippage + self.commission + self.swap


def trade_costs(side: int, qty: float, entry_mid: float, exit_mid: float,
                m: CostModel, entry_time=None, exit_time=None,
                entry_bar_spread: float | None = None,
                exit_bar_spread: float | None = None) -> TradeCosts:
    """Gross (mid to mid) and net P&L of one round trip, in money.

    net == gross - spread_and_slippage - commission - swap, exactly.
    """
    if side not in (1, -1):
        raise ValueError("side must be +1 or -1")
    if qty <= 0:
        raise ValueError("qty must be positive")
    pv = m.point_value
    gross = side * (exit_mid - entry_mid) * qty * pv
    e_fill = fill_price(entry_mid, side == 1, m, entry_bar_spread)
    x_fill = fill_price(exit_mid, side == -1, m, exit_bar_spread)
    filled = side * (x_fill - e_fill) * qty * pv
    friction = gross - filled
    comm = commission(e_fill, qty, m) + commission(x_fill, qty, m)
    nights = (rollover_nights(entry_time, exit_time, m)
              if entry_time is not None and exit_time is not None else 0)
    rate = m.swap_long_bp if side == 1 else m.swap_short_bp
    if nights > 0 and rate is None:
        which = "swap_long_bp" if side == 1 else "swap_short_bp"
        raise ValueError(
            f"{which} is not declared but this trade is held over {nights} rollover "
            "night(s). Set it from your broker's swap schedule, or set it to 0.0 if "
            "financing is truly zero; an unknown swap is never charged as zero.")
    swap = nights * rate / 1e4 * abs(qty) * entry_mid * pv if nights else 0.0
    net = gross - friction - comm - swap
    return TradeCosts(gross=gross, entry_fill=e_fill, exit_fill=x_fill,
                      spread_and_slippage=friction, commission=comm, swap=swap,
                      net=net, nights=nights)


def round_trip_cost_bp(mid: float, m: CostModel, qty: float = 1.0) -> float:
    """Spread + slippage + commission of an instant round trip at `mid`, in
    bp of notional (no swap). Handy for a cost bar such as "gross edge must
    be at least 2x the round trip"."""
    tc = trade_costs(1, qty, mid, mid, m)
    return tc.total_cost / (qty * mid * m.point_value) * 1e4
