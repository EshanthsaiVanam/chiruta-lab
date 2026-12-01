"""Standard backtest engine: ONE loop, per-strategy knobs from strategy.yaml.

Post-entry simulation covers two standard intraday designs:
  an opening-range breakout   (next_bar_open entry, gap_aware exits)
  a stop-entry breakout       (stop_trigger entry, exact stop fills)
Float-op order is fixed wherever it can affect P&L, so a refactor that keeps
it cannot move a result by a cent.

Signal contract:
  entry_type = next_bar_open:
      generate(setup_bars, daily_ctx, params) -> (side, stop_level_price, target_R)
      Entry is the open of the first bar after the setup window.
  entry_type = stop_trigger:
      generate(setup_bars, daily_ctx, params)
          -> list of (side, entry_level_price, stop_level_price, target_R)
      The engine scans for the first bar that touches a candidate's entry
      level; a bar touching two candidates is ambiguous -> no trade.
The engine slices each day BEFORE calling generate; post-entry bars are
never in the signal's scope. daily_ctx features arrive pre-shifted and
ATR arrives pre-multiplied by split_adj (the engine adjusts, not you).

Layering note (the engine imports nothing else from the package): this
module validates the execution/engine keys it consumes with explicit checks
instead of importing chiruta.contracts.loader; full contract validation of
strategy.yaml happens at the runner layer.
"""
from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from chiruta.engine import execution as _x  # declared extensions
RESULT_CSV_COLUMNS = ["Date", "AUM", "pnl_R", "in_trade", "shares", "margin_pct"]
_ENTRY_TYPES = ("next_bar_open", "stop_trigger")
_STOP_FILLS = ("gap_aware", "exact")
_DAILY_ADJUSTMENTS = ("all", "raw")
_ENGINE_KEYS = ("setup_bars", "risk", "max_Lev", "AUM_0",
                "one_trade_per_day", "stop_tp_conflict")


# Defined beside the extensions, which raise it too; the same class either way.
EngineConfigError = _x.EngineConfigError


@dataclass(frozen=True)
class EngineConfig:
    entry_type: str
    stop_fill: str
    atr_period: int
    daily_adjustment: str
    setup_bars: int
    risk: float
    max_lev: float
    aum_0: float
    commission: float  # per share, dollars (the only supported unit)
    ext: Any = None  # execution.Extensions; None = no extension key declared

def _check_execution_block(spec: dict) -> dict:
    execution = spec.get("execution")
    if not isinstance(execution, dict):
        raise EngineConfigError(
            "spec has no execution block; the engine refuses specs that omit "
            "it (strategy_spec.v2 required — v1 specs are not runnable)")
    missing = [k for k in ("entry_type", "stop_fill", "atr_period", "daily_adjustment")
               if k not in execution]
    if missing:
        raise EngineConfigError(f"execution block missing knob(s): {missing}")
    if execution["entry_type"] not in _ENTRY_TYPES:
        raise EngineConfigError(f"entry_type must be one of {_ENTRY_TYPES}")
    if execution["stop_fill"] not in _STOP_FILLS:
        raise EngineConfigError(f"stop_fill must be one of {_STOP_FILLS}")
    if execution["daily_adjustment"] not in _DAILY_ADJUSTMENTS:
        raise EngineConfigError(f"daily_adjustment must be one of {_DAILY_ADJUSTMENTS}")
    if not isinstance(execution["atr_period"], int) or execution["atr_period"] < 1:
        raise EngineConfigError("atr_period must be an integer >= 1")
    return execution


def _check_costs(spec: dict) -> float:
    costs = spec.get("costs", {})
    commission = costs.get("commission", {})
    slippage = costs.get("slippage", {})
    if commission.get("unit") != "per_share":
        raise EngineConfigError(
            f"commission unit {commission.get('unit')!r} not implemented in "
            "this engine (per_share only)")
    if slippage.get("value", 0) != 0:
        raise EngineConfigError(
            "this engine does not model slippage; declare 0 with a "
            "slippage_note")
    return float(commission["value"])


def _check_engine_section(engine_raw: dict) -> dict:
    missing = [k for k in _ENGINE_KEYS if k not in engine_raw]
    if missing:
        raise EngineConfigError(f"engine section missing key(s): {missing}")
    if engine_raw["one_trade_per_day"] is not True and "max_trades_per_day" not in engine_raw:
        raise EngineConfigError(
            "one_trade_per_day must be true unless max_trades_per_day is declared"
            "; other values unsupported")
    if engine_raw["stop_tp_conflict"] != "earliest_hit_wins":
        raise EngineConfigError(
            "stop_tp_conflict must be 'earliest_hit_wins' (stop wins ties); "
            "other rules unsupported")
    if not isinstance(engine_raw["setup_bars"], int) or engine_raw["setup_bars"] < 1:
        raise EngineConfigError("setup_bars must be an integer >= 1")
    for key in ("risk", "max_Lev", "AUM_0"):
        if not engine_raw[key] > 0:
            raise EngineConfigError(f"{key} must be > 0")
    return engine_raw


def build_config(spec: dict, engine_raw: dict) -> EngineConfig:
    """Validate spec execution/costs + engine section into an EngineConfig."""
    execution = _check_execution_block(spec)
    commission = _check_costs(spec)
    engine = _check_engine_section(engine_raw)
    return EngineConfig(
        entry_type=execution["entry_type"],
        stop_fill=execution["stop_fill"],
        atr_period=execution["atr_period"],
        daily_adjustment=execution["daily_adjustment"],
        setup_bars=engine["setup_bars"],
        risk=float(engine["risk"]),
        max_lev=float(engine["max_Lev"]),
        aum_0=float(engine["AUM_0"]),
        commission=commission, ext=_x.build_extensions(engine_raw, execution["entry_type"]),
    )


def _load_signal(signal_ref: str, root: Path) -> Callable:
    path = root / signal_ref
    if not path.exists():
        raise EngineConfigError(f"signal_ref not found: {path}")
    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    if not hasattr(module, "generate"):
        raise EngineConfigError(f"{signal_ref} does not define generate()")
    return module.generate


def load_strategy(strategy_dir: Path | str, root: Path | str = ".") -> tuple[dict, EngineConfig, dict, Callable]:
    """Read strategy.yaml -> (spec, config, params, generate).

    strategy.yaml layout: top-level 'spec' (a strategy_spec.v2 document) and
    'engine' (account/engine settings that are not part of the portable spec).
    """
    strategy_dir, root = Path(strategy_dir), Path(root)
    yaml_path = strategy_dir / "strategy.yaml"
    if not yaml_path.exists():
        raise EngineConfigError(f"missing {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "spec" not in raw or "engine" not in raw:
        raise EngineConfigError(
            f"{yaml_path} must have top-level 'spec' and 'engine' sections")
    spec = raw["spec"]
    if spec.get("contract") != "strategy_spec.v2":
        raise EngineConfigError(
            f"engine requires strategy_spec.v2 (got {spec.get('contract')!r})")
    config = build_config(spec, raw["engine"])
    generate = _load_signal(spec["signal_ref"], root)
    return spec, config, spec.get("params", {}), generate


# ---------------------------------------------------------------------------
# Entry resolution
# ---------------------------------------------------------------------------

def _resolve_next_bar_open(sig: Any, ohlc: np.ndarray, setup_n: int):
    """Opening-range style: (side, stop_level_price, target_R); entry at
    next bar open."""
    if sig is None:
        return None
    side, stop_level, target_r = sig
    side = int(side) if side else 0
    if side == 0 or stop_level is None:
        return None
    entry = ohlc[setup_n, 0]
    # Fixed op order: frac from the level/entry ratio.
    stop = abs(stop_level / entry - 1)
    if np.isnan(stop) or np.isnan(entry) or stop == 0:
        return None
    stop_price = entry * (1 - stop) if side == 1 else entry * (1 + stop)
    return side, entry, setup_n, stop, stop_price, target_r


def _resolve_stop_trigger(sig: Any, ohlc: np.ndarray, setup_n: int):
    """Stop-entry style: first bar touching a candidate entry level; fills exactly
    at the threshold. Scan starts at the LAST setup bar (its open is known at
    bar start, so a stop order is live during it — with a 1-bar setup that is
    a scan from bar 0). Signals in this mode must only use the last setup bar's open.
    """
    candidates = list(sig or [])
    if not candidates:
        return None
    for i in range(setup_n - 1, len(ohlc)):
        hits = []
        for cand in candidates:
            side, entry_level = cand[0], cand[1]
            if side == 1 and ohlc[i, 1] >= entry_level:
                hits.append(cand)
            elif side == -1 and ohlc[i, 2] <= entry_level:
                hits.append(cand)
        if len(hits) > 1:
            return None  # one bar touched both thresholds — ambiguous
        if hits:
            side, entry_level, stop_level, target_r = hits[0]
            entry = entry_level  # fills exactly at threshold
            # FP note: from a stop LEVEL the closest form of
            # stop_frac = M*ATR/entry is |entry - level|/entry. The two differ
            # only below ~1e-12 relative; that can matter only if sizing
            # lands within ~1e-10 shares of an integer.
            stop = abs(entry - stop_level) / entry
            if np.isnan(stop) or stop <= 0:
                return None
            return side, entry, i, stop, stop_level, target_r
    return None


# ---------------------------------------------------------------------------
# Exit simulation — op order fixed (cent-exact reproducibility)
# ---------------------------------------------------------------------------

def _exit_gap_aware(post: np.ndarray, side: int, entry: float, stop: float,
                    stop_price: float, target_r: float | None):
    """Opening-range exit block, ported exactly: earliest hit wins, stop wins ties,
    gap-throughs fill at the bar open beyond the level. -> (pnl, kind, exit idx)."""
    target_r = float("inf") if target_r is None else target_r
    if side == 1:
        target_price = entry * (1 + target_r * stop) if np.isfinite(target_r) else float("inf")
        stop_hits = post[:, 2] <= stop_price
        target_hits = post[:, 1] > target_price
        if np.any(stop_hits) and np.any(target_hits):
            idx_stop = np.argmax(stop_hits)
            idx_target = np.argmax(target_hits)
            if idx_target < idx_stop:
                return max(target_price, post[idx_target, 0]) - entry, "target", idx_target
            return min(stop_price, post[idx_stop, 0]) - entry, "stopped", idx_stop
        if np.any(stop_hits):
            idx_stop = np.argmax(stop_hits)
            return min(stop_price, post[idx_stop, 0]) - entry, "stopped", idx_stop
        if np.any(target_hits):
            idx_target = np.argmax(target_hits)
            return max(target_price, post[idx_target, 0]) - entry, "target", idx_target
        return post[-1, 3] - entry, "eod", len(post) - 1

    # side == -1 (short) — mirror of the long branch
    target_price = entry * (1 - target_r * stop) if np.isfinite(target_r) else 0
    stop_hits = post[:, 1] >= stop_price
    target_hits = post[:, 2] < target_price
    if np.any(stop_hits) and np.any(target_hits):
        idx_stop = np.argmax(stop_hits)
        idx_target = np.argmax(target_hits)
        if idx_target < idx_stop:
            return entry - min(target_price, post[idx_target, 0]), "target", idx_target
        return entry - max(stop_price, post[idx_stop, 0]), "stopped", idx_stop
    if np.any(stop_hits):
        idx_stop = np.argmax(stop_hits)
        return entry - max(stop_price, post[idx_stop, 0]), "stopped", idx_stop
    if np.any(target_hits):
        idx_target = np.argmax(target_hits)
        return entry - min(target_price, post[idx_target, 0]), "target", idx_target
    return entry - post[-1, 3], "eod", len(post) - 1


def _exit_exact(post: np.ndarray, side: int, entry: float, stop: float,
                stop_price: float, target_r: float | None):
    """Stop-entry exit, ported: stop fills exactly at stop_price (including on the
    entry bar), else EOD close. Target support is the standard extension
    (earliest hit, stop wins the same-bar tie). -> (pnl, kind, idx)."""
    target_r = float("inf") if target_r is None else target_r
    has_target = np.isfinite(target_r)
    if side == 1:
        target_price = entry * (1 + target_r * stop) if has_target else float("inf")
    else:
        target_price = entry * (1 - target_r * stop) if has_target else 0.0
    for i in range(len(post)):
        stop_hit = post[i, 2] <= stop_price if side == 1 else post[i, 1] >= stop_price
        if stop_hit:  # checked first: stop wins the same-bar tie
            return (stop_price - entry if side == 1 else entry - stop_price), "stopped", i
        if has_target:
            target_hit = post[i, 1] > target_price if side == 1 else post[i, 2] < target_price
            if target_hit:
                return (target_price - entry if side == 1 else entry - target_price), "target", i
    return (post[-1, 3] - entry if side == 1 else entry - post[-1, 3]), "eod", len(post) - 1


# ---------------------------------------------------------------------------
# The loop — one structure shared by both entry types
# ---------------------------------------------------------------------------

def run_backtest(p: pd.DataFrame, config: EngineConfig, params: dict,
                 generate: Callable) -> tuple[pd.DataFrame, dict]:
    """Run the standard engine over a prepared frame (see data.prepare_data).

    Returns (results, diagnostics). results carries Date/AUM/pnl_R/side/
    in_trade/shares/margin_pct; select RESULT_CSV_COLUMNS for the standard CSV shape.
    """
    day_groups = dict(tuple(p.groupby(p["day"].dt.date)))
    days = pd.DatetimeIndex(sorted(p["day"].unique()))
    results = pd.DataFrame({
        "Date": days, "AUM": np.nan, "pnl_R": np.nan, "side": 0,
        "in_trade": 0, "shares": 0, "margin_pct": 0.0,
    })
    results.loc[0, "AUM"] = config.aum_0
    diag = {"n_long": 0, "n_short": 0, "n_stopped": 0, "n_target": 0,
            "n_eod": 0, "n_no_trade": 0, "n_skipped": 0, **_x.diag_keys(config)}

    resolve = _x.select_resolver(config, p, diag, _resolve_next_bar_open if config.entry_type
                                 == "next_bar_open" else _resolve_stop_trigger)
    simulate = _exit_gap_aware if config.stop_fill == "gap_aware" else _exit_exact

    for t in range(1, len(days)):
        current_day = days[t].date()
        prev_aum = results.loc[t - 1, "AUM"]

        def _skip(counter: str = "n_skipped") -> None:
            if not _x.carry(config, results, diag, t, prev_aum, day_groups.get(current_day)):
                results.loc[t, "pnl_R"] = 0; results.loc[t, "AUM"] = prev_aum
            diag[counter] += 1

        if current_day not in day_groups:
            _skip(); continue
        day_data = (day_groups[current_day]
                    .sort_values("caldt").reset_index(drop=True))
        if len(day_data) < 2:
            _skip(); continue

        ohlc = _x.day_matrix(day_data, config)
        d_open = day_data["dOpen"].iloc[0]
        if pd.isna(d_open) or d_open <= 0:
            _skip(); continue
        split_adj = ohlc[0, 0] / d_open  # always before ATR or price levels

        if len(ohlc) <= config.setup_bars:
            _skip(); continue

        daily_ctx = {
            "dOpen": d_open,
            "split_adj": split_adj,
            "ATR": (day_data["ATR"].iloc[0] * split_adj
                    if "ATR" in day_data else np.nan),
            "prev_close": (day_data["prev_close"].iloc[0]
                           if "prev_close" in day_data else np.nan),
            "prev_day_ret": (day_data["prev_day_ret"].iloc[0]
                             if "prev_day_ret" in day_data else np.nan),
        }
        sig = generate(day_data.iloc[:config.setup_bars], daily_ctx, params)
        entry_info = resolve(sig, ohlc, config.setup_bars)
        if entry_info is None:
            _skip("n_no_trade"); continue
        side, entry, entry_bar_idx, stop, stop_price, target_r = entry_info
        if _x.extended(config): _x.run_day(results, diag, t, prev_aum, entry_info, ohlc, config, simulate, resolve, sig); continue
        shares = math.floor(min(
            prev_aum * config.risk / (entry * stop),
            config.max_lev * prev_aum / entry,
        ))
        if shares <= 0:
            _skip(); continue

        post = ohlc[entry_bar_idx:, :]
        if len(post) == 0:
            _skip(); continue
        pnl_per_share, exit_kind, _ = simulate(post, side, entry, stop,
                                               stop_price, target_r)

        trade_pnl = shares * pnl_per_share - shares * config.commission * 2
        results.loc[t, "AUM"] = prev_aum + trade_pnl
        results.loc[t, "pnl_R"] = trade_pnl / (config.risk * prev_aum)
        results.loc[t, "side"] = side
        results.loc[t, "in_trade"] = 1
        results.loc[t, "shares"] = shares
        results.loc[t, "margin_pct"] = (shares * entry) / (prev_aum * config.max_lev) * 100
        diag["n_long" if side == 1 else "n_short"] += 1
        diag[f"n_{exit_kind}"] += 1

    results["AUM"] = results["AUM"].ffill()
    results["pnl_R"] = results["pnl_R"].fillna(0)
    return results, diag


def results_csv_frame(results: pd.DataFrame) -> pd.DataFrame:
    """Exactly the standard result CSV columns, in order."""
    return results[RESULT_CSV_COLUMNS]
