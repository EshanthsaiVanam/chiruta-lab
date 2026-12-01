"""Prop-firm rules as plain data, read by the simulator (`sim.py`) and the
independent reference simulator (`ref.py`).

VERIFY BEFORE USE. Firms change their rules often. Every value below was
read on the firm's own public page on ACCESSED (URL beside it) and is tagged
VERIFIED only in that narrow sense: it is what the page said that day. A
value the page did not state, or a page that could not be fetched, is
UNVERIFIED and stored as None. A plan with any UNVERIFIED field the
simulator needs REFUSES to build until you supply that value yourself
(`build_plan(spec, overrides={...})`), and your value is then tagged
USER-SUPPLIED. Nothing is filled in from memory or from third-party sites.

Units: dollars; "sessions" = trading sessions of the simulated path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ACCESSED = "2026-11-30"
VERIFY_NOTE = "verify before use"

INF = float("inf")
FUNDED_SESSIONS = 252
EVAL_CAP = 252                       # "no time limit" is simulated as a 252-session cap
SESSIONS_14D, SESSIONS_48H, SESSIONS_MONTH = 10, 2, 21

# ---- exchange contract specs (CME Group contract specifications) -------------------------------------------------
TICK_PTS = 0.25
POINT_VALUE = {"ES": 50.0, "MES": 5.0, "NQ": 20.0, "MNQ": 2.0}
MICRO = {"ES": "MES", "NQ": "MNQ"}

#: $ per contract round trip, by firm key, then "mini"/"micro". No firm's
#: commission schedule could be read on its pages, so this starts EMPTY:
#: fill it from your own account statement before simulating futures plans.
COMM_RT: dict[str, dict[str, float]] = {}

#: Price step (in index points) of the CFD you trade, used to charge one step
#: of slippage per side in CFD plans. Unset until you set it.
CFD_TICK_PTS: float | None = None

# ---- payout / drawdown / daily-loss / consistency modes (simulator codes) -----------------------------------------
PAY_FTMO, PAY_TOPSTEP_STD, PAY_TOPSTEP_CONS, PAY_APEX, PAY_MFFU_BUILDER, PAY_MFFU_RAPID, PAY_MFFU_PRO = range(1, 8)
DD_STATIC, DD_TRAIL, DD_TRAIL_LOCK_AT, DD_TRAIL_LOCK_AFTER_PAYOUT = range(4)
DLL_NONE, DLL_FAIL, DLL_PAUSE = range(3)
CONS_NONE, CONS_PROFIT, CONS_POSITIVE_DAYS = range(3)


@dataclass(frozen=True)
class Phase:
    target: float
    dd: float
    dd_mode: int
    min_days: int = 0
    cap_sessions: int = EVAL_CAP
    cap_label: str = "still_running"                          # or "expired"
    dll: float = 0.0
    dll_mode: int = DLL_NONE
    cons: float = 0.0
    cons_mode: int = CONS_NONE
    cap_micro: int = 0                                        # contract limit in micro-equivalents; 0 = none


@dataclass(frozen=True)
class Funded:
    dd: float
    dd_mode: int
    lock_offset: float = 0.0                                  # DD_TRAIL_LOCK_AT: floor locks at S0 + offset
    dll: float = 0.0
    dll_mode: int = DLL_NONE
    hwm_drop_on_payout: bool = False
    cap_low_micro: int = 0
    cap_high_micro: int = 0
    tier_extra: float = 0.0
    pay_mode: int = 0
    period: int = 0                                           # sessions between payouts
    need_days: int = 0                                        # winning / qualifying days per cycle
    day_threshold: float = 0.0
    need_trading_days: int = 0
    cons: float = 0.0                                         # best day <= cons x cycle profit (0 = none)
    cons_until_payout: int = 10**9
    cons_positive_days: bool = False
    pct_of_profit: float = 1.0                                # amount <= pct x (B - S0)
    cap_amount: float = INF
    ladder: tuple = ()
    buffer: float = 0.0                                       # amount <= B - (S0 + buffer)
    min_amount: float = 0.0
    net_since_last_min: float = 0.0
    max_payouts: int = 0                                      # 0 = no cap
    lifetime_cap: float = INF
    daily_profit_cap: float = INF
    split: float = 1.0


@dataclass(frozen=True)
class Plan:
    name: str
    firm: str
    plan: str
    size: int
    kind: str                                                 # "fut" | "cfd"
    phases: tuple
    funded: Funded
    risk_base: float
    comm_firm: str = ""
    leverage: float = 0.0
    fees: dict = field(default_factory=dict)
    tags: tuple = ()


# ---------------------------------------------------------------------------------------------------------------------
# Sourced values
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Src:
    value: Any
    status: str                     # VERIFIED | UNVERIFIED | USER-SUPPLIED | MODEL (a simulator convention, not a rule)
    url: str = ""
    note: str = ""


def V(value: Any, url: str, note: str = "") -> Src:
    return Src(value, "VERIFIED", url, note)


def U(note: str, url: str = "") -> Src:
    return Src(None, "UNVERIFIED", url, note)


def M(value: Any, note: str) -> Src:
    """A modelling convention of this simulator (not a firm rule)."""
    return Src(value, "MODEL", "", note)


class UnverifiedRuleError(ValueError):
    """A plan was built while a field it needs is UNVERIFIED."""


FTMO_OBJ = "https://ftmo.com/en/trading-objectives/"
FTMO_CMP = "https://ftmo.com/en/comparison-table/"
FTMO_FEES = "https://ftmo.com/en/faq/are-the-fees-recurrent/"
FTMO_SPECS = "https://ftmo.com/en/faq/what-are-the-account-specifications/"
FTMO_PAY = "https://ftmo.com/faq/how-do-i-withdraw-my-profits/"
TS_COMBINE = "https://help.topstep.com/en/articles/8284197-trading-combine-parameters"
TS_PRICE = "https://help.topstep.com/en/articles/9208217-topstep-pricing"
TS_XFA = "https://help.topstep.com/en/articles/8284204-express-funded-account-parameters"
TS_PAY = "https://help.topstep.com/en/articles/8284233-topstep-payout-policy"
TS_SCALE = "https://help.topstep.com/en/articles/8284223-scaling-plan"
MF_BUILDER = "https://myfundedfutures.com/plans/builder"
MF_RAPID = "https://myfundedfutures.com/plans/rapid"
MF_RAPID_EOD = "https://myfundedfutures.com/plans/rapid-eod"
MF_PRO = "https://myfundedfutures.com/plans/pro"
MF_HOME = "https://myfundedfutures.com/"
APEX_HOME = "https://apextraderfunding.com/"

_PRICE_UNSTATED = "per-size price not stated on the fetched pages"


def _ftmo_specs() -> list[dict]:
    out = []
    for acct, lev_src in (("Standard", V(100.0, FTMO_SPECS, "Standard up to 1:100")),
                          ("Swing", V(30.0, FTMO_SPECS, "Swing up to 1:30"))):
        out.append({
            "name": f"FTMO 2-Step {acct} 100K", "firm": "FTMO", "plan": f"2-Step {acct}",
            "size": 100_000, "kind": "cfd", "risk_base": M(100_000.0, "risk sized off the initial balance"),
            "leverage": lev_src,
            "phases": [
                {"target": V(10_000.0, FTMO_OBJ, "Phase 1: 10%"), "dd": V(10_000.0, FTMO_OBJ, "static max loss, floor $90,000"),
                 "dd_mode": V(DD_STATIC, FTMO_OBJ), "min_days": V(4, FTMO_OBJ, "at least 4 trading days"),
                 "dll": V(5_000.0, FTMO_OBJ, "5% daily loss, equity, reset 00:00 CE(S)T"), "dll_mode": V(DLL_FAIL, FTMO_OBJ)},
                {"target": V(5_000.0, FTMO_OBJ, "Verification: 5%"), "dd": V(10_000.0, FTMO_OBJ),
                 "dd_mode": V(DD_STATIC, FTMO_OBJ), "min_days": V(4, FTMO_OBJ),
                 "dll": V(5_000.0, FTMO_OBJ), "dll_mode": V(DLL_FAIL, FTMO_OBJ)},
            ],
            "funded": {"dd": U("funded-stage max loss not read on the fetched pages"),
                       "dd_mode": U("funded-stage max-loss type not read"),
                       "dll": U("funded-stage daily loss not read"), "dll_mode": U("not read"),
                       "pay_mode": M(PAY_FTMO, "simulator payout mode"),
                       "period": U("first claim on day 14 after the first trade; later interval not stated", FTMO_PAY),
                       "min_amount": V(20.0, FTMO_PAY, "$20 by bank/card"),
                       "split": V(0.80, FTMO_PAY, "80% by default; up to 90% under scaling/premium")},
            "fees": {"price_once": U(_PRICE_UNSTATED, FTMO_CMP),
                     "refund_on_first_payout": V(True, FTMO_FEES, "2-Step fee refunded with the first reward")},
        })
    out.append({
        "name": "FTMO 1-Step Standard 100K", "firm": "FTMO", "plan": "1-Step Standard",
        "size": 100_000, "kind": "cfd", "risk_base": M(100_000.0, "risk sized off the initial balance"),
        "leverage": V(100.0, FTMO_SPECS, "Standard up to 1:100; Swing not offered for 1-Step"),
        "phases": [{"target": V(10_000.0, FTMO_OBJ), "dd": V(10_000.0, FTMO_OBJ, "10% end-of-day trailing, never decreases"),
                    "dd_mode": V(DD_TRAIL, FTMO_OBJ), "min_days": V(0, FTMO_CMP, "no minimum"),
                    "dll": V(3_000.0, FTMO_OBJ, "3% daily loss on equity"), "dll_mode": V(DLL_FAIL, FTMO_OBJ),
                    "cons": V(0.5, FTMO_OBJ, "Best Day <= 50% of total profit (orders from 12 Oct 2026)"),
                    "cons_mode": V(CONS_PROFIT, FTMO_OBJ)}],
        "funded": {"dd": U("funded-stage max loss not read"), "dd_mode": U("not read"),
                   "dll": U("funded-stage daily loss not read"), "dll_mode": U("not read"),
                   "pay_mode": M(PAY_FTMO, "simulator payout mode"),
                   "period": U("later payout interval not stated", FTMO_PAY),
                   "min_amount": V(20.0, FTMO_PAY), "split": V(0.90, FTMO_PAY, "90% of the simulated profit")},
        "fees": {"price_once": U(_PRICE_UNSTATED, FTMO_CMP),
                 "refund_on_first_payout": V(False, FTMO_FEES, "entry fee not refundable for other products")},
    })
    return out


_TS = {50_000: (3_000.0, 2_000.0, 50, 49.0, 95.0, 2_000.0, 3_000.0),
       100_000: (6_000.0, 3_000.0, 100, 99.0, 149.0, 3_000.0, 4_000.0),
       150_000: (9_000.0, 4_500.0, 150, 199.0, 229.0, 5_000.0, 6_000.0)}


def _topstep_specs() -> list[dict]:
    out = []
    for size, (tgt, mll, cap, std, naf, cap_std, cap_cons) in _TS.items():
        for path in ("STANDARD", "CONSISTENCY"):
            if path == "STANDARD":
                pay = {"pay_mode": M(PAY_TOPSTEP_STD, "simulator payout mode"),
                       "need_days": V(5, TS_PAY, "5 winning days"), "day_threshold": V(150.0, TS_PAY, "$150+ net"),
                       "pct_of_profit": V(0.5, TS_PAY, "50% of balance up to the cap"),
                       "cap_amount": V(cap_std, TS_PAY), "min_amount": V(125.0, TS_PAY)}
            else:
                pay = {"pay_mode": M(PAY_TOPSTEP_CONS, "simulator payout mode"),
                       "need_trading_days": V(3, TS_PAY), "cons": V(0.40, TS_PAY, "40% consistency objective"),
                       "pct_of_profit": V(0.5, TS_PAY), "cap_amount": V(cap_cons, TS_PAY),
                       "min_amount": V(125.0, TS_PAY)}
            out.append({
                "name": f"Topstep {size // 1000}K {path}", "firm": "Topstep", "plan": f"payout {path}",
                "size": size, "kind": "fut", "comm_firm": "TOPSTEP",
                "risk_base": M(mll, "risk sized off the max loss limit"),
                "phases": [{"target": V(tgt, TS_COMBINE), "dd": V(mll, TS_COMBINE, "trails EOD balance, locks at start"),
                            "dd_mode": V(DD_TRAIL_LOCK_AT, TS_COMBINE), "min_days": V(2, TS_COMBINE),
                            "cons": V(0.55, TS_COMBINE, "consistency target 55% of profit target (read as best day)"),
                            "cons_mode": V(CONS_PROFIT, TS_COMBINE), "cap_micro": V(cap, TS_COMBINE)}],
                "funded": {"dd": V(mll, TS_XFA), "dd_mode": V(DD_TRAIL_LOCK_AFTER_PAYOUT, TS_XFA, "MLL $0 after first payout"),
                           "split": V(0.90, TS_XFA), "cap_low_micro": U("XFA scaling tiers are an image", TS_SCALE),
                           "cap_high_micro": U("XFA scaling tiers are an image", TS_SCALE), **pay},
                "fees": {"monthly": {"Standard": V(std, TS_PRICE), "NAF": V(naf, TS_PRICE)},
                         "activation": {"Standard": V(149.0, TS_PRICE), "NAF": V(0.0, TS_PRICE)}},
            })
    return out


_MF_BUILDER = {25_000: (1_500.0, 1_000.0, 600.0, 20, 250.0, 1_000.0, 1_100.0),
               50_000: (3_000.0, 2_000.0, 1_000.0, 40, 500.0, 2_000.0, 2_100.0),
               100_000: (6_000.0, 3_000.0, 1_750.0, 60, 1_000.0, 3_000.0, 3_100.0),
               150_000: (9_000.0, 4_500.0, 2_500.0, 90, 1_500.0, 3_500.0, 4_600.0)}
_MF_PRO = {50_000: (3_000.0, 2_000.0, 30, 2_100.0), 100_000: (6_000.0, 3_000.0, 60, 3_100.0),
           150_000: (9_000.0, 4_500.0, 90, 4_600.0)}


def _mffu_specs() -> list[dict]:
    out = []
    for size, (tgt, dd, dll, cap, mn, mx, buf) in _MF_BUILDER.items():
        out.append({
            "name": f"MFFU Builder {size // 1000}K", "firm": "MFFU", "plan": "Builder", "size": size, "kind": "fut",
            "comm_firm": "MFFU", "risk_base": M(dd, "risk sized off the max loss limit"),
            "phases": [{"target": V(tgt, MF_BUILDER), "dd": V(dd, MF_BUILDER, "EOD trailing, locks at +$100"),
                        "dd_mode": V(DD_TRAIL_LOCK_AT, MF_BUILDER), "min_days": V(1, MF_BUILDER),
                        "dll": V(dll, MF_BUILDER, "soft pause"), "dll_mode": V(DLL_PAUSE, MF_BUILDER),
                        "cap_micro": V(cap, MF_BUILDER)}],
            "funded": {"dd": V(dd, MF_BUILDER), "dd_mode": V(DD_TRAIL_LOCK_AT, MF_BUILDER),
                       "lock_offset": V(100.0, MF_BUILDER), "pay_mode": M(PAY_MFFU_BUILDER, "simulator payout mode"),
                       "period": V(SESSIONS_48H, MF_BUILDER, "every 48h"), "cons": V(0.5, MF_BUILDER),
                       "need_days": V(2, MF_BUILDER, "2 qualifying days per cycle"),
                       "day_threshold": U("qualifying-day threshold not read", MF_BUILDER),
                       "cap_amount": V(mx, MF_BUILDER, "page also says $500-$2,000: conflict"),
                       "buffer": V(buf, MF_BUILDER), "min_amount": V(mn, MF_BUILDER),
                       "max_payouts": V(5, MF_BUILDER), "split": V(0.80, MF_BUILDER)},
            "fees": {"price_once": U(_PRICE_UNSTATED, MF_HOME)},
        })
    for size, (tgt, dd, cap, buf) in _MF_PRO.items():
        out.append({
            "name": f"MFFU Pro {size // 1000}K", "firm": "MFFU", "plan": "Pro", "size": size, "kind": "fut",
            "comm_firm": "MFFU", "risk_base": M(dd, "risk sized off the max loss limit"),
            "phases": [{"target": V(tgt, MF_PRO), "dd": V(dd, MF_PRO, "EOD trailing"), "dd_mode": V(DD_TRAIL, MF_PRO),
                        "min_days": V(2, MF_PRO), "cons": V(0.5, MF_PRO), "cons_mode": V(CONS_PROFIT, MF_PRO),
                        "cap_micro": V(cap, MF_PRO)}],
            "funded": {"dd": V(dd, MF_PRO), "dd_mode": V(DD_TRAIL_LOCK_AFTER_PAYOUT, MF_PRO, "locks at start + $100 after first payout"),
                       "lock_offset": V(100.0, MF_PRO), "pay_mode": M(PAY_MFFU_PRO, "simulator payout mode"),
                       "period": V(SESSIONS_14D, MF_PRO, "every 14 days"), "buffer": V(buf, MF_PRO),
                       "min_amount": V(1_000.0, MF_PRO), "lifetime_cap": V(100_000.0, MF_PRO), "split": V(0.80, MF_PRO)},
            "fees": {"price_once": U(_PRICE_UNSTATED, MF_HOME)},
        })
    for size, (tgt, dd, buf) in {25_000: (1_500.0, 1_000.0, 1_100.0), 50_000: (3_000.0, 2_000.0, 2_100.0)}.items():
        out.append({
            "name": f"MFFU Rapid EOD {size // 1000}K", "firm": "MFFU", "plan": "Rapid EOD", "size": size, "kind": "fut",
            "comm_firm": "MFFU", "risk_base": M(dd, "risk sized off the max loss limit"),
            "phases": [{"target": V(tgt, MF_RAPID_EOD), "dd": V(dd, MF_RAPID_EOD, "EOD, locks at +$100"),
                        "dd_mode": V(DD_TRAIL_LOCK_AT, MF_RAPID_EOD), "min_days": V(4, MF_RAPID_EOD),
                        "cons": V(0.30, MF_RAPID_EOD), "cons_mode": V(CONS_PROFIT, MF_RAPID_EOD),
                        "cap_micro": U("contract limit not read", MF_RAPID_EOD)}],
            "funded": {"dd": V(dd, MF_RAPID_EOD), "dd_mode": V(DD_TRAIL_LOCK_AT, MF_RAPID_EOD),
                       "lock_offset": V(100.0, MF_RAPID_EOD), "pay_mode": M(PAY_MFFU_RAPID, "simulator payout mode"),
                       "period": V(1, MF_RAPID_EOD, "daily payouts"), "buffer": V(buf, MF_RAPID_EOD),
                       "min_amount": V(500.0, MF_RAPID_EOD), "split": V(0.90, MF_RAPID_EOD)},
            "fees": {"price_once": U(_PRICE_UNSTATED, MF_RAPID_EOD)},
        })
    return out


def _apex_specs() -> list[dict]:
    """Every official Apex page returned HTTP 403 on ACCESSED: nothing is
    shipped. Fill a spec yourself from the firm's current pages."""
    blocked = "official pages returned HTTP 403 on " + ACCESSED
    return [{
        "name": "Apex EOD 50K", "firm": "Apex", "plan": "EOD evaluation", "size": 50_000, "kind": "fut",
        "comm_firm": "APEX", "risk_base": U(blocked, APEX_HOME),
        "phases": [{"target": U(blocked, APEX_HOME), "dd": U(blocked, APEX_HOME), "dd_mode": U(blocked, APEX_HOME)}],
        "funded": {"dd": U(blocked, APEX_HOME), "dd_mode": U(blocked, APEX_HOME), "split": U(blocked, APEX_HOME)},
        "fees": {"price_once": U(blocked, APEX_HOME)},
    }]


def plan_specs() -> list[dict]:
    """Every plan spec (sourced values), buildable or not."""
    return _ftmo_specs() + _topstep_specs() + _mffu_specs() + _apex_specs()


# ---------------------------------------------------------------------------------------------------------------------
# Building plans
# ---------------------------------------------------------------------------------------------------------------------
def _walk(spec: dict, prefix: str = ""):
    for k, v in spec.items():
        path = f"{prefix}{k}"
        if isinstance(v, Src):
            yield path, v
        elif isinstance(v, dict):
            yield from _walk(v, path + ".")
        elif isinstance(v, list):
            for i, item in enumerate(v):
                yield from _walk(item, f"{path}[{i}].")


def unverified_fields(spec: dict) -> list[str]:
    return [p for p, s in _walk(spec) if s.value is None]


def sources(spec: dict) -> list[dict]:
    """One row per field: path, value, status, url, note, accessed."""
    return [{"field": p, "value": s.value, "status": s.status, "url": s.url, "note": s.note,
             "accessed": ACCESSED if s.status == "VERIFIED" else "",
             "caveat": VERIFY_NOTE} for p, s in _walk(spec)]


def _apply_overrides(spec: dict, overrides: dict) -> dict:
    import copy
    spec = copy.deepcopy(spec)
    for path, value in overrides.items():
        node = spec
        parts = path.replace("]", "").replace("[", ".").split(".")
        for part in parts[:-1]:
            node = node[int(part)] if part.isdigit() else node[part]
        last = parts[-1]
        node[last] = Src(value, "USER-SUPPLIED", "", "supplied by the caller")
    return spec


def build_plan(spec: dict, overrides: dict | None = None) -> Plan:
    """Turn a sourced spec into a simulator `Plan`.

    `overrides` maps a field path (as listed by `unverified_fields`, e.g.
    "fees.price_once" or "funded.dd") to YOUR value. Raises
    UnverifiedRuleError while any field is still None.
    """
    spec = _apply_overrides(spec, overrides or {})
    missing = unverified_fields(spec)
    if missing:
        raise UnverifiedRuleError(
            f"{spec['name']}: UNVERIFIED field(s) {missing}. Read them on the firm's "
            "current pages and pass them via overrides={...}; nothing is guessed.")

    def val(d: dict) -> dict:
        return {k: (v.value if isinstance(v, Src) else val(v) if isinstance(v, dict) else v)
                for k, v in d.items()}

    phases = tuple(Phase(**val(p)) for p in spec["phases"])
    funded = Funded(**val(spec["funded"]))
    tags = tuple(sorted({s.status for _, s in _walk(spec)}))
    return Plan(name=spec["name"], firm=spec["firm"], plan=spec["plan"], size=spec["size"],
                kind=spec["kind"], phases=phases, funded=funded,
                risk_base=spec["risk_base"].value, comm_firm=spec.get("comm_firm", ""),
                leverage=spec["leverage"].value if "leverage" in spec else 0.0,
                fees=val(spec["fees"]), tags=tags + (VERIFY_NOTE,))


def all_plans(overrides_by_name: dict[str, dict] | None = None) -> list[Plan]:
    """Every plan that builds with the given overrides; unbuildable plans are
    skipped (see `plan_status()` for why)."""
    out = []
    for spec in plan_specs():
        try:
            out.append(build_plan(spec, (overrides_by_name or {}).get(spec["name"])))
        except UnverifiedRuleError:
            continue
    return out


def plan_status() -> list[dict]:
    return [{"name": s["name"], "unverified": unverified_fields(s)} for s in plan_specs()]


def fee_paths(p: Plan) -> list[str]:
    return ["Standard", "NAF"] if "monthly" in p.fees else ["once"]


def attempt_fees(p: Plan, path: str, eval_sessions, passed, paid_out):
    """Fees for one evaluation attempt, as arrays over paths. Returns (fees, refund)."""
    import numpy as np
    eval_sessions = np.asarray(eval_sessions)
    passed, paid_out = np.asarray(passed, bool), np.asarray(paid_out, bool)
    if "monthly" in p.fees:
        months = np.ceil(np.maximum(eval_sessions, 1) / SESSIONS_MONTH)
        fees = p.fees["monthly"][path] * months + p.fees["activation"][path] * passed
        return fees, np.zeros_like(fees)
    fees = np.full(len(passed), p.fees["price_once"])
    refund = fees * paid_out if p.fees.get("refund_on_first_payout") else np.zeros_like(fees)
    return fees, refund


def require(name: str):
    """Module-level setting the simulator needs (COMM_RT entry, CFD_TICK_PTS)."""
    value = globals()[name]
    if value is None or value == {}:
        raise UnverifiedRuleError(f"rules.{name} is unset; set it from your own broker/account data")
    return value
