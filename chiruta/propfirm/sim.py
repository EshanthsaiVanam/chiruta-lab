"""Fast prop-firm path simulator (numba).

Scores many resampled paths of trading sessions against one prop-firm plan
(evaluation phases, then a funded stage with payouts). The rules it applies
are documented in INTERFACE.md; the rule data comes from `rules.py`. It must
agree exactly with the independent plain-Python reference simulator `ref.py`
on every output field; the test suite checks that on synthetic paths.

A plan is encoded into one float64 parameter vector (indices below) plus a
payout-ladder vector, so the kernel stays numeric. Pure functions; no file
access.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from . import rules as R

# ---- parameter vector layout ------------------------------------------------------------------------------------------
K_KIND, K_RISK, K_V, K_COMM, K_TICKD, K_PESS, K_S0, K_LEV, K_TICKPTS, K_NPH, K_COSTM = range(11)
PH0, PH_W = 11, 11                       # phase p fields start at PH0 + p * PH_W
(P_TARGET, P_DD, P_DDMODE, P_MINDAYS, P_CAP, P_CAPLABEL, P_DLL, P_DLLMODE, P_CONS, P_CONSMODE, P_CAPUNITS) = range(PH_W)
F0 = PH0 + 2 * PH_W
(F_DD, F_DDMODE, F_LOCKOFF, F_DLL, F_DLLMODE, F_HWMDROP, F_CAPLOW, F_CAPHIGH, F_TIER, F_PERIOD, F_NEEDDAYS, F_DAYTHR,
 F_NEEDTD, F_CONS, F_CONSUNTIL, F_CONSPOS, F_PCT, F_CAPAMT, F_BUFFER, F_MINAMT, F_NETMIN, F_MAXPAY, F_LIFE, F_DAYCAP,
 F_NLADDER, F_SESSIONS) = range(26)
NPAR = F0 + 26

OUTCOMES = ("pass", "fail_dd", "fail_dll", "still_running", "expired")
FUNDED_END = ("", "survived", "lost", "completed", "censored")
BIG = 1e300


def _units(cap_micro: int, unit: str | None) -> float:
    if cap_micro <= 0 or unit is None:
        return 0.0
    return float(cap_micro if unit == "micro" else cap_micro // 10)


def encode(plan: R.Plan, risk_frac: float, unit: str | None, inst: str | None, pess: bool,
           cost_mult: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Encode a plan and one risk / unit / bound setting into the kernel's parameter vectors.

    cost_mult is a cost stress multiplier (e.g. 3.0 for a "3x costs" view): it multiplies the commission and the
    slippage tick (futures) or the spread cost and the stop tick (CFD). The pessimistic intraday touch
    (-1 R - 1 tick) is never multiplied."""
    p = np.zeros(NPAR)
    p[K_COSTM] = cost_mult
    if plan.kind == "fut":
        sym = inst if unit == "mini" else R.MICRO[inst]
        p[K_KIND], p[K_V] = 0, R.POINT_VALUE[sym]
        p[K_COMM] = R.require("COMM_RT")[plan.comm_firm][unit] * cost_mult
        p[K_TICKD] = R.TICK_PTS * p[K_V] * cost_mult
    else:
        p[K_KIND], p[K_LEV], p[K_TICKPTS] = 1, plan.leverage, R.require("CFD_TICK_PTS") * cost_mult
    p[K_RISK] = risk_frac * plan.risk_base
    p[K_PESS], p[K_S0], p[K_NPH] = float(pess), plan.size, len(plan.phases)
    for i, ph in enumerate(plan.phases):
        b = PH0 + i * PH_W
        p[b + P_TARGET], p[b + P_DD], p[b + P_DDMODE] = ph.target, ph.dd, ph.dd_mode
        p[b + P_MINDAYS], p[b + P_CAP], p[b + P_CAPLABEL] = ph.min_days, ph.cap_sessions, 4 if ph.cap_label == "expired" else 3
        p[b + P_DLL], p[b + P_DLLMODE], p[b + P_CONS], p[b + P_CONSMODE] = ph.dll, ph.dll_mode, ph.cons, ph.cons_mode
        p[b + P_CAPUNITS] = _units(ph.cap_micro, unit)
    f = plan.funded
    vals = {F_DD: f.dd, F_DDMODE: f.dd_mode, F_LOCKOFF: f.lock_offset, F_DLL: f.dll, F_DLLMODE: f.dll_mode,
            F_HWMDROP: float(f.hwm_drop_on_payout), F_CAPLOW: _units(f.cap_low_micro, unit),
            F_CAPHIGH: _units(f.cap_high_micro, unit), F_TIER: f.tier_extra, F_PERIOD: f.period, F_NEEDDAYS: f.need_days,
            F_DAYTHR: f.day_threshold, F_NEEDTD: f.need_trading_days, F_CONS: f.cons,
            F_CONSUNTIL: min(f.cons_until_payout, 10**9), F_CONSPOS: float(f.cons_positive_days), F_PCT: f.pct_of_profit,
            F_CAPAMT: min(f.cap_amount, BIG), F_BUFFER: f.buffer, F_MINAMT: f.min_amount, F_NETMIN: f.net_since_last_min,
            F_MAXPAY: f.max_payouts, F_LIFE: min(f.lifetime_cap, BIG), F_DAYCAP: min(f.daily_profit_cap, BIG),
            F_NLADDER: len(f.ladder), F_SESSIONS: R.FUNDED_SESSIONS}
    for k_, v in vals.items():
        p[F0 + k_] = v
    lad = np.array(f.ladder if f.ladder else (0.0,), dtype=np.float64)
    return p, lad


def path_length(plan: R.Plan) -> int:
    return sum(ph.cap_sessions for ph in plan.phases) + R.FUNDED_SESSIONS


# ---- kernel -------------------------------------------------------------------------------------------------------------
@njit(cache=True)
def _day(s, B, cap_units, p, traded, Rr, stop, sp, dist, costR, entry):
    """Sizing, P&L and worst intraday loss for one session (INTERFACE.md "Day rules").
    Returns (has_trade, taken, pnl, wl, zero, capb, levb)."""
    if not traded[s]:
        return 0, 0, 0.0, 0.0, 0, 0, 0
    pess = p[K_PESS] > 0.5
    if p[K_KIND] < 0.5:                                        # futures
        V, comm, tickd = p[K_V], p[K_COMM], p[K_TICKD]
        d1 = sp[s] * V + comm + tickd
        c = float(math.floor(p[K_RISK] / d1))
        capb = 0
        if cap_units > 0.0 and c > cap_units:
            c = cap_units
            capb = 1
        if c <= 0:
            return 1, 0, 0.0, 0.0, 1, capb, 0
        slip = tickd if stop[s] else 0.0
        pnl = c * (Rr[s] * sp[s] * V - comm - tickd - slip)
        if pess:
            wl = max(c * (sp[s] + 0.25) * V, -pnl)
        else:
            wl = max(-pnl, 0.0)
        return 1, 1, pnl, wl, 0, capb, 0
    rk = p[K_RISK]                                             # CFD
    levb = 0
    notional = rk * 1e4 / dist[s]
    lim = p[K_LEV] * B
    if notional > lim:
        rk = lim * dist[s] / 1e4
        levb = 1
    tickR = p[K_TICKPTS] / (dist[s] * entry[s] / 1e4)
    slipR = tickR if stop[s] else 0.0
    cR = costR[s] * p[K_COSTM]
    pnl = rk * (Rr[s] - cR - slipR)
    if pess:
        wl = max(rk * (1.0 + costR[s] + tickR / p[K_COSTM]), -pnl)      # touch at 1x cost, always
    else:
        wl = max(-pnl, 0.0)
    return 1, 1, pnl, wl, 0, 0, levb


@njit(cache=True)
def _floor(mode, H, S0, dd, off, paid_any):
    if mode == R.DD_STATIC:
        return S0 - dd
    if mode == R.DD_TRAIL:
        return H - dd
    if mode == R.DD_TRAIL_LOCK_AT:
        return min(H - dd, S0 + off)
    return S0 if paid_any else H - dd                          # DD_TRAIL_LOCK_AFTER_PAYOUT


@njit(cache=True)
def _one(order, p, lad, traded, Rr, stop, sp, dist, costR, entry, out_i, out_f):
    S0 = p[K_S0]
    t = 0
    n_tr = zero = capb_n = levb_n = dllh = 0
    eval_s = 0
    nph = int(p[K_NPH])
    outcome = 0
    passed_ph = 0
    for ph in range(nph):
        b = PH0 + ph * PH_W
        dd, ddm = p[b + P_DD], int(p[b + P_DDMODE])
        dll, dllm = p[b + P_DLL], int(p[b + P_DLLMODE])
        capu = p[b + P_CAPUNITS]
        B = S0
        H = S0
        floor = S0 - dd
        td = 0
        best = -BIG
        posum = 0.0
        ps = 0
        done = False
        failed = False
        while True:
            s = order[t]
            if s < 0:                                          # censoring: no more data (cannot occur in eval)
                outcome = 3
                failed = True
                break
            t += 1
            ps += 1
            eval_s += 1
            has, taken, pnl, wl, z, cb, lb = _day(s, B, capu, p, traded, Rr, stop, sp, dist, costR, entry)
            n_tr += has
            zero += z
            capb_n += cb
            levb_n += lb
            if taken:
                if dllm > 0 and wl >= dll:
                    dllh += 1
                    if dllm == R.DLL_FAIL:
                        outcome = 2
                        failed = True
                        break
                    pnl = -dll
                    wl = dll
                if B - wl <= floor:
                    outcome = 1
                    failed = True
                    break
                B += pnl
                td += 1
                if pnl > best:
                    best = pnl
                if pnl > 0:
                    posum += pnl
            if B > H:
                H = B
            floor = _floor(ddm, H, S0, dd, 0.0, False)
            profit = B - S0
            ok = profit >= p[b + P_TARGET] and td >= p[b + P_MINDAYS]
            cm = int(p[b + P_CONSMODE])
            if ok and cm == R.CONS_PROFIT:
                ok = best <= p[b + P_CONS] * profit
            elif ok and cm == R.CONS_POSITIVE_DAYS:
                ok = best <= p[b + P_CONS] * posum
            if ok:
                passed_ph += 1
                done = True
                break
            if ps >= p[b + P_CAP]:
                outcome = int(p[b + P_CAPLABEL])
                failed = True
                break
        if failed:
            break
    fend = 0
    fs = 0
    npay = 0
    gross = 0.0
    first = -1
    if not failed:
        outcome = 0
        f = F0
        dd, ddm, off = p[f + F_DD], int(p[f + F_DDMODE]), p[f + F_LOCKOFF]
        dll, dllm = p[f + F_DLL], int(p[f + F_DLLMODE])
        B = S0
        H = S0
        paid_any = False
        floor = S0 - dd
        life = p[f + F_LIFE]
        cyc_s = 0
        cyc_p = 0.0
        cyc_best = -BIG
        cyc_pos = 0.0
        cyc_q = 0
        cyc_td = 0
        while True:
            s = order[t]
            if s < 0:                                          # censoring: replay reached the data end
                fend = 4
                break
            t += 1
            fs += 1
            cyc_s += 1
            capu = p[f + F_CAPLOW]
            if p[f + F_TIER] > 0.0 and B >= S0 + p[f + F_TIER]:
                capu = p[f + F_CAPHIGH]
            has, taken, pnl, wl, z, cb, lb = _day(s, B, capu, p, traded, Rr, stop, sp, dist, costR, entry)
            n_tr += has
            zero += z
            capb_n += cb
            levb_n += lb
            if taken:
                if pnl > p[f + F_DAYCAP]:
                    pnl = p[f + F_DAYCAP]
                if dllm > 0 and wl >= dll:
                    dllh += 1
                    if dllm == R.DLL_FAIL:
                        fend = 2
                        break
                    pnl = -dll
                    wl = dll
                if B - wl <= floor:
                    fend = 2
                    break
                B += pnl
                cyc_td += 1
                cyc_p += pnl
                if pnl > cyc_best:
                    cyc_best = pnl
                if pnl > 0:
                    cyc_pos += pnl
                if pnl >= p[f + F_DAYTHR] and p[f + F_NEEDDAYS] > 0:
                    cyc_q += 1
            if B > H:
                H = B
            floor = _floor(ddm, H, S0, dd, off, paid_any)
            ok = cyc_s >= p[f + F_PERIOD] and cyc_q >= p[f + F_NEEDDAYS] and cyc_td >= p[f + F_NEEDTD]
            if ok and p[f + F_CONS] > 0.0 and npay < p[f + F_CONSUNTIL]:
                base = cyc_pos if p[f + F_CONSPOS] > 0.5 else cyc_p
                ok = cyc_p > 0.0 and cyc_best <= p[f + F_CONS] * base
            if ok and p[f + F_NETMIN] > 0.0 and npay >= 1:
                ok = cyc_p >= p[f + F_NETMIN]
            if ok:
                amt = min(p[f + F_PCT] * (B - S0), B - S0 - p[f + F_BUFFER], p[f + F_CAPAMT], life)
                if p[f + F_NLADDER] > 0:
                    amt = min(amt, lad[npay])
                if amt > 0.0 and amt >= p[f + F_MINAMT]:
                    B -= amt
                    gross += amt
                    life -= amt
                    npay += 1
                    if first < 0:
                        first = fs
                    paid_any = True
                    if p[f + F_HWMDROP] > 0.5:
                        H -= amt
                    floor = _floor(ddm, H, S0, dd, off, paid_any)
                    cyc_s = 0
                    cyc_p = 0.0
                    cyc_best = -BIG
                    cyc_pos = 0.0
                    cyc_q = 0
                    cyc_td = 0
                    if (p[f + F_MAXPAY] > 0 and npay >= p[f + F_MAXPAY]) or life <= 0.0:
                        fend = 3
                        break
            if fs >= p[f + F_SESSIONS]:
                fend = 1
                break
    out_i[0], out_i[1], out_i[2], out_i[3], out_i[4] = outcome, eval_s, passed_ph, fend, fs
    out_i[5], out_i[6], out_i[7], out_i[8], out_i[9], out_i[10], out_i[11] = npay, first, n_tr, zero, capb_n, levb_n, dllh
    out_f[0] = gross


@njit(cache=True, parallel=True)
def _many(orders, p, lad, traded, Rr, stop, sp, dist, costR, entry, out_i, out_f):
    for i in prange(orders.shape[0]):
        _one(orders[i], p, lad, traded, Rr, stop, sp, dist, costR, entry, out_i[i], out_f[i])


INT_COLS = ("outcome", "eval_sessions", "phases_passed", "funded_end", "funded_sessions", "n_payouts",
            "first_payout_session", "traded_sessions", "zero_size", "cap_bound", "lev_bound", "dll_hits")


def _arrays(tab: dict) -> tuple:
    n = len(tab["traded"])
    z = np.zeros(n)
    g = lambda k_: np.ascontiguousarray(tab.get(k_, z), dtype=np.float64)  # noqa: E731
    return (np.ascontiguousarray(tab["traded"], dtype=np.bool_), g("R"), np.ascontiguousarray(tab["stop"], dtype=np.bool_),
            g("sp"), np.ascontiguousarray(tab.get("dist_bp", np.ones(n)), dtype=np.float64), g("cost_R"),
            np.ascontiguousarray(tab.get("entry", np.ones(n)), dtype=np.float64))


def simulate(tab: dict, orders: np.ndarray, plan: R.Plan, risk_frac: float, unit: str | None, pess: bool,
             cost_mult: float = 1.0) -> dict:
    """All paths of one cell. orders: (paths, >= path_length(plan)) int64."""
    assert orders.shape[1] >= path_length(plan)
    p, lad = encode(plan, risk_frac, unit, tab.get("inst"), pess, cost_mult)
    out_i = np.zeros((orders.shape[0], len(INT_COLS)), dtype=np.int64)
    out_f = np.zeros((orders.shape[0], 1))
    _many(np.ascontiguousarray(orders, dtype=np.int64), p, lad, *_arrays(tab), out_i, out_f)
    res = {c: out_i[:, i] for i, c in enumerate(INT_COLS)}
    res["gross_paid"] = out_f[:, 0]
    return res


def simulate_path(tab: dict, order: np.ndarray, plan: R.Plan, risk_frac: float, unit: str | None, pess: bool) -> dict:
    """Single-path form of `simulate` with the INTERFACE.md output dict (used to compare against `ref`)."""
    r = simulate(tab, np.asarray(order)[None, :], plan, risk_frac, unit, pess)
    d = {c: int(r[c][0]) for c in INT_COLS}
    d["outcome"] = OUTCOMES[d["outcome"]]
    d["funded_end"] = FUNDED_END[d["funded_end"]]
    d["gross_paid"] = float(r["gross_paid"][0])
    return d
