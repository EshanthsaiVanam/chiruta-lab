"""Independent plain-Python reference simulator for the prop-firm engine.

Written from the rules in INTERFACE.md only, without reading the numba kernel in `sim.py`, so that the two
implementations check each other: the test suite requires identical outputs for identical inputs. Rule data
comes from `rules.py`. Plain loops, one block per rule step, readability over speed. It scores ONE path for
ONE plan / risk / unit / bound: `simulate_path(...)`.

READINGS (points where the rules could be read more than one way; the reading coded here, and in `sim.py`, is
stated)
 1. Does the funded account start from a fresh balance? Read: YES. The funded stage starts like a phase, with
    B = H = S0 and floor S0 - dd (by the funded dd mode). "The drawdown rule carries over" is read as the rule
    carrying over, not the level reached in the evaluation.
 2. `dll_hits` ("counted only when the stage has a daily limit"): counted when the stage's dll_mode != DLL_NONE
    (and dll > 0), in both FAIL and PAUSE mode, including the failing day itself. A stage that stores a dll
    value with DLL_NONE counts no hits.
 3. PAUSE mode when wl >= limit but the close is better than -limit (possible only at the pessimistic bound):
    read literally, the day's P&L is set to -limit (flattened at the limit), even if the close would have been
    a gain.
 4. `cons_until_payout` ("payouts numbered < this"): consistency applies while the number of payouts ALREADY
    MADE is < cons_until_payout; e.g. cons_until_payout = 5 checks payouts 1-5 and not payout 6.
 5. Funded tier: the contract limit is chosen each day from the start-of-day balance (cap_high if
    B >= S0 + tier_extra, else cap_low). Reversible: a later fall below S0 + tier_extra returns the account to
    cap_low.
 6. DD_TRAIL_LOCK_AFTER_PAYOUT ("H - dd until the first payout, then S0 for good"), read literally: at the first
    payout the floor is set to S0 even when H - dd was above S0 (the floor can move DOWN at that moment).
 7. Consistency "cycle profit": the sum of day P&L over the cycle's sessions (the balance change since the
    funded start or the last payout, before the payout itself), not B - S0. Cycle best day = largest day P&L on
    a traded day of the cycle; a cycle with no traded day has no best day (the best-day clause is then vacuous,
    but the "cycle profit > 0" clause still fails).
 8. Funded consistency with cons_positive_days: "cycle positive-day sum > 0 and cycle best day <= cons x cycle
    positive-day sum" (the positive-day sum replaces "cycle profit" in both clauses).
 9. Qualifying / winning days: a day counts when its final (post-clip, post-pause) day P&L >= day_threshold.
    Only traded days can qualify.
10. net_since_last_min ("cycle P&L >= X after the first payout"): the same cycle P&L sum as item 7; checked
    only when at least one payout has already been made.
11. Lifetime cap: "lifetime cap left" = lifetime_cap - sum of gross amounts already paid (before split); the
    account is "completed" once that sum >= lifetime_cap.
12. Daily-loss vs max-loss on the same day in FAIL mode: the daily-loss check comes first (day order), so a day
    breaching both is "fail_dll" (evaluation) / lost (funded).
13. Mini contract limit = cap_micro // 10, and "a limit of 0 means none". A non-zero micro cap below 10 would
    give a mini limit of 0 and so be read as NO limit; supply caps of at least 10 micros when trading minis.
14. The CFD leverage check is made only on traded sessions (dist_bp is only defined there) and uses the
    start-of-day balance B, in both the evaluation and the funded stage.
15. Evaluation pass and phase cap on the same day: the pass check comes first, so a pass on the cap day is a
    pass. Funded: the payout step (and a "completed" close) comes before the FUNDED_SESSIONS "survived" check.
16. At most one payout per day (the check runs once at the end of each day).
17. Censoring: an `order` entry of -1 means no more data. Funded: stop before that session (not consumed),
    funded_end = "censored", funded_sessions = sessions actually consumed. Evaluation: stop,
    outcome = "still_running", eval_sessions = sessions actually consumed. Payout / cycle state is irrelevant
    at a censored stop, and a -1 entry is only checked when that step is about to be read, so -1 entries past
    the point where the path already ended (pass / fail / cap / completed) have no effect.
18. An evaluation Phase may use DD_TRAIL_LOCK_AT with lock offset 0: floor = min(H - dd, S0) (the trail stops
    once the floor reaches the starting balance).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import rules as R


# ---------------------------------------------------------------------------------------------------------------------
# Per-day trade result (INTERFACE.md: futures sizing, CFD sizing, worst intraday loss)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Day:
    taken: bool          # a trade was taken (futures c > 0, CFD risk$ > 0) -> trading day
    pnl: float           # day P&L in $ (before the daily-loss pause override)
    wl: float            # worst loss inside the day in $
    zero_size: bool      # futures: input had a trade but c == 0
    cap_bound: bool      # futures: c reduced to the contract limit
    lev_bound: bool      # CFD: risk$ reduced by leverage


_NO_TRADE = _Day(taken=False, pnl=0.0, wl=0.0, zero_size=False, cap_bound=False, lev_bound=False)


def _futures_day(tab: dict, i: int, plan: R.Plan, risk_frac: float, unit: str, pess: bool,
                 limit_micro: int) -> _Day:
    """Futures sizing / P&L and the worst intraday loss wl for one session (session index i of tab)."""
    if not bool(tab["traded"][i]):
        return _NO_TRADE                                          # a day with no trade has wl = 0

    inst = tab["inst"]
    # unit = "micro" or "mini"; point values from rules.POINT_VALUE
    V = R.POINT_VALUE[inst] if unit == "mini" else R.POINT_VALUE[R.MICRO[inst]]
    # commission per contract, round trip (rules.COMM_RT: a user setting)
    comm = R.require("COMM_RT")[plan.comm_firm][unit]
    # one tick = rules.TICK_PTS points
    tick_usd = R.TICK_PTS * V
    sp = float(tab["sp"][i])
    r = float(tab["R"][i])
    stop_exit = bool(tab["stop"][i])

    # risk$ = risk_frac x plan.risk_base, fixed for the whole path
    risk_usd = risk_frac * plan.risk_base

    # c = floor(risk$ / (sp*V + comm + 1 tick*V))
    denom = sp * V + comm + tick_usd
    c = int(math.floor(risk_usd / denom))

    # c = 0 -> no trade, counted as zero-size
    if c == 0:
        return _Day(taken=False, pnl=0.0, wl=0.0, zero_size=True, cap_bound=False, lev_bound=False)

    # if the plan has a limit in micro-equivalents (the mini limit is floor(limit / 10)) and c > limit,
    # then c = limit, counted as cap-bound; a limit of 0 means none
    limit = limit_micro if unit == "micro" else limit_micro // 10
    cap_bound = False
    if limit > 0 and c > limit:
        c = limit
        cap_bound = True

    # day P&L = c x (R*sp*V - comm - 1 tick*V - [stop exit] 1 tick*V)
    per_contract = r * sp * V - comm - tick_usd
    if stop_exit:
        per_contract -= tick_usd
    pnl = c * per_contract

    # OPTIMISTIC wl = max(-P&L, 0). PESSIMISTIC, traded days: wl = max(literal touch, -P&L),
    # literal touch (futures) = c x (sp + tick) x V
    if pess:
        touch = c * (sp + R.TICK_PTS) * V
        wl = max(touch, -pnl)
    else:
        wl = max(-pnl, 0.0)
    return _Day(taken=True, pnl=pnl, wl=wl, zero_size=False, cap_bound=cap_bound, lev_bound=False)


def _cfd_day(tab: dict, i: int, plan: R.Plan, risk_frac: float, pess: bool, B: float) -> _Day:
    """CFD sizing / P&L and the worst intraday loss wl for one session; B = start-of-day balance."""
    if not bool(tab["traded"][i]):
        return _NO_TRADE                                          # a day with no trade has wl = 0

    dist_bp = float(tab["dist_bp"][i])
    cost_r = float(tab["cost_R"][i])
    entry = float(tab["entry"][i])
    r = float(tab["R"][i])
    stop_exit = bool(tab["stop"][i])

    # risk$ = risk_frac x plan.risk_base
    risk_usd = risk_frac * plan.risk_base

    # notional = risk$ x 10^4 / dist_bp. If notional > leverage x B (start-of-day balance), that day's
    # risk$ = leverage x B x dist_bp / 10^4, counted as leverage-bound
    notional = risk_usd * 1e4 / dist_bp
    lev_bound = False
    if notional > plan.leverage * B:
        risk_usd = plan.leverage * B * dist_bp / 1e4
        lev_bound = True

    # tick_R = CFD_TICK_PTS / (dist_bp x entry / 10^4)
    tick_r = R.require("CFD_TICK_PTS") / (dist_bp * entry / 1e4)

    # day P&L = risk$ x (R - cost_R - [stop exit] tick_R); no commission
    r_net = r - cost_r
    if stop_exit:
        r_net -= tick_r
    pnl = risk_usd * r_net

    # PESSIMISTIC literal touch (CFD) = risk$ x (1 + cost_R + tick_R), costs included
    if pess:
        touch = risk_usd * (1.0 + cost_r + tick_r)
        wl = max(touch, -pnl)
    else:
        wl = max(-pnl, 0.0)
    taken = risk_usd > 0.0                                        # trading day = risk$ > 0
    return _Day(taken=taken, pnl=pnl, wl=wl, zero_size=False, cap_bound=False, lev_bound=lev_bound)


def _trade_day(tab: dict, i: int, plan: R.Plan, risk_frac: float, unit: str | None, pess: bool,
               B: float, limit_micro: int) -> _Day:
    if plan.kind == "fut":
        assert unit in ("mini", "micro"), "futures plans need unit 'mini' or 'micro'"
        return _futures_day(tab, i, plan, risk_frac, unit, pess, limit_micro)
    return _cfd_day(tab, i, plan, risk_frac, pess, B)


# ---------------------------------------------------------------------------------------------------------------------
# Floors (end of day: the floor by drawdown mode)
# ---------------------------------------------------------------------------------------------------------------------
def _floor(dd_mode: int, S0: float, H: float, dd: float, lock_offset: float, paid_once: bool) -> float:
    if dd_mode == R.DD_STATIC:
        return S0 - dd                                            # STATIC: S0 - dd
    if dd_mode == R.DD_TRAIL:
        return H - dd                                             # TRAIL: H - dd
    if dd_mode == R.DD_TRAIL_LOCK_AT:
        return min(H - dd, S0 + lock_offset)                      # TRAIL_LOCK_AT: min(H - dd, S0 + lock_offset)
    if dd_mode == R.DD_TRAIL_LOCK_AFTER_PAYOUT:
        return S0 if paid_once else H - dd                        # H - dd until the first payout, then S0 for good
    raise ValueError(f"unknown dd_mode {dd_mode}")


# ---------------------------------------------------------------------------------------------------------------------
# Daily-loss check
# ---------------------------------------------------------------------------------------------------------------------
def _daily_loss(day: _Day, dll: float, dll_mode: int) -> tuple[str, float, float, bool]:
    """Returns (status, pnl, wl, hit). status: "ok" | "fail". PAUSE overrides pnl and wl."""
    pnl, wl = day.pnl, day.wl
    has_limit = dll_mode != R.DLL_NONE and dll > 0.0
    if not has_limit or wl < dll:
        return "ok", pnl, wl, False
    # the mode is not DLL_NONE and wl >= the limit
    if dll_mode == R.DLL_FAIL:
        return "fail", pnl, wl, True                              # fail mode: the phase fails / the account is lost
    # pause mode: that day's P&L = -limit and wl = limit (flat for the day)
    return "ok", -dll, dll, True


# ---------------------------------------------------------------------------------------------------------------------
# Counters shared by both stages
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class _Counts:
    traded_sessions: int = 0
    zero_size: int = 0
    cap_bound: int = 0
    lev_bound: int = 0
    dll_hits: int = 0

    def add(self, tab: dict, i: int, day: _Day, hit: bool) -> None:
        if bool(tab["traded"][i]):
            self.traded_sessions += 1
        self.zero_size += int(day.zero_size)
        self.cap_bound += int(day.cap_bound)
        self.lev_bound += int(day.lev_bound)
        self.dll_hits += int(hit)


# ---------------------------------------------------------------------------------------------------------------------
# Evaluation phase
# ---------------------------------------------------------------------------------------------------------------------
def _eval_phase(tab: dict, order: np.ndarray, t0: int, plan: R.Plan, ph: R.Phase, risk_frac: float,
                unit: str | None, pess: bool, cnt: _Counts) -> tuple[str, int]:
    """Runs one phase from path step t0. Returns (result, sessions used); result in
    "pass" | "fail_dd" | "fail_dll" | ph.cap_label."""
    S0 = float(plan.size)
    # a phase starts with B = H = S0 and floor S0 - dd
    B = S0
    H = S0
    floor = S0 - ph.dd
    trading_days = 0
    best_day = -math.inf            # largest day P&L on a traded day
    pos_sum = 0.0                   # sum of positive day P&L (CONS_POSITIVE_DAYS)

    for k in range(ph.cap_sessions):
        i = int(order[t0 + k])
        # --- censoring (reading 17): -1 = no more data -> stop, "still_running", session not consumed ---
        if i < 0:
            return "still_running", k
        used = k + 1

        # --- size + P&L, using B at the start of the day; eval contract limit = cap_micro ---
        day = _trade_day(tab, i, plan, risk_frac, unit, pess, B, ph.cap_micro)

        # --- daily-loss check ---
        status, pnl, wl, hit = _daily_loss(day, ph.dll, ph.dll_mode)
        cnt.add(tab, i, day, hit)
        if status == "fail":
            return "fail_dll", used

        # --- max-loss check: B - wl <= floor -> fail (ties breach) ---
        if B - wl <= floor:
            return "fail_dd", used

        # --- B += P&L ---
        B += pnl

        # --- day statistics: trading day, best day, positive-day sum ---
        if day.taken:
            trading_days += 1
            if pnl > best_day:
                best_day = pnl
            if pnl > 0.0:
                pos_sum += pnl

        # --- end of day: H = max(H, B), floor by mode ---
        H = max(H, B)
        # reading 18: an evaluation DD_TRAIL_LOCK_AT phase has lock offset 0 -> floor = min(H - dd, S0)
        floor = _floor(ph.dd_mode, S0, H, ph.dd, 0.0, False)

        # --- evaluation pass check ---
        profit = B - S0
        ok = profit >= ph.target and trading_days >= ph.min_days
        if ok and ph.cons_mode == R.CONS_PROFIT:
            # CONS_PROFIT: best day <= cons x profit, i.e. the target rises to best / cons
            ok = best_day <= ph.cons * profit
        elif ok and ph.cons_mode == R.CONS_POSITIVE_DAYS:
            # CONS_POSITIVE_DAYS: best day <= cons x the sum of positive days
            ok = best_day <= ph.cons * pos_sum
        if ok:
            return "pass", used

    # --- phase cap reached with no pass: the phase's cap_label ("still_running" or "expired") ---
    return ph.cap_label, ph.cap_sessions


# ---------------------------------------------------------------------------------------------------------------------
# Funded stage
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class _Cycle:
    sessions: int = 0
    win_days: int = 0
    trading_days: int = 0
    best_day: float = -math.inf
    profit: float = 0.0
    pos_sum: float = 0.0


def _funded_limit(fd: R.Funded, B: float, S0: float) -> int:
    # the contract limit for a day is cap_high_micro if (start-of-day) B >= S0 + tier_extra else
    # cap_low_micro (reading 5)
    return fd.cap_high_micro if B >= S0 + fd.tier_extra else fd.cap_low_micro


def _payout_amount(fd: R.Funded, B: float, S0: float, cyc: _Cycle, n_paid: int, gross_paid: float) -> float | None:
    """Payout eligibility + amount. Returns the amount, or None when no payout is allowed today."""
    # period: sessions in the cycle >= period
    if cyc.sessions < fd.period:
        return None
    # qualifying / winning days: count of (day P&L >= day_threshold) >= need_days
    if cyc.win_days < fd.need_days:
        return None
    # trading days in the cycle >= need_trading_days
    if cyc.trading_days < fd.need_trading_days:
        return None
    # consistency, where set, while the number already paid < cons_until_payout (reading 4)
    if fd.cons > 0.0 and n_paid < fd.cons_until_payout:
        if fd.cons_positive_days:
            # best day against the cycle's positive-day sum (reading 8)
            if not (cyc.pos_sum > 0.0 and cyc.best_day <= fd.cons * cyc.pos_sum):
                return None
        else:
            # cycle profit > 0 and cycle best day <= cons x cycle profit (reading 7)
            if not (cyc.profit > 0.0 and cyc.best_day <= fd.cons * cyc.profit):
                return None
    # after the first payout: cycle P&L >= net_since_last_min (reading 10)
    if fd.net_since_last_min > 0.0 and n_paid >= 1 and cyc.profit < fd.net_since_last_min:
        return None

    # amount = min(pct x (B - S0), B - S0 - buffer, per-payout cap, ladder[i], lifetime cap left)
    bal_profit = B - S0
    amount = min(fd.pct_of_profit * bal_profit, bal_profit - fd.buffer, fd.cap_amount,
                 fd.lifetime_cap - gross_paid)
    if len(fd.ladder) > 0:
        amount = min(amount, fd.ladder[n_paid])
    # the payout happens if amount >= the minimum
    if amount >= fd.min_amount:
        return amount
    return None


def _funded(tab: dict, order: np.ndarray, t0: int, plan: R.Plan, risk_frac: float, unit: str | None, pess: bool,
            cnt: _Counts) -> dict:
    fd = plan.funded
    S0 = float(plan.size)
    # funded start (reading 1): B = H = S0, floor by mode from H = S0
    B = S0
    H = S0
    paid_once = False
    floor = _floor(fd.dd_mode, S0, H, fd.dd, fd.lock_offset, paid_once)
    cyc = _Cycle()
    n_paid = 0
    gross_paid = 0.0
    first_payout_session = -1
    end = "survived"
    used = 0

    for k in range(R.FUNDED_SESSIONS):
        i = int(order[t0 + k])
        # --- censoring (reading 17): -1 = no more data -> stop before it, "censored" ---
        if i < 0:
            end = "censored"
            break
        used = k + 1

        # --- size (tier from start-of-day B) + P&L ---
        limit = _funded_limit(fd, B, S0)
        day = _trade_day(tab, i, plan, risk_frac, unit, pess, B, limit)

        # --- funded daily-profit cap clips P&L ---
        if day.pnl > fd.daily_profit_cap:
            day = _Day(taken=day.taken, pnl=fd.daily_profit_cap, wl=day.wl, zero_size=day.zero_size,
                       cap_bound=day.cap_bound, lev_bound=day.lev_bound)

        # --- daily-loss check: fail -> account lost ---
        status, pnl, wl, hit = _daily_loss(day, fd.dll, fd.dll_mode)
        cnt.add(tab, i, day, hit)
        if status == "fail":
            end = "lost"
            break

        # --- max-loss check: B - wl <= floor -> lost ---
        if B - wl <= floor:
            end = "lost"
            break

        # --- B += P&L ---
        B += pnl

        # --- day statistics: cycle stats ---
        cyc.sessions += 1
        cyc.profit += pnl
        if day.taken:
            cyc.trading_days += 1
            if pnl > cyc.best_day:
                cyc.best_day = pnl
            if pnl > 0.0:
                cyc.pos_sum += pnl
            if pnl >= fd.day_threshold:
                cyc.win_days += 1

        # --- end of day: H, floor ---
        H = max(H, B)
        floor = _floor(fd.dd_mode, S0, H, fd.dd, fd.lock_offset, paid_once)

        # --- payout check ---
        amount = _payout_amount(fd, B, S0, cyc, n_paid, gross_paid)
        if amount is not None:
            # paying: B -= amount
            B -= amount
            n_paid += 1
            gross_paid += amount
            if first_payout_session < 0:
                first_payout_session = used
            # DD_TRAIL_LOCK_AFTER_PAYOUT: the floor locks at S0 (reading 6)
            paid_once = True
            # hwm_drop_on_payout: H -= amount, then the floor is recomputed
            if fd.hwm_drop_on_payout:
                H -= amount
            floor = _floor(fd.dd_mode, S0, H, fd.dd, fd.lock_offset, paid_once)
            # reset cycle statistics; the next session is cycle session 1
            cyc = _Cycle()
            # payout-count cap or lifetime cap reached -> "completed"
            if (fd.max_payouts > 0 and n_paid >= fd.max_payouts) or gross_paid >= fd.lifetime_cap:
                end = "completed"
                break
        # --- funded cap: FUNDED_SESSIONS sessions -> "survived" (loop end) ---

    return {"funded_end": end, "funded_sessions": used, "n_payouts": n_paid, "gross_paid": gross_paid,
            "first_payout_session": first_payout_session}


# ---------------------------------------------------------------------------------------------------------------------
# Public entry point (INTERFACE.md)
# ---------------------------------------------------------------------------------------------------------------------
def simulate_path(tab: dict, order: np.ndarray, plan: R.Plan, risk_frac: float, unit: str | None,
                  pess: bool) -> dict:
    need = sum(ph.cap_sessions for ph in plan.phases) + R.FUNDED_SESSIONS
    if len(order) < need:
        raise ValueError(f"order has {len(order)} steps, plan {plan.name} needs {need}")
    if plan.kind == "cfd" and unit is not None:
        raise ValueError("CFD plans take unit None")

    cnt = _Counts()
    t = 0
    phases_passed = 0
    outcome = "pass"
    for ph in plan.phases:
        result, used = _eval_phase(tab, order, t, plan, ph, risk_frac, unit, pess, cnt)
        t += used
        if result != "pass":
            outcome = result
            break
        phases_passed += 1          # a pass starts the next phase, or the funded account, from the next session

    out = {"outcome": outcome, "eval_sessions": t, "phases_passed": phases_passed, "funded_end": "",
           "funded_sessions": 0, "n_payouts": 0, "gross_paid": 0.0, "first_payout_session": -1}
    if outcome == "pass":
        out.update(_funded(tab, order, t, plan, risk_frac, unit, pess, cnt))
    out.update({"traded_sessions": cnt.traded_sessions, "zero_size": cnt.zero_size, "cap_bound": cnt.cap_bound,
                "lev_bound": cnt.lev_bound, "dll_hits": cnt.dll_hits})
    return out
