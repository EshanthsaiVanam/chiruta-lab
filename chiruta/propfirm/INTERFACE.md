# Simulator interface (`sim.py` and `ref.py`)

Both simulators score ONE path of sessions for ONE plan, one risk setting, one unit (futures) and one bound
(optimistic / pessimistic intraday loss). They must give identical outputs for identical inputs; the test suite
checks this. The rules below are authoritative for both; rule data (plans, fees, modes) lives in `rules.py`.
Where a rule could be read more than one way, the reading both simulators implement is listed in the `ref.py`
module docstring ("READINGS").

## Session table (per series): numpy arrays of length n, one entry per historical session
- `traded` bool: the session has a trade.
- `R` float: gross R of that trade (any haircut already applied by the caller); 0 when not traded.
- `stop` bool: the trade exited at its stop.
- futures only: `sp` float = stop distance in points at that day's price; `inst` = any instrument with an entry in
  `rules.POINT_VALUE` (and in `rules.MICRO` when trading micros; `rules.TICK_PTS` is one tick size for all).
  CME E-mini / Micro S&P 500 and Nasdaq-100 (`"ES"`, `"NQ"`) are shipped.
- CFD only: `dist_bp` (stop distance in basis points of the entry price), `cost_R` (round-trip spread cost of the
  trade, in R; the caller computes it from its own spread data), `entry` (entry price, used for tick_R).

## Call
```
simulate_path(tab: dict, order: np.ndarray[int], plan: rules.Plan, risk_frac: float, unit: str | None, pess: bool) -> dict
```
- `order` = the path: session indices into `tab`, length >= sum(phase cap_sessions) + FUNDED_SESSIONS. Step t of the
  path uses session `order[t]`. A trailing run of -1 entries means "no more data" (censoring, below).
- futures: unit "mini" or "micro"; V = POINT_VALUE[inst] (mini) or POINT_VALUE[MICRO[inst]] (micro);
  comm = COMM_RT[plan.comm_firm][unit] (a user setting); tick$ = TICK_PTS x V; contract limit in units =
  cap_micro (micro) or cap_micro // 10 (mini); a limit of 0 means none. CFD: unit None.
- risk$ = risk_frac x plan.risk_base, fixed for the whole path.
- `sim.simulate(tab, orders, ...)` is the vectorised form: `orders` is (paths, steps) and the result holds one
  array per output field.

## Day rules
**Futures sizing and P&L.** c = floor(risk$ / (sp x V + comm + tick$)). c = 0 -> no trade, counted as zero-size.
If the stage has a contract limit and c > limit, c = limit, counted as cap-bound. Day P&L =
c x (R x sp x V - comm - tick$ - [stop exit] tick$).

**CFD sizing and P&L.** notional = risk$ x 10^4 / dist_bp. If notional > leverage x B (start-of-day balance), that
day's risk$ = leverage x B x dist_bp / 10^4, counted as leverage-bound. tick_R = CFD_TICK_PTS / (dist_bp x entry /
10^4). Day P&L = risk$ x (R - cost_R - [stop exit] tick_R); no commission.

**Worst intraday loss wl.** A day with no trade has wl = 0. OPTIMISTIC: wl = max(-P&L, 0). PESSIMISTIC (traded
days): wl = max(literal touch, -P&L), where the literal touch is c x (sp + TICK_PTS) x V (futures) or
risk$ x (1 + cost_R + tick_R) (CFD). The touch is never multiplied by a cost-stress multiplier.

**Daily-loss limit.** If the stage's dll_mode is not DLL_NONE and wl >= dll: DLL_FAIL -> the phase fails / the
funded account is lost; DLL_PAUSE -> that day's P&L = -dll and wl = dll (flat for the day).

**Max-loss limit.** If B - wl <= floor (ties breach) -> the phase fails / the funded account is lost.

**Floor by drawdown mode** (recomputed at the end of each day): DD_STATIC: S0 - dd. DD_TRAIL: H - dd.
DD_TRAIL_LOCK_AT: min(H - dd, S0 + lock_offset) (evaluation phases use lock offset 0). DD_TRAIL_LOCK_AFTER_PAYOUT:
H - dd until the first payout, then S0 for good.

## Day order
size -> P&L (funded daily_profit_cap clips) -> wl -> daily-loss check -> max-loss check (B - wl <= floor) ->
B += P&L -> day statistics (trading day if a trade was taken; best day; positive-day sum; cycle stats) -> end of day:
H = max(H, B); floor update; evaluation pass check OR funded payout check; phase / funded caps.

**Evaluation.** A phase starts with B = H = S0 and floor S0 - dd. Pass when profit = B - S0 >= target and trading
days >= min_days, plus consistency: CONS_PROFIT -> best day <= cons x profit; CONS_POSITIVE_DAYS -> best day <=
cons x the sum of positive days. A pass starts the next phase, or the funded account, from the next session. If, at
the end of a day, the phase has used cap_sessions sessions and has not passed -> outcome = phase.cap_label, stop.

**Funded.** Starts with B = H = S0. The contract limit for a day is cap_high_micro if (start-of-day)
B >= S0 + tier_extra, else cap_low_micro. A payout is checked once at the end of each day: the cycle needs
>= period sessions, >= need_days days with P&L >= day_threshold, >= need_trading_days trading days, consistency
where set (cycle profit > 0 and best day <= cons x cycle profit, or the positive-day sum in place of cycle profit
when cons_positive_days; only while payouts already made < cons_until_payout), and, after the first payout, cycle
P&L >= net_since_last_min. Amount = min(pct_of_profit x (B - S0), B - S0 - buffer, cap_amount, ladder[i],
lifetime cap left); the payout happens if amount >= min_amount. After a payout: B -= amount;
DD_TRAIL_LOCK_AFTER_PAYOUT floor = S0 permanently; hwm_drop_on_payout -> H -= amount; recompute the floor from H by
mode; reset cycle statistics; the cycle session count restarts at 0 (the next session is cycle session 1).
Payout cap reached (max_payouts, or lifetime cap fully used) -> "completed", stop at that day. After the end-of-day
payout step, if funded_sessions == FUNDED_SESSIONS -> "survived".

**Censoring.** When the next session to read is -1: in the FUNDED stage, stop immediately (that session is not
consumed), `funded_end = "censored"`, `funded_sessions` = funded sessions actually consumed. In the EVALUATION
(cannot happen when the path is long enough, but defined): stop, `outcome = "still_running"`.

## Output dict (all keys always present)
- `outcome`: "pass" | "fail_dd" | "fail_dll" | "still_running" | "expired"   (evaluation result; "pass" = all phases passed)
- `eval_sessions` int: path sessions consumed by the evaluation (all phases), including the passing / failing / last day.
- `phases_passed` int.
- `funded_end`: "" (no pass) | "survived" (FUNDED_SESSIONS funded sessions) | "lost" | "completed" (payout cap
  reached) | "censored" (data ran out)
- `funded_sessions` int: funded sessions consumed (0 if no pass), including the day the account was lost / completed.
- `n_payouts` int, `gross_paid` float (sum of amounts withdrawn, before split).
- `first_payout_session` int: funded sessions elapsed at the first payout (1-based), or -1.
- `traded_sessions` int: path sessions (eval + funded) whose input has a trade.
- `zero_size` int (futures: c == 0), `cap_bound` int (futures: c reduced to the limit), `lev_bound` int (CFD),
  `dll_hits` int (days with wl >= daily limit, any mode; counted only when the stage has a daily limit).
