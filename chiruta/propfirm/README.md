# propfirm: prop-firm challenge simulator

Given a daily trade table (one row per historical session: traded or not, R multiple, stop exit, stop distance)
and a prop-firm plan, the engine resamples paths of sessions and plays each path through the plan's evaluation
phases and then its funded stage. Per path it reports pass / fail / expiry, sessions used, payouts and fees;
`run.cell_stats` turns many paths into pass rates, cost per funded account and expected value per attempt.

| File | Role |
|------|------|
| `rules.py` | Plan data (targets, drawdowns, daily limits, consistency, payout rules, fees) and the user settings |
| `sim.py` | Fast simulator (numba), many paths at once |
| `ref.py` | Independent plain-Python reference simulator, one path at a time |
| `run.py` | Summary statistics for one simulated cell |
| `INTERFACE.md` | The rules both simulators implement, inputs and outputs |

## Rules are sourced, and you must verify them
Every rule value in `rules.py` was read from the firm's own public page; the URL and the access date
(`rules.ACCESSED`) are stored beside it (`rules.sources(spec)`). Firms change their rules often: **verify before
use**. A value the public page did not state is tagged UNVERIFIED and stored as None; a plan that needs an
UNVERIFIED field **refuses to build** (`UnverifiedRuleError`) until you supply the value yourself:

```python
from chiruta.propfirm import rules as R
spec = next(s for s in R.plan_specs() if s["name"] == "...")
R.unverified_fields(spec)                       # what you still have to supply
plan = R.build_plan(spec, overrides={"fees.price_once": ...})   # tagged USER-SUPPLIED
```

## User settings
These are your own numbers, not firm rules, and start unset (the simulator refuses until they are set):
- `rules.COMM_RT[firm]["mini" | "micro"]`: commission per contract, round trip, from your own account statement.
- `rules.CFD_TICK_PTS`: the price step of the CFD you trade, in index points.

## Two simulators that must agree
`sim.py` (fast) and `ref.py` (written from `INTERFACE.md` without reading `sim.py`) must return identical output
for identical inputs. `tests/propfirm/test_prop_engine.py` checks this field by field on synthetic paths for every
plan it can build (arbitrary test values stand in for UNVERIFIED fields), both futures units and both bounds;
change one simulator and the test fails until the other matches.

## Known limitations
- **Closed-balance checks only.** Limits are checked once per session against the start-of-day balance and a
  modelled worst intraday loss `wl`, not against tick-by-tick equity.
- **Daily loss is a lower bound.** Under the optimistic bound the day's loss is measured on closed P&L, so the
  true intraday drawdown can be larger; the pessimistic bound (`pess=True`) charges a full stop touch instead.
- **Swap / overnight financing is not modelled.** Fold it into the input `R` (or `cost_R`) yourself.
- One trade per session; the input P&L, costs and haircuts are the caller's responsibility.
