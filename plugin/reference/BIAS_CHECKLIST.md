# BIAS CHECKLIST

Everything that protects you from **fooling yourself**, in plain English.
Fill in this table in every `findings.md`: item, status (pass / fail / open /
n/a), and the file or number that is the evidence.

## 1. Lookahead: did the strategy peek at the future?

| # | Check | How we check it |
|---|---|---|
| L1 | The signal returns the shape the engine expects for its entry type | the engine refuses otherwise; note it if it refused |
| L2 | Every input is labelled "known the day before" or "known today, before the entry bar", with the reason | written in `signal.py`'s docstring, like `chiruta/examples/orb_demo/signal.py` |
| L3 | **The lookahead audit passes on real parameters** | `lab.py run <idea> lookahead --variant <v>`: it scrambles and cuts the future bars and checks the signal doesn't change |
| L4 | The signal has no memory between calls (no caching, no globals) | read the code; the audit cannot catch a memoizing signal |
| L5 | Feature hooks only use earlier rows | compute on a truncated history and compare the overlapping rows (`chiruta.guards.planted.truncation_check`); they must be identical |
| L6 | No statistic used for a decision was computed using holdout rows | quantiles, thresholds and z-scores come from the study period only |
| L7 | Warm-up is honest: indicators are blank until they have enough history, and those days are no-trade and disclosed | first trade date vs `start`, stated in findings |

## 2. Sample size, display and overfitting: is the number real?

| # | Check | Rule |
|---|---|---|
| N1 | Every performance claim states its trade count in the same sentence or table | always |
| N2 | Any bucket with fewer than 20 trades is flagged "thin" | e.g. day-of-week, volatility quintiles |
| N3 | Deciles (or finer) with fewer than 10 trades aren't shown without a thin flag | |
| N4 | A holdout conclusion needs the minimum trade count the `oos` verdicts state | `lab.py holdout` prints it |
| N5 | Long vs short comparisons state the smaller side's n | |
| N6 | Extreme buckets (top/bottom quintile or decile) show counts next to means | |
| N7 | A failed or missing test is shown as failed or missing, never quietly dropped or presented as a pass | |
| N8 | Every claim in the prose matches the number it cites | re-read findings against the result JSONs |
| N9 | Costs are stated wherever results are shown | per side, and a cost-stress run (`sensitivity`, or `CostModel.scaled(k)`) |
| N10 | **Parameters are justified beyond "they backtested best"** | say where each value came from; if it was searched: `param_sweep` + `dsr_pbo` + `spa_rc` + `walk_forward` |
| N11 | The number of variants tried is counted and disclosed | keep a running tally in findings; it feeds the deflated Sharpe |
| N12 | The holdout was looked at how many times, and was anything tuned after a look? | from `holdout_log.md` |

### The standard battery (run once a candidate looks interesting)

`python lab.py run <idea> backtest lookahead sensitivity sharpe_ci permutation_test walk_forward param_sweep dsr_pbo --variant <v> --label "battery"`

- **lookahead**: did it peek at the future? (L3)
- **sensitivity**: does it survive small parameter nudges and higher costs?
- **sharpe_ci**: the range the "true" Sharpe plausibly sits in. If it
  includes 0, we can't tell it apart from luck.
- **permutation_test**: are the drawdowns unusual compared with the same
  trades in random order?
- **walk_forward**: re-tune on rolling windows and test on the next window.
- **param_sweep + dsr_pbo**: after trying many settings, how much of the best
  result is "best of N" luck? (DSR = deflated Sharpe; PBO = probability the
  backtest is overfit.)
- **cpcv / spa_rc**: heavier versions of the same overfitting question.

Beyond the battery: `chiruta.robustness` (decay, breaks, kill bands) and
`chiruta.book` (combining strategies) — see TOOLKIT.md §4.

## 3. Drift: the extra tests each kind of drift requires

A drifted result is labelled **"drifted — not yet cleared"** until every test
in its row passes and is recorded in `drift_log.md`.

| Drift kind | Example | Extra tests required before we believe it |
|---|---|---|
| **D-SIG** new signal logic in `signal.py` (still runs on the frozen engine) | a new indicator, a new filter | L2 labels for each new input · L3 `lookahead` · L4 purity read · L5 truncation test if it uses a hook · a hand-check of the indicator on 3 dates against a manual calculation |
| **D-EXIT** an exit the engine can't model | trailing stop, exit on a signal, time stop inside the day | a separate scratch simulator **plus** a reconciliation: with the new exit switched off, the scratch simulator must reproduce `backtest`'s trades and P&L exactly. Then: no exit decision uses the bar it fills on; intrabar order (stop vs target in the same bar) is stated and is pessimistic |
| **D-ANALYSIS** analysis written from scratch in pandas | a custom regime study, an event study | `.shift()` shown for every feature; quantile edges computed from the study period only; one deliberately-broken version (the feature shifted one day into the future, `chiruta.guards.planted.leak_future`) that must look *better*, which proves the test can detect lookahead; n per bucket |
| **D-COST** a different cost or fill model | per-bar spread, partial fills | results at 1× and 2× of the new cost; state which side of the spread fills |
| **D-DATA** a new data source or bar size | a vendor CSV | count missing bars and duplicate timestamps; check the session hours and timezone; compare overlapping days with an existing source if there is one; disclose survivorship |
| **D-METRIC** a hand-written performance number | a custom Sharpe | recompute one known result with it and match `chiruta.engine.metrics` exactly; otherwise use `chiruta.engine.metrics` |
| **D-MULTI** many variants searched | grid search over 50 combos | `param_sweep` + `dsr_pbo` (+ `spa_rc`); report the deflated number next to the raw one |

## 4. Red flags: stop and look for a bug

- Sharpe above ~2 on daily data, a win rate above ~70% with a symmetric stop
  and target, or a very smooth equity curve. Assume a bug first.
- The result vanishes at 2× costs.
- One year or one month makes most of the money (`chiruta.robustness.edge`).
- The holdout is much *better* than the study period. That can also mean a bug.
- `lab.py` printed **FENCE BREACH**.
- A placebo (coin-flip signal on zero-edge data) shows an "edge": the
  pipeline is broken. Note: a coin flip is NOT a placebo on trending data —
  stops can harvest a trend through the asymmetric payoff.
