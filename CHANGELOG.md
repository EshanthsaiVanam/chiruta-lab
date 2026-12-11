# Changelog

## v0.1.2 — correctness and fencing fixes

- **Holdout and OOS now evaluate their first day.** The engine never trades
  the first day of the frame it is given (`for t in range(1, len(days))`: row 0
  seeds the account). Walk-forward already ran each window from one warm-up
  day; `lab holdout` and the `oos` capability did not, so their first day was
  an untraded seed while still counted in `holdout_n_days` / `oos_n_days`. Both
  now run from one warm-up day (the last study-period day, no trade), report
  `*_warm_up_day` and `*_first_day_evaluated`, and count only window days.
  Holdout and OOS figures can change by one day of P&L. `results.csv` keeps the
  seed row, dated the warm-up day, so returns taken from its AUM column cover
  every window day.
- **`lab run` and `lab script` audit reads and keep the holdout sealed.** Data
  files a run opens are listed in run.json (`reads`) and run.md; opening another
  idea's files or this idea's `holdout/` folder is refused. `lab.script_context()`
  drops rows on or after `dates.is_end` and records the count
  (`holdout_sealed`). New module `chiruta.guards.reads`; Python-process only.
- **Breaking: an undeclared swap rate is an error, not zero.**
  `CostModel.swap_long_bp` and `swap_short_bp` now default to `None` (not
  declared), and `trade_costs` raises for a trade held over a rollover whose
  side has no declared rate, instead of charging zero. Intraday trades are
  unaffected. **Migration:** set both rates from your broker's swap schedule,
  or pass `swap_long_bp=0.0, swap_short_bp=0.0` to keep the old behaviour.
- **Trial counts can be pinned.** `trial_log.rows_at`, `count_at` and
  `parse_pin`, and `count --at N_BYTES:SHA256` on the CLI, read the log as it
  was at a `head()` pin and refuse a pinned prefix that was edited. `lab run`
  and `lab script` record the idea's trial-log head in run.json.
- **Sweep EV is labelled descriptive.** `ev_sweep` tables carry
  `attrs["ev_kind"] == "descriptive"` and a note, plus an optional
  `selected_on` column; `cell_stats(..., label=...)` passes a label through.
- **Backtests say what `pnl_R` contains.** New metric `cost_scope_note`: the
  engine charges no slippage or market impact, and under `bid_only` no spread.
- **Regression test for refundable evaluation fees.** No behaviour change.
- **Engine: spreads of zero or less are counted; ENGINE_SHA256 re-pinned.**
  Under `spread_model: bid_ask`, new diagnostics
  `trades_filled_at_nonpositive_spread` and
  `entry_scans_over_nonpositive_spread` count crossing-leg fills and buy-entry
  scans on bars that record a spread of zero or less (before, such a fill looked
  like a priced one). No fill or P&L changes. The `slippage` capability reports
  the fill count. The engine hash was re-pinned for this change alone, after
  review: diagnostics added in `chiruta/engine/execution.py`
  (`d4fbe344…` → `767b0d53…`). Runs record the new `engine_sha`.

## v0.1.1 — PyPI package

- Installable from PyPI as `chiruta-lab`, with a `chiruta` command (same as
  `python lab.py`): `chiruta demo`, `chiruta example-csv`,
  `chiruta new <idea> --from orb_demo`.
- The project templates and the ORB demo now ship inside the package
  (`chiruta/templates/project`, `chiruta/examples/orb_demo`); the clone paths
  `examples/orb_demo/run_demo.py` and `examples/make_example_csv.py` still work.
- Release workflow publishes to PyPI through trusted publishing on a GitHub
  release. Package dependencies use compatible ranges; `requirements.txt`
  keeps exact pins for reproducible runs.

## v0.1.0 — first public release

- `/ChirutaVS` Claude Code command and `lab.py` research CLI: interview,
  plan cards, variants, counted holdout look, auto-generated indexes.
- Hash-pinned intraday backtest engine (next-bar-open and stop-trigger
  entries, gap-aware stops, overnight holds, spread models).
- 49 analysis capabilities: bias battery (lookahead audit, sensitivity,
  Sharpe CI, permutation, walk-forward, parameter sweep, deflated Sharpe /
  PBO, SPA / Reality Check, CPCV), conditional splits, market-structure
  measures, risk and portfolio views.
- Statistics: HAC / HC3 / Holm / stationary bootstrap (matched to
  statsmodels), probabilistic and deflated Sharpe, effective number of
  trials, hash-chained trial log.
- Robustness: edge over time, structural breaks, decay-shape fit, consistency
  tests, shrinkage, out-of-sample haircut, kill bands with calibration, power.
- Book construction: worst-point sizing, equal-risk / handcrafted / ERC
  weights, caps, book diagnostics, multi-account co-failure, EV sweep.
- Guards: planted edge, placebo and lookahead-cheat generators, write fence,
  export freezing, snapshot fingerprinting, holdout guard.
- Prop-firm simulator with rules sourced from public pages (verify before
  use), cost framework, data adapters (CSV, Alpaca, Yahoo daily, CBOE VIX).
- End-to-end demo on synthetic data; 1,100+ tests; CI on Ubuntu and Windows,
  Python 3.11–3.13.
