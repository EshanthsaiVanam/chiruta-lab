# Changelog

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
