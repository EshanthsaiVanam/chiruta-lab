# TOOLKIT — data, templates, tests, and what the engine can express

## 1. Data (`python lab.py data` lists what you have)

Chiruta ships **no market data**. Bring your own:

| Source | Bars | How to run | Notes |
|---|---|---|---|
| Your CSV | 1-minute (+ daily aggregated from it) | `--provider csv --csv data/MYSYM_1min.csv [--csv-tz UTC]` | `timestamp,open,high,low,close,volume[,spread]`; see `chiruta/data/csv_source.py` |
| Alpaca | 1-minute + daily | `--provider alpaca` (default) | keys in `.env` (see `.env.example`); subject to Alpaca's terms |
| Yahoo daily | daily only | `chiruta.data.yahoo.fetch_daily(...)` in scratch code | unofficial endpoint; for daily studies only |
| CBOE VIX | daily | read automatically by `vix` / `variance_premium` | public CBOE history CSV |
| Synthetic | 1-minute | `--provider synthetic --seed N` | seeded random walk, for tests |
| Your DataFrame | 1-minute | `chiruta.data.frame_provider.FrameProvider` in scratch code | e.g. planted data |

Notes that matter:
- A CSV feed of **bid-quoted CFD prices** must be run with `--bid-quoted` and
  the strategy must declare `engine.spread_model` (`bid_ask` charges the
  recorded spread; `bid_only` is cost-free and must be declared on purpose).
- Session hours default to the US cash session (09:30–15:59 ET). Other
  sessions need a session-hours decision and the D-DATA tests first.
- The bar cache under `data/cache/` is read-only during runs unless
  `--allow-fetch` is given; `--idea-cache` uses a writable per-idea cache.

## 2. Templates and starting points

| Start from | What it is | Command |
|---|---|---|
| `orb_demo` (built in: `chiruta/examples/orb_demo`) | opening-range breakout, next-bar-open entry (a rejected idea, kept as a template) | `python lab.py new <n> --from orb_demo` |
| `chiruta/guards/planted_signals/` | a coin-flip placebo and a planted lookahead cheat | copy into a variant to test your pipeline |

`lab.py new --from` copies `strategy.yaml` and `signal.py` into
`variants/base/` and rewrites two fields: `signal_ref` (to the copy) and
`spec.name` (to the variant name). Neither changes any number.

## 3. What the frozen engine can express (anything else is drift D-EXIT / D-SIG)

The engine makes **one decision per day** after the first `setup_bars` bars:

- **Entry**: `next_bar_open` (market order at the open of the bar after the
  setup window) or `stop_trigger` (a stop order at a price level; the first
  bar that touches it fills).
- **Stop**: a fixed price set at entry. Fills `exact` at the level, or
  `gap_aware` (at the worse of level vs open if price gaps through).
- **Target**: optional, as an R-multiple (`target_R`); if a bar hits both
  stop and target, the stop wins.
- **Exit**: end of day by default. `hold_overnight: true` +
  `max_hold_sessions: N` holds for up to N sessions.
- **Sizing**: `risk` (fraction of the account risked per trade), `max_Lev`,
  `AUM_0`. Costs: commission/slippage per share; `spread_model` for CFDs.
- **Extras**: `max_trades_per_day`, `partials`, `pending_orders`.
- **Inputs a signal may see**: today's setup bars, plus prior-day features
  (prior close, ATR, anything from a `daily_features` hook, which only sees
  prior days).

**Not expressible without drift:** trailing stops, exits triggered by a
signal, decisions made mid-session after the setup window, several
instruments in one strategy, and entries that depend on bars after the setup
window. These need a scratch simulator **reconciled against the engine**
(BIAS_CHECKLIST §3, D-EXIT).

## 4. Tests and analyses (`python lab.py caps` prints every capability)

| Group | Where | Plain English |
|---|---|---|
| Core | `backtest` | the study-period backtest: equity curve, daily CSV, Sharpe, n trades |
| Bias / overfitting | `lookahead`, `sensitivity`, `sharpe_ci`, `permutation_test`, `walk_forward`, `param_sweep`, `dsr_pbo`, `spa_rc`, `cpcv`, `drawdown` | see BIAS_CHECKLIST §2 |
| "When does it work?" | `distribution`, `long_short`, `seasonality`, `turn_of_month`, `event_days`, `streaks`, `trend`, `volatility`, `vix`, `volume`, `relative_volume`, `signal_size`, `gap_class`, `day_type`, `vol_regime` | split trades by a condition and compare. **Watch the n per bucket** |
| Market structure | `realized_vol`, `range_vol`, `har_rv`, `jump_risk`, `session_decomp`, `intraday_momentum`, `variance_premium`, `amihud`, `vwap`, `volume_profile`, `volume_climax`, `spread_proxies`, `spread_tod`, `slippage` | properties of the instrument itself |
| Risk | `montecarlo`, `var_cvar`, `ruin_kelly` | how bad can it get |
| Data checks | `cache_completeness`, `setup_contiguity` | is the data whole? (verdict IDs: [CHECK_IDS.md](CHECK_IDS.md)) |
| Statistics | `chiruta.stats.inference`, `chiruta.stats.sharpe`, `chiruta.stats.effective_n` | HAC/HC3 t, Holm, block bootstrap, PSR/DSR, effective number of trials, SPA |
| Decay & kill bands | `chiruta.robustness.*` | yearly/rolling edge, Chow / sup-Wald / Bai–Perron breaks, decay-shape fit + floor test, KS / binomial / runs / drawdown-vs-bootstrap, Bayesian shrinkage, OOS haircut, kill bands + their calibration, power of "no decay" claims |
| Books | `chiruta.book.*` | worst-point sizing, equal-risk / handcrafted / ERC weights, group and open-risk caps, correlation on bad days, leave-one-out, drawdown overlap, book DSR, multi-account co-failure, EV sizing sweep |
| Prop firms | `chiruta.propfirm` | evaluation + funded-stage simulator, rules sourced from public pages (verify before use) |
| Costs | `chiruta.costs` | spread / commission / slippage / tick / swap framework (your numbers) |
| Guards | `chiruta.guards.*` | planted edge / placebo / lookahead generators, write fence, export freeze, snapshot fingerprinting, holdout cut and look log |
| **Refused** | `oos` | belongs to locked strategies; use `lab.py holdout` |

## 5. Commands

```
python lab.py data                                    # what data exists
python lab.py caps                                    # every runnable capability
python lab.py new <idea> [--from orb_demo]   # start an idea (variant "base")
python lab.py variant <idea> <new> --from <v> --note "<exact change>"   # a new try
python lab.py run <idea> backtest --variant <v> --label "<plan card title>"
python lab.py holdout <idea> --variant <v>            # the one look at held-back data
python lab.py script <idea> scratch/<file>.py         # custom (drift) code, filed as a run
python lab.py index                                   # rebuild every INDEX.md
```

Outputs: `projects/<idea>/runs/NN_<label>/` holds `run.md` (plain summary),
`run.json`, and the raw outputs under `<variant>/<capability>/<timestamp>/`.

## 6. What lab.py guarantees

- **Refused before anything runs:** the `oos` capability; projects outside
  `research/projects/`; a `signal_ref` pointing outside the variant; a
  `spec.name` that isn't a plain name; a second holdout look without `--again`.
- **The bar cache is read-only** unless `--allow-fetch` is given.
- **Checked after every run:** protected files (by default `data/cache/`; add
  globs with `CHIRUTA_PROTECT`) are fingerprinted before and after. Any change
  prints **FENCE BREACH**. This *detects* damage; it doesn't prevent it.
- The engine refuses to run if its source no longer matches
  `chiruta/engine/ENGINE_SHA256` (re-pin deliberately with
  `chiruta.engine.guards.pin_engine_hash()` after reviewing the diff).
- **The holdout's first day is evaluated:** the engine never trades the first
  day of the frame it is given, so `lab holdout` hands it one warm-up day (the
  last study-period day, which carries no trade). `summary.json` records it as
  `holdout_warm_up_day`.
- **Reads are audited** in `lab run` and `lab script`: data files the run opens
  are listed in run.json (`reads`) and run.md. Opening another idea's files, or
  this idea's `holdout/` folder, is refused. `lab.script_context()` drops rows
  on or after `dates.is_end` and records how many (`holdout_sealed`). This sees
  the Python process only, not subprocesses or C extensions that skip Python's
  audit events.
- **Trial counts are pinned:** when the idea keeps a trial log
  (`<idea>/trial_log/`), run.json records its head (`trial_log_head`, plus
  `trial_log_head_end` if the run appended). Quote a trial count with that pin;
  `chiruta.stats.trial_log.count_at` reproduces it.
