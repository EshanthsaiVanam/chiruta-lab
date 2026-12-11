# Chiruta

[![tests](https://github.com/EshanthsaiVanam/chiruta-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/EshanthsaiVanam/chiruta-lab/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)

![chiruta demo: the gates pass, a planted lookahead cheat is caught, the holdout is looked at once, and a second look is refused](docs/demo.gif)

**Chiruta is a Claude Code workflow plus the infrastructure that enforces an
honest quant research process.** You bring an idea and your own data; a
research assistant (`/ChirutaVS`) interviews you until every rule is exact,
writes a plan before every run, waits for your "go", and reports every number
next to its sample size. Underneath, a hash-pinned backtest engine, a bias
battery, planted-fault tests, luck corrections and decay monitors make the
honest path the easy one. **Chiruta is not a strategy, contains no strategy
with an edge, and makes no performance claims.**

---

## Contents
- [Why it exists](#why-it-exists)
- [Quickstart](#quickstart)
- [Using it with Claude Code](#using-it-with-claude-code)
- [Worked example: a new study from the template to a verdict](#worked-example-a-new-study-from-the-template-to-a-verdict)
- [Bring your own data](#bring-your-own-data)
- [The workflow, step by step](#the-workflow-step-by-step)
- [Feature reference](#feature-reference)
- [Prop-firm module](#prop-firm-module)
- [Project layout](#project-layout)
- [FAQ and troubleshooting](#faq-and-troubleshooting)
- [Citing](#citing) · [Contributing](#contributing) · [License](#license) · [Disclaimer](#disclaimer)

---

## Why it exists

Most backtests that look good are wrong in one of a handful of ways. Chiruta
blocks each one with a mechanism, not a guideline:

| Problem | What goes wrong | How Chiruta enforces against it |
|---|---|---|
| **Lookahead** | the signal uses information it could not have had | the engine only shows a signal its setup bars and prior-day features; the `lookahead` capability scrambles and truncates future bars and fails any signal whose output moves; a planted cheat (`chiruta/guards/planted_signals/peek_last_setup_close.py`) proves the audit can fail; `truncation_check` does the same for hand-written features |
| **Overfitting** | parameters tuned until the backtest looks good | `param_sweep`, `walk_forward`, `cpcv`, `dsr_pbo` (deflated Sharpe + probability of backtest overfitting), `spa_rc` (Hansen SPA / White Reality Check); every change is a new, counted variant |
| **Data mining** | the best of many tries looks good by luck alone | an append-only, hash-chained trial log (`chiruta.stats.trial_log`); effective number of independent trials and the deflated Sharpe (`chiruta.stats.effective_n`, `chiruta.stats.sharpe`); Holm correction |
| **Unrealistic costs** | a strategy that only works when trading is free | a cost framework (`chiruta.costs`) with spread, commission, slippage, adverse tick rounding and overnight swap; cost-stress runs (`sensitivity`, `CostModel.scaled(k)`); bid-quoted CFD data is refused unless a spread model is declared |
| **Peeking at the holdout** | the "out-of-sample" data has already shaped the strategy | the holdout is cut off during the study (`chiruta.guards.holdout`); `lab.py holdout` is the one sanctioned look, every look is logged, and a second look is refused without a written reason |
| **Moving the goalposts** | rules and pass criteria change after results arrive | the brief and kill/keep criteria are written before any result and frozen with SHA-256 (`chiruta.guards.export.freeze_export`); the engine itself is hash-pinned |
| **Silent breakage** | a check that can never fail | every guard ships with a planted case: plant an edge and it must be found, plant a cheat and it must be caught, plant nothing and it must stay quiet at its stated false-positive rate |

---

## Quickstart

Requires Python 3.11–3.13.

### Option A: install from PyPI (fastest)

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install chiruta-lab
chiruta demo
```

**Windows (PowerShell)**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install chiruta-lab
chiruta demo
```

`chiruta` is the same CLI as `python lab.py` in a clone:
`chiruta new my_idea --from orb_demo`, `chiruta run …`, `chiruta holdout …`,
`chiruta example-csv`. For exact, reproducible dependency versions, use the
clone path below with `requirements.txt`.

### Option B: clone the repository (tests, docs, Claude Code command)

Requires git as well.

**macOS / Linux**
```bash
git clone https://github.com/EshanthsaiVanam/chiruta-lab.git
cd chiruta-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/gate.py
python examples/orb_demo/run_demo.py
```

**Windows (PowerShell)**
```powershell
git clone https://github.com/EshanthsaiVanam/chiruta-lab.git
cd chiruta-lab
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python scripts/gate.py
python examples/orb_demo/run_demo.py
```
If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled"),
run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that
window first; it lasts only for that window.

`scripts/gate.py` checks the engine pin and runs the test suite (about 5
minutes). It ends with:

```
[gate] engine pin: PASS (1s)
[gate] pytest tests -m not e2e: PASS (...)
```

`run_demo.py` runs the whole workflow offline on seeded synthetic data (no
edge planted) in about a minute. Real output:

```
[1] data: seeded synthetic minute bars, no planted edge
    170,040 bars, 436 sessions -> DEMO_1min.csv

[2] prereg: rules and criteria written before any result

[3] freeze: SHA-256 manifest over the pre-registration
    research\projects\orb_demo\prereg/MANIFEST.sha256 written; FROZEN.txt present

[4] reproduce: two backtests of the frozen spec must agree exactly
    PASS: final AUM 26383.02 both times, n = 260 trades

[5] cheat: a planted lookahead signal must fail the audit
    PASS: cheat -> fail, real signal -> pass

[6] placebo: a coin-flip side on the same zero-edge data
    PASS: placebo mean -0.024 R, HAC t -0.25 (n = 260)

[7] holdout: one look; a second look without a reason is refused
    look #1 done; look #2 refused as it should be

[8] report
# Findings: orb_demo (synthetic data, RESEARCH-GRADE, not a performance claim)

## Bottom line
Verdict: **dead**. On zero-edge synthetic data the opening-range breakout
shows no edge, which is the right answer.
...
| Study-period mean R per trade (HAC t) | +0.042 (+0.33) | 260 trades |
| Holdout Sharpe (daily) | 1.6413 | 129 trades |
| Placebo mean R per trade (HAC t) | -0.024 (-0.25) | 260 trades |
```

Note the holdout Sharpe of 1.64 on data with no edge: a few months and ~100
trades of holdout is mostly luck. The verdict comes from the pre-registered
rule, not from whichever number looks best.

---

## Using it with Claude Code

1. Open the cloned folder in Claude Code (terminal `claude`, or the VS Code /
   JetBrains extension). `CLAUDE.md` and `.claude/commands/ChirutaVS.md` are
   picked up automatically.

   **Or install the plugin** in any project where `chiruta-lab` is installed:
   ```
   claude plugin marketplace add EshanthsaiVanam/chiruta-lab
   claude plugin install chiruta@chiruta-lab
   ```
   The command is then `/chiruta:ChirutaVS` (see [plugin/README.md](plugin/README.md)).
2. Type `/ChirutaVS` followed by your idea in plain English, for example:
   `/ChirutaVS does an opening-range breakout still pay after realistic costs on my data?`
3. A session then goes like this:
   - The assistant reads `docs/PROTOCOL.md`, `docs/BIAS_CHECKLIST.md`,
     `docs/TOOLKIT.md` and `docs/STANDING_RULES.md`, lists your ideas in
     progress (`python lab.py index`) and the data you have (`python lab.py data`).
   - **Interview.** It asks 3–4 questions at a time, each with a suggested
     default, until every rule is exact: which bar, which price, which clock
     time, `>` vs `>=`, what happens on ties and half-days, costs per side,
     kill and keep criteria. Vague answers get concrete numbered options.
   - **Plan card.** Before every run it shows the exact command, variant,
     dates, bias checks and "what would change our mind", and waits for "go".
   - **Run and report.** Bottom line in plain English, every number with its
     trade count, what could be fooling us, recommended next step.
   - **Drift.** Anything the engine can't express (a trailing stop, a custom
     indicator) is logged in `drift_log.md` and labelled "drifted — not yet
     cleared" until its extra tests pass.
   - **Holdout once, then a verdict:** dead / keep digging / candidate.
4. Everything it writes lives under `research/` (gitignored), so your ideas
   and results stay on your machine.

---

## Worked example: a new study from the template to a verdict

This is what the assistant runs for you, shown as plain commands so you can
also drive it by hand. It uses the example CSV (synthetic, no edge). Run from
the repository root with the virtual environment active.

```bash
# 1. data: write an example CSV in the adapter's format
python examples/make_example_csv.py

# 2. a new idea, starting from the opening-range template
python lab.py new orb_study --from orb_demo
python lab.py data

# 3. (interview) fill in research/projects/orb_study/brief.md:
#    rules exactly as coded + kill/keep criteria, BEFORE any result

# 4. study-period backtest plus the first bias checks, in one run folder
python lab.py run orb_study backtest lookahead sharpe_ci permutation_test --variant base --label "battery" --provider csv --csv data/DEMO_1min.csv

# 5. a change is a NEW variant, never an edit of one that has runs
python lab.py variant orb_study or10 --from base --note "opening range of 10 bars instead of 5"
#    now edit research/projects/orb_study/variants/or10/strategy.yaml:
#    set  or_candles: 10  (under spec.params)  and  setup_bars: 10  (under engine)
python lab.py run orb_study backtest --variant or10 --label "or10 backtest" --provider csv --csv data/DEMO_1min.csv

# 6. the one look at the held-back period (a second look is refused)
python lab.py holdout orb_study --variant base --provider csv --csv data/DEMO_1min.csv

# 7. the index: every idea, its runs and holdout looks
python lab.py index
```

What you should see:
- step 4: `== backtest on base: pass`, `sharpe -1.22…`, `n_trades 260`, and
  `verdict PL05: pass` from the lookahead audit;
- step 6: `holdout_n_trades 129`, `R29_min_trades pass`; running it again
  prints `REFUSED: this idea's holdout was already looked at 1x. Another look
  needs --again "<reason>" …`;
- step 7: `research/INDEX.md` lists `orb_study` with 2 variants, 2 runs, 1
  holdout look.

Verdict for this example: **dead**. The study-period Sharpe is negative over
260 trades, so the pre-registered keep rule (HAC t ≥ 3) fails before the
holdout matters. That is the correct answer on data with no edge.

---

## Bring your own data

Chiruta ships **no market data**: vendor data is rarely redistributable.

### Your own CSV (any vendor you are licensed for)
Put the file under `data/` (gitignored) and pass `--provider csv --csv <file>`.

| Column | Required | Meaning |
|---|---|---|
| `timestamp` | yes | the bar's OPEN time. ISO 8601. With an offset or `Z` it is converted from that; without one it is read in `--csv-tz` (default `UTC`) |
| `open`, `high`, `low`, `close` | yes | prices |
| `volume` | yes | integer volume (or tick count) |
| `spread` | no | full bid-ask spread in units of 0.1 price points; `0` means "not recorded" (missing), never "free" |

Example: the first rows of `data/DEMO_1min.csv` as written by
`python examples/make_example_csv.py`:
```
timestamp,open,high,low,close,volume
2021-11-01T13:30:00Z,100.00049206255362,100.02859290936756,99.9903176427751,100.01841848958904,46285
2021-11-01T13:31:00Z,100.01841848958904,100.05741712941773,99.9629699018186,100.00196854164729,23480
```
Then run any study on it with `--provider csv --csv data/DEMO_1min.csv`.
Bars are converted to US/Eastern, kept between 09:30 and 15:59, and a day
whose last bar is not 15:59 is dropped as incomplete. For a bid-quoted CFD
feed add `--bid-quoted` and declare `engine.spread_model` in the strategy.

### Alpaca
```bash
cp .env.example .env        # Windows: copy .env.example .env
# edit .env:
#   ALPACA_API_KEY_ID=...
#   ALPACA_API_SECRET_KEY=...
python lab.py run <idea> backtest --provider alpaca
```
Downloads go into `data/cache/`, which runs treat as read-only unless you
add `--allow-fetch`. `.env` is gitignored; never commit keys.

### Yahoo daily (free, unofficial)
```python
from chiruta.data.yahoo import fetch_daily
df = fetch_daily("SPY", "2015-01-01", "2024-01-01", adjusted=True)
```
Daily bars only. The endpoint is undocumented and its terms apply to you;
use it for daily studies and cross-checks.

### Synthetic
`--provider synthetic --seed N` for offline tests, or
`chiruta.guards.planted.synthetic_minute_bars(...)` with
`chiruta.data.frame_provider.FrameProvider` in your own scripts.

---

## The workflow, step by step

| # | Step | What happens | Enforced by |
|---|---|---|---|
| 1 | **Idea** | the economic story: why it should pay, who is on the other side | `/ChirutaVS` interview, `brief.md` |
| 2 | **Venue fit** | can it be traded where you trade, at your costs and hours? | `lab.py data`, `chiruta.costs`, `chiruta.propfirm` |
| 3 | **Brief** | every rule pinned to exact wording; kill/keep criteria written first | `chiruta/templates/project/brief.md`, PROTOCOL §1a |
| 4 | **Pre-register + hash** | brief, spec and signal frozen before any result | `chiruta.guards.export.freeze_export`, engine pin `chiruta/engine/ENGINE_SHA256` |
| 5 | **Reproduction gate** | the same spec on the same data gives the same numbers, to the cent | two `lab.py run` folders compared; `pd.read_csv(..., float_precision="round_trip")` |
| 6 | **Planted faults** | the checks can fail: planted edge found, cheat caught, placebo quiet | `chiruta.guards.planted`, `chiruta/guards/planted_signals/`, `lookahead` |
| 7 | **Signal tests** | the bias battery on the study period only | `lab.py run <idea> backtest lookahead sensitivity sharpe_ci permutation_test walk_forward param_sweep dsr_pbo` |
| 8 | **Trial log / DSR** | every evaluated variant counted; luck-adjusted significance | `python -m chiruta.stats.trial_log`, `chiruta.stats.effective_n`, `chiruta.stats.sharpe.deflated_sharpe`, `chiruta.stats.inference.holm` |
| 9 | **Holdout once** | one counted look at held-back data | `lab.py holdout`, `chiruta.guards.holdout` |
| 10 | **Verdict** | dead / keep digging / candidate, by the pre-registered rule | `findings.md`, BIAS_CHECKLIST table |
| 11 | **Portfolio / sizing** | combine survivors honestly | `chiruta.book` (sizing, weights, caps, diagnostics, accounts, ev_sweep), `portfolio`, `portfolio_corr`, `book_corr` |
| 12 | **Kill bands** | decide in advance what live result stops the strategy, and know its false-fire rate | `chiruta.robustness.kill_bands`, `chiruta.robustness.calibration` |

---

## Feature reference

### `chiruta/engine` — the frozen backtest engine
| Module | One line |
|---|---|
| `engine.py` | loads a strategy, runs one decision per day after the setup window, next-bar-open or stop-trigger entries, gap-aware stops, R-multiple targets |
| `execution.py` | declared extensions: spread models, several trades per day, partial exits, overnight holds, pending orders, intraday equity |
| `guards.py` | engine hash pin, spec/data hashes, lookahead audit, stage gates, one-shot OOS lock |
| `metrics.py` | Sharpe, CAGR, max drawdown, bootstrap Sharpe CI, block bootstrap |
| `data.py` | provider interface, Alpaca provider, synthetic provider, parquet bar cache, frame preparation |
| `plots.py` | equity curves, histograms, bar charts, Monte Carlo fans |

### `chiruta/analyses` — the 49 capabilities (`python lab.py caps`)
| Group | Capability | One line |
|---|---|---|
| Core | `backtest` | study-period backtest: equity curve, daily CSV, Sharpe, trade count |
| Bias / overfitting | `lookahead` | perturbation audit of every evaluated day |
| | `sensitivity` | setup-window and cost (1×/3×/7×) robustness |
| | `sharpe_ci` | bootstrap confidence interval on the Sharpe |
| | `permutation_test` | is the drawdown unusual for these trades in random order? |
| | `walk_forward` | rolling and anchored re-optimisation inside the study period |
| | `param_sweep` | sweep of declared numeric parameters, no "best" promoted |
| | `dsr_pbo` | deflated Sharpe and probability of backtest overfitting (CSCV) |
| | `spa_rc` | Hansen SPA and White Reality Check over the sweep |
| | `cpcv` | combinatorial purged cross-validation |
| | `drawdown` | underwater curve, episodes, Ulcer index |
| When does it work | `distribution` | trade-outcome histograms, best/worst days |
| | `long_short` | long vs short split |
| | `seasonality` | day of week / month / quarter, OpEx week |
| | `turn_of_month` | turn-of-month window (Ariel 1987) |
| | `event_days` | FOMC, pre-FOMC, CPI, OpEx days |
| | `streaks` | win/loss streak structure |
| | `trend` | prior-day and 5-day return, distance from 20-day high |
| | `volatility` | prior ATR and realised volatility buckets |
| | `vix` | prior-day VIX level and change |
| | `volume` | prior-day and relative volume |
| | `relative_volume` | setup-window volume vs its expanding history |
| | `signal_size` | opening-range width vs outcome |
| | `gap_class` | overnight gap in range and variance units |
| | `day_type` | trend / range / reversal day classifier |
| | `vol_regime` | volatility × trend-efficiency regimes |
| Market structure | `realized_vol` | realised variance with a signature plot |
| | `range_vol` | Parkinson, Garman–Klass, Rogers–Satchell, Yang–Zhang |
| | `har_rv` | HAR-RV forecasts vs random walk (QLIKE, Diebold–Mariano) |
| | `jump_risk` | bipower variation and Lee–Mykland jump test |
| | `session_decomp` | overnight vs intraday return split |
| | `intraday_momentum` | first-30 vs last-30-minute regression |
| | `variance_premium` | VIX² minus realised variance |
| | `amihud` | Amihud illiquidity |
| | `vwap` | approximate VWAP and distance from it |
| | `volume_profile` | volume at price |
| | `volume_climax` | rolling volume z-scores |
| | `spread_proxies` | Corwin–Schultz and Abdi–Ranaldo spread estimators |
| | `spread_tod` | recorded spread by time of day (CFD feeds) |
| | `slippage` | modelled fill cost overlay |
| Risk | `montecarlo` | block-bootstrap Monte Carlo of the equity path |
| | `var_cvar` | historical and Cornish–Fisher VaR / CVaR |
| | `ruin_kelly` | risk of ruin at the drawdown limits you supply + Kelly fractions |
| Portfolio | `portfolio` | equal-weight book of several strategies |
| | `portfolio_corr` | equal-risk-contribution weights (reported, never applied) |
| | `book_corr` | a candidate's correlation with an existing book |
| Data checks | `cache_completeness` | cached bars vs an independent count of the source file |
| | `setup_contiguity` | every setup window is contiguous minutes |
| Locked strategies | `oos` | one-shot out-of-sample gate (refused inside `lab.py`; research uses `lab.py holdout`) |

### `chiruta/stats`
| Module | One line |
|---|---|
| `inference.py` | HAC (Newey–West) and HC3 t-statistics, Holm, stationary block bootstrap — matched to statsmodels to 1e-10 |
| `sharpe.py` | probabilistic Sharpe, expected maximum Sharpe, deflated Sharpe |
| `effective_n/` | effective number of independent trials (correlation clustering), DSR at that N, Hansen SPA over your trial universe |
| `trial_log.py` | append-only, hash-chained trial log with a lock |

### `chiruta/robustness`
| Module | One line |
|---|---|
| `edge.py` | per-year and rolling-window mean with HAC t |
| `breaks.py` | Chow test at known dates, sup-Wald (QLR) for an unknown break, Bai–Perron multiple breaks |
| `decay.py` | flat vs slow fade vs cliff fit, and a floor test on the recent edge |
| `consistency.py` | KS across periods, binomial win rate, runs test, drawdown vs block bootstrap |
| `shrinkage.py` | normal–normal shrinkage toward a skeptical prior |
| `haircut.py` | out-of-sample haircut as a mean shift on gross edge (not path scaling) |
| `kill_bands.py` | rolling-expectancy band, CUSUM, SPRT, drawdown band |
| `calibration.py` | false-fire rate and detection delay of any kill band |
| `power.py` | power and minimum detectable drop for "no decay" claims |

### `chiruta/book`
| Module | One line |
|---|---|
| `sizing.py` | size trades to a quantile of their worst intra-trade point |
| `weights.py` | equal risk, handcrafted buckets + diversification multiplier, ERC and ERC sleeves |
| `caps.py` | group caps and an open-risk cap |
| `diagnostics.py` | correlation on all / worst days / rolling, same-day losses, leave-one-out, drawdown overlap, book DSR |
| `accounts.py` | several prop accounts on one market path: co-failure vs independence |
| `ev_sweep.py` | expected value per attempt across a sizing scale k |

### `chiruta/guards`
| Module | One line |
|---|---|
| `planted.py` | synthetic bars, planted continuation edge, planted returns, future-leak cheat, truncation check |
| `planted_signals/` | a coin-flip placebo signal and a lookahead-cheat signal |
| `fence.py` | write fence: refuses writes outside one folder (audit hook) |
| `export.py` | freeze an export (manifest + `FROZEN.txt`), refuse rewrites, version the next one |
| `snapshot.py` | fingerprint files before and after a step |
| `holdout.py` | cut data at the holdout start; counted look log |

### Other packages
| Package | One line |
|---|---|
| `chiruta/propfirm` | evaluation + funded-stage simulator (fast and reference versions), sourced rules |
| `chiruta/costs` | spread / commission / slippage / tick / swap model — your numbers |
| `chiruta/data` | CSV adapter, in-memory provider, Yahoo daily, CBOE VIX |
| `chiruta/lab` | the `lab.py` CLI, index and report writers |
| `chiruta/contracts` | JSON schemas for strategy specs, explorations and run results |
| `chiruta/params` | parameter documents read by the analyses (CPCV settings, the Harvey–Liu–Zhu hurdle) and public FOMC/CPI reference dates |

---

## Prop-firm module

`chiruta/propfirm` simulates evaluations and funded stages. `rules.py`
encodes rules **read from each firm's own public pages** on the access date it
records, each value with its source URL.

| Firm | Plans encoded | Not stated on the fetched pages (UNVERIFIED) |
|---|---|---|
| FTMO | 2-Step Standard & Swing 100K, 1-Step Standard 100K | purchase price; funded-stage loss limits; later payout interval |
| Topstep | 50K / 100K / 150K, Standard and Consistency payout paths | funded contract caps (scaling table); commissions |
| MyFundedFutures | Builder, Pro, Rapid EOD | purchase prices; Builder qualifying-day threshold; commissions |
| Apex | skeleton only | everything (the firm's pages refused automated access) |

A plan with any UNVERIFIED field **refuses to build** until you supply it:
```python
from chiruta.propfirm import rules as R
spec = next(s for s in R.plan_specs() if s["name"] == "Topstep 50K STANDARD")
R.unverified_fields(spec)        # ['funded.cap_low_micro', 'funded.cap_high_micro']
plan = R.build_plan(spec, {"funded.cap_low_micro": 20, "funded.cap_high_micro": 20})
R.COMM_RT = {"TOPSTEP": {"mini": 0.0, "micro": 0.0}}   # set from YOUR statement
```
**Verify every rule yourself.** Firms change terms often; treat these values
as a starting point to check against the firm's current terms.

---

## Project layout

```
chiruta-lab/
├── chiruta/
│   ├── engine/        frozen backtest engine + ENGINE_SHA256 pin
│   ├── analyses/      49 capabilities run by lab.py
│   ├── stats/         inference, Sharpe/DSR, effective N, trial log
│   ├── robustness/    decay, breaks, kill bands, power
│   ├── book/          sizing, weights, caps, book diagnostics
│   ├── guards/        planted faults, fence, export freeze, holdout
│   ├── propfirm/      prop-firm simulator + sourced rules
│   ├── costs/         cost model
│   ├── data/          data adapters
│   ├── lab/           the CLI (lab.py / chiruta)
│   ├── examples/      built-in orb_demo template + demo runner, example CSV writer
│   ├── templates/     files copied into every new idea
│   ├── contracts/     JSON schemas
│   └── params/        parameter and reference documents
├── docs/              PROTOCOL, BIAS_CHECKLIST, STANDING_RULES, TOOLKIT, METHODOLOGY, CHECK_IDS, prompts/, launch/
├── examples/          clone entry points: orb_demo/run_demo.py, make_example_csv.py
├── plugin/            Claude Code plugin (/chiruta:ChirutaVS); .claude-plugin/marketplace.json at the root
├── tests/             1,100+ tests on synthetic data
├── scripts/           gate.py (engine pin + tests), demo GIF and social preview renderers
├── lab.py             research CLI entry point in a clone (same as `chiruta`)
├── .claude/commands/  /ChirutaVS for a clone
└── research/          YOUR ideas and results (created on first use, gitignored)
```

---

## FAQ and troubleshooting

**`engine hash mismatch — chiruta/engine/ has drifted from the pin`.** Engine
source changed. If you changed it on purpose, review the diff, run the full
suite, then re-pin: `python -c "from chiruta.engine import guards; guards.pin_engine_hash()"`.

**`Alpaca keys missing`.** Add them to `.env` (see `.env.example`) or use
`--provider csv` / `--provider synthetic`.

**`this run needs data not in the cache`.** Runs never overwrite
`data/cache/` silently. Add `--allow-fetch` if you mean to download, or
`--idea-cache` to use a per-idea cache. CSV and synthetic data always use the
per-idea cache.

**`REFUSED: this idea's holdout was already looked at`.** By design. A second
look needs `--again "<reason>"`, and the holdout is then contaminated: say so
in `findings.md`.

**`ruin_kelly needs ruin_thresholds.json`.** Write the drawdown limits of the
account you trade beside the variant's `strategy.yaml`:
`{"thresholds": [{"pct": 0.10, "shape": "static", "label": "10% max loss"}]}`.

**A bid-quoted CFD file is refused.** Declare `engine.spread_model: bid_ask`
(charge the recorded spread) or `bid_only` (cost-free, on purpose).
Either way, the engine charges no slippage or market impact: every `backtest`
result says what its `pnl_R` contains in `cost_scope_note`, and the `slippage`
capability serves a modelled estimate beside it.

**Windows console shows odd characters.** Some reports contain Unicode
dashes; run `chcp 65001` or set `PYTHONIOENCODING=utf-8`.

**Can I trade something Chiruta found?** Chiruta reports what your tests
showed, not what to trade. See the disclaimer.

---

## Citing

If Chiruta helps your research, please cite it. GitHub's "Cite this
repository" button reads [CITATION.cff](CITATION.cff); in BibTeX:

```bibtex
@software{vanam_chiruta,
  author  = {Vanam, Eshanthsai},
  title   = {Chiruta: an honest quant research workflow for Claude Code},
  year    = {2026},
  version = {0.1.1},
  url     = {https://github.com/EshanthsaiVanam/chiruta-lab},
  license = {MIT}
}
```

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md). In short: `python scripts/gate.py` must
pass, every new check ships with a planted case that makes it fail, defaults
are cited or required, and no data, keys or results are committed.

## License
[MIT](LICENSE).

## Disclaimer
Chiruta is research software provided **as is, without warranty of any
kind**. It is **not financial advice**, not a recommendation to buy or sell
anything, and not an offer of any product or service. No result produced with
it — including every number in this repository's tests, examples and
documentation — is a performance claim; the examples run on synthetic data.
Backtests are hypothetical and routinely overstate what is achievable.
**Prop-firm rules change**: verify every rule against the firm's current terms
before relying on it. You are responsible for your data licences, your
broker's and prop firm's terms, and your own decisions.
