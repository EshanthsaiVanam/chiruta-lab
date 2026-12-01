# Good-first-issue drafts

Five starter issues to open after launch. Each has a title, a body and
labels; `gh issue create` commands are in MORNING.md (local).

---

## 1. Add a `--json` flag to `lab.py run` for machine-readable summaries
**Labels:** good first issue, enhancement, cli

`lab.py run` prints a human summary and writes `run.json` inside the run
folder. Scripts that drive Chiruta have to find and parse that file. Add a
`--json` flag that prints the same record (`run`, `variant`, `capabilities`,
per-capability `status`, `headline`, `verdicts`) to stdout as one JSON
document, and nothing else.

Done when: `python lab.py run <idea> backtest --variant base --provider synthetic --json`
prints valid JSON; a test in `tests/lab/` parses it; `python scripts/gate.py` passes.
Where to look: `chiruta/lab/cli.py` (`cmd_run`, `_print_result`).

---

## 2. Document every column of a backtest's `results.csv`
**Labels:** good first issue, documentation

`results.csv` (written by the `backtest` capability) has columns such as
`Date`, `AUM`, `pnl_R`, `in_trade`, `shares`, `margin_pct`, plus optional ones
added by engine extensions. There is no single place that explains them.
Add a section to `docs/TOOLKIT.md` with one line per column: meaning, unit,
and when the optional columns appear.

Done when: every column produced by `chiruta/engine/engine.py` and
`chiruta/engine/execution.py` is listed. No code changes needed.

---

## 3. Add a `--resample` option to the CSV adapter (5- and 15-minute bars)
**Labels:** good first issue, enhancement, data

`chiruta/data/csv_source.py` reads one-minute bars. Some vendors export 5- or
15-minute bars only. Add an optional `resample_minutes` argument that
aggregates minute bars to the requested size (open = first, high = max,
low = min, close = last, volume = sum), applied after the session filter so a
bar never spans two sessions.

Done when: a test builds a known minute series, resamples it, and checks the
OHLCV values by hand; incomplete trailing bars at the session close are
dropped and the count is reported in coverage.

---

## 4. Plot the kill-band calibration (false-fire rate vs horizon)
**Labels:** good first issue, enhancement, statistics

`chiruta.robustness.calibration.false_fire_rate` gives one number for one
horizon. A plot of the false-fire rate as the live horizon grows (e.g. 50 to
500 results) would show users how quickly a CUSUM or rolling band becomes
trigger-happy. Add a helper that returns a table over a list of horizons and
an example in `docs/` that plots it with matplotlib.

Done when: the helper is tested on a healthy synthetic stream (the rate must
rise with the horizon) and the example runs on synthetic data only.

---

## 5. Run the test suite on macOS in CI
**Labels:** good first issue, ci

CI runs Ubuntu and Windows on Python 3.11–3.13. Add `macos-latest` to the
matrix in `.github/workflows/tests.yml`. numba and pyarrow publish macOS
wheels, so it should work as is; if a test is platform-specific, fix the test
rather than skipping it.

Done when: the workflow passes on all three operating systems.
