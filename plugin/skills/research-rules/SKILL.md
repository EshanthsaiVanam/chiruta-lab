---
name: research-rules
description: Rules for honest quant research with the chiruta-lab toolkit. Use when the user is testing a trading idea, running a backtest, reading backtest results, tuning parameters, looking at a holdout or out-of-sample period, or editing chiruta's engine, analyses or tests.
---

# Chiruta research rules

These apply whenever you help with trading-strategy research in a workspace
that uses the `chiruta-lab` toolkit (`chiruta` CLI or `python lab.py`).

## Research
- Pre-register before any result: rules exactly as coded and the kill/keep
  criteria go into the idea's `brief.md` first. A change is a new variant
  (`chiruta variant`), never an edit of a variant that already has runs.
- Nothing runs without a plan card the user approved ("go").
- Every number is reported next to its sample size (trades or days).
- Tuning happens on the study period only. The holdout is looked at once
  (`chiruta holdout`); a second look needs a written reason and contaminates it.
- Anything the frozen engine cannot express (trailing stops, custom
  indicators, hand-written analyses) is drift: log it in `drift_log.md` and
  label results "drifted — not yet cleared" until its extra tests pass
  (see `${CLAUDE_PLUGIN_ROOT}/reference/BIAS_CHECKLIST.md` §3).
- Count every variant tried; report the deflated Sharpe next to the raw one
  once more than one variant exists.
- Never describe a test as passing because it "should"; report only what ran.

## Changing the toolkit itself
- The engine (`chiruta/engine/*.py`) is hash-pinned by `ENGINE_SHA256`; don't
  edit it to make a study work.
- Every new check ships with a planted case that makes it fail: plant the
  effect and show it is found; plant nothing and show it stays quiet at its
  stated false-positive rate.
- A threshold, prior, quantile, cap or haircut is either a cited literature
  value or a required argument.
- No market data, API keys or research results in the repository.

Full rulebook: `${CLAUDE_PLUGIN_ROOT}/reference/PROTOCOL.md`; methodology and
references: `${CLAUDE_PLUGIN_ROOT}/reference/METHODOLOGY.md`.
