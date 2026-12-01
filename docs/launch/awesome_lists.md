# Awesome-list submissions (drafts)

Check each list's CONTRIBUTING file before opening the PR: entry format,
alphabetical order, and any star/age minimums can change.

## awesome-quant (github.com/wilsonfreitas/awesome-quant)

**Section:** Python → *Backtesting & Live Trading* (if the maintainers prefer,
*Risk Analysis* is the alternative; the tool is research hygiene around
backtests rather than a live-trading engine).

**Entry line** (keep the list's alphabetical order):
```
- [chiruta-lab](https://github.com/EshanthsaiVanam/chiruta-lab) - Research-hygiene toolkit for backtests: pre-registration, hash-pinned engine, lookahead audit, planted-fault tests, deflated Sharpe/SPA and kill bands.
```

**PR title:** Add chiruta-lab (backtest research-hygiene toolkit)

**PR body:**
> Adds chiruta-lab, an MIT-licensed Python toolkit (on PyPI as `chiruta-lab`)
> that wraps backtesting in verification: rules are pre-registered and hashed,
> the engine is hash-pinned, a perturbation audit catches lookahead, and every
> check ships with a planted case (fake edge, fake cheat, placebo) proving it
> can fail. It includes HAC/HC3 inference, deflated Sharpe, PBO, Hansen SPA and
> kill-band calibration. Not a strategy; no performance claims. CI runs on
> Ubuntu and Windows, Python 3.11–3.13.

## awesome-claude-code (github.com/hesreallyhim/awesome-claude-code)

**Section:** *Workflows & Knowledge Guides* (alternative: *Slash-Commands*,
since the entry point is the `/ChirutaVS` command). This list currently takes
submissions through an issue form rather than direct PRs; if so, paste the
same text into the form.

**Entry line:**
```
- [Chiruta](https://github.com/EshanthsaiVanam/chiruta-lab) by EshanthsaiVanam - A research workflow for testing trading ideas honestly: `/ChirutaVS` interviews you until every rule is exact, writes a plan card before each run and waits for "go", backed by a hash-pinned backtest engine and bias checks that are proven able to fail.
```

**PR / submission title:** Add Chiruta (honest quant research workflow)

**PR / submission body:**
> Chiruta packages a Claude Code workflow for quantitative research: a slash
> command that interviews the user until every trading rule is specified
> exactly, writes a plan before each run, waits for approval, and reports every
> number with its sample size, plus the Python infrastructure that enforces it
> (pre-registration with SHA-256, lookahead audit, planted-fault tests, luck
> corrections). It also ships as a Claude Code plugin marketplace in the repo.
> MIT licensed; not a strategy and no performance claims.
