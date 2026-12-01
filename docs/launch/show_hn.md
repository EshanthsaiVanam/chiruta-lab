# Show HN (draft)

**Title:** Show HN: Chiruta – a Claude Code workflow that stops backtests from lying

**URL:** https://github.com/EshanthsaiVanam/chiruta-lab

**First comment:**

Hi HN. I test systematic trading ideas as a side project, and I kept finding
that my own backtests were wrong in boring, repeatable ways: a signal that
peeked at a bar it couldn't have seen, parameters tuned until the curve looked
nice, a holdout I'd quietly looked at twice, costs that assumed trading was free.

Chiruta is my attempt to make the honest path the easy one. It has two halves:

1. A Claude Code command (`/ChirutaVS`) that interviews you until every rule is
   specific enough that two people would code it identically, writes a "plan
   card" before every run, waits for "go", and reports every number next to its
   sample size.
2. The Python infrastructure that enforces it: a small intraday backtest engine
   whose source is hash-pinned; a bias battery (lookahead audit, walk-forward,
   deflated Sharpe / PBO, Hansen SPA, CPCV); a hash-chained trial log; decay and
   kill-band statistics with their false-fire rates calibrated by simulation;
   and a prop-firm simulator whose rules carry source URLs.

The part I care most about: every check ships with a planted case. The test
suite plants a real edge (it must be found), a lookahead cheat (it must be
caught) and a placebo (it must stay quiet at its stated false-positive rate).
A check you have never seen fail is a check you can't trust.

Things it is not: a strategy, a signal service, or a performance claim. The
demo runs on synthetic data with no edge, and the correct verdict is "dead".
It ships no market data; you bring your own CSV or an Alpaca key.

`pip install chiruta-lab && chiruta demo` runs the whole workflow offline in
about a minute. MIT licensed. I'd especially welcome criticism of the
statistics choices (docs/METHODOLOGY.md lists the references).
