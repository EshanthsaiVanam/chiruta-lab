# X thread (draft, 7 posts)

**1/**
Most backtests lie. Mine did.

Not through fraud: through small, invisible mistakes. So I built a tool to stop
my own research from fooling me, and open-sourced it.

Chiruta: an honest quant research workflow for Claude Code.
github.com/EshanthsaiVanam/chiruta-lab

**2/**
The usual liars:
- a signal that peeks at a bar it couldn't have seen
- parameters tuned on the data they're judged on
- the "best of 50 tries" that only looks good by luck
- costs that assume trading is free
- a holdout you've already looked at twice

**3/**
Chiruta makes you write the rules and the pass/kill criteria before any result,
then freezes them with SHA-256. The backtest engine itself is hash-pinned: if
its source changes, it refuses to run.

**4/**
Every check ships with a planted case. A fake edge must be found. A fake
lookahead cheat must be caught. A placebo must stay quiet.

A check you've never seen fail is a check you can't trust.

**5/**
Luck gets counted: a hash-chained trial log, the deflated Sharpe ratio, PBO,
Hansen's SPA test, and an effective number of independent trials. The holdout
can be looked at once. A second look is refused unless you write down why.

**6/**
Inside Claude Code, /ChirutaVS interviews you until every rule is exact,
writes a plan before each run, waits for "go", and reports every number next
to its sample size.

Without Claude: pip install chiruta-lab && chiruta demo

**7/**
It's not a strategy and makes no performance claims. The demo runs on
synthetic data and correctly concludes "no edge here".

MIT licensed. Feedback on the statistics very welcome:
github.com/EshanthsaiVanam/chiruta-lab
