# r/algotrading (draft)

**Check before posting:** r/algotrading allows open-source tools, but read the
current sidebar rules first (self-promotion limits, required flair, and any
"weekly thread" requirement for projects). Post as a text post, use the
flair the rules ask for (e.g. "Infrastructure" or "Other"), and don't cross-post
the same day to r/quant.

**Title:** I open-sourced the guardrails I built after my backtests kept lying to me (Claude Code workflow + bias checks, no strategy inside)

**Body:**

Over the last year most of my "promising" backtests died for the same handful of
reasons: lookahead that wasn't obvious, parameters tuned on the data they were
judged on, peeking at the holdout, and costs that were too kind.

I turned the fixes into a tool, Chiruta, and open-sourced it (MIT):
https://github.com/EshanthsaiVanam/chiruta-lab

What it does:
- **Pre-registration:** rules and pass/kill criteria are written and SHA-256 frozen before any result.
- **Hash-pinned engine:** the backtest engine refuses to run if its source changed.
- **Lookahead audit:** future bars are scrambled and truncated; any signal whose output moves fails.
- **Planted faults:** a fake edge must be found, a fake cheat caught, a placebo stay quiet.
- **Luck checks:** a trial log, deflated Sharpe, PBO, Hansen SPA, effective number of trials.
- **Holdout once:** the second look is refused without a written reason.
- **Kill bands:** CUSUM / SPRT / bootstrap bands with simulated false-fire rates.
- **Prop-firm simulator:** rules sourced from public pages, with unverified fields refusing to run.

It's built around Claude Code (a `/ChirutaVS` command interviews you and waits for
"go" before every run), but the Python package works on its own:
`pip install chiruta-lab && chiruta demo`.

No strategy, no data, no performance claims: the demo runs on synthetic data and
the correct answer is "no edge". Happy to hear what checks you'd add.
