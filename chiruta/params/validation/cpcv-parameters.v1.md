# CPCV parameters — v1

These four numbers parameterize `chiruta/analyses/cpcv.py`. They live here rather than
as literals in a function because a rule-like number buried in code is a number
nobody can audit. They are read through
`chiruta/analyses/_prereg.py:load_tolerance`, and every `cpcv` run records this file's
sha256 in its metrics, so a result says which version of these choices produced
it.

Changing any of them changes what every future run means. Bump to a `.v2.md`
sibling rather than editing in place.

## 1. CPCV groups N = 6

The number of contiguous, unshuffled groups the in-sample day list is
partitioned into. Six is the worked example of ch. 12 §12.4.1
(López de Prado, *Advances in Financial Machine Learning*, 2018, Figure 12.1) and, at
k = 2, yields C(6,2) = 15 splits and φ[6,2] = 5 backtest paths. On e.g. a
seven-year in-sample window (~1,760 trading days) that is ~293 days per
group, which is large enough that a group spans several market regimes rather
than one.

It is deliberately NOT pushed toward the chapter's limit of N = T. That limit
maximises the number of paths, and here it would also make every group shorter
than the purge horizon below, at which point purging would delete the entire
training set and the procedure would have no meaning.

## 2. CPCV test groups per split k = 2

Ch. 12 §12.4.3: at k = 1 CPCV degenerates to ordinary CV and yields exactly one
path; at k = 2 it yields N − 1 paths while still training on θ = 1 − 2/N of the
data. The chapter says plainly that "in practice, k = 2 is often enough".

## 3. CPCV embargo fraction of the in-sample window = 0.01

Ch. 7 §7.4.2: "A small value h ≈ .01T often suffices to prevent all leakage."
The embargo length in trading days is `ceil(0.01 × T)`, T being the number of
in-sample daily observations, and it is applied AFTER each contiguous test
block — the direction the chapter specifies, for the reason it gives there
(training labels that predate a test set contain only information already
available at the test's start).

## 4. CPCV purge horizon beyond the ATR window, in trading days = 1

The purge horizon is `execution.atr_period + 1` trading days, read from the
strategy's own spec plus the number above.

`atr_period` is there because the engine sizes every stop from an ATR computed
over that many prior DAILY bars and shifted one day, so a day's P&L is a
function of roughly that many preceding sessions. The `+ 1` is there because
`prev_close` and `prev_day_ret` are `shift(1)` on the daily grid
(`chiruta/engine/data.py`), which reaches one further session back.

**This horizon is a LOWER BOUND on the true information window, and the
capability says so in its own artifact.** A strategy whose `daily_features`
hook carries a longer lookback — a 50-day SMA, say — has a real information
window far wider than `atr_period + 1`, and nothing in this repository can
introspect a hook's lookback to discover that. Where the purge is too short,
some training observations that overlap the test window survive, the parameter
selection is made partly on the test window's own information, and the path
Sharpes reported are optimistic by an unknown amount. That is a known, named
residual, not an oversight.
