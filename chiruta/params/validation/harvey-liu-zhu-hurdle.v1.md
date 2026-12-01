# Harvey-Liu-Zhu multiple-testing hurdle — v1

The NUMBER is the published one and is not a drafting choice; the WORDING
below is.

The value lives here, not in code, because a threshold buried in a function is a
threshold nobody can audit. It is read by
`chiruta/analyses/_hurdle.py` through `chiruta/analyses/_prereg.py:load_tolerance`, and every
capability that reports it also records this file's sha256, so a run says which
version of this document it was read against.

## 1. Harvey-Liu-Zhu multiple-testing t-statistic hurdle = 3.0

## Source

Campbell R. Harvey, Yan Liu & Heqing Zhu (2016), "…and the Cross-Section of
Expected Returns", *Review of Financial Studies* 29(1), 5-68.

Harvey, Liu & Zhu catalogue 316 factors published in the top finance journals
and ask what t-statistic a NEW factor must clear once the whole search is
accounted for. Their answer, under multiple-testing adjustments that control
the family-wise error rate and the false-discovery rate across that published
literature, is that the conventional 2.0 is far too generous and that a
newly-proposed factor should clear roughly **t > 3.0**.

## THIS HURDLE GATES NOTHING IN THIS REPOSITORY

It is REPORTED and never enforced. No capability refuses, fails, warns or emits
a verdict on it. Policy: the capability informs, the researcher decides.

A number that both appears in an artifact and can refuse an action is a gate
whether or not it is called one, so the rule is structural rather than a matter
of intent: nothing reads the emitted `hlz_*` metrics except a human.

## WHAT DOES NOT TRANSFER, STATED BEFORE ANY NUMBER IS READ

Three ways the published setting differs from a single strategy's daily P&L.
All three are reproduced in the artifact a reader actually sees, not only here.

1. **It is calibrated to somebody else's multiplicity.** The 3.0 is derived
   from the number of factors the *published equity-factor literature* tried.
   The multiplicity that threatens a strategy in this repository is the number
   of configurations, filters, windows and ideas THIS research process tried —
   a different, unobserved number. `chiruta/analyses/dsr_pbo.py` bounds that one from
   below with an enumerated grid and says so. Importing 3.0 here borrows a
   threshold calibrated on a different search. That is an EXTRAPOLATION, not an
   application.
2. **It is a different test statistic on a different series.** Harvey, Liu &
   Zhu work with t-statistics on factor portfolio returns in the cross-section
   of equity returns, typically monthly and typically with standard errors that
   allow for autocorrelation. The number reported here is the ordinary
   one-sample t on DAILY strategy P&L, `mean / (sd / sqrt(n))`, which assumes
   the daily returns are independent and identically distributed. Strategy
   returns are neither: volatility clusters, and losing days follow losing
   days. The iid t therefore OVERSTATES precision, so the reported t is
   optimistic by an unknown amount before the hurdle is even applied.
3. **A hurdle is not a correction.** Clearing 3.0 does not deflate anything.
   The Deflated Sharpe Ratio in `chiruta/analyses/dsr_pbo.py` is the capability that
   actually applies a multiple-testing correction, against a trial count it
   names. This hurdle is a comparison, reported beside it.

## Amendment rule

Changing the number above changes what every future run is compared against,
and moves this document's sha256, so old and new records stop matching. Bump to
a `.v2.md` sibling rather than editing this file in place, and say in the new
file what moved and why.
