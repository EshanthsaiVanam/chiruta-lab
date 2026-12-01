# Methodology

The principles behind Chiruta's workflow, and the literature they rest on.
Nothing here describes a specific strategy or result. The operational rules
are in [PROTOCOL.md](PROTOCOL.md), [BIAS_CHECKLIST.md](BIAS_CHECKLIST.md) and
[STANDING_RULES.md](STANDING_RULES.md); this document explains why they exist.

## 1. Economic rationale first

A backtest can find a pattern in any long enough series. Before any data is
touched, an idea must say why it should pay and who is on the other side of
the trade: a risk being carried, a constraint forcing someone to trade, a
behavioural bias, a structural flow. Ideas without a mechanism are not
forbidden, but they need far stronger evidence, because the prior that a
random pattern persists is low (Harvey, Liu & Zhu 2016; McLean & Pontiff 2016
show that published anomalies weaken after publication).

## 2. Pre-registration

Rules, data windows, costs and the kill/keep criteria are written down
before the first result, frozen with a cryptographic hash, and never edited.
A change is a new, counted variant. This turns "I tried a few things" into a
number that later corrections can use (Nosek et al. 2018 on pre-registration;
Harvey 2017 on the cost of flexible research choices). Specificity is part
of pre-registration: a rule that two people could code differently is not
yet a rule.

## 3. Gates that can fail

A check that has never failed may be unable to fail. Every gate is shipped
with a planted case: a synthetic edge it must find, a lookahead cheat it must
catch, a placebo on which it must stay quiet at its stated false-positive
rate, and a reproduction that must match to the cent. A deliberately broken
analysis (a feature shifted into the future) must look *better* than the
honest one — otherwise the comparison could not have detected lookahead.

## 4. Lookahead and the holdout

Lookahead is prevented structurally (the engine shows a signal only what was
known at its decision time) and tested empirically (perturbing and truncating
future data must not change the signal). The holdout is cut off during the
study and looked at once; repeated looks turn it into training data (Bailey,
Borwein, López de Prado & Zhu 2014 on backtest overfitting). A holdout that
looks much better than the study period is a red flag, not a reward.

## 5. Realistic, tiered costs

A strategy is screened at its average cost multiplied by 1, 1.5 and 2, and
re-costed trade by trade where cost is a large share of the edge or varies
with conditions (spreads at the open and around news, overnight financing,
futures costed in basis points over long price histories). Set the cost bar
before testing: gross edge per trade must exceed a stated multiple of the
round-trip cost, chosen in advance.
Spreads can be estimated from OHLC data when quotes are unavailable (Corwin &
Schultz 2012; Abdi & Ranaldo 2017).

## 6. Luck checks: how many tries, really?

The best of many backtests looks good by chance. Three tools address it:
- **Counting tries.** An append-only, hash-chained trial log records every
  evaluated variant.
- **Effective number of trials.** Correlated tries are not independent; the
  count is reduced by clustering trial return streams (López de Prado 2018,
  ch. 4 and 8).
- **Deflated Sharpe ratio and reality checks.** The deflated Sharpe compares
  the observed Sharpe with the maximum expected from that many tries under no
  skill (Bailey & López de Prado 2014). White's (2000) Reality Check and
  Hansen's (2005) SPA test ask whether the best rule beats the benchmark once
  the whole search is accounted for. A single-test t-statistic of about 3
  rather than 2 is a common hurdle after multiple testing (Harvey, Liu & Zhu
  2016). Holm (1979) controls the family-wise error across a set of tests.

Standard errors use heteroskedasticity- and autocorrelation-consistent
estimators (Newey & West 1987, 1994; MacKinnon & White 1985), because trade
and daily returns are rarely independent.

## 7. Decay and robustness

An edge is checked for stability before and after it is adopted:
- per-year and rolling edges with HAC t-statistics;
- structural breaks at known dates (Chow 1960), at an unknown date (Andrews
  1993) and at several unknown dates (Bai & Perron 2003);
- the shape of decay — flat, slow fade or cliff — and whether the recent edge
  is still above a floor such as the round-trip cost;
- distribution consistency across periods (Kolmogorov–Smirnov, binomial win
  rate, Wald–Wolfowitz runs, drawdown against a block bootstrap; Politis &
  Romano 1994);
- shrinkage of the estimated edge toward a skeptical prior (Spiegelhalter,
  Freedman & Parmar 1994);
- an out-of-sample haircut applied as a mean shift on gross edge, never as a
  scaling that would also shrink losses and costs (Harvey & Liu 2015);
- a power check before claiming "no decay": absence of a significant drop is
  evidence only if the test could have detected the drop that matters (Cohen
  1988).

## 8. Book construction

Combining strategies is its own source of error:
- sizing each trade to a quantile of its worst intra-trade point, not only to
  its stop;
- equal-risk weights, handcrafted group weights with a diversification
  multiplier (Carver 2015), or equal risk contribution (Maillard, Roncalli &
  Teiletche 2010);
- group caps and a cap on total open risk;
- correlation measured on the book's worst days and in rolling windows, not
  only on all days, together with same-day losses, leave-one-out contribution
  and drawdown overlap;
- a deflated Sharpe at the book level that counts every construction tried;
- for prop-firm accounts, co-failure of accounts that trade the same signals,
  and expected value per attempt across sizing levels.

## 9. Kill bands

Before trading starts, decide which live result stops a strategy: a rolling
expectancy below its bootstrapped band, a CUSUM alarm (Page 1954), a
sequential probability ratio test (Wald 1945) or a drawdown beyond a
bootstrapped quantile. Each band is calibrated by simulation: its
false-fire rate on a healthy stream over your horizon, and its detection
delay after a real decay. A band whose false-fire rate is unknown is not a
rule; it is a mood.

## References

- Abdi, F. & Ranaldo, A. (2017). A simple estimation of bid-ask spreads from daily close, high, and low prices. *Review of Financial Studies* 30(12).
- Andrews, D. W. K. (1993). Tests for parameter instability and structural change with unknown change point. *Econometrica* 61(4).
- Bai, J. & Perron, P. (2003). Computation and analysis of multiple structural change models. *Journal of Applied Econometrics* 18(1).
- Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. J. (2014). Pseudo-mathematics and financial charlatanism. *Notices of the AMS* 61(5).
- Bailey, D. H. & López de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management* 40(5).
- Carver, R. (2015). *Systematic Trading*. Harriman House.
- Chow, G. C. (1960). Tests of equality between sets of coefficients in two linear regressions. *Econometrica* 28(3).
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.).
- Corwin, S. A. & Schultz, P. (2012). A simple way to estimate bid-ask spreads from daily high and low prices. *Journal of Finance* 67(2).
- Hansen, P. R. (2005). A test for superior predictive ability. *Journal of Business & Economic Statistics* 23(4).
- Harvey, C. R. (2017). Presidential address: The scientific outlook in financial economics. *Journal of Finance* 72(4).
- Harvey, C. R. & Liu, Y. (2015). Backtesting. *Journal of Portfolio Management* 42(1).
- Harvey, C. R., Liu, Y. & Zhu, H. (2016). …and the cross-section of expected returns. *Review of Financial Studies* 29(1).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2).
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- MacKinnon, J. G. & White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators. *Journal of Econometrics* 29(3).
- Maillard, S., Roncalli, T. & Teiletche, J. (2010). The properties of equally weighted risk contribution portfolios. *Journal of Portfolio Management* 36(4).
- McLean, R. D. & Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance* 71(1).
- Newey, W. K. & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3).
- Newey, W. K. & West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *Review of Economic Studies* 61(4).
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C. & Mellor, D. T. (2018). The preregistration revolution. *PNAS* 115(11).
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika* 41(1/2).
- Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association* 89(428).
- Spiegelhalter, D. J., Freedman, L. S. & Parmar, M. K. B. (1994). Bayesian approaches to randomized trials. *Journal of the Royal Statistical Society A* 157(3).
- Wald, A. (1945). Sequential tests of statistical hypotheses. *Annals of Mathematical Statistics* 16(2).
- White, H. (2000). A reality check for data snooping. *Econometrica* 68(5).
