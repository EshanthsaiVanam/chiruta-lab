# Standing rules — every study

Defaults that apply to every study unless its pre-registration says
otherwise, in writing, before any result. Edit the bracketed values for your
own program once, at the start, and record every later change in the change
log below *before* any result it affects.

1. **Pre-register pass/fail before any return.** Any change is a new, counted
   trial. Fix one split for the whole program — study period
   [your start] → [your study end], holdout [your holdout start] → , looked at
   once — and let it win over any document that says otherwise. A study may
   declare an earlier training period for fitted constants (scalars, cut-offs),
   frozen before the study period is read.
2. **Use dependence-robust t-statistics** (HAC/Newey-West or HC3, see
   `chiruta.stats.inference`). A mechanism needs t ≥ 3 (Harvey, Liu & Zhu
   2016); when several variants are tested, correct for it (Holm, or the
   deflated Sharpe).
3. **Cost bar:** the gross mean per trade must be at least [your multiple]
   × the measured round-trip cost for that instrument, and positive in both
   halves of the study period. Report the bar again at a higher cost as a
   stress line.
4. **Enough trades.** Set a minimum trades-per-year for the program
   ([your minimum]). Strategies that trade a handful of times a year cannot
   be told apart from luck in any realistic history.
5. **Hold direction and drift constant** when a signal is mostly one-sided:
   compare against the same-side baseline, not against zero.
6. **Required checks for every study:** a planted cheat must be caught; a
   cut-at-decision-time (truncation) test; hand-check 3 days; charts also
   given as tables; a made-up-data test with a planted effect
   (`chiruta.guards.planted`).
7. **Run order:** a data/cost run (no returns) first, then the returns run. A
   failed run is kept; the fix reruns under the next number.
8. **Model financing (swap) on any overnight hold** (`chiruta.costs`).
9. **Check-code bugs:** a bug in CHECK code (never the engine or the data) may
   be fixed and rerun without a new pre-registration only if no pass criterion
   is loosened, the failed run is kept, and a reviewer confirms the fix.
10. **One session, one project.** No session edits another study's files. A
    decision counts only if the researcher made it in their own words.
11. **The trial log is append-only and written through one script**
    (`python -m chiruta.stats.trial_log ... add rows.csv`), so every row is
    validated and hash-chained.
12. **Paid data and APIs:** no purchase without an explicit decision;
    respect each provider's rate limits; stop on authentication errors
    instead of retrying.
13. **What counts as a trial:** a run that evaluated or selected a trading
    rule's performance. Data builds, gates that compute no return statistic
    and quote checks are logged but not counted.
14. **Tiered costing:** screen every candidate at its average cost × {1, 1.5,
    2}. Re-cost trade by trade only where cost is a large share of the gross
    edge or varies with conditions (multi-night swaps, news timing, futures
    costed in bp over long price histories).
15. **Exact reproduction gates read CSVs with**
    `pandas.read_csv(..., float_precision="round_trip")`: the default parser
    can misread a stored float by about one unit in the last place, which
    breaks exact-equality checks.

## Change log
| Date | Change | Why | Applies to |
|---|---|---|---|
| | | | |
