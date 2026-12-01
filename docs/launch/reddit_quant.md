# r/quant (draft)

**Check before posting:** r/quant is strict about self-promotion and low-effort
posts. Read the current rules; if project posts are only allowed in a weekly
thread, post there instead of a top-level post. Lead with methodology, not the
tool. Don't cross-post the same day as r/algotrading.

**Title:** Open-source research-hygiene tooling: planted-fault tests for backtest checks, DSR/SPA, kill-band calibration

**Body:**

I've open-sourced the research-hygiene layer I use for testing systematic ideas.
It's tooling, not a strategy, and I'm mainly after methodological criticism.

Design choices that may be of interest:
- **Every check must be able to fail.** Each guard ships with a planted case: a
  synthetic continuation edge the engine must detect (HAC t > 3), a lookahead
  cheat the perturbation audit must flag, and a placebo whose false-positive
  rate over 400 draws must sit near 5%.
- **Inference:** Newey–West HAC and HC3 matched to statsmodels to 1e-10; Holm;
  stationary bootstrap; deflated Sharpe at an effective number of trials
  obtained by clustering the trial return streams; Hansen SPA over the user's
  own trial universe.
- **Decay:** Chow / sup-Wald (QLR) / Bai–Perron for breaks; flat vs fade vs
  cliff by BIC; a power check before any "no decay" claim.
- **Kill bands:** CUSUM (Page), SPRT (Wald), bootstrapped rolling-expectancy and
  drawdown bands, each with a simulated false-fire rate and detection delay.
- **OOS haircut** as a mean shift on gross edge rather than path scaling, so
  costs and loss dispersion aren't haircut along with the edge.

Repo (MIT): https://github.com/EshanthsaiVanam/chiruta-lab
Methodology and references: docs/METHODOLOGY.md

It's packaged as a Claude Code workflow (an assistant that pre-registers rules
before running anything), but the statistics are plain Python. Criticism of any
of the defaults is very welcome.
