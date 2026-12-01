# Brief — <idea name>

Filled in during the interview. Nothing runs until every line has an answer,
or an explicit "don't care, use default X".

## The idea
- **The idea in one sentence:**
- **Why it might work (who is on the other side of the trade):**
- **Template it starts from:** (or "new — drift")

## Kill / keep criteria (decided BEFORE any result, never edited after)
- **We call it dead if:**
- **It's worth pursuing if:**

## Rules exactly as coded
Each line must be specific enough that two people would write identical code:
exact numbers, which bar and which price (open/high/low/close), time and time
zone, `>` vs `>=`, what "yesterday" means, and what happens on ties, missing
bars, half-days and holidays. If a rule here is vague, the assistant asks
before writing code. The code must match these lines, and any change is a
new variant.

| # | Rule | Exact wording (as coded) | Confirmed by you |
|---|------|--------------------------|------------------|
| R1 | Instrument + bar size | | ☐ |
| R2 | Study window / holdout split / end (`start`, `is_end`, `end`) | | ☐ |
| R3 | Setup window (how many bars before a decision) | | ☐ |
| R4 | Long entry condition | | ☐ |
| R5 | Short entry condition (or "long only") | | ☐ |
| R6 | Entry order type + price | | ☐ |
| R7 | Stop (where, how it fills on a gap) | | ☐ |
| R8 | Target (R-multiple, or none) | | ☐ |
| R9 | Time exit: flat at end of day / hold up to N sessions | | ☐ |
| R10 | Trades per day; what if stop and target hit in the same bar | | ☐ |
| R11 | Costs per side (commission, slippage, spread) | | ☐ |
| R12 | Risk per trade, leverage cap, starting account | | ☐ |
| R13 | Warm-up: first day a trade is allowed | | ☐ |
