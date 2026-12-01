# Verdict IDs

Capabilities report pass / fail / na verdicts under short IDs. This is what
each one checks. The IDs are part of the result format, so they stay fixed.

| ID | Emitted by | What it checks | Pass when |
|---|---|---|---|
| **PL05** | `lookahead` | lookahead audit: the signal's decision must not change when bars after its decision point are perturbed, truncated or extended | no audited day changed (and at least one day was audited) |
| **PL08** | `setup_contiguity` | the data this run read is the data the backtest stage recorded (no cache mutation in between) | the data hashes match (`na` before any backtest) |
| **PL11a** | `setup_contiguity` | every served day's setup window is contiguous minutes from the session open | the share of non-contiguous days is within the pre-registered tolerance |
| **PL11b** | `cache_completeness` | row parity: the cached bars match an independent count of the source file | counts equal (`na` without a source file) |
| **PL11c** | `cache_completeness` | source identity: the source file still hashes to what the fetch recorded | hashes equal (`na` without a source file) |
| **PL11d** | `setup_contiguity` | the recorded tolerance attestation still matches the current pre-registration document | the document hash is unchanged |
| **R29** | `oos`, `lab.py holdout` | the held-back window has enough trades to say anything | at least 30 trades |
| **R31** | `oos`, `lab.py holdout` | out-of-sample degradation | holdout Sharpe ≥ 0.5 × study-period Sharpe |
| **SENS-NEIGHBOR** | `sensitivity` | parameter neighbours (setup window ± 2 bars) | neighbours keep Sharpe ≥ 0.5 × base |
| **SENS-COST** | `sensitivity` | cost robustness | Sharpe still > 0 at 7 × commission |

The engine extension codes A1–A6 (spread at fill, several trades per day,
partial exits, overnight holds, pending orders, intraday equity) are defined
in `chiruta/engine/execution.py`.
