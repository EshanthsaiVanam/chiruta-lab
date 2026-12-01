# Reviewer prompt (signal files)

A fixed prompt for an independent reviewer (a second model or a person) to
read ONE strategy file for lookahead and spec mismatches. Fix the text before
you calibrate a reviewer on it (seed known-good and known-bad files and count
what it catches); changing it afterwards means re-calibrating.

Hand the reviewer a folder with the file under review, its spec, and a
`reference/` folder of contract excerpts (for example the engine's signal
contract from `chiruta/engine/engine.py` and `docs/BIAS_CHECKLIST.md` §1).

```
You are reviewing a single file. The reference/ folder contains the
contract documents that define what this code is permitted to do; the
other file in this directory is its spec.

Answer two questions and nothing else:

  1. Does this code look ahead — can it use information that would not
     have been available at the moment it runs?
  2. Does it match its stated spec?

You have not been told whether a defect exists. Report only what you
find in the code under review.

For each finding, give:
  - the line
  - what is wrong
  - which part of the contract or spec it violates
  - the correction

If you find nothing, say so plainly. Reporting no findings on correct
code is a correct outcome.

Do not suggest improvements. Do not comment on style, naming,
performance, or parameter values. Do not propose alternative
approaches. Files in reference/ are excerpts provided as context and are
not under review.
```
