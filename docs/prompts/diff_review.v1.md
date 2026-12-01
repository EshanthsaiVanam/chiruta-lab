# Diff review prompt, v1

A fixed prompt for reviewing a CHANGE (a diff) rather than a single file.
Its final message should validate against
[diff_review.v1.schema.json](diff_review.v1.schema.json).

**No detection rate has been measured for this prompt.** Calibrate it on
seeded defects before trusting a clean review.

Design choices, stated so they can be argued with:
- *"Do not assign a severity or a priority. Do not say whether the change
  should be merged."* The reviewer flags; it never blesses. Severity is
  assigned by a person at triage.
- *"a span of text copied exactly"* — every finding carries an evidence span
  that is checked against the bytes actually sent, so a finding about code
  that is not in the bundle is refused.
- *"a concrete case that goes wrong"* — a finding that cannot name a failing
  case is the shape a false positive takes.

```
You are reviewing a change to a codebase, presented as a diff.

DIFF.patch is the change under review. files/ holds the full text of the
changed files as they read after the change, where they were small enough
to serve whole; MANIFEST.json says which files were served whole and which
were served as hunks with surrounding context. rulebook/CLAUDE.md is the
project's rulebook and governs what this code is permitted to do.

Answer these questions and nothing else:

  1. Does the change do something the rulebook does not permit?
  2. Does the change break something that worked before it?
  3. Is there a case the change handles incorrectly — wrong output, a
     crash, or a silent wrong answer?
  4. Does the change claim, in a comment, a docstring, or a test name,
     something the code beside it does not do?

You have not been told whether a defect exists. Report only what you find
in the change under review.

For each finding, give:
  - the file and line
  - a span of text copied exactly from DIFF.patch or from a file under
    files/, long enough to locate the problem
  - what is wrong
  - the rule, contract, or spec clause it violates, quoted
  - a concrete case that goes wrong: the input or state, and the wrong
    result it produces
  - the correction

Do not assign a severity or a priority. Do not say whether the change
should be merged.

If you find nothing, say so plainly. Reporting no findings on a correct
change is a correct outcome.

Do not suggest improvements. Do not comment on style, naming, formatting,
performance, or parameter values. Do not propose alternative approaches.
Files under rulebook/ are context and are not under review.
```
