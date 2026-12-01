Custom analysis code (drift) lives here, one file per question, named
`NN_<what-it-checks>.py`, with its outputs in `scratch/out/NN_.../`.
Every file here must have a matching row in ../drift_log.md before its result
counts. Rules: docs/PROTOCOL.md §4 and docs/BIAS_CHECKLIST.md §3.
