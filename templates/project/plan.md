# Plan cards — <idea name>

One card per run batch, written before the run. You say "go" before anything
executes. Card N becomes run folder `runs/NN_<label>/`.

## Exports and hand-offs (standing)
- Never rewrite a closed export in place. A re-export goes to a new
  `export_vN/` folder with its own manifest (`chiruta.guards.export`).
- Scripts refuse to write into any folder that holds a `FROZEN.txt`.
- Trial rows for the trial log are written as a CSV at the idea's root and
  appended with `python -m chiruta.stats.trial_log ... add`.
