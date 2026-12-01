# CLAUDE.md

Chiruta is a research workflow plus verification infrastructure for
systematic trading ideas. It is not a strategy and makes no performance
claims. Read [README.md](README.md) for the layout.

## Two modes

1. **Research** (`/ChirutaVS`): work only under `research/`, run only through
   `python lab.py`, follow [docs/PROTOCOL.md](docs/PROTOCOL.md) exactly. The
   researcher decides; you interview, plan, run and report.
2. **Building the toolkit** (editing `chiruta/`, `tests/`, `docs/`): the rules
   below apply.

## Hard rules for code changes

- **The engine is frozen.** `chiruta/engine/*.py` is pinned by
  `chiruta/engine/ENGINE_SHA256`. Don't edit it to make a study work. If a
  change is truly needed, make it in its own commit, run the full suite, and
  re-pin with `chiruta.engine.guards.pin_engine_hash()` only after the
  researcher has reviewed the diff.
- **Tests define done.** `python scripts/gate.py` must pass before a change is
  finished; `--full` before a release.
- **Every check must be able to fail.** A new guard or statistic ships with a
  planted case: plant the effect and show it is found; plant nothing and show
  it stays quiet at its stated false-positive rate.
- **No silent defaults for judgement calls.** A threshold, prior, quantile,
  cap or haircut is either a cited literature value or a required argument.
- **No data, keys or results in the repo.** `research/`, `data/` and `.env`
  are gitignored. Synthetic data only in tests and examples.
- **Prop-firm rules** in `chiruta/propfirm/rules.py` carry a source URL, an
  access date and "verify before use". A value nobody read on the firm's own
  page is UNVERIFIED (None) and the plan refuses to build.
- Plain-English messages; every reported number next to its sample size.
