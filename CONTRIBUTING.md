# Contributing

Thanks for helping. Chiruta's value is that its checks can be trusted, so
contributions are held to a few firm rules.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python scripts/gate.py             # engine pin + tests (about 5 minutes)
python scripts/gate.py --full      # also runs the end-to-end demo
```

## Rules
1. **Every check must be able to fail.** A new guard, statistic or kill band
   ships with a planted test: plant the effect and show it is found; plant
   nothing and show it stays quiet at its stated false-positive rate.
2. **No silent judgement calls.** A threshold, prior, quantile, cap or
   haircut is either a literature value with a citation in the docstring, or
   a required argument.
3. **The engine is frozen.** Changes to `chiruta/engine/*.py` go in their own
   pull request with a clear reason, the full suite, and a re-pinned
   `ENGINE_SHA256` (`python -c "from chiruta.engine import guards; guards.pin_engine_hash()"`).
4. **Synthetic data only.** Never commit market data, vendor files, API keys,
   or research results. `data/`, `research/` and `.env` are gitignored.
5. **Prop-firm rules** need a source URL and an access date; anything not
   read on the firm's own page stays UNVERIFIED.
6. Plain-English messages, every number next to its sample size.

## Pull requests
- One topic per pull request; describe what changed and how it was tested.
- Statistical code: cite the formula's source and test against a reference
  implementation or a hand calculation where one exists.
- CI runs the suite and the demo on Ubuntu and Windows, Python 3.11–3.13.
