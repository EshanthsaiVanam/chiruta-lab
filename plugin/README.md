# Chiruta plugin for Claude Code

Packages the `/ChirutaVS` research assistant and the research rules as a
Claude Code plugin. The Python toolkit it drives is installed separately.

## Install
```bash
pip install chiruta-lab                                   # the toolkit (in a virtual environment)
claude plugin marketplace add EshanthsaiVanam/chiruta-lab # this repo is the marketplace
claude plugin install chiruta@chiruta-lab
```
Or inside Claude Code: `/plugin marketplace add EshanthsaiVanam/chiruta-lab`,
then `/plugin install chiruta@chiruta-lab`.

## Use
In your project folder, start Claude Code and run:
```
/chiruta:ChirutaVS does an opening-range breakout still pay after realistic costs on my data?
```

## Contents
| Path | What it is |
|---|---|
| `commands/ChirutaVS.md` | the research-assistant command (`/chiruta:ChirutaVS`) |
| `skills/research-rules/SKILL.md` | the rules Claude applies to research and toolkit changes |
| `reference/` | PROTOCOL, BIAS_CHECKLIST, TOOLKIT, STANDING_RULES, CHECK_IDS, METHODOLOGY (copies of `docs/`, kept identical by a test) |

Not a strategy; no performance claims; not financial advice.
