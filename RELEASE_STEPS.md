# Release steps (v0.1.0)

Run from the repository root, in this order, only after the final review.

> **Name check first.** GitHub repository names are case-insensitive. If a
> repository with the target name already exists on the account (for example
> a private one), `gh repo create` fails, and a push could land in the wrong
> repository. The first command below stops if the name is taken. If you
> change `REPO`, also update the three badge/clone URLs in `README.md` and the
> CI badge.

```bash
REPO=EshanthsaiVanam/chiruta-lab

gh auth status
gh repo view "$REPO" >/dev/null 2>&1 && { echo "STOP: $REPO already exists"; exit 1; }

gh repo create "$REPO" --public --source . --remote origin \
  --description "A Claude Code research workflow and verification toolkit for systematic trading ideas: pre-registration, frozen engine, bias battery, planted-fault guards, luck and decay checks. Not a strategy."

git push -u origin main

gh repo edit "$REPO" --add-topic quant,backtesting,claude-code,algorithmic-trading,research,prop-trading,python

git tag v0.1.0 && git push origin v0.1.0

gh release create v0.1.0 --repo "$REPO" --title "Chiruta v0.1.0" --notes-file CHANGELOG.md
```

After pushing: check that the `tests` workflow passes on every matrix job
(Actions tab) before announcing the release.
