# Security policy

## Supported versions

Security fixes go into the latest release on PyPI (`chiruta-lab`) and the
`main` branch.

## Reporting a vulnerability

Please report vulnerabilities **privately** through GitHub's private
vulnerability reporting:
<https://github.com/EshanthsaiVanam/chiruta-lab/security/advisories/new>

Include what you found, how to reproduce it, and what an attacker could do
with it. You should get an acknowledgement within a week. Please do not open
a public issue for a vulnerability until a fix is released.

## Scope notes

- Chiruta runs your own strategy code (`signal.py`) with full privileges. The
  write fence and fingerprint checks *detect* damage; they are not a sandbox.
  Do not run signal code you do not trust.
- API keys belong in `.env`, which is gitignored. If you think a key was
  committed anywhere, rotate it first, then report.
