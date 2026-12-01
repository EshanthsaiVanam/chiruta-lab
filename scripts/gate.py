"""Test gate: the one command to run before you trust a change.

    python scripts/gate.py               # fast: every test except the end-to-end demo
    python scripts/gate.py --full        # everything, including the end-to-end demo
    python scripts/gate.py --engine      # only the engine pin + engine tests

Checks, in order:
  1. the Python version is at least PYTHON_FLOOR (the version the pins were tested on);
  2. the engine source matches chiruta/engine/ENGINE_SHA256 (refuses on drift;
     re-pin only deliberately, after reviewing the diff);
  3. pytest on the chosen selection.
Exit code 0 only if every step passed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON_FLOOR = (3, 11)


def _step(name: str, cmd: list[str]) -> bool:
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=REPO)
    ok = r.returncode == 0
    print(f"[gate] {name}: {'PASS' if ok else 'FAIL'} ({time.perf_counter() - t0:.0f}s)")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--full", action="store_true")
    g.add_argument("--engine", action="store_true")
    args = ap.parse_args(argv)

    if sys.version_info[:2] < PYTHON_FLOOR:
        print(f"[gate] Python {sys.version.split()[0]} is below the tested floor "
              f"{'.'.join(map(str, PYTHON_FLOOR))}")
        return 1
    py = sys.executable
    pin = [py, "-c", "from chiruta.engine import guards; guards.verify_or_die(); "
                     "print('[gate] engine hash matches the pin')"]
    if not _step("engine pin", pin):
        return 1
    if args.engine:
        selection = ["tests/core"]
    elif args.full:
        selection = ["tests"]
    else:
        selection = ["tests", "-m", "not e2e"]
    return 0 if _step("pytest " + " ".join(selection), [py, "-m", "pytest", "-q", *selection]) else 1


if __name__ == "__main__":
    sys.exit(main())
