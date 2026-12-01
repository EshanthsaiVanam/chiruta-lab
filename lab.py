"""Entry point: `python lab.py <command>` (see chiruta/lab/cli.py)."""
import sys

from chiruta.lab.cli import FenceError, main

if __name__ == "__main__":
    try:
        sys.exit(main())
    except FenceError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        sys.exit(2)
