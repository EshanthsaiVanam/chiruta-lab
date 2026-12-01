"""Entry point from a clone: `python lab.py <command>` (same as `chiruta <command>`)."""
import sys

from chiruta.lab.cli import console

if __name__ == "__main__":
    sys.exit(console())
