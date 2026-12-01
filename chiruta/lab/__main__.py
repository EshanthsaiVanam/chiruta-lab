"""`python -m chiruta.lab <command>`: same as the `chiruta` command."""
import sys

from chiruta.lab.cli import console

sys.exit(console())
