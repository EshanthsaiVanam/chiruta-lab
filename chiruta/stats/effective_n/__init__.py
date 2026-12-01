"""Effective number of independent trials, deflated Sharpe at that number, and SPA / Reality Check.

See `effective_n.py` for the API and references.
CLI: python -m chiruta.stats.effective_n streams.csv --cut 0.5
"""
from ._core import MIN_OVERLAP
from .effective_n import dsr, n_eff, spa_test

__all__ = ["MIN_OVERLAP", "dsr", "n_eff", "spa_test"]
