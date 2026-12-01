"""python -m chiruta.stats.effective_n streams.csv --cut 0.5"""
import sys

from .effective_n import main

sys.exit(main())
