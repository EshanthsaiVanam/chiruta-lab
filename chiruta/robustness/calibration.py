"""Calibrating a kill band: how often does it fire on a HEALTHY stream (the
false-fire rate over your horizon), and how long does it take to fire after
the edge really goes away (the detection delay)?

Both are simulated. You supply:
* `rule(series) -> index | None` -- e.g. a `functools.partial` of a rule in
  `kill_bands`, with its band already fitted on history;
* `healthy(rng) -> series` -- streams with the SAME edge as history;
* `decayed(rng) -> (series, onset)` -- streams whose edge changes at `onset`.

A rule's stated false-fire rate is only meaningful together with the horizon
(series length) and the data-generating process it was calibrated on.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def false_fire_rate(rule: Callable, healthy: Callable, n_sims: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    fires = sum(rule(healthy(rng)) is not None for _ in range(int(n_sims)))
    p = fires / n_sims
    return {"n_sims": int(n_sims), "false_fire_rate": p,
            "se": float(np.sqrt(p * (1 - p) / n_sims))}


def detection_delay(rule: Callable, decayed: Callable, n_sims: int, seed: int) -> dict:
    """Delay = fire index - onset, over simulations where the rule fired at
    or after the onset. Fires before the onset are counted separately (they
    are false fires, not detections)."""
    rng = np.random.default_rng(seed)
    delays, early, missed = [], 0, 0
    for _ in range(int(n_sims)):
        series, onset = decayed(rng)
        t = rule(series)
        if t is None:
            missed += 1
        elif t < onset:
            early += 1
        else:
            delays.append(t - onset)
    d = np.array(delays, float)
    return {"n_sims": int(n_sims), "p_detect": len(delays) / n_sims,
            "p_fire_before_onset": early / n_sims, "p_missed": missed / n_sims,
            "median_delay": float(np.median(d)) if d.size else float("nan"),
            "p90_delay": float(np.quantile(d, 0.9)) if d.size else float("nan")}
