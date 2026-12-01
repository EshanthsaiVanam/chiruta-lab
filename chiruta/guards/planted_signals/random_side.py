"""PLACEBO signal (next_bar_open): a coin-flip side every day.

The side comes from a hash of `params["placebo_seed"]` and the first setup
bar's OPEN, so it is deterministic, known before entry, and unrelated to any
price pattern. Stop = opening-range low (long) / high (short), like an
opening-range breakout, so costs and sizing match a real strategy's.
On ZERO-EDGE data, any "edge" this signal shows is a false positive of the
test pipeline. On trending data it is NOT a placebo: with stops at the
opening range, a random side still harvests a trend through the asymmetric
payoff (losers stopped at about -1 R, winners run).
"""
import hashlib

import numpy as np


def generate(setup_bars, daily_ctx, params):
    ohlc = setup_bars[["open", "high", "low", "close"]].to_numpy()
    seed = int(params.get("placebo_seed", 0))
    digest = hashlib.sha256(f"{seed}:{float(ohlc[0, 0])!r}".encode()).digest()
    side = 1 if digest[0] & 1 else -1
    stop_level = np.min(ohlc[:, 2]) if side == 1 else np.max(ohlc[:, 1])
    return side, stop_level, params.get("target_R")
