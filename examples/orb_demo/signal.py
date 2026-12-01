"""ORB signal: N-bar opening range; side = sign(last setup close - first setup open).

Stop level = opening-range low (long) / high (short); no profit target unless
params.target_R is set. The engine derives the stop distance as
abs(stop_level / entry - 1).

Inputs and when they are known:
- setup_bars (the first N minute bars of today): known before the entry bar,
  because entry is at the open of bar N+1.
- params: fixed before the run.
"""
import numpy as np


def generate(setup_bars, daily_ctx, params):
    ohlc = setup_bars[["open", "high", "low", "close"]].to_numpy()
    side = int(np.sign(ohlc[-1, 3] - ohlc[0, 0]))
    if side == 1:
        stop_level = np.min(ohlc[:, 2])
    elif side == -1:
        stop_level = np.max(ohlc[:, 1])
    else:
        return 0, None, None
    return side, stop_level, params.get("target_R")
