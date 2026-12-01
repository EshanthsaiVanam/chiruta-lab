"""PLANTED LOOKAHEAD CHEAT (stop_trigger): do not trade this.

A stop_trigger order is live from the START of the last setup bar, so only
that bar's OPEN is known when the order is placed. This signal reads the same
bar's CLOSE to choose the direction -- information from inside the bar the
order can fill on. A lookahead audit must flag it.
"""


def generate(setup_bars, daily_ctx, params):
    last = setup_bars.iloc[-1]
    side = 1 if last["close"] >= last["open"] else -1
    level = float(last["open"])
    stop = level * (0.995 if side == 1 else 1.005)
    return [(side, level, stop, params.get("target_R"))]
