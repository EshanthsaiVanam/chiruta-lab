"""Test fixture only (not a strategy): a stop_trigger signal with two real
numeric parameters, used to exercise the parameter-sweep capabilities.

Bracket stop orders at the first setup bar's OPEN plus/minus `band_pct`
percent; each order's protective stop sits `stop_pct` percent of the entry
level beyond it.

stop_trigger contract: only the last setup bar's OPEN may be read (the
engine's entry scan includes that bar, so its high/low/close would be
lookahead).
"""


def generate(setup_bars, daily_ctx, params):
    band = float(params["band_pct"])
    stop = float(params["stop_pct"])
    target_r = params.get("target_R")
    first_open = float(setup_bars["open"].iloc[-1])
    long_level = first_open * (1.0 + band / 100.0)
    short_level = first_open * (1.0 - band / 100.0)
    return [
        (1, long_level, long_level * (1.0 - stop / 100.0), target_r),
        (-1, short_level, short_level * (1.0 + stop / 100.0), target_r),
    ]
