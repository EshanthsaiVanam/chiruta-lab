"""Shared caveat text for the volume/spread capability family (vwap,
relative_volume, spread_tod, spread_proxies, amihud, volume_profile,
volume_climax). Not a capability (underscore prefix: skipped by
analyses.discover()).

ONE PRODUCER, so the wording of each FACT cannot drift across seven
capabilities. The hard rule these exist for is that a caveat is served WITH
the result, in the payload, not only in a docstring.

WHERE EACH CONSTANT IS USED VERBATIM, AND WHERE IT IS NOT. It would be easy
to assume every string here is copied byte for byte into each capability's
`@register(..., description=...)` and into its `.md` note artifact. Only half
of that holds:

  * The served `.md` NOTES interpolate these constants directly, so the
    note text IS this text, byte for byte. That is asserted, not assumed.
  * The registered DESCRIPTIONS mostly PARAPHRASE them, because a
    description is one continuous sentence about the capability and the
    constants are written as standalone clauses. `vwap`'s description says
    "(09:30-15:59 ET)" where `SESSION_CAVEAT` says
    "_MARKET_OPEN=09:30, _MARKET_CLOSE=15:59 ET". Both are true; they are
    not the same bytes, and changing the constant would not have changed
    the description.
  * `OHLC_BID_CAVEAT` is the exception: `amihud` and `volume_profile`
    concatenate it into their descriptions verbatim, so for that one fact
    the description really does consume this producer.

The claim is narrowed rather than the mechanism widened: making seven
descriptions consume the constants would rewrite seven served strings to
fix a docstring, which is the larger and riskier diff.
"""
from __future__ import annotations

#: The session-boundary caveat every capability that depends on session open/
#: close must serve. Cites the data layer's session constants
#: (`_MARKET_OPEN = time_type(9, 30)`, `_MARKET_CLOSE = time_type(15, 59)` in
#: `chiruta/engine/data.py`), applied to 1Min bars only, and states the CFD consequence: quoting is
#: near-24h, so "open"/"close" are the SESSION's, not the calendar day's.
SESSION_CAVEAT = (
    "session boundaries are chiruta/engine/data.py (_MARKET_OPEN=09:30, "
    "_MARKET_CLOSE=15:59 ET), applied to 1Min bars only; CFD quoting is "
    "near-24h, so \"open\" and \"close\" here are the SESSION's, not the "
    "day's")

#: The volume-provenance caveat every volume-consuming capability must serve.
#: The description is data-source-conditional because the SAME capability can
#: run on Alpaca (equity, exchange-consolidated) or a CSV source (see
#: `chiruta/data/csv_source.py`): stated so it is true under either.
VOLUME_CAVEAT = (
    "volume is a BROKER-QUOTED series, not exchange-consolidated, on a CFD "
    "feed: on a CSV source (see chiruta/data/csv_source.py) volume may be a "
    "TICK COUNT, not contracts -- read "
    "ctx.data_coverage's "
    "data_source to see which provider served a given run")

#: The OHLC-are-BID-prices caveat (a CSV loaded with --bid-quoted declares
#: that OHLC are BID prices, and such feeds usually carry a `spread` column
#: too). ONE
#: producer for the fact so it cannot drift between the capabilities that
#: need it: SPREAD_CAVEAT folds it in below (every spread-serving
#: capability already serves that string, so the fact rides along without
#: a second copy), and any OTHER capability that computes a number FROM
#: the OHLC columns of a bid-quoted source imports and serves this
#: constant directly (see `vwap.py`'s typical-price VWAP, which
#: approximates a trade-price benchmark from this same bid-quoted OHLC).
OHLC_BID_CAVEAT = (
    "on a CSV loaded with --bid-quoted (see chiruta/data/csv_source.py), OHLC "
    "(open, high, low, close) are BID prices, not trade prices -- any number "
    "computed from the OHLC columns on that source is a bid-side value, "
    "not a traded-price one")

#: The spread-provenance caveat every spread-consuming capability must serve.
#: `spread` exists ONLY on a CSV source that carries one; a run on any other
#: provider must decline BY NAME rather than silently produce nothing.
SPREAD_CAVEAT = (
    "the `spread` column exists ONLY on a CSV source that carries one "
    "(see chiruta/data/csv_source.py, typically loaded with --bid-quoted), "
    "is in units of SPREAD_POINT price points (0.1 by default), and spread==0 "
    "means MISSING (emitted as NaN) -- a run on a source without a spread "
    "column DECLINES by name rather than fabricating one; " + OHLC_BID_CAVEAT)


def has_spread_column(frame) -> bool:
    """True iff the prepared frame carries the `spread` column.

    The ONE predicate every spread-dependent capability's decline check
    reads, so "does this source have a spread" is answered once rather than
    duplicated as a column-name string in five modules.
    """
    return "spread" in frame.columns
