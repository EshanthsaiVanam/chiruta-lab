"""Which recorded window a tail statistic was computed on, and saying so.

WHY THIS EXISTS. `chiruta/analyses/montecarlo.py` (like a `propfirm`-stage
capability) HARD-REQUIRES an `oos` stage: two `find_results_csv` calls, and
the second raises when nothing is recorded. That requirement is defensible
there -- a bootstrap over the combined series has to be reproducible exactly
-- but it has a consequence: the out-of-sample window is spent once, so most
strategies carry no `oos` result, and on every one of them a capability that
hard-requires OOS cannot run at all.

`chiruta/analyses/sharpe_ci.py` shows the other posture: one
`find_results_csv` call, in-sample, and the statistic is a real statistic.
`ruin_kelly` and `var_cvar` have no reason to inherit the OOS requirement:
nothing
in Kelly (1956), Feller's gambler's ruin, the Brownian first-passage form, an
empirical quantile or the Cornish-Fisher expansion requires OUT-OF-SAMPLE data
specifically. More observations sharpen a tail estimate and an autocorrelation
estimate; which side of `is_end` they came from does not enter any of those
formulas.

So: USE THE COMBINED SERIES WHEN AN `oos` STAGE EXISTS, AND THE IN-SAMPLE
SERIES ALONE WHEN IT DOES NOT.

ABSENCE AND MISMATCH ARE DIFFERENT FACTS, and only absence is tolerable. A
recorded `oos` result belonging to a DIFFERENT spec still raises, exactly as
before: quietly reading a provenance failure as "no OOS" would convert a
refusal into a quieter answer, which is among the commonest ways a research
pipeline misleads its reader.

AND THE WINDOW IS SERVED. A reader holding a `ruin_kelly` number beside a
`propfirm` number has to be told the two may rest on different windows.
`window_sentence` is that disclosure, and both capabilities put it at the top
of the note and in `metrics`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ._conditions import count_phrase, find_results_csv
from ._multitrade import refuse_if_multi_trade

#: The two window values `metrics["series_window"]` can take. Spelled once so
#: two capabilities cannot coin synonyms for the same state.
IS_ONLY = "is_only"
IS_PLUS_OOS = "is_plus_oos"


@dataclass(frozen=True)
class SeriesWindow:
    """A recorded pnl_R series and an honest description of where it came
    from. Immutable, like every other context object here."""
    pnl_R: np.ndarray
    n_trades: int
    window: str
    has_oos: bool
    n_is_days: int
    n_oos_days: int
    sources: tuple[str, ...]

    @property
    def n_days(self) -> int:
        return int(len(self.pnl_R))

    def metrics(self) -> dict:
        """The window as flat scalars, for a reader who never opens the
        note."""
        return {"series_window": self.window,
                "has_oos": bool(self.has_oos),
                "n_days": self.n_days,
                "n_is_days": int(self.n_is_days),
                "n_oos_days": int(self.n_oos_days),
                "n_trades": int(self.n_trades)}


def optional_results_csv(results_root, strategy: str, capability: str,
                         spec_hash: str) -> Path | None:
    """`find_results_csv`, except that a stage which has NEVER RUN is None.

    Every other failure `find_results_csv` raises on -- an unreadable
    result.json, a spec_hash belonging to another spec, a result folder with no
    results.csv -- still raises, because it delegates for all of them. Only the
    "no result recorded at all" case is answered with None, and it is detected
    the same way `find_results_csv` detects it, so the two cannot drift into
    disagreeing about what absence means.
    """
    stage_dir = Path(results_root, strategy, capability)
    if not sorted(stage_dir.glob("*/result.json")):
        return None
    return find_results_csv(results_root, strategy, capability, spec_hash)


def _read(csv_path: Path) -> tuple[np.ndarray, int]:
    frame = pd.read_csv(csv_path)
    return (frame["pnl_R"].values.astype(float),
            int(frame["in_trade"].sum()))


def pnl_R_window(ctx) -> SeriesWindow:
    """The widest recorded pnl_R series this context can honestly offer.

    IS is required: a capability with no backtest has nothing to describe, and
    `find_results_csv` refuses for it as it always did. OOS is consumed when
    present and its absence is recorded rather than worked around.

    REFUSES A MULTI-TRADE SPEC, before either read: `n_trades` below is an
    `in_trade` sum, and for such a spec that is a count of trading days. The
    guard is one line and could move to `ruin_kelly` and `var_cvar`
    unchanged if that placement is ever reversed.
    """
    refuse_if_multi_trade(
        ctx.config, "analyses._series_window.pnl_R_window",
        'it sums `in_trade` over the recorded results.csv files to '
        'produce the `n_trades` its window sentence quotes')
    is_csv = find_results_csv(ctx.results_root, ctx.strategy, "backtest",
                              ctx.spec_hash)
    is_pnl, is_trades = _read(is_csv)
    if len(is_pnl) == 0:
        raise ValueError(
            f"{ctx.strategy}: the recorded backtest results.csv has no rows, "
            "so there is no return series to describe")

    oos_csv = optional_results_csv(ctx.results_root, ctx.strategy, "oos",
                                   ctx.spec_hash)
    if oos_csv is None:
        return SeriesWindow(pnl_R=is_pnl, n_trades=is_trades, window=IS_ONLY,
                            has_oos=False, n_is_days=len(is_pnl),
                            n_oos_days=0, sources=(is_csv.as_posix(),))

    oos_pnl, oos_trades = _read(oos_csv)
    return SeriesWindow(
        pnl_R=np.concatenate([is_pnl, oos_pnl]),
        n_trades=is_trades + oos_trades, window=IS_PLUS_OOS, has_oos=True,
        n_is_days=len(is_pnl), n_oos_days=len(oos_pnl),
        sources=(is_csv.as_posix(), oos_csv.as_posix()))


def window_sentence(win: SeriesWindow) -> str:
    """THE served disclosure.

    It says three things, because a reader needs all three to use the number:
    which window, how many observations, and that a `propfirm` or `montecarlo`
    figure for the same strategy may not rest on the same window.

    The trade count goes through `_conditions.count_phrase` rather than being
    formatted here, so this sentence and every verdict detail in the
    package spell a sample size the same way (one producer).
    """
    if win.has_oos:
        return (
            f"**Series: in-sample + out-of-sample** — {win.n_days:,} recorded "
            f"trading days ({win.n_is_days:,} in-sample, {win.n_oos_days:,} "
            f"out-of-sample), {count_phrase(win.n_trades)} trades. This is "
            f"the same window `propfirm` and `montecarlo` use, so a figure "
            f"here and a figure there rest on the same observations.")
    return (
        f"**Series: in-sample only** — {win.n_days:,} recorded trading days, "
        f"{count_phrase(win.n_trades)} trades. No out-of-sample stage has "
        f"been recorded for this strategy, so every figure below rests on "
        f"the in-sample "
        f"window alone. Nothing in these formulas requires out-of-sample data "
        f"— more observations would sharpen the tail and autocorrelation "
        f"estimates, not change what is being estimated — but `propfirm` and "
        f"`montecarlo` both require an out-of-sample stage and compute their "
        f"numbers on the combined series, so a figure here and a figure there "
        f"may rest on DIFFERENT windows and should not be compared as though "
        f"they did not.")
