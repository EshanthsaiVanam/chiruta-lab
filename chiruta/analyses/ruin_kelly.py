"""ruin_kelly capability: analytic risk of ruin at the drawdown limits you supply,
and the Kelly fraction, with the assumptions those formulas require measured
rather than assumed.

THE GAP THIS CLOSES. The prop-firm simulator (`chiruta/propfirm/`) sweeps risk levels and reports a
pass rate per firm, but it never answers the question a trader asks before
choosing one: at this risk fraction, what is the chance the account ever falls
far enough to hit the firm's Maximum Loss at all? `chiruta/analyses/montecarlo.py`
answers a NEARBY question by simulation. This module answers the CLOSED-FORM
one, at the drawdown limits you supply in ruin_thresholds.json, and spends most of its
output saying what that answer is worth.

HOW THIS DIFFERS FROM montecarlo's PROBABILITY OF RUIN, WHICH IT MUST.
`montecarlo` bootstraps the return series and counts the fraction of simulated
paths that hit a drawdown over a FINITE horizon. This module evaluates a
closed form for an INFINITE horizon under an idealised process. They are not
two estimates of one quantity:

  * different horizon: "ever" versus "within this many days";
  * different object: an analytic model of the series versus a resampling of
    the series itself;
  * different failure mode: this one is wrong when the assumptions are wrong;
    that one is wrong when the resample misrepresents dependence.

Two numbers under one word, answering different questions, is an easy and
recurring mistake, so the difference is stated in the served note and not
only here.

METHOD SOURCES.
  * Kelly fraction -- J. L. Kelly Jr., "A New Interpretation of Information
    Rate", *Bell System Technical Journal* 35(4):917-926, 1956. For a bet
    paying `b` to 1 with win probability `p` and `q = 1 - p`, the growth-
    optimal stake is `f* = (bp - q) / b`. The continuous analogue used beside
    it, `f* = mu / sigma^2`, is the standard Gaussian/diffusion form -- see
    E. O. Thorp, "The Kelly Criterion in Blackjack, Sports Betting, and the
    Stock Market" (2006), and MacLean, Thorp & Ziemba, *The Kelly Capital
    Growth Investment Criterion* (2011), which is also the source for
    reporting HALF Kelly beside full: full Kelly maximises long-run growth and
    is famously volatile, and the practitioner's convention is a fraction of
    it.
  * Gambler's ruin -- W. Feller, *An Introduction to Probability Theory and
    Its Applications*, Vol. I, 3rd ed., ch. XIV, 1968. For a simple random
    walk with up-probability `p` and `u` units between the current level and
    ruin, with no upper absorbing barrier, `P(ruin) = (q/p)^u` for `p > q` and
    `1` otherwise. SIMPLE means every step is the same size. Where a series'
    R-multiples are not, `p > q` no longer implies positive drift and this
    formula can report a small ruin probability for a walk that reaches the
    barrier with probability 1 -- six `+0.1R` wins and four `-1R` losses give
    `p = 0.6` and a mean increment of `-0.34R`. The estimate is therefore
    WITHHELD unless `equal_step_bets` holds on the series in hand, and the
    served table and metrics carry the reason.
  * Diffusion approximation -- the first-passage probability for Brownian
    motion with drift: `P(ever fall a below the start) = exp(-2*mu*a/sigma^2)`
    for `mu > 0`, and `1` for `mu <= 0`. Cox & Miller, *The Theory of
    Stochastic Processes* (1965), ch. 5; Karlin & Taylor, *A First Course in
    Stochastic Processes* (1975), ch. 7.

WHAT THE FORMULAS ASSUME, AND WHETHER THIS SERIES OBLIGES. Both ruin forms
assume INDEPENDENT, IDENTICALLY DISTRIBUTED increments; the diffusion form
assumes them GAUSSIAN as well; Feller's form assumes every bet is the same
size. A daily R-multiple series from a real strategy is typically none of
these: it is serially dependent to some degree, fat-tailed, skewed, has a
large point mass at exactly zero (flat days), and is finite. So the module
MEASURES lag-1 through lag-5 autocorrelation, skew and excess kurtosis on the
series in hand, serves them beside the ruin numbers, and says plainly when
they fail. The number is not withheld -- it is a useful order of magnitude --
but it is never served alone.

STATIC THRESHOLD ONLY. The closed form answers "does equity ever fall `a`
below the START", which is a STATIC Maximum Loss. Under the same model a
TRAILING drawdown limit is breached with probability 1 given an infinite
horizon, because the drawdown process of a Brownian motion with drift is
recurrent below its running maximum. Quoting this number for a trailing-shape
ruleset without saying so would be wrong in the flattering direction, so every
figure here is stated as a LOWER BOUND for those rulesets and the note says
which shape each threshold came from.

WHICH WINDOW IT READS. The combined in-sample + out-of-sample series when an
`oos` stage exists, and the IN-SAMPLE series alone when it does not -- the
posture `chiruta/analyses/sharpe_ci.py`, `distribution` and `drawdown` take, not
`propfirm`'s hard requirement. See `chiruta/analyses/_series_window.py` for why that
requirement, inherited here by proximity rather than by argument, made this
capability unrunnable on every strategy anyone may actually run. A recorded
`oos` belonging to a DIFFERENT spec still refuses; only absence is tolerable.
The window used and its observation count are SERVED at the top of the note
and in metrics, because a reader holding this number beside a `propfirm`
number has to be told the two may rest on different windows.

NO VERDICT. `verdicts` is `[]`. A firm's Maximum Loss percentage is a
pre-registered threshold, but a pass/fail would have to rest on a probability
computed under assumptions this very module measures and reports as violated.
Reporting the number with its assumptions attached is the honest form;
converting it into a judgement is not. `chiruta/propfirm/` judges these
rulesets, against its own declared rules and its own declared approximations.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import Context, register  # noqa: E402
from ._conditions import (build_condition_result,  # noqa: E402
                          condition_out_dir, now_iso)
from pathlib import Path as _Path  # noqa: E402

#: REQUIRED input, no shipped default: the drawdown limits the ruin table is
#: quoted at live in `<strategy folder>/ruin_thresholds.json`, written by you
#: from the limits of the account you trade:
#:   {"thresholds": [{"pct": 0.10, "shape": "static", "label": "my 10% limit"}]}
THRESHOLDS_FILE = "ruin_thresholds.json"
from ._series_window import pnl_R_window, window_sentence  # noqa: E402
#: Risk-per-trade sweep the ruin table is evaluated on: 0.25%-3% in 0.25%
#: steps, then 5%-50% in 5% steps (22 levels).
RISK_LEVELS = np.round(np.concatenate([
    np.arange(0.0025, 0.031, 0.0025),
    np.arange(0.05, 0.51, 0.05),
]), 4)

#: Risk fractions the ruin table is evaluated at. The SAME ladder propfirm
#: sweeps, deliberately: a reader comparing a pass rate with a ruin
#: probability must be able to read both off the same rung.
RUIN_RISKS = RISK_LEVELS

#: Autocorrelation lags measured. Five is the block size propfirm bootstraps
#: with, so this reports dependence over exactly the span that resampling
#: assumes it has captured.
AUTOCORR_LAGS = (1, 2, 3, 4, 5)


# ---------------------------------------------------------------------------
# Kelly
# ---------------------------------------------------------------------------

def kelly_fraction_binary(win_rate: float,
                          payoff_odds: float | None) -> float | None:
    """Kelly (1956): `f* = (bp - q) / b`, or None where `b` is undefined.

    Returns a NEGATIVE number for an unfavourable bet rather than clamping to
    zero. The clamp is the caller's decision to state ("bet nothing"), and a
    silent floor of 0.0 would make a losing edge indistinguishable from a
    break-even one in the served metrics.

    UNDEFINED ODDS STAY UNDEFINED: `payoff_odds` is None when the series has no
    losing day, and a fraction computed from a missing denominator would be a
    number with nothing behind it.
    """
    if payoff_odds is None:
        return None
    if payoff_odds <= 0:
        return 0.0
    q = 1.0 - win_rate
    return (payoff_odds * win_rate - q) / payoff_odds


def kelly_fraction_gaussian(mu: float, sigma: float) -> float | None:
    """The continuous analogue `f* = mu / sigma^2` (Thorp 2006), or None where
    it has no finite value.

    ZERO VARIANCE WITH POSITIVE DRIFT HAS NO KELLY FRACTION, and this returns
    None for it rather than a number. As sigma falls to zero with mu positive,
    `mu/sigma^2` grows without bound: the modelled growth rate rises with every
    additional unit of exposure, so there is no maximising stake to report and
    the honest output is an absent one.

    RETURNING 0.0 HERE WOULD NOT BE A ROUNDING BUT A REVERSAL. The one input
    that says "stake as much as you can" would be served as the number that says "stake nothing". It is
    reachable: a series whose every active day is the same positive R has
    positive mu and, at ddof=1, a measured sigma of exactly zero.

    ZERO IS STILL THE ANSWER WHERE THE DRIFT IS NOT POSITIVE. With no edge
    there is nothing to stake, which is what this module's negative-Kelly
    convention already says -- a fraction at or below zero means the
    growth-optimal stake is zero.
    """
    if sigma > 0:
        return mu / (sigma ** 2)
    if mu > 0:
        return None
    return 0.0


def payoff_odds(pnl_R: np.ndarray) -> float | None:
    """Mean win over mean absolute loss, in R -- the `b` Kelly's formula wants,
    or None where there is no mean loss to divide by.

    Computed on ACTIVE days only (non-zero R). A flat day is not a bet that
    was won or lost, and folding thousands of them into the win rate would
    drag `p` toward zero and make the Kelly fraction a statement about how
    often the strategy trades rather than about its edge.

    THE TWO DEGENERATE SIDES ARE NOT THE SAME CASE, so they must not both
    return 0.0:

    - NO LOSING DAY: there is no mean loss, so `b` is undefined -- unbounded,
      not zero. Returning 0.0 would make `kelly_fraction_binary` read `b <= 0`
      and answer "bet nothing" for a series that never loses, which states the
      opposite of what the input says. It returns None and the absence
      travels with a reason, exactly as `kelly_fraction_gaussian` does for zero
      variance with positive drift (same shape).
    - NO WINNING DAY: the mean win IS zero, so `b = 0` is a value rather than a
      refusal, and "bet nothing" is the correct reading of it.
    """
    active = pnl_R[pnl_R != 0]
    wins = active[active > 0]
    losses = active[active < 0]
    if len(losses) == 0:
        return None
    if len(wins) == 0:
        return 0.0
    return float(wins.mean() / abs(losses.mean()))


def win_rate(pnl_R: np.ndarray) -> float:
    """Share of ACTIVE days closed in profit (see `payoff_odds`)."""
    active = pnl_R[pnl_R != 0]
    if len(active) == 0:
        return 0.0
    return float((active > 0).mean())


# ---------------------------------------------------------------------------
# Ruin
# ---------------------------------------------------------------------------

def equal_step_bets(pnl_R, rtol: float = 1e-9) -> bool:
    """Is every active day the SAME size bet, up or down?

    Feller's `(q/p)^u` is the first-passage probability of a SIMPLE random
    walk: every step is `+1` or `-1` of the same unit. That is the assumption
    that lets a win probability alone decide the answer. Where wins and losses
    have different magnitudes the walk is not simple, `p > q` no longer means
    positive drift, and the formula can say "ruin is unlikely" about a walk
    whose drift is negative — for six `+0.1R` wins and four `-1R` losses,
    `p = 0.6` but the mean increment is `-0.34R` and an iid walk with negative
    drift and no upper barrier reaches the lower barrier with probability 1.

    So the condition is checked, on the series in hand, rather than assumed:
    at least one win, at least one loss, and every active day the same |R|.
    """
    active = np.asarray(pnl_R, dtype=float)
    active = active[active != 0]
    if len(active) == 0:
        return False
    wins = active[active > 0]
    losses = active[active < 0]
    if len(wins) == 0 or len(losses) == 0:
        return False
    sizes = np.abs(active)
    return bool(np.allclose(sizes, sizes[0], rtol=rtol, atol=0.0))


def ruin_probability_units(p: float, units: float) -> float:
    """Feller's gambler's ruin: `(q/p)^u` for `p > q`, else 1.

    `units` is how many average losing bets fit between here and the
    threshold. It need not be an integer; the formula is continuous in `u` and
    rounding it would move the answer by more than the rounding.

    VALID ONLY FOR EQUAL-MAGNITUDE UP AND DOWN STEPS. This function does not
    police its own inputs — it is the formula, and it is tested as the
    formula — so every caller must gate it on `equal_step_bets` and withhold
    the estimate where that is false. `ruin_table` does.
    """
    q = 1.0 - p
    if p <= q or p <= 0:
        return 1.0
    if units <= 0:
        return 1.0
    return float(min(1.0, (q / p) ** units))


def ruin_probability_diffusion(mu: float, sigma: float,
                               distance: float) -> float:
    """`exp(-2*mu*a/sigma^2)` for `mu > 0`, else 1.

    `mu` and `sigma` are per-period drift and volatility of LOG equity;
    `distance` is the log distance to the threshold. Feeding a raw percentage
    in where a log distance belongs would understate the distance and make
    every probability too large -- losing 10% is a log distance of 0.10536,
    not 0.10 -- so `ruin_thresholds` converts once, at the source.

    ZERO VOLATILITY IS A DETERMINISTIC PATH, NOT A CERTAINTY OF RUIN. With
    `sigma == 0` the equity path has no randomness at all: it drifts at `mu`
    and does nothing else. It reaches a threshold a positive distance BELOW
    the start only if it is falling, so `mu < 0` gives 1 and `mu >= 0` gives
    0 -- including `mu == 0`, an all-flat strategy, which must not be
    reported as 100% ruin when equity never moves. That is different from `mu == 0`
    WITH volatility, which is recurrent and does reach the barrier almost
    surely; the branch below keeps that answer.
    """
    if sigma <= 0:
        return 0.0 if mu >= 0 else 1.0
    if mu <= 0:
        return 1.0
    return float(min(1.0, math.exp(-2.0 * mu * distance / (sigma ** 2))))


def log_drift_and_vol(daily_returns) -> tuple[float, float]:
    """Per-day drift and volatility of LOG equity.

    Log space because ruin is multiplicative: an account does not lose 10% of
    its starting balance, it falls to 0.9x of it, and the first-passage
    formula is a statement about a random walk that adds. A day at or below
    -100% is refused rather than silently producing -inf and poisoning every
    number downstream.
    """
    r = np.asarray(daily_returns, dtype=float)
    if len(r) == 0:
        return 0.0, 0.0
    if np.any(r <= -1.0):
        raise ValueError(
            "ruin_kelly: a daily return of -100% or worse takes log equity to "
            "-inf; the account was wiped out and no first-passage probability "
            "is defined past that point")
    logs = np.log1p(r)
    return float(logs.mean()), float(logs.std(ddof=1) if len(logs) > 1 else 0.0)


def ruin_thresholds(source) -> list[dict]:
    """The drawdown limits a ruin probability is quoted at. REQUIRED.

    `source` is a path to a JSON file, a dict {"thresholds": [...]}, or the
    list itself; each entry is {"pct", "shape", "label"} with 0 < pct < 1.
    Nothing is defaulted: the threshold a ruin probability is quoted at must
    be the limit of the account you trade, or the number answers a question
    nobody asked.
    """
    if isinstance(source, (str, _Path)):
        source = json.loads(_Path(source).read_text(encoding="utf-8"))
    entries = source["thresholds"] if isinstance(source, dict) else source
    if not entries:
        raise ValueError("ruin thresholds: at least one threshold is required")
    out = []
    for entry in sorted(entries, key=lambda e: e["pct"]):
        pct = float(entry["pct"])
        if not 0.0 < pct < 1.0:
            raise ValueError(f"ruin threshold pct must be in (0, 1), got {pct}")
        out.append({"pct": pct, "log_distance": -math.log(1 - pct),
                    "shapes": [entry.get("shape", "static")],
                    "rulesets": [entry.get("label", f"{pct * 100:g}% limit")]})
    return out


def thresholds_for(ctx: Context) -> list[dict]:
    """Read `<strategy folder>/ruin_thresholds.json`; refuse if it is absent."""
    folder = _Path(ctx.manifest_path).parent if ctx.manifest_path else None
    path = folder / THRESHOLDS_FILE if folder else None
    if path is None or not path.exists():
        raise ValueError(
            f"ruin_kelly needs {THRESHOLDS_FILE} beside strategy.yaml, listing the "
            "drawdown limits of the account you trade, e.g. "
            '{"thresholds": [{"pct": 0.10, "shape": "static", "label": "10% max loss"}]}. '
            "No default is shipped on purpose.")
    return ruin_thresholds(path)


# ---------------------------------------------------------------------------
# Assumptions
# ---------------------------------------------------------------------------

def _autocorr(x: np.ndarray, lag: int) -> float:
    if len(x) <= lag + 1:
        return 0.0
    a, b = x[:-lag], x[lag:]
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def assumption_scalars(series) -> dict:
    """What the formulas require, measured on the series actually in hand.

    Serial dependence (lags 1-5), skew and excess kurtosis, plus the
    approximate 95% band `1.96 / sqrt(n)` within which an autocorrelation is
    indistinguishable from zero at this sample size. The band is reported
    beside the coefficients rather than used to hide them: "0.08 with a band
    of 0.05" and "0.08 with a band of 0.12" are the same number and different
    evidence.

    Skew and kurtosis are computed here with numpy rather than imported from
    scipy (a pinned dependency), so the exact estimator is visible in this
    module.
    """
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3 or x.std() == 0:
        return {"n": int(n), "lag1_autocorr": 0.0, "max_abs_autocorr": 0.0,
                "autocorr_95_band": 0.0, "skew": 0.0, "excess_kurtosis": 0.0}
    centred = x - x.mean()
    m2 = float((centred ** 2).mean())
    m3 = float((centred ** 3).mean())
    m4 = float((centred ** 4).mean())
    acs = {lag: _autocorr(x, lag) for lag in AUTOCORR_LAGS}
    return {"n": int(n),
            "lag1_autocorr": acs[1],
            "max_abs_autocorr": float(max(abs(v) for v in acs.values())),
            "autocorr_95_band": float(1.96 / math.sqrt(n)),
            "skew": m3 / (m2 ** 1.5),
            "excess_kurtosis": m4 / (m2 ** 2) - 3.0}


def assumptions_hold(scal: dict) -> bool:
    """A single blunt boolean: iid AND Gaussian, on the crude published
    conventions -- every measured autocorrelation inside the 95% band, |skew|
    below 0.5, and |excess kurtosis| below 1.

    It is NOT a verdict and never becomes one: no threshold here is
    pre-registered, these three cut-offs are rules of thumb,
    and the individual scalars are served beside the flag so a reader can
    disagree with them. It exists so that a reader who takes one number away
    takes the right one.
    """
    return bool(scal["max_abs_autocorr"] <= scal["autocorr_95_band"]
                and abs(scal["skew"]) < 0.5
                and abs(scal["excess_kurtosis"]) < 1.0)


# ---------------------------------------------------------------------------
# Table, chart, note
# ---------------------------------------------------------------------------

def ruin_table(pnl_R: np.ndarray, risks, thresholds: list[dict]) -> list[dict]:
    """Ruin probability at every threshold x every risk fraction.

    The diffusion first-passage figure is computed for every series. The
    Feller figure is computed ONLY where the series is the equal-step walk
    Feller's formula describes (`equal_step_bets`); anywhere else it is None
    and the row carries the reason, because that formula applied to unequal
    R-multiples can reverse the conclusion about eventual ruin.
    """
    p_win = win_rate(pnl_R)
    b = payoff_odds(pnl_R)
    active = pnl_R[pnl_R != 0]
    mean_loss_R = float(abs(active[active < 0].mean())) if np.any(active < 0) \
        else 0.0
    feller_ok = equal_step_bets(pnl_R)
    feller_reason = None if feller_ok else "unequal_step_sizes"
    rows = []
    for risk in risks:
        daily = pnl_R * float(risk)
        mu, sigma = log_drift_and_vol(daily)
        for threshold in thresholds:
            # Units of "one average losing bet" between here and the limit.
            loss_per_bet = mean_loss_R * float(risk)
            units = (threshold["pct"] / loss_per_bet) if loss_per_bet > 0 \
                else 0.0
            rows.append({
                "risk": float(risk),
                "threshold_pct": threshold["pct"],
                "shapes": "|".join(threshold["shapes"]),
                "ruin_diffusion": ruin_probability_diffusion(
                    mu, sigma, threshold["log_distance"]),
                "ruin_units": (ruin_probability_units(p_win, units)
                               if feller_ok else None),
                "ruin_units_unavailable_reason": feller_reason,
                "units_to_ruin": units,
                "log_mu": mu, "log_sigma": sigma,
                "win_rate": p_win, "payoff_odds": b})
    return rows


def _chart(rows: list[dict], path: Path, strategy: str) -> str:
    fig, ax = plt.subplots(figsize=(11, 5))
    for pct in sorted({r["threshold_pct"] for r in rows}):
        sel = [r for r in rows if r["threshold_pct"] == pct]
        sel.sort(key=lambda r: r["risk"])
        ax.plot([r["risk"] * 100 for r in sel],
                [r["ruin_diffusion"] * 100 for r in sel], "o-",
                linewidth=1.6, markersize=3.5,
                label=f"Maximum Loss {pct * 100:g}%")
    ax.set_xscale("log")
    ax.set_xlabel("risk fraction per R (%, log scale)")
    ax.set_ylabel("P(equity ever falls to the limit)  (%)")
    ax.set_ylim(-2, 105)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(f"Analytic risk of ruin at the supplied drawdown limits — "
                 f"{strategy}\ndiffusion first-passage, infinite horizon, "
                 f"static threshold")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return Path(path).as_posix()


def _note(out_dir: Path, strategy: str, scal: dict, kelly: dict,
          rows: list[dict], n_trades: int, win,
          threshold_list: list[dict]) -> dict:
    holds = assumptions_hold(scal)
    # A withheld Kelly fraction has no half-Kelly rung, so there is no row to
    # quote. The table is left empty and answered by a sentence, rather than
    # quoted at some other risk level under a half-Kelly heading.
    kelly_unavailable = kelly["half"] is None
    at_half = [] if kelly_unavailable else [
        r for r in rows
        if abs(r["risk"] - _nearest_risk(kelly["half"])) < 1e-12]
    if kelly_unavailable:
        kelly_lines = [
            "- **Gaussian form** (`f* = μ/σ²`, Thorp 2006): "
            "**UNAVAILABLE for this series.** Every active day is the same "
            "size, so the measured σ is exactly zero while μ is "
            "positive, and `μ/σ²` then has no finite value: the "
            "modelled growth rate rises with every additional unit of exposure "
            "and there is no maximising stake to report. It is withheld rather "
            "than served as 0%, which would state the opposite of what the "
            "series says.",
            "- **Half Kelly**: **unavailable**, because the full fraction is.",
        ]
    else:
        kelly_lines = [
            f"- **Gaussian form** (`f* = μ/σ²`, Thorp 2006): "
            f"**{kelly['gaussian'] * 100:.2f}%**.",
            f"- **Half Kelly**: **{kelly['half'] * 100:.2f}%**. Full Kelly "
            "maximises long-run growth and is famously volatile; a fraction "
            "of it is the practitioner's convention (MacLean, Thorp & "
            "Ziemba, 2011).",
        ]
    lines = [
        f"# {strategy} — analytic risk of ruin, and the Kelly fraction\n",
        window_sentence(win) + " All figures are in R-multiples.\n",
        "## Kelly fraction\n",
        (f"- **Binary form** (Kelly 1956, `f* = (bp − q)/b`): "
         f"**{kelly['binary'] * 100:.2f}%** of equity per R — "
         f"win rate {kelly['win_rate'] * 100:.1f}% on active days at payoff "
         f"odds {kelly['payoff_odds']:.2f}R."
         if kelly["binary"] is not None else
         f"- **Binary form** (Kelly 1956, `f* = (bp − q)/b`): "
         f"**unavailable — no losing day**. The win rate is "
         f"{kelly['win_rate'] * 100:.1f}% on active days, and with no losing "
         "day there is no mean loss for `b` to divide by, so the odds are "
         "undefined rather than zero. A zero here would read *bet nothing* "
         "for a series that never lost, which is the opposite of what the "
         "input says."),
        *kelly_lines,
        "",
        "The two forms disagree whenever the return distribution is not the "
        "one each assumes, and the size of the disagreement is itself "
        "information: the binary form sees a win rate and an odds ratio, the "
        "Gaussian form sees a mean and a variance, and only a Gaussian series "
        "makes them the same statement.",
        "",
        "## Risk of ruin at the drawdown limits you supply in ruin_thresholds.json\n",
        "| Maximum Loss | Declared by | P(ruin) diffusion | P(ruin) Feller | "
        "units to ruin |",
        "|---|---|---|---|---|"]
    thresholds = {t["pct"]: t for t in threshold_list}
    for row in sorted(at_half, key=lambda r: r["threshold_pct"]):
        t = thresholds[row["threshold_pct"]]
        feller = ("not applicable"
                  if row["ruin_units"] is None
                  else f"{row['ruin_units'] * 100:.2f}%")
        lines.append(
            f"| {row['threshold_pct'] * 100:g}% | "
            f"{', '.join(t['rulesets'])} | "
            f"{row['ruin_diffusion'] * 100:.2f}% | "
            f"{feller} | "
            f"{row['units_to_ruin']:.1f} |")
    feller_withheld = any(r["ruin_units"] is None for r in at_half)
    if kelly_unavailable:
        # at_half is empty, so neither Feller sentence has anything to be
        # about. "The Feller column applies here" read off an empty table
        # would be a claim derived from an absence.
        ruin_paragraph = (
            "**The table above is empty, and that is the finding.** It quotes "
            "the ruin probability at the half-Kelly risk level, and half "
            "Kelly is unavailable for this series, so there is no rung to "
            "quote it at. `ruin_by_risk.csv` carries every swept risk level "
            "with its ruin probability, for a reader who chooses a stake by "
            "some other rule.")
    else:
        ruin_paragraph = (
            "**The Feller column is NOT APPLICABLE to this series.** Feller's "
         "`(q/p)^u` is the first-passage probability of a SIMPLE random walk "
         "— every step the same size, up or down — and that is the assumption "
         "that lets a win probability alone decide the answer. These "
         "R-multiples are not equal in size, so `p > q` no longer means "
         "positive drift and the formula can report a small ruin probability "
         "for a walk whose drift is negative: six +0.1R wins and four −1R "
         "losses give p = 0.6 and a mean increment of −0.34R, where an iid "
         "walk with negative drift and no upper barrier reaches the lower "
         "barrier with probability 1. Rather than serve a number that can "
         "reverse the conclusion, the estimate is withheld. `units to ruin` "
         "is still shown: it is a distance measured in AVERAGE losing bets, "
         "which is a description of the threshold and not a probability."
         if feller_withheld else
            "**The Feller column applies here**: every active day on this "
            "series is the same size bet up or down, which is the simple "
            "random walk `(q/p)^u` describes.")
    lines += [
        "",
        ruin_paragraph,
        "",
        quoted_risk_phrase(kelly["half"])
        + " `ruin_by_risk.csv` carries every risk "
        "level on the same ladder `propfirm` sweeps, so a pass rate and a ruin "
        "probability can be read off the same rung.",
        "",
        "## What these formulas assume, and whether this series obliges\n",
        "- **Independent increments.** Feller's gambler's ruin (Feller 1968, "
        "Vol. I, ch. XIV) and the diffusion first-passage form (Cox & Miller "
        "1965) both require them.",
        "- **Identically distributed increments**, and for the diffusion "
        "form, **Gaussian** ones.",
        "- **Equal bet sizes**, for Feller's form specifically. R-multiples "
        "vary in size by construction, so its `units to ruin` is a distance "
        "measured in AVERAGE losing bets and not a count of anything.",
        "",
        "Measured on this series:",
        "",
        f"| lag-1 autocorrelation | {scal['lag1_autocorr']:+.4f} |",
        "|---|---|",
        f"| largest \\|autocorrelation\\|, lags 1–5 | "
        f"{scal['max_abs_autocorr']:.4f} |",
        f"| 95% band at this sample size (±1.96/√n) | "
        f"{scal['autocorr_95_band']:.4f} |",
        f"| skew | {scal['skew']:+.4f} |",
        f"| excess kurtosis | {scal['excess_kurtosis']:+.4f} |",
        "",
        ("**These assumptions are NOT satisfied by this series.** The numbers "
         "above are an order of magnitude, not a probability you can act on: "
         "serial dependence, fat tails or skew of this size move a "
         "first-passage probability by more than the difference between the "
         "supplied limits."
         if not holds else
         "**On the crude conventions used here these assumptions are not "
         "contradicted by this series** — every measured autocorrelation sits "
         "inside the 95% band, |skew| is under 0.5 and |excess kurtosis| under "
         "1. Those cut-offs are rules of thumb, not pre-registered thresholds, "
         "and the scalars above are served so a reader can disagree with "
         "them."),
        "",
        "There is a further assumption the table cannot measure: a daily "
        "R-multiple series has a large point mass at exactly zero (every flat "
        "day). No Gaussian has that. The Kelly figures are computed on ACTIVE "
        "days for exactly this reason — a win rate diluted by flat days would "
        "describe how often the strategy trades, not its edge.",
        "",
        "## Static threshold only, and what that means for trailing limits\n",
        "The closed form answers *does equity ever fall a given distance "
        "below the START*. That is a **static** Maximum Loss, the shape "
        "a typical two-step prop-firm evaluation documents. Under the same model a **trailing** limit is breached "
        "with probability 1 given an infinite horizon, because the drawdown "
        "below a running maximum is recurrent. For every threshold whose "
        "declaring rulesets use a trailing shape, the figure above is a "
        "**lower bound** and nothing more.",
        "",
        "## This is not montecarlo's probability of ruin\n",
        "`chiruta/analyses/montecarlo.py` already reports a probability of ruin BY "
        "SIMULATION: it bootstraps the series and counts the fraction of paths "
        "that hit a drawdown over a **finite** horizon. This module evaluates "
        "a closed form over an **infinite** horizon under an idealised "
        "process. The two are not two estimates of one quantity — different "
        "horizon, different object, different failure mode — and they should "
        "not be averaged, compared for agreement, or quoted "
        "interchangeably.",
        "",
        "## No verdict\n",
        "`verdicts` is `[]`. A firm's Maximum Loss percentage is a "
        "pre-registered threshold, but a pass/fail here would have to rest on "
        "a probability computed under assumptions this module measures and "
        "reports. Reporting the number with its assumptions attached is the "
        "honest form; converting it into a judgement is not. "
        "`chiruta/propfirm/` judges these rulesets, against its own "
        "declared rules and its own declared approximations.",
        ""]
    path = Path(out_dir) / "ruin_kelly.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "risk of ruin + Kelly, with assumptions"}


def _nearest_risk(target: float) -> float:
    """The swept risk level closest to a target fraction.

    The note quotes one row of the table, and it has to be a row that EXISTS:
    interpolating between two swept levels would print a ruin probability at a
    risk the table never evaluated. A target outside the swept range is
    CLIPPED to it -- see `quoted_risk_phrase` for why a clipped row must not
    be labelled "half Kelly".
    """
    clipped = float(min(max(target, float(RUIN_RISKS[0])),
                        float(RUIN_RISKS[-1])))
    return float(min(RUIN_RISKS, key=lambda r: abs(float(r) - clipped)))


def quoting_status(half_kelly: float | None) -> str:
    """Which of four things the quoted ruin row actually is.

    `kelly_unavailable` -- there is no half-Kelly target at all, because the
    Gaussian fraction has no finite value on this series (see
    `kelly_fraction_gaussian`). No rung is quoted: choosing one anyway and
    labelling it half Kelly would name a stake the series never selected.

    `at_kelly_half` -- the target sits inside the swept ladder and the quoted
    level is the nearest RUNG to it. That is rounding, and calling it rounding
    is honest.

    `clipped_to_smallest_swept_risk` / `clipped_to_largest_swept_risk` -- the
    target is OUTSIDE the ladder and `_nearest_risk` clipped it to an end.
    Clipping is not rounding: a half-Kelly of 80% quoted at 50% is not an 80%
    row rounded, it is the largest risk the sweep contains, and the 80% was
    never evaluated. Every label and every metric name downstream keys off
    this rather than re-deriving it, so the sentence and the metrics cannot
    disagree.
    """
    if half_kelly is None:
        return "kelly_unavailable"
    lo, hi = float(RUIN_RISKS[0]), float(RUIN_RISKS[-1])
    if half_kelly < lo:
        return "clipped_to_smallest_swept_risk"
    if half_kelly > hi:
        return "clipped_to_largest_swept_risk"
    return "at_kelly_half"


def quoted_risk_phrase(half_kelly: float | None) -> str:
    """The sentence that says WHICH risk the quoted ruin table row is at.

    A strategy whose edge is negative has a negative Kelly fraction -- e.g.
    a series that wins 25% of days at 2R has 0.25 x 2 < 0.75, so `f*` is
    below zero. `_nearest_risk` clips that
    to the smallest swept level, and a naive note would then print
    the resulting row under the heading "quoted at half Kelly", which reads as
    a recommendation to stake 0.25%.

    The growth-optimal stake on a negative edge is ZERO. So a non-positive
    Kelly says so in its own sentence, and the row it quotes is labelled the
    smallest swept risk -- which is what it is.

    THE SAME DEFECT AT THE OTHER END. A POSITIVE half-Kelly above the swept
    maximum is clipped to 50%, and calling that "rounded to the nearest
    swept risk level" would be rounding 80% to 50%. The
    80% risk was never evaluated. An above-maximum target gets its own branch
    naming the row for what it is: the LARGEST swept risk.
    """
    if half_kelly is None:
        return (
            "Half Kelly is UNAVAILABLE on this series: every active day is "
            "the same size, so the measured variance is exactly zero while "
            "the drift is positive, and `f* = μ/σ²` has no finite value "
            "there. No row is quoted at half Kelly, because there is no "
            "half-Kelly risk level to quote one at, and quoting some other "
            "rung under that heading would name a stake this series never "
            "selected.")
    quoted = _nearest_risk(half_kelly)
    status = quoting_status(half_kelly)
    if half_kelly <= 0:
        return (f"Kelly is NEGATIVE on this series "
                f"({half_kelly * 100:.2f}% at half): the growth-optimal stake "
                f"is **zero** and no risk level below is a recommendation. "
                f"The row below is quoted at the SMALLEST swept risk "
                f"({quoted * 100:.2f}%), because the table has to be quoted "
                f"somewhere.")
    if status == "clipped_to_smallest_swept_risk":
        return (f"Half Kelly on this series ({half_kelly * 100:.2f}%) is "
                f"BELOW the smallest risk this ladder sweeps, so it was never "
                f"evaluated. The row below is quoted at the smallest swept "
                f"risk ({quoted * 100:.2f}%) — which is a larger stake than "
                f"half Kelly, not a rounding of it.")
    if status == "clipped_to_largest_swept_risk":
        return (f"Half Kelly on this series ({half_kelly * 100:.2f}%) is "
                f"ABOVE the largest risk this ladder sweeps, so it was never "
                f"evaluated. The row below is quoted at the largest swept "
                f"risk ({quoted * 100:.2f}%) — which is a smaller stake than "
                f"half Kelly, not a rounding of it, and its ruin probability "
                f"is therefore a LOWER BOUND on the one at half Kelly.")
    return (f"Quoted at half Kelly ({half_kelly * 100:.2f}%, rounded to the "
            f"nearest swept risk level, {quoted * 100:.2f}%).")


@register("ruin_kelly", category="validation", stage="propfirm",
          description="Analytic risk of ruin at the drawdown limits you "
                      "supply in ruin_thresholds.json (the Brownian first-passage form, and Feller's "
                      "gambler's ruin only where the series is the "
                      "equal-step walk that formula describes) plus the "
                      "Kelly fraction in both its binary and Gaussian forms, "
                      "with the iid/Gaussian assumptions those formulas "
                      "require measured on the series and served beside the "
                      "answers. Emits no verdicts; complements, and does not "
                      "restate, montecarlo's simulated ruin.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    win = pnl_R_window(ctx)
    pnl_R, n_trades = win.pnl_R, win.n_trades

    scal = assumption_scalars(pnl_R)
    p_win, b = win_rate(pnl_R), payoff_odds(pnl_R)
    active = pnl_R[pnl_R != 0]
    gaussian = kelly_fraction_gaussian(
        float(active.mean()) if len(active) else 0.0,
        float(active.std(ddof=1)) if len(active) > 1 else 0.0)
    # A withheld Gaussian fraction stays withheld: half of "no finite value"
    # is not zero, and the reason travels with the absence rather than being
    # inferred from it downstream (the var_cvar pattern).
    kelly = {"binary": kelly_fraction_binary(p_win, b),
             "gaussian": gaussian,
             "half": None if gaussian is None else gaussian / 2.0,
             "win_rate": p_win, "payoff_odds": b}
    half = kelly["half"]

    threshold_list = thresholds_for(ctx)
    rows = ruin_table(pnl_R, RUIN_RISKS, threshold_list)
    out_dir = condition_out_dir(ctx, "ruin_kelly")
    csv_path = out_dir / "ruin_by_risk.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics = {
        **win.metrics(),
        "n_active_days": int((pnl_R != 0).sum()),
        "kelly_binary": (None if kelly["binary"] is None
                         else float(kelly["binary"])),
        # WHY the binary fraction is absent, on the same principle as the
        # Gaussian one below: no losing day means no mean loss to divide by,
        # so `b` is undefined and a zero here would read "bet nothing" for a
        # series that never lost.
        "kelly_binary_unavailable_reason": (
            None if kelly["binary"] is not None else "no_losing_day"),
        "kelly_gaussian": None if gaussian is None else float(gaussian),
        "kelly_half_gaussian": None if half is None else float(half),
        # WHY the Gaussian fraction is absent, carried rather than inferred: a
        # reader must not have to guess whether a null means "not computed",
        # "zero" or "out of range".
        "kelly_gaussian_unavailable_reason": (
            None if gaussian is not None else "zero_variance_positive_drift"),
        "win_rate_active_days": float(p_win),
        "payoff_odds_R": None if b is None else float(b),
        "lag1_autocorr": scal["lag1_autocorr"],
        "max_abs_autocorr": scal["max_abs_autocorr"],
        "autocorr_95_band": scal["autocorr_95_band"],
        "skew": scal["skew"],
        "excess_kurtosis": scal["excess_kurtosis"],
        "assumptions_satisfied": assumptions_hold(scal),
        "ruin_quoted_at_risk": (None if half is None
                                else _nearest_risk(half)),
        # Whether the quoted rung is the ROUNDED half-Kelly one or a CLIPPED
        # end of the ladder. A clipped row is not a half-Kelly row, and the
        # `_at_kelly_half` metric keys below are withheld when it is one.
        "ruin_quoting_status": quoting_status(half),
        # A negative Kelly means the growth-optimal stake is ZERO. The flag
        # rides in metrics so a reader of the table alone cannot mistake the
        # clipped quoting level for a recommendation.
        # None, not False: a withheld Kelly is not a negative one, and
        # "unknown" is its own state.
        "kelly_is_negative": None if half is None else bool(half <= 0),
        "ruin_horizon": "infinite",
        "ruin_threshold_shape": "static_initial_capital",
        # Feller's (q/p)^u is a SIMPLE random walk's first-passage
        # probability. Where the R-multiples are not equal in size it is not
        # applicable and every `ruin_*_units` metric is None, with the reason
        # here rather than inferred from the absence.
        "feller_equal_step_bets": bool(equal_step_bets(pnl_R)),
        "ruin_units_unavailable_reason": (
            None if equal_step_bets(pnl_R) else "unequal_step_sizes"),
    }
    quoted = None if half is None else _nearest_risk(half)
    # A CLIPPED row is not a half-Kelly row and does not get a half-Kelly
    # name: the target was outside the swept ladder and never evaluated. The
    # value is always served under `_at_quoted_risk`, `ruin_quoted_at_risk`
    # says which rung that is, and `_at_kelly_half` is None unless the quoted
    # rung really is the rounded half-Kelly one.
    clipped = metrics["ruin_quoting_status"] != "at_kelly_half"
    if quoted is None:
        # The key SET does not depend on whether a number was available. Every
        # threshold still gets its three keys, each explicitly null, so a
        # reader comparing two runs sees a withheld value and not a missing
        # field they must decide the meaning of.
        for threshold in threshold_list:
            key = f"{threshold['pct'] * 100:g}pct"
            metrics[f"ruin_{key}_at_quoted_risk"] = None
            metrics[f"ruin_{key}_at_kelly_half"] = None
            metrics[f"ruin_{key}_units"] = None
    for row in rows:
        if quoted is None or abs(row["risk"] - quoted) > 1e-12:
            continue
        key = f"{row['threshold_pct'] * 100:g}pct"
        metrics[f"ruin_{key}_at_quoted_risk"] = float(row["ruin_diffusion"])
        metrics[f"ruin_{key}_at_kelly_half"] = (
            None if clipped else float(row["ruin_diffusion"]))
        metrics[f"ruin_{key}_units"] = (
            None if row["ruin_units"] is None else float(row["ruin_units"]))

    artifacts = [
        {"type": "csv", "uri": csv_path.as_posix(),
         "label": "ruin probability by risk level and threshold"},
        _note(out_dir, ctx.strategy, scal, kelly, rows, n_trades, win,
              threshold_list=threshold_list),
        {"type": "plot",
         "uri": _chart(rows, out_dir / "01_ruin_by_risk.png", ctx.strategy),
         "label": "ruin probability by risk level"},
    ]
    return build_condition_result(ctx, "ruin_kelly", out_dir, metrics,
                                  artifacts, started_at, status="pass",
                                  category="validation")
