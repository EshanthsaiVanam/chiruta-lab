"""lookahead capability: runs chiruta.engine.guards.lookahead_audit, emits PL05.

WHAT THIS CLOSES. `guards.lookahead_audit` is only useful when something calls
it with a `signal_fn` that is the same composed path the engine runs.
`chiruta/analyses/_signal_fn.py` is that composer, bound to the engine by
`tests/analyses/test_signal_composer.py`. This module is the caller the guard
needs.

WHAT PL05 IS. PL05 (docs/CHECK_IDS.md) is the pre-lock check "`guards.lookahead_audit` passes,
including the structural trials; for `stop_trigger`, the last-setup-bar
high/low/close perturbation." This capability makes that check mechanical and
emits it under the verdict-ID convention `chiruta/analyses/contiguity.py`
already uses (PL08, PL11a-d). Nothing here invents a rubric.

WHAT IT DOES NOT CLAIM. A green PL05 is the absence of evidence of lookahead
over the days audited under the trials the guard runs. It is not proof the
signal is causal — `guards.lookahead_audit`'s own docstring records that a
memoizing signal defeats any perturbation audit, and purity remains a separate
pre-lock check, not this capability's business. The artifact says so in those words.

WHAT A GREEN PL05 IS WORTH DIFFERS BY ENTRY TYPE. A deliberately non-causal
`next_bar_open` fixture cannot be made to fail the audit, and the reason is
structural: the composer hands `generate` exactly
`day_data.iloc[:setup_bars]` plus a `daily_ctx` whose five fields are all read
from ROW 0 (`chiruta/engine/engine.py`), while `_perturb_post_setup` perturbs
only rows PAST `setup_n`. The slice is the same 5 rows whether the day has 30
bars or 3.

  * `next_bar_open`: a correctly-composed signal CANNOT see perturbed data, so
    the noise/large-noise/truncate/extend trials cannot expose slice-borne
    leakage — there is none to expose. What PL05 still tests here is real but
    narrower: a STATEFUL or memoizing signal (signal purity), and drift
    between this composer and the engine.
  * `stop_trigger`: the audit additionally garbles the LAST SETUP BAR's
    high/low/close while preserving its open, and that bar IS in the
    signal's input. A signal reading that bar's close instead of its open is
    caught. This is the case the PL05 check calls out by name, and it is the
    one where PL05 has teeth against the signal itself.

Both statements are pinned by tests
(`tests/analyses/test_lookahead.py`): the stop_trigger violation fails, and its
contract-obeying twin passes — without that control a `fail` would be
consistent with the garble rejecting every stop_trigger signal.

IS-ONLY, AND THE LABEL DOES NOT LIE. Registered at stage='sensitivity', which
is in `guards.IS_ONLY_STAGES`. The frame is sliced
`frame[frame["day"] < is_end]` before anything is audited, so no bar at or past
`is_end` is ever read. `check_stage_dates` is deliberately NOT called here: the
slice above makes the assertion tautologically true, and a check that cannot
fail is worse than no check because a green one reads as evidence.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from chiruta.engine import guards

from . import Context, register
from ._conditions import (build_condition_result, condition_out_dir,
                          count_phrase, now_iso)
from ._signal_fn import make_signal_fn

#: The check ID this capability mechanises (see docs/CHECK_IDS.md).
CHECKLIST_ITEM = "PL05"

#: Passed through to `guards.lookahead_audit`. The guard runs n_trials noise
#: trials PLUS a 50% noise trial, a truncate and an extend — the "structural
#: trials" the PL05 check names — and, for `stop_trigger` only, the
#: last-setup-bar garble. `trials_per_day` is the one place that arithmetic is
#: done. Fixed, not a parameter: a capability whose rigour varied per run could
#: not be compared across runs.
N_TRIALS = 3
NOISE_SCALE = 0.01
#: The entry type for which `guards.lookahead_audit` runs ONE MORE trial than
#: the four above: the last-setup-bar high/low/close garble, as the PL05 check
#: specifies.
SUPPORTED_GARBLE_ENTRY_TYPE = "stop_trigger"
#: One seed for the whole capability, recorded in metrics so a failing day can
#: be reproduced exactly. `lookahead_audit` builds its own Generator from it
#: per call, so every day is audited with the same trial sequence.
SEED = 0


def trials_per_day(entry_type: str) -> int:
    """How many trials `guards.lookahead_audit` actually runs for one day.

    ONE DERIVATION, read by the metric, the verdict detail and the Markdown
    artifact alike. Writing the literal `N_TRIALS + 3` at all three sites would
    count the noise trials plus 50% noise, truncate and extend — and silently
    omit the LAST-SETUP-BAR GARBLE that `guards.lookahead_audit` additionally
    runs for `stop_trigger`. All three would then understate the rigour of the
    one entry type where PL05 has teeth against the signal itself, and do so
    identically, so no two of them disagreeing could reveal it.
    """
    return N_TRIALS + 3 + int(entry_type == SUPPORTED_GARBLE_ENTRY_TYPE)


def _auditable_days(ctx: Context, frame: pd.DataFrame) -> list:
    """The IS days the ENGINE would actually evaluate, in order.

    Mirrors the engine's own skip guards so the audit is asked only about days
    that produce a decision. The mirrored checks are `len(day_data) < 2`, NaN
    or non-positive `dOpen`, and `len(ohlc) <= config.setup_bars`. Auditing a
    skipped day would not be wrong so much as meaningless — and for
    `next_bar_open` it is worse than meaningless: `guards.lookahead_audit`
    REFUSES a vacuous invocation with no
    post-setup bars to perturb, so an unfiltered loop would raise GuardError on
    a short day and report a lookahead finding that is really a data finding.

    The engine's day loop also starts at `t=1`, so the first day of the window is never evaluated. It is excluded here for the
    same reason: the audit must describe the days the engine actually decides.
    """
    out = []
    groups = dict(tuple(frame.groupby(frame["day"].dt.date)))
    for i, day in enumerate(sorted(groups)):
        if i == 0:
            continue                                  # engine starts at t=1
        day_data = groups[day].sort_values("caldt").reset_index(drop=True)
        if len(day_data) < 2:                         # engine skip: too few bars
            continue
        d_open = day_data["dOpen"].iloc[0]
        if pd.isna(d_open) or d_open <= 0:            # engine skip: bad dOpen
            continue
        if len(day_data) <= ctx.config.setup_bars:    # engine skip: no post-setup bars
            continue
        out.append((day, day_data))
    return out


def audit_days(ctx: Context, frame: pd.DataFrame) -> dict:
    """Run the guard over every auditable IS day. Returns a plain summary.

    STOPS AT THE FIRST FAILING DAY. `lookahead_audit` raises on the first
    differing trial, and a signal that leaks on one day leaks by construction,
    not by accident — continuing would produce a count of failing days that
    reads like a severity measure while actually measuring how many days the
    perturbation happened to disturb. One named day and its trial is the
    actionable fact.
    """
    signal_fn = make_signal_fn(ctx.generate, ctx.params, ctx.config.setup_bars)
    days = _auditable_days(ctx, frame)
    audited: list[dict] = []
    failure: dict | None = None
    for day, day_data in days:
        try:
            guards.lookahead_audit(
                day_data, signal_fn, ctx.config.setup_bars,
                entry_type=ctx.config.entry_type, n_trials=N_TRIALS,
                noise_scale=NOISE_SCALE, seed=SEED)
        except guards.LookaheadError as err:
            failure = {"day": str(day), "error": str(err)}
            audited.append({"day": str(day), "n_bars": len(day_data),
                            "passed": False})
            break
        except guards.GuardError as err:
            # A vacuous or misconfigured invocation is NOT a lookahead finding
            # and must never be reported as one (a failure from an unrelated
            # refusal falsifies nothing). The filter above should make this unreachable; if it
            # fires, the filter has drifted from the engine and the run must
            # say so loudly rather than quietly downgrade to 'fail'.
            raise ValueError(
                f"lookahead_audit refused on {day} for a reason that is not a "
                f"lookahead finding: {err}. This means _auditable_days has "
                f"drifted from the engine's own skip guards "
                f"(too few bars, bad dOpen, no post-setup bars); the run is "
                f"void, not failing."
            ) from err
        audited.append({"day": str(day), "n_bars": len(day_data),
                        "passed": True})
    return {"audited": audited, "failure": failure,
            "n_available": len(days)}


def _pl05(summary: dict, ctx: Context) -> dict:
    """The PL05 verdict. Detail carries this claim's OWN count (the trade-count disclosure rule).

    THREE OUTCOMES, NOT TWO. `failure is None` is true both when every audited
    day was clean and when NO DAY WAS AUDITED, and letting those two share the
    passing branch would satisfy a check ID with an audit that never
    ran. The empty case is separated out
    FIRST and is never a pass: `_auditable_days` can legitimately return nothing
    (a window whose only day is the engine's unevaluated first day, or whose
    every day is skipped by the engine's own guards), and that is an audit with
    no evidence in it, not evidence of no lookahead.
    """
    n = count_phrase(len(summary["audited"]))
    # + large-noise, truncate, extend — and the garble, for stop_trigger.
    trials = trials_per_day(ctx.config.entry_type)
    if not summary["audited"]:
        return {
            "item": CHECKLIST_ITEM, "verdict": "fail", "source": "auto",
            "detail": (
                f"NOT SATISFIED — no in-sample day was audited, so there is no "
                f"evidence either way. {summary['n_available']:,} of the "
                f"window's in-sample days are auditable: the engine's day loop "
                f"never evaluates the window's first day, "
                f"and the rest were skipped by the "
                f"engine's own guards (too few bars, absent or non-positive "
                f"dOpen, or fewer bars than setup_bars={ctx.config.setup_bars}"
                f"). This is NOT a lookahead finding — no signal leaked, none "
                f"was tested — and it is not a pass either: PL05 "
                f"asks that the audit PASS, and an audit that did not "
                f"run cannot. Widen the in-sample window or lower setup_bars, "
                f"then re-run.")}
    if summary["failure"] is None:
        return {
            "item": CHECKLIST_ITEM, "verdict": "pass", "source": "auto",
            "detail": (
                f"guards.lookahead_audit passed on every audited in-sample day "
                f"({n}), {trials} trials each (noise x{N_TRIALS} at "
                f"{NOISE_SCALE}, 50% noise, truncate, extend"
                + (", plus the last-setup-bar garble"
                   if ctx.config.entry_type == SUPPORTED_GARBLE_ENTRY_TYPE
                   else "")
                + "). Absence of evidence of lookahead over these days and "
                  "trials — not proof of causality; a memoizing signal defeats "
                  "any perturbation audit (see guards.lookahead_audit), which "
                  "is a signal-purity question, not this one's.")}
    return {
        "item": CHECKLIST_ITEM, "verdict": "fail", "source": "auto",
        "detail": (
            f"guards.lookahead_audit FAILED on {summary['failure']['day']} "
            f"after {n} day(s) audited: "
            f"{summary['failure']['error'].splitlines()[0]} "
            f"The signal's output changed when data past the setup boundary "
            f"was perturbed, so it reads information unavailable at the "
            f"decision point. Do not lock this spec (PL05).")}


def _artifacts(out_dir: Path, summary: dict, ctx: Context) -> list[dict]:
    csv_path = Path(out_dir) / "audited_days.csv"
    pd.DataFrame(summary["audited"],
                 columns=["day", "n_bars", "passed"]).to_csv(csv_path,
                                                             index=False)
    md_path = Path(out_dir) / "lookahead.md"
    fail = summary["failure"]
    md_path.write_text(
        f"# {ctx.strategy} — lookahead audit (in-sample)\n\n"
        f"Days audited   : {len(summary['audited']):,} of "
        f"{summary['n_available']:,} auditable in-sample days\n"
        f"Trials per day : {trials_per_day(ctx.config.entry_type)} "
        f"(noise x{N_TRIALS} @ {NOISE_SCALE}, 50% noise, truncate, extend"
        + (", last-setup-bar garble"
           if ctx.config.entry_type == SUPPORTED_GARBLE_ENTRY_TYPE
           else "") + ")\n"
        f"Entry type     : {ctx.config.entry_type}\n"
        f"setup_bars     : {ctx.config.setup_bars}\n"
        f"Seed           : {SEED}\n"
        + (f"Result         : "
           + ("NOT SATISFIED (no day was audited — an audit that did not run "
              "is not a pass)" if not summary["audited"]
              else "PASS" if fail is None else "FAIL") + "\n\n")
        + ("" if fail is None else
           f"## Failing day\n\n{fail['day']}\n\n```\n{fail['error']}\n```\n\n")
        + "## What a pass does and does not mean\n\n"
          "This is the absence of evidence of lookahead over the days audited "
          "and the trials run. It is NOT proof that the signal is causal. "
          "`guards.lookahead_audit` records that a signal which memoizes on "
          "day identity defeats any perturbation audit; signal purity is "
          "a separate pre-lock check and is checked by reading the signal, not "
          "by running this.\n\n"
          "The audit perturbs everything past the setup boundary: "
          "multiplicative noise on OHLC and volume, a 50% noise trial that "
          "catches threshold and quantisation leaks, a truncation that catches "
          "`len()` and last-bar leaks, and an extension that catches count and "
          "time leaks. For `stop_trigger` it additionally garbles the last "
          "setup bar's high/low/close coherently, preserving its open.\n",
        encoding="utf-8")
    return [
        {"type": "csv", "uri": csv_path.as_posix(),
         "label": "in-sample days audited"},
        {"type": "table", "uri": md_path.as_posix(),
         "label": "lookahead audit summary"},
    ]


@register("lookahead", category="validation", stage="sensitivity",
          description="Runs chiruta.engine.guards.lookahead_audit over every "
                      "in-sample day the engine evaluates, through the "
                      "production signal composer, and emits the pre-lock "
                      "lookahead check (PL05) as a mechanical verdict.")
def run(ctx: Context) -> dict:
    started_at = now_iso()
    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]   # IS-only; stage says so
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy}: frame has no days before "
            f"is_end {is_end.date()}")

    summary = audit_days(ctx, frame)
    verdict = _pl05(summary, ctx)
    # An audit that ran zero times is INCONCLUSIVE, and inconclusive is not
    # pass. It is reported as a failed run so no surface can read it as a
    # satisfied check in docs/CHECK_IDS.md, and `lookahead_inconclusive` is what separates
    # it from the other failure — there, a named day leaked.
    inconclusive = not summary["audited"]
    out_dir = condition_out_dir(ctx, "lookahead")
    metrics = {
        "lookahead_n_days_audited": len(summary["audited"]),
        "lookahead_n_days_auditable": summary["n_available"],
        "lookahead_n_trials_per_day": trials_per_day(ctx.config.entry_type),
        "lookahead_noise_scale": NOISE_SCALE,
        "lookahead_seed": SEED,
        "lookahead_entry_type": ctx.config.entry_type,
        "lookahead_setup_bars": int(ctx.config.setup_bars),
        "lookahead_first_failing_day": (None if summary["failure"] is None
                                        else summary["failure"]["day"]),
        "lookahead_inconclusive": inconclusive,
        "lookahead_pass": summary["failure"] is None and not inconclusive,
    }
    return build_condition_result(
        ctx, "lookahead", out_dir, metrics,
        _artifacts(out_dir, summary, ctx), started_at,
        status="pass" if metrics["lookahead_pass"] else "fail",
        category="validation", verdicts=[verdict])
