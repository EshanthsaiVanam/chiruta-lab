"""param_sweep capability: IS-only sweep over a strategy's DECLARED signal
parameters — the numeric entries of `spec.params` whose grid CHANGES the
engine's output on this in-sample data. (Deliberately not "the parameters
the signal's generate() actually reads": that is a claim about
`generate()`'s source code this capability never reads — see
`consumed_parameters` below.)

THE GAP THIS CLOSES, AND HOW IT DIFFERS FROM `sensitivity.py`.
`chiruta/analyses/sensitivity.py` already sweeps ONE knob, `setup_bars`,
which is an `EngineConfig` field and therefore common to every strategy;
its own docstring records that `params.or_candles` is INERT for that sweep —
"the signal reads the engine-sliced window", not the declared value.
Nothing in this package sweeps the OTHER kind of knob: the numbers a
strategy's own `generate()` reads out of `params` — a signal's declared
numeric parameters, such as a lookback, a threshold or a band width.
Those are the parameters a researcher actually tunes when building a signal,
and no capability reports how the backtest moves as they move. This one
does, IS-only, with the caveat every descriptive capability here is built
under: every number here is REPORTED, nothing is a gate, and no
configuration is promoted as "best".

THE PARAMETER SET IS DERIVED, NEVER HAND-LISTED. `declared_parameters` below
reads `ctx.spec["params"]` — the strategy.yaml `params:` block, the same
document the engine's `load_strategy` hands to every `generate()` call
verbatim — and keeps every entry that is numeric, non-null, not a `bool`
(a `bool` is a `int` subtype in Python; "sweep True/False proportionally" is
not a question), and not `or_candles`. `or_candles` is excluded BY NAME
because `sensitivity.py` already established, and this module cites rather
than re-derives, that it is inert for a `next_bar_open` opening-range
signal: the engine slices `setup_bars` bars into `generate()` positionally,
so a value declared in `params` and never read by the
signal is not a signal parameter at all. No other exclusion is hard-coded:
a strategy that legitimately declares a numeric `params` entry its signal
reads gets it swept, whatever its name.

WHEN A SPEC DECLARES NOTHING BUT INERT OR ABSENT ENTRIES, THIS CAPABILITY
DECLINES — status="declined" with the `decline` object `chiruta/contracts/
run_result.v1.json` defines, never a `verdict` and never a silent empty
sweep. A typical opening-range breakout spec is exactly this case:
`params: {or_candles: 5}`, with a signal that reads nothing else from
`params` except an optional `target_R`. The decline message
states what the spec would need to add — at least one numeric `params.*`
entry whose grid changes the engine's output on this in-sample data —
rather than a bare refusal.

THE GRID IS PROPORTIONAL, NOT ADDITIVE, AND THAT IS A DELIBERATE DEPARTURE
FROM `_trials.param_grid`. `param_grid` sweeps `setup_bars`,
a bar COUNT with a natural unit of one bar, by an additive radius
(base +/- 4). A declared signal parameter has no such natural unit — `band_pct=0.3`
is a percentage band, `lookback=20` is a bar count, `stop_pct=1.0` is a
percentage stop — so `_trials.signal_param_grid` sweeps PROPORTIONALLY,
`base * {0.5, 0.75, 1.0, 1.25, 1.5}`, beside `param_grid` in that same
module rather than as a second, competing producer: the existing
`chiruta/analyses/_trials.py` producer is extended, not duplicated.
`param_grid` and `trial_matrix` — the functions `dsr_pbo` and
`walk_forward` read — are untouched by it, so neither of those
capabilities' outputs depends on this one.

EACH DECLARED PARAMETER IS SWEPT UNIVARIATELY, HOLDING THE OTHERS AT THEIR
BASE VALUE — the same style `sensitivity.py` uses for its own two independent
sweeps (setup_bars, then commission), not a full factorial cross product.
A strategy with five declared numeric params would cost 5^5 = 3,125 engine
runs under a factorial grid and 5*5 = 25 under this one; the univariate
choice is what keeps a sweep of an arbitrary strategy's params tractable, at
the cost of never reporting an INTERACTION between two parameters. That cost
is stated in the served note.

THE TRIAL COUNT — the sum of every declared parameter's grid size — is
reported as `param_sweep_n_trials`, in the same shape (`*_n_trials` /
`*_trials_source`) `chiruta/analyses/dsr_pbo.py` already publishes its own
setup_bars-grid trial count in (`dsr_n_trials` / `dsr_trials_source`), so a
reader who already knows where to look for one finds the other the same way.
NEITHER `dsr_pbo` NOR THE SHARED HARVEY-LIU-ZHU HURDLE READER IS
AFFECTED BY THIS CAPABILITY: `dsr_pbo` computes its own trial
count independently
via `_trials.param_grid(ctx.config.setup_bars)` — folding `param_sweep`'s
grid into that number would change `dsr_pbo`'s output for every strategy
that declares a swept parameter. `spa_rc`
is the actual consumer of this capability's trial SET (the per-configuration
return series, not just the count) — see `chiruta/analyses/spa_rc.py`.

NO VERDICT, AND NO "BEST". `verdicts` is `[]`: no per-parameter Sharpe
threshold is pre-registered, and reporting one here would be inventing a
gate — nothing consumes these numbers to refuse anything. The
metric `param_sweep_promotes_best` is `False` and the served note says so in
plain language, because a table of Sharpes next to each other invites a
reader to circle the highest one, and the invitation itself is the thing this
docstring exists to refuse.

IN-SAMPLE ONLY. `stage="sensitivity"`, one of the two `IS_ONLY_STAGES`
(`chiruta/engine/guards.py`); the frame is sliced to strictly before
`spec.dates.is_end` before any engine run, exactly as `sensitivity.py` and
`dsr_pbo.py` do.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from chiruta.engine.metrics import cagr, max_drawdown, price2return, sharpe_ratio
from chiruta.engine.plots import bar_chart

from . import Context, register
from ._conditions import build_condition_result, condition_out_dir, now_iso
from ._multitrade import refuse_if_multi_trade
from ._trials import run_config, signal_param_grid

#: `spec.params` entries never swept even when numeric: documented elsewhere
#: as inert for the signal (the engine slices `setup_bars` positionally; the
#: signal never reads this value) — see `chiruta/analyses/sensitivity.py`.
INERT_PARAMS = frozenset({"or_candles"})

#: Emitted verbatim into `param_sweep_trials_source`, the same role
#: `chiruta/analyses/dsr_pbo.py:TRIALS_SOURCE` plays for its own grid: a
#: reader of a bare result.json can tell where the trial count came from
#: without opening this module.
TRIALS_SOURCE = ("chiruta/analyses/param_sweep.py:declared_parameters + "
                 "chiruta/analyses/_trials.py:signal_param_grid — the "
                 "declared spec.params grid this run actually evaluated")


def declared_parameters(spec_params: dict | None) -> dict:
    """The subset of `spec.params` this capability may sweep.

    Numeric (`int`/`float`), non-null, not `bool` (a Python `bool` IS an
    `int`; sweeping True/False proportionally is not a question this
    function will pretend to answer), and not a name in `INERT_PARAMS`.
    Order-preserving over the input dict, so a served table's column order
    matches the strategy.yaml author's own.
    """
    out: dict = {}
    for key, value in (spec_params or {}).items():
        if key in INERT_PARAMS:
            continue
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            out[key] = value
    return out


def _run_point(frame: pd.DataFrame, config, params: dict, generate) -> dict:
    """One frozen-engine run at `params` -> Sharpe/CAGR/MDD/n_trades.

    Routed through `analyses._trials.run_config`, the shared thin wrapper
    over `chiruta.engine.engine.run_backtest` — "the existing producer", not
    a second hand-rolled call site (this module's docstring).
    """
    results = run_config(frame, config, params, generate)
    returns = price2return(results["AUM"].values)
    return {"sharpe": float(sharpe_ratio(returns)),
            "cagr": float(cagr(returns)),
            "mdd": float(max_drawdown(returns)),
            "n_trades": int(results["in_trade"].sum())}


def sweep_one(frame: pd.DataFrame, config, base_params: dict, generate,
              key: str) -> pd.DataFrame:
    """Univariate grid for one declared parameter; every other declared
    parameter (and every engine config field) is held at its base value."""
    grid = signal_param_grid(base_params[key])
    rows = []
    for value in grid:
        params = {**base_params, key: value}
        rows.append({key: value, **_run_point(frame, config, params,
                                              generate)})
    return pd.DataFrame(rows)


def _decline(spec_params: dict | None) -> dict:
    declared = sorted((spec_params or {}).keys())
    return {
        # the decline shape chiruta/analyses/_conditions.py documents
        "requested_capability": "param_sweep",
        "reason": (
            "spec.params declares no numeric signal parameter this "
            "capability may sweep. "
            + (f"Its declared keys are {declared}, "
               if declared else "It declares no params at all, ")
            + f"and every numeric one is either absent or a known-inert "
            f"engine-analog key ({sorted(INERT_PARAMS)}, documented as "
            "inert in chiruta/analyses/sensitivity.py — the engine slices the "
            "setup window positionally and the signal never reads that "
            "value). To run param_sweep, strategy.yaml's spec.params block "
            "would need to declare at least one numeric entry whose grid "
            "changes the engine's output on this in-sample data — e.g. a "
            "lookback period, a threshold, or a band width such as "
            "band_pct."),
    }


#: The engine-output columns a sweep row carries. Two grid points that agree
#: on all four produced the same backtest, so the parameter moved nothing.
_OUTPUT_COLS = ("sharpe", "cagr", "mdd", "n_trades")


def consumed_parameters(sweeps: dict[str, pd.DataFrame]
                        ) -> tuple[list[str], list[str], list[str]]:
    """`(consumed, inert, undetermined)` — which declared parameters
    CHANGED THE ENGINE'S OUTPUT on this in-sample data.

    THIS IS MEASURED, NOT TRUSTED, AND NARROWED TO WHAT WAS MEASURED.
    `declared_parameters` accepts any numeric `spec.params` entry, and
    calling every one of them a trial the signal "actually consumes" would
    be a claim about `generate()`'s SOURCE CODE this function never reads
    (an identifier not read from its producer is a claim, not a fact).
    What IS observed is narrower and honest: whether
    the tested grid points produced the SAME Sharpe/CAGR/MDD/n_trades on
    THIS window. A parameter `generate()` genuinely ignores will always
    look identical this way, but so can a parameter it reads if none of
    the tested grid values happen to cross a decision boundary on this
    particular sample — the observation cannot distinguish those two
    causes, and does not claim to:

      * **consumed** — at least two grid points and at least two distinct
        output rows. Some grid value changed the backtest on this sample.
      * **inert** — at least two grid points, all outputs identical. No
        tested grid value changed anything on this sample, whatever the
        reason.
      * **undetermined** — fewer than two grid points, so nothing could
        vary and neither claim can be made. Deliberately NOT merged into
        `inert`: "we could not tell" is a different statement from "it
        changed nothing", and this package does not report the second
        when it only established the first.
    """
    consumed, inert, undetermined = [], [], []
    for key, df in sweeps.items():
        if len(df) < 2:
            undetermined.append(key)
            continue
        outputs = df[list(_OUTPUT_COLS)]
        if len(outputs.drop_duplicates()) < 2:
            inert.append(key)
        else:
            consumed.append(key)
    return consumed, inert, undetermined


def effective_trial_count(sweeps: dict[str, pd.DataFrame]) -> int:
    """Grid points belonging to CONSUMED parameters only.

    `chiruta/analyses/dsr_pbo.py` and the Harvey-Liu-Zhu hurdle read this
    number AS the number of trials, and a multiple-testing correction is a
    function of
    how many DISTINCT things were tried. Five identical runs are one trial;
    counting them as five inflates the correction against every later
    capability that reads it.
    """
    consumed, _inert, _undetermined = consumed_parameters(sweeps)
    return sum(len(sweeps[key]) for key in consumed)


def eligible_trial_set(frame: pd.DataFrame, config, base_params: dict,
                       generate, declared: dict
                       ) -> tuple[dict[str, pd.DataFrame], list[str],
                                 list[str], list[str]]:
    """`(sweeps, consumed, inert, undetermined)` -- runs `sweep_one` for
    every declared parameter and classifies the result with
    `consumed_parameters`.

    THE ONE PRODUCER OF "is this spec eligible for a trial set". `spa_rc`
    shares this function rather than re-deriving a looser rule: declining
    only when `declared_parameters` is empty would let a spec that DECLARES
    a parameter its signal never reads make `param_sweep` decline (on
    inertness) while `spa_rc` ran and tested duplicate columns as though
    they were independent trials. Calling the SAME function both
    capabilities call is the only way two capabilities can be guaranteed to
    agree on one input, short of one calling the other's result — which
    would make spa_rc depend on param_sweep's I/O rather than its own
    re-derivation (spa_rc's module docstring: a live import dependency, not
    a file-on-disk dependency).
    """
    sweeps = {key: sweep_one(frame, config, base_params, generate, key)
             for key in declared}
    consumed, inert, undetermined = consumed_parameters(sweeps)
    return sweeps, consumed, inert, undetermined


def _decline_inert(declared: list[str], inert: list[str],
                   undetermined: list[str],
                   capability: str = "param_sweep") -> dict:
    """No declared parameter changed the engine's output on this in-sample
    data.
    `capability` names WHICH capability is declining -- `spa_rc` calls this
    with its own name so the decline object's
    `requested_capability` is honest about who is refusing, while the
    stated REASON is the same eligibility fact both capabilities share."""
    parts = []
    if inert:
        parts.append(
            "produced byte-identical engine output at every tested grid "
            f"point on this in-sample data: {sorted(inert)}")
    if undetermined:
        parts.append(
            "collapsed to a single grid point, so whether it changes "
            f"anything could not be determined either way: "
            f"{sorted(undetermined)}")
    return {
        # the decline shape chiruta/analyses/_conditions.py documents
        "requested_capability": capability,
        "reason": (
            f"the spec declares {sorted(declared)}, and every one of them "
            "changed no engine output on this in-sample data: "
            + "; ".join(parts) + ". param_sweep reports trials, and a run "
            "that repeats one effective configuration under five labels is "
            "one effective trial whatever the cause -- so it declines "
            "rather than publish a trial count dsr_pbo and the "
            "Harvey-Liu-Zhu hurdle would read as five independent tries. "
            "Declare a parameter whose grid moves this window's engine "
            "output, or correct the spec to drop the ones that do not."),
    }


def _note(out_dir: Path, ctx: Context, declared: dict,
         sweeps: dict[str, pd.DataFrame], n_trials: int,
         n_grid_points: int) -> dict:
    path = Path(out_dir) / "param_sweep.md"
    sections = []
    for key, df in sweeps.items():
        base = declared[key]
        rows = "\n".join(
            f"| {row[key]:g} | {row['sharpe']:.4f} | {row['cagr']:.4f} | "
            f"{row['mdd']:.4f} | {row['n_trades']:,} |"
            for row in df.to_dict("records"))
        sections.append(
            f"### `{key}` (base {base:g})\n\n"
            "| value | Sharpe | CAGR | MDD | trades |\n"
            "|---|---|---|---|---|\n" + rows + "\n")
    path.write_text(
        f"# {ctx.strategy} — declared-parameter sweep (in-sample)\n\n"
        f"Declared parameters swept: {sorted(declared)}\n"
        f"Grid points evaluated (every parameter's own grid, whatever it "
        f"changed): {n_grid_points}\n"
        f"Trials counted (grid points of parameters that changed engine "
        f"output on this in-sample data): "
        f"{n_trials}\n\n"
        "## REPORTED, NOT A GATE, AND NO CONFIGURATION IS PROMOTED\n\n"
        "Every number below is served as a plain fact about how the "
        "backtest moves as one declared parameter moves, holding every "
        "other declared parameter and every engine config field at its "
        "base value. Nothing in this repository grades these numbers: "
        "`verdicts` is `[]`, no per-parameter Sharpe threshold is "
        "pre-registered, and no configuration "
        "above — including the base row — is marked, ranked or returned "
        "as a recommendation. Reading this table and trading whichever "
        "row has the highest Sharpe is exactly the multiple-testing "
        "hazard `chiruta/analyses/dsr_pbo.py` and "
        "`chiruta/analyses/spa_rc.py` exist to "
        "quantify; this capability reports the grid, it does not pick a "
        "winner from it.\n\n"
        "## Univariate, not factorial\n\n"
        "Each declared parameter is swept on its own, holding every other "
        "one at base. A full cross product of N declared parameters would "
        "cost (grid size)^N engine runs and this module does not run it — "
        "so an INTERACTION between two parameters (a Sharpe that only "
        "looks good when both move together) is not visible in this "
        "table.\n\n"
        "## Method\n\n"
        "Grid: `base * {0.5, 0.75, 1.0, 1.25, 1.5}` "
        "(`chiruta/analyses/_trials.py:signal_param_grid`), rounded to the "
        "nearest int and deduplicated when the declared value is itself an "
        "int. "
        "Every point is a full run of the frozen engine "
        "(`chiruta.engine.engine.run_backtest`) with that one `params` entry "
        "replaced; the engine loop itself is never reimplemented.\n\n"
        "All windows are IN-SAMPLE. Nothing here reads a bar at or past "
        "`is_end`.\n\n"
        + "\n".join(sections),
        encoding="utf-8")
    return {"type": "table", "uri": path.as_posix(),
            "label": "param sweep note"}


@register("param_sweep", category="validation", stage="sensitivity",
          description="IS-only sweep over a strategy's DECLARED numeric "
                      "spec.params (excluding the documented-inert "
                      "or_candles), each swept proportionally around its "
                      "base value holding every other declared parameter "
                      "fixed. Reports Sharpe/CAGR/MDD/n_trades per value, "
                      "the grid points evaluated, and the trial count -- "
                      "grid points whose values changed engine output on "
                      "this in-sample data; declines by name when the spec "
                      "declares no such parameter, or when every declared "
                      "parameter changed no engine output on this "
                      "in-sample data. Emits no verdicts and promotes no "
                      "configuration as best.")
def run(ctx: Context) -> dict:
    refuse_if_multi_trade(
        ctx.config, "param_sweep",
        'each sweep row reports `n_trades` as `results["in_trade"].sum()`')
    started_at = now_iso()
    out_dir = condition_out_dir(ctx, "param_sweep")
    spec_params = ctx.spec.get("params")
    declared = declared_parameters(spec_params)

    if not declared:
        metrics = {"param_sweep_n_declared_params": 0}
        return build_condition_result(
            ctx, "param_sweep", out_dir, metrics, [], started_at,
            status="declined", category="validation", verdicts=[],
            decline=_decline(spec_params))

    is_end = pd.Timestamp(ctx.spec["dates"]["is_end"])
    frame = ctx.frame[ctx.frame["day"] < is_end]  # IS-only, like sensitivity
    if frame.empty:
        raise ValueError(
            f"no in-sample data for {ctx.strategy} before is_end "
            f"{is_end.date()}")

    sweeps, consumed, inert, undetermined = eligible_trial_set(
        frame, ctx.config, ctx.params, ctx.generate, declared)
    if not consumed:
        # Every declared parameter is inert or undetermined: there is no
        # trial set here, only one configuration run under several labels.
        return build_condition_result(
            ctx, "param_sweep", out_dir,
            {"param_sweep_n_declared_params": len(declared),
             "param_sweep_n_trials": 0,
             "param_sweep_n_inert_params": len(inert),
             "param_sweep_n_undetermined_params": len(undetermined)},
            [], started_at, status="declined", category="validation",
            verdicts=[],
            decline=_decline_inert(sorted(declared), inert, undetermined))

    n_trials = effective_trial_count(sweeps)
    n_grid_points = sum(len(df) for df in sweeps.values())

    metrics = {
        "param_sweep_n_declared_params": len(declared),
        "param_sweep_n_trials": n_trials,
        "param_sweep_n_grid_points_evaluated": n_grid_points,
        "param_sweep_n_inert_params": len(inert),
        "param_sweep_n_undetermined_params": len(undetermined),
        "param_sweep_consumed_params": ", ".join(sorted(consumed)),
        "param_sweep_trials_source": TRIALS_SOURCE,
        "param_sweep_promotes_best": False,
    }
    if inert or undetermined:
        metrics["param_sweep_inert_caveat"] = (
            "param_sweep_n_trials counts grid points of the "
            f"{len(consumed)} parameter(s) whose grid CHANGED engine "
            f"output on this in-sample data ({', '.join(sorted(consumed))}); "
            f"{len(inert)} inert and {len(undetermined)} undetermined "
            "parameter(s) are swept and reported below but EXCLUDED from "
            "that count, because dsr_pbo and the Harvey-Liu-Zhu hurdle read "
            "it as the number of distinct things tried.")
    artifacts = []
    for key, df in sweeps.items():
        metrics[f"param_sweep_{key}_base"] = float(declared[key])
        metrics[f"param_sweep_{key}_n_points"] = len(df)
        for row in df.to_dict("records"):
            tag = f"{row[key]:g}"
            metrics[f"param_sweep_{key}_{tag}_sharpe"] = float(row["sharpe"])
            metrics[f"param_sweep_{key}_{tag}_cagr"] = float(row["cagr"])
            metrics[f"param_sweep_{key}_{tag}_mdd"] = float(row["mdd"])
            metrics[f"param_sweep_{key}_{tag}_n_trades"] = int(
                row["n_trades"])
        csv_path = out_dir / f"{key}_sweep.csv"
        df.to_csv(csv_path, index=False)
        plot = bar_chart(
            pd.DataFrame({"bucket": df[key], "mean_y": df["sharpe"],
                          "count": df["n_trades"]}),
            "bucket", "mean_y", "count",
            f"Sharpe vs {key} — {ctx.strategy} (IS, REPORTED not gated)",
            key, "Sharpe", out_dir / f"01_{key}_sweep.png")
        artifacts += [{"type": "csv", "uri": csv_path.as_posix(),
                       "label": f"{key} sweep"},
                      {"type": "plot", "uri": Path(plot).as_posix(),
                       "label": f"{key} sweep Sharpe"}]

    artifacts.append(_note(out_dir, ctx, declared, sweeps, n_trials,
                          n_grid_points))
    return build_condition_result(ctx, "param_sweep", out_dir, metrics,
                                  artifacts, started_at, status="pass",
                                  category="validation", verdicts=[])
