"""Tests for the param_sweep validation capability (chiruta/analyses/param_sweep.py).

Covers: the declared-parameter filter
(numeric spec.params entries, `or_candles` excluded as documented-inert), the
decline path when a spec has none, the real sweep on a synthetic band-breakout
fixture whose signal actually reads its declared params (k, m), the trial
count, and that no configuration is promoted as "best".
"""
from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chiruta.analyses import discover, get, make_context, run_capability
from chiruta.analyses._trials import signal_param_grid
from chiruta.analyses.param_sweep import (_decline_inert, consumed_parameters,
                                  declared_parameters,
                                  effective_trial_count)
from chiruta.contracts.loader import validate
from chiruta.engine import guards
from chiruta.engine.data import SyntheticProvider

from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

#: A spec whose declared params are only the documented-inert `or_candles` —
#: the ORB fixture every other capability test already uses. param_sweep
#: must DECLINE on this one; nothing about it changes.
DECLINE_DOC = copy.deepcopy(STRATEGY_DOC)
DECLINE_DOC["spec"]["name"] = "ORB_DECLINE_SYN"

#: A spec whose signal (a percentage-band stop_trigger fixture) reads
#: two declared numeric params — k and m — for real. This is the sweep-runs
#: fixture. Widened window so the stop_trigger backtest has enough days for a
#: non-vacuous IS-only sweep, dates.end past is_end.
SWEEP_DOC = copy.deepcopy(STRATEGY_DOC)
SWEEP_DOC["spec"]["name"] = "BAND_SWEEP_SYN"
SWEEP_DOC["spec"]["dates"] = {"start": "2025-11-03", "is_end": "2026-01-09",
                              "end": "2026-01-13"}
SWEEP_DOC["spec"]["params"] = {"band_pct": 0.3, "stop_pct": 0.5}
SWEEP_DOC["spec"]["signal_ref"] = "tests/fixtures/pct_band_signal.py"
SWEEP_DOC["spec"]["execution"] = {
    "entry_type": "stop_trigger", "stop_fill": "exact", "atr_period": 5,
    "daily_adjustment": "raw",
}
SWEEP_DOC["engine"]["setup_bars"] = 1
IS_END = pd.Timestamp(SWEEP_DOC["spec"]["dates"]["is_end"])

#: A spec that DECLARES a numeric parameter (so `declared_parameters` is
#: non-empty) that the opening-range demo signal never reads (only `target_R`
#: is read, via `params.get`). `param_sweep`
#: declines here on INERTNESS, not on an empty declared set, which is the
#: gap `spa_rc` did not share: it declined only when `declared_parameters`
#: was empty and ran (and tested duplicate columns) on this spec.
INERT_DOC = copy.deepcopy(STRATEGY_DOC)
INERT_DOC["spec"]["name"] = "ORB_INERT_SYN"
INERT_DOC["spec"]["params"] = {"bogus_threshold": 2.0}
# Widened like SWEEP_DOC: spa_rc's bootstrap needs >=10 IS-only daily
# observations per trial, more than the base ORB fixture's Jan 5-9 window.
INERT_DOC["spec"]["dates"] = {"start": "2025-11-03", "is_end": "2026-01-09",
                              "end": "2026-01-13"}


def _ctx_for(doc, tmp_path_factory, name, timestamp):
    tmp = tmp_path_factory.mktemp(name)
    strategy_dir = tmp / doc["spec"]["name"]
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(yaml.safe_dump(doc),
                                                 encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp=timestamp)


@pytest.fixture(scope="module")
def decline_ctx(tmp_path_factory):
    return _ctx_for(DECLINE_DOC, tmp_path_factory, "psweep_decline",
                    "20260901_000000")


@pytest.fixture(scope="module")
def sweep_ctx(tmp_path_factory):
    return _ctx_for(SWEEP_DOC, tmp_path_factory, "psweep_run",
                    "20260901_000001")


@pytest.fixture(scope="module")
def decline_result(decline_ctx):
    return run_capability("param_sweep", decline_ctx)


@pytest.fixture(scope="module")
def sweep_result(sweep_ctx):
    return run_capability("param_sweep", sweep_ctx)


def _outdir(ctx, strategy) -> Path:
    return Path(ctx.results_root) / strategy / "param_sweep" / ctx.timestamp


# -- registration -------------------------------------------------------------

def test_registry_metadata():
    registry = discover()
    assert registry["param_sweep"].category == "validation"
    assert registry["param_sweep"].stage == "sensitivity"
    assert registry["param_sweep"].stage in guards.IS_ONLY_STAGES


# -- declared_parameters (pure) -----------------------------------------------

def test_declared_parameters_excludes_or_candles():
    """or_candles is the documented-inert engine analog (see sensitivity.py)
    — never swept even though it is numeric."""
    assert declared_parameters({"or_candles": 5}) == {}


def test_declared_parameters_excludes_none_and_bool():
    assert declared_parameters({"target_R": None, "flag": True}) == {}


def test_declared_parameters_keeps_real_numeric_entries():
    assert declared_parameters({"band_pct": 0.3, "stop_pct": 0.5, "or_candles": 5}) == {
        "band_pct": 0.3, "stop_pct": 0.5}


def test_declared_parameters_handles_empty_and_missing():
    assert declared_parameters({}) == {}
    assert declared_parameters(None) == {}


# -- signal_param_grid (pure, in _trials.py) ----------------------------------

def test_signal_param_grid_float_base_is_proportional():
    assert signal_param_grid(0.2) == pytest.approx(
        [0.1, 0.15, 0.2, 0.25, 0.3])


def test_signal_param_grid_int_base_rounds_and_dedupes():
    # 2 * (0.5, 0.75, 1.0, 1.25, 1.5) = 1.0, 1.5, 2.0, 2.5, 3.0
    # round-half-even: 1, 2, 2, 2, 3 -> {1, 2, 3}
    assert signal_param_grid(2) == [1, 2, 3]


def test_signal_param_grid_rejects_zero_base():
    with pytest.raises(ValueError, match="nonzero"):
        signal_param_grid(0)


def test_signal_param_grid_rejects_non_numeric_base():
    with pytest.raises(ValueError, match="int or float"):
        signal_param_grid("0.2")


# -- decline path ---------------------------------------------------------

def test_decline_status_and_decline_object(decline_result):
    validate(decline_result)
    assert decline_result["status"] == "declined"
    assert decline_result["capability"] == "param_sweep"
    assert decline_result["verdicts"] == []
    assert "or_candles" in decline_result["decline"]["reason"]


def test_decline_names_what_the_spec_would_need(decline_result):
    reason = decline_result["decline"]["reason"]
    assert "numeric" in reason
    assert "spec.params" in reason


def test_decline_writes_no_sweep_artifacts(decline_ctx, decline_result):
    out = _outdir(decline_ctx, "ORB_DECLINE_SYN")
    assert not list(out.glob("*_sweep.csv"))
    assert decline_result["artifacts"] == [
        a for a in decline_result["artifacts"] if a["type"] == "json"]


# -- the real sweep ---------------------------------------------------------

def test_sweep_runs_and_validates(sweep_result):
    validate(sweep_result)
    assert sweep_result["status"] == "pass"
    assert sweep_result["capability"] == "param_sweep"
    assert sweep_result["verdicts"] == []


def test_sweep_covers_both_declared_params(sweep_result):
    m = sweep_result["metrics"]
    assert m["param_sweep_n_declared_params"] == 2
    for key, base in (("band_pct", 0.3), ("stop_pct", 0.5)):
        assert f"param_sweep_{key}_base" in m
        assert m[f"param_sweep_{key}_base"] == pytest.approx(base)


def test_sweep_trial_count_is_the_sum_of_both_grids(sweep_result):
    m = sweep_result["metrics"]
    assert m["param_sweep_n_trials"] == len(signal_param_grid(0.2)) * 2
    assert "analyses/param_sweep.py" in m["param_sweep_trials_source"]


def test_sweep_never_touches_data_at_or_after_is_end(sweep_ctx, monkeypatch):
    """Spy proof, the same shape sensitivity.py's own test uses: every point
    is a real frozen-engine run whose frame never reaches is_end."""
    import chiruta.analyses.param_sweep as mod
    seen_max_days = []
    real_run_config = mod.run_config

    def spy(frame, config, params, generate):
        seen_max_days.append(frame["day"].max())
        return real_run_config(frame, config, params, generate)

    monkeypatch.setattr(mod, "run_config", spy)
    ctx2 = sweep_ctx
    result = get("param_sweep").fn(
        __import__("dataclasses").replace(ctx2, timestamp="20260901_000002"))
    validate(result)
    assert seen_max_days, "the spy never ran — the sweep took no points"
    assert all(d < IS_END for d in seen_max_days)


def test_sweep_promotes_no_best(sweep_result):
    assert sweep_result["metrics"]["param_sweep_promotes_best"] is False
    note = [a for a in sweep_result["artifacts"] if a["type"] == "table"][0]
    text = Path(note["uri"]).read_text(encoding="utf-8")
    assert "no configuration" in text.lower()
    assert "REPORTED" in text or "reported" in text


def test_sweep_writes_one_csv_and_one_chart_per_declared_param(
        sweep_ctx, sweep_result):
    out = _outdir(sweep_ctx, "BAND_SWEEP_SYN")
    for key in ("band_pct", "stop_pct"):
        assert (out / f"{key}_sweep.csv").exists()
        matches = list(out.glob(f"*{key}*.png"))
        assert matches, f"no chart written for {key}"


def test_every_artifact_exists_and_pngs_are_pngs(sweep_result):
    png_magic = b"\x89PNG\r\n\x1a\n"
    for art in sweep_result["artifacts"]:
        path = Path(art["uri"])
        assert path.exists()
        assert path.stat().st_size > 0
        if path.suffix.lower() == ".png":
            assert path.read_bytes()[:8] == png_magic


# -- inert parameters are detected, not trusted ------------------------------

def _sweep(key, values, sharpes):
    return pd.DataFrame({key: values, "sharpe": sharpes,
                         "cagr": [0.1] * len(values),
                         "mdd": [-0.2] * len(values),
                         "n_trades": [40] * len(values)})


def test_a_parameter_whose_trials_are_all_identical_is_inert():
    """`declared_parameters` accepts any numeric spec.params entry, so the
    capability must not simply call them trials the signal 'actually
    consumes'. A parameter generate() ignores produces byte-identical
    engine output at every grid point; that is observable, so it is observed
    rather than assumed."""
    sweeps = {"unused": _sweep("unused", [5, 8, 10, 12, 15], [0.9] * 5),
              "band_pct": _sweep("band_pct", [1, 2, 3], [0.4, 0.7, 0.5])}
    consumed, inert, undetermined = consumed_parameters(sweeps)
    assert consumed == ["band_pct"]
    assert inert == ["unused"]
    assert undetermined == []


def test_a_single_point_grid_is_undetermined_not_inert():
    """A grid that collapsed to one point cannot demonstrate consumption
    either way. 'We could not tell' is a different statement from 'it is
    ignored', and the two must not be merged."""
    sweeps = {"tiny": _sweep("tiny", [1], [0.5])}
    consumed, inert, undetermined = consumed_parameters(sweeps)
    assert consumed == []
    assert inert == []
    assert undetermined == ["tiny"]


def test_the_trial_count_handed_downstream_counts_only_consumed_parameters():
    """dsr_pbo and the Harvey-Liu-Zhu hurdle read this
    number AS the number of trials. Five identical runs are one trial, not
    five, and reporting five would inflate the multiple-testing correction
    those two capabilities apply."""
    sweeps = {"unused": _sweep("unused", [5, 8, 10, 12, 15], [0.9] * 5),
              "band_pct": _sweep("band_pct", [1, 2, 3], [0.4, 0.7, 0.5])}
    assert effective_trial_count(sweeps) == 3


def test_the_decline_names_what_the_spec_declares_versus_what_was_consumed():
    obj = _decline_inert(["band_pct", "unused"], ["unused"], [])
    assert obj["requested_capability"] == "param_sweep"
    assert "unused" in obj["reason"]
    assert "band_pct" in obj["reason"]


# -- end to end: a genuinely inert declared parameter -----------------------

@pytest.fixture(scope="module")
def inert_ctx(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("inert")
    strategy_dir = tmp / INERT_DOC["spec"]["name"]
    strategy_dir.mkdir()
    (strategy_dir / "strategy.yaml").write_text(
        yaml.safe_dump(INERT_DOC), encoding="utf-8")
    return make_context(strategy_dir, SyntheticProvider(seed=42),
                        results_root=tmp / "results", root=REPO_ROOT,
                        timestamp="20260902_000000")


def test_param_sweep_declines_on_a_declared_but_unread_parameter(inert_ctx):
    result = run_capability("param_sweep", inert_ctx)
    validate(result)
    assert result["status"] == "declined"
    assert "bogus_threshold" in result["decline"]["reason"]


# -- claim narrowed to what is measured, not proved -------------------------

def test_decline_reason_does_not_claim_generate_never_reads_it(inert_ctx):
    """'the signal does not read them' / 'generate()
    actually consumes' claims PRODUCER BEHAVIOR this capability never reads
    from generate() -- only sameness of output on THIS in-sample data is
    observed (an identifier not read from its producer is a claim, not a
    fact). The reason is narrowed to what was measured."""
    result = run_capability("param_sweep", inert_ctx)
    reason = result["decline"]["reason"]
    assert "changed no engine output on this in-sample data" in reason
    assert "does not read" not in reason
    assert "actually consumes" not in reason


def test_registered_description_does_not_overclaim_consumption():
    desc = discover()["param_sweep"].description
    assert "changed engine output" in desc or "changed no engine output" in desc
    assert "actually consumes" not in desc
    assert "demonstrably consumes" not in desc


def test_the_note_states_exactly_what_n_trials_counts_and_serves_grid_points(
        sweep_result):
    """`param_sweep_n_trials` counts grid points of
    parameters that CHANGED output on this sample -- not parameters
    'consumed' by generate(), a claim never verified from the producer.
    `param_sweep_n_grid_points_evaluated` is served beside it so a reader
    sees both the filtered count and the total evaluated."""
    m = sweep_result["metrics"]
    assert "param_sweep_n_grid_points_evaluated" in m
    assert m["param_sweep_n_grid_points_evaluated"] >= m["param_sweep_n_trials"]
    uri = next(a["uri"] for a in sweep_result["artifacts"]
              if a["uri"].endswith("param_sweep.md"))
    text = Path(uri).read_text(encoding="utf-8")
    assert "grid points of parameters that changed" in text
