"""make_exploration_context: the signal-only loader and its sibling context.

Toy exploration documents and signal modules are written to tmp dirs, mirroring
the fixture shape of test_daily_features.py / test_capabilities.py. The
exploration path never touches the engine's load_strategy, so everything here
runs on SyntheticProvider with no strategy.yaml anywhere.

The claims under test:
  1. the document is validated BEFORE anything is hashed;
  2. spec_hash is guards.spec_hash — one producer, no new hashing code;
  3. _prepare is one producer of the prepared frame, not two;
  4. the strategy path's setup-contiguity scalars are SILENT here, not zero;
  5. the kept guards still fire on this path;
  6. the events() entry point refuses by name.
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from chiruta import analyses
from chiruta.analyses import (
    Context,
    ExplorationContext,
    ExplorationLoadError,
    make_context,
    make_exploration_context,
)
from chiruta.contracts.loader import ContractValidationError
from chiruta.engine.data import SyntheticProvider
from chiruta.engine.guards import LookaheadError
from tests.analyses.test_capabilities import STRATEGY_DOC
from tests.analyses.test_daily_features import _ExtraColumnProvider

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Same window and same data knobs as STRATEGY_DOC, so the two paths can be
#: compared frame-to-frame (claim 3). Divergence there would mean two producers.
EXPLORATION_DOC = {
    "contract": "exploration_spec.v1",
    "schema_version": 1,
    "name": "PREBREAKOUT_SYN",
    "version": 1,
    "symbol": "SYN",
    "dates": {"start": "2026-01-05", "end": "2026-01-13"},
    "params": {"breakout_k": 0.2},
    "data": {"atr_period": 14, "daily_adjustment": "raw"},
    "signal_ref": "events_under_test.py",
}

BASE_EVENTS = (
    "import pandas as pd\n"
    "\n"
    "def events(frame, params):\n"
    "    days = sorted(frame['day'].unique())\n"
    "    return pd.DataFrame({'day': days, 'x': range(len(days))})\n"
)

HOOK_EVENTS = BASE_EVENTS + (
    "\n"
    "def daily_features(daily, params):\n"
    "    out = daily[['day']].copy()\n"
    "    out['toy_sma_prev'] = (daily['prev_close']\n"
    "                           .rolling(3, min_periods=3).mean())\n"
    "    return out\n"
)


def _write(tmp_path, doc=None, events_src=BASE_EVENTS, name="PREBREAKOUT_SYN"):
    """Write an exploration dir; return it. root=tmp_path resolves signal_ref."""
    doc = copy.deepcopy(EXPLORATION_DOC if doc is None else doc)
    doc["name"] = name
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / doc["signal_ref"]).write_text(events_src, encoding="utf-8")
    edir = tmp_path / name
    edir.mkdir(exist_ok=True)
    (edir / "exploration.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    return edir


def _make(tmp_path, provider=None, **kw):
    return make_exploration_context(
        _write(tmp_path, **kw), provider or SyntheticProvider(seed=42),
        results_root=tmp_path / "results", root=tmp_path,
        timestamp="20260806_000000")


# --- 1. validate before hash -------------------------------------------------

def test_an_unknown_key_is_refused_by_the_contract(tmp_path):
    """additionalProperties:false actually refuses, unlike strategy.yaml.

    The gap this closes: no runtime path validates an installed
    strategy.yaml, so a typo'd key there is silently hashed into spec_hash.
    """
    doc = copy.deepcopy(EXPLORATION_DOC)
    doc["excecution"] = {"entry_type": "next_bar_open"}  # typo, and forbidden
    with pytest.raises(ContractValidationError, match="excecution"):
        _make(tmp_path, doc=doc)


def test_an_execution_block_is_refused_with_a_contract_error_not_an_engine_one(
        tmp_path):
    """The refusal says what is true — a second reason for a separate contract.

    A relaxed strategy_spec.v2 would have reached build_config and complained
    about a missing execution knob: an engine complaint about a document that
    was never meant to reach an engine.
    """
    doc = copy.deepcopy(EXPLORATION_DOC)
    doc["execution"] = {"entry_type": "next_bar_open", "stop_fill": "exact",
                        "atr_period": 5, "daily_adjustment": "raw"}
    with pytest.raises(ContractValidationError) as exc:
        _make(tmp_path, doc=doc)
    assert "execution" in str(exc.value)


def test_validation_runs_before_anything_is_hashed(tmp_path, monkeypatch):
    """Ordering is the claim, so ordering is what is asserted.

    A loader that validated AFTER hashing would raise the same exception from
    the same call and look identical from outside — so the exception type alone
    proves nothing about order. spec_hash is booby-trapped instead: if the
    invalid document reaches it, the test fails with a distinguishable error.
    """
    def _must_not_run(spec):
        raise AssertionError(
            "guards.spec_hash was reached with an unvalidated document")

    monkeypatch.setattr(analyses.guards, "spec_hash", _must_not_run)
    # Invalid in a way that does NOT break frame preparation: `del doc["data"]`
    # would KeyError inside _prepare long before spec_hash, so a loader that
    # validated too late would redden for an unrelated reason and the mutation
    # would prove nothing (the mutation must fail the assertion under test).
    doc = copy.deepcopy(EXPLORATION_DOC)
    doc["excecution"] = {"entry_type": "next_bar_open"}
    with pytest.raises(ContractValidationError):
        _make(tmp_path, doc=doc)


def test_a_missing_document_and_a_non_mapping_document_each_refuse(tmp_path):
    (tmp_path / "EMPTY").mkdir()
    with pytest.raises(ExplorationLoadError, match="missing"):
        make_exploration_context(tmp_path / "EMPTY", SyntheticProvider(seed=42),
                                 root=tmp_path)
    scalar = tmp_path / "SCALAR"
    scalar.mkdir()
    (scalar / "exploration.yaml").write_text("just a string\n", encoding="utf-8")
    with pytest.raises(ExplorationLoadError, match="mapping"):
        make_exploration_context(scalar, SyntheticProvider(seed=42),
                                 root=tmp_path)


# --- 2. spec_hash is the one producer ----------------------------------------

def test_spec_hash_is_guards_spec_hash_over_the_document(tmp_path):
    ctx = _make(tmp_path)
    assert ctx.spec_hash == analyses.guards.spec_hash(ctx.spec)


def test_notes_is_excluded_from_spec_hash_exactly_as_for_a_strategy(tmp_path):
    """The spec-hash exclusion list applies unchanged — no new hashing code."""
    plain = _make(tmp_path / "a")
    doc = copy.deepcopy(EXPLORATION_DOC)
    doc["notes"] = "an annotation, not semantics"
    annotated = _make(tmp_path / "b", doc=doc)
    assert annotated.spec_hash == plain.spec_hash


def test_a_different_data_knob_is_a_different_spec_hash(tmp_path):
    """The reason `data` is a hashed block rather than a runner argument.

    An exploration that sets atr_period 5 instead of the default 14 must not
    share a spec_hash with one that uses the default — they must not silently
    join on spec_hash — which is the key every downstream selector looks results up by.
    """
    five = copy.deepcopy(EXPLORATION_DOC)
    five["data"]["atr_period"] = 5
    assert _make(tmp_path / "a", doc=five).spec_hash != \
        _make(tmp_path / "b").spec_hash


# --- 3. one producer of the prepared frame -----------------------------------

def test_the_prepared_frame_matches_the_strategy_paths_frame(tmp_path):
    """_prepare is THE producer: same inputs, byte-comparable frame.

    STRATEGY_DOC and EXPLORATION_DOC declare the same symbol, window and data
    knobs, and neither signal module defines a hook here, so any divergence
    would mean the extraction left two producers behind rather than one.
    """
    sdir = tmp_path / "ORB_SYN"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(STRATEGY_DOC),
                                        encoding="utf-8")
    strategy = make_context(sdir, SyntheticProvider(seed=42),
                            results_root=tmp_path / "r", root=REPO_ROOT,
                            timestamp="20260806_000000")
    exploration = _make(tmp_path / "e")
    assert list(exploration.frame.columns) == list(strategy.frame.columns)
    pd.testing.assert_frame_equal(exploration.frame, strategy.frame)


def test_the_daily_features_hook_runs_on_the_exploration_path(tmp_path):
    """Discovered on events().__globals__ — the hook is a module property.

    Kept for explorations deliberately: dropping it would give the
    two paths different frames, which is what the shared producer exists to
    prevent.
    """
    ctx = _make(tmp_path, events_src=HOOK_EVENTS)
    assert "toy_sma_prev" in ctx.frame.columns


def test_a_non_causal_hook_raises_on_the_exploration_path(tmp_path):
    """Prefix-invariance is the ONLY causality mechanism on this path.

    An exploration's events() receives the whole frame and no lookahead_audit
    runs over it, so this check covering the hook — and
    covering nothing else — is a fact worth pinning rather than assuming.
    """
    non_causal = BASE_EVENTS + (
        "\n"
        "def daily_features(daily, params):\n"
        "    out = daily[['day']].copy()\n"
        "    out['peek'] = daily['prev_close'].shift(-1)\n"
        "    return out\n")
    with pytest.raises(LookaheadError, match="not causal"):
        _make(tmp_path, events_src=non_causal)


# --- 4. silence, not a measured zero -----------------------------------------

def test_setup_contiguity_scalars_are_absent_from_an_exploration(tmp_path):
    """Paired against the strategy path on purpose — one half proves nothing.

    An absence assertion alone would pass if the scalars had simply stopped
    being emitted everywhere. The strategy half is what makes this a claim
    about the exploration path specifically.

    A fail-closed default chosen for "X is absent"
    must not be reachable by "we never asked about X". There is no setup_bars
    here, so data_setup_contiguity_fail_pct is not 0.0 and not null — the
    question was never asked, and absence is how that is said.
    """
    sdir = tmp_path / "ORB_SYN"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(STRATEGY_DOC),
                                        encoding="utf-8")
    strategy = make_context(sdir, SyntheticProvider(seed=42),
                            results_root=tmp_path / "r", root=REPO_ROOT,
                            timestamp="20260806_000000")
    exploration = _make(tmp_path / "e")

    contiguity_keys = {k for k in strategy.data_coverage
                       if k.startswith("data_setup_")}
    assert contiguity_keys, (
        "the strategy path emits no setup-contiguity scalars, so the "
        "exploration half of this test is comparing against nothing")
    assert "data_setup_contiguity_fail_pct" in contiguity_keys
    assert not contiguity_keys & set(exploration.data_coverage)


# --- 5. the kept guards fire on this path ------------------------------------

def test_a_shadowed_provider_column_is_refused_on_the_exploration_path(tmp_path):
    """_assert_no_shadowed_columns, kept verbatim from the strategy path."""
    with pytest.raises(ValueError, match="merge-renamed column"):
        _make(tmp_path, provider=_ExtraColumnProvider("ATR"))


def test_a_hook_derived_provider_column_is_refused_on_the_exploration_path(
        tmp_path):
    """_assert_no_hook_derived_columns, kept verbatim from the strategy path."""
    with pytest.raises(ValueError, match="prev_open"):
        _make(tmp_path, provider=_ExtraColumnProvider("prev_open"))


def test_verify_or_die_still_covers_an_exploration_run(tmp_path):
    """An exploration reads frozen core, so the pin covers it like everything else.

    Asserted through run_capability's real path rather than by reading the
    source: the engine hash check is the first thing it does, before the
    capability function.
    """
    ctx = _make(tmp_path)
    calls = []
    original = analyses.guards.verify_or_die

    def _spy():
        calls.append(True)
        return original()

    analyses.register("_exploration_probe", "probe", "data", "test-only")(
        lambda c: {"status": "pass", "metrics": {}})
    try:
        analyses.guards.verify_or_die = _spy
        analyses.run_capability("_exploration_probe", ctx)
    finally:
        analyses.guards.verify_or_die = original
        analyses._REGISTRY.pop("_exploration_probe", None)
    assert calls == [True]


# --- 6. the events() entry point ---------------------------------------------

def test_a_module_without_events_is_refused_by_name(tmp_path):
    """generate() is not accepted: one name over two shapes is the failure."""
    strategy_shaped = (
        "def generate(setup_bars, daily_ctx, params):\n"
        "    return 0, None, None\n")
    with pytest.raises(ExplorationLoadError, match="events"):
        _make(tmp_path, events_src=strategy_shaped)


def test_a_missing_signal_ref_is_refused_with_the_path(tmp_path):
    doc = copy.deepcopy(EXPLORATION_DOC)
    doc["signal_ref"] = "nowhere/absent.py"
    edir = tmp_path / "PREBREAKOUT_SYN"
    edir.mkdir()
    (edir / "exploration.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(ExplorationLoadError, match="signal_ref not found"):
        make_exploration_context(edir, SyntheticProvider(seed=42),
                                 root=tmp_path)


def test_events_is_carried_on_the_context_and_is_the_loaded_callable(tmp_path):
    ctx = _make(tmp_path)
    assert callable(ctx.events)
    assert ctx.events.__name__ == "events"
    out = ctx.events(ctx.frame, ctx.params)
    assert isinstance(out, pd.DataFrame) and "day" in out.columns


# --- the sibling context's shape ---------------------------------------------

def test_exploration_context_is_frozen(tmp_path):
    ctx = _make(tmp_path)
    with pytest.raises(Exception):
        ctx.frame = None


def test_exploration_context_carries_no_strategy_definitional_fields(tmp_path):
    """A claim about a type this commit defines, not about a set it does not.

    The four absent fields are the reason for a sibling type over widened
    Context fields: an EngineConfig describes an execution model that does not
    exist here, and lock_hash / manifest_path describe a one-shot gate an
    exploration never enters. Making them Optional on Context would have put a
    None-able field on the path of every committed result in the repo.
    """
    ctx = _make(tmp_path)
    absent = {f for f in ("config", "generate", "lock_hash", "manifest_path")
              if hasattr(ctx, f)}
    assert not absent, f"ExplorationContext gained {sorted(absent)}"
    # Positive half: the provenance it DOES carry, which is what makes the
    # subject honest under run_result.v1.
    for field in ("exploration", "spec", "params", "events", "frame",
                  "results_root", "timestamp", "engine_sha", "spec_hash",
                  "data_hash", "data_coverage", "cache_root"):
        assert hasattr(ctx, field), f"ExplorationContext lost {field}"
    assert ctx.exploration == "PREBREAKOUT_SYN"
    assert ctx.engine_sha == analyses.guards.compute_engine_hash()


def test_exploration_context_is_not_a_context(tmp_path):
    """Two types, so a consumer cannot take one for the other by duck-typing."""
    ctx = _make(tmp_path)
    assert isinstance(ctx, ExplorationContext)
    assert not isinstance(ctx, Context)
