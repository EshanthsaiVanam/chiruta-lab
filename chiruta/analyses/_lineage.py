"""Parent-lineage check for variant strategies.

A spec that declares `parent_strategy` + `parent_signal_sha256` asserts that it
was derived from a specific parent whose signal.py had specific bytes. This
module is where that assertion is checked, at load time, before anything is
hashed or locked.

Underscore-prefixed so `chiruta.analyses.discover()` skips it — this is a
helper, not a capability, exactly like _conditions.py / _coverage.py.

Scope of the guard, stated here rather than left to be inferred (a guard
whose scope is narrower than the thing it appears to protect is a trap, so
the coverage is spelled out):

  COVERED   the parent's signal.py BYTES, and which file the parent's own
            strategy.yaml points signal_ref at.
  NOT       the parent's spec. A parent whose params or setup_bars changed
            passes this check. That binding belongs to the parent-vs-variant
            comparison; the gap is deliberate, not an oversight.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from chiruta.engine import guards


class ParentLineageError(guards.GuardError):
    """A declared parent is missing, half-recorded, or has drifted.

    Subclasses guards.GuardError so the CLI's existing GuardError handler
    prints it and exits 1 with no change; the engine is not touched to obtain
    that (the engine is frozen).
    """


def _signal_sha256(path: Path) -> str:
    """SHA-256 of signal bytes, CRLF normalized to LF.

    DUPLICATE, deliberately: this is the same normalization the engine
    performs in chiruta/engine/guards.py, and it has to be repeated here because
    strategy_lock_hash digests three things at once (spec + engine section +
    signal digest) and cannot return a signal-only digest.

    The duplicate is bound by tests/analyses/test_parent_lineage.py's
    `test_strategy_lock_hash_is_line_ending_invariant`, which asserts that
    guards.strategy_lock_hash ITSELF still produces one digest for CRLF and LF
    input. If the engine ever stops normalizing, that assertion goes red and names
    this function as the copy that must follow. A test asserting only that this
    function is self-consistent would attest nothing.
    """
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _parent_signal_ref(parent_yaml: Path) -> str:
    """signal_ref read from the PARENT's own strategy.yaml.

    Read with yaml.safe_load rather than chiruta.engine.engine.load_strategy on
    purpose:
    load_strategy execs the parent's signal module and runs build_config, so it
    would both execute arbitrary parent code during a check and raise for
    engine-config reasons that have nothing to do with lineage — muddying the
    refusal this function exists to produce.
    """
    if not parent_yaml.exists():
        raise ParentLineageError(
            f"parent_strategy points at {parent_yaml.parent.as_posix()!r}, "
            f"which has no strategy.yaml ({parent_yaml.as_posix()}). "
            "parent_strategy is a repo-relative DIRECTORY path, not a strategy "
            "name.")
    try:
        raw = yaml.safe_load(parent_yaml.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ParentLineageError(
            f"parent strategy.yaml at {parent_yaml.as_posix()} is not "
            f"parseable: {exc}") from exc
    signal_ref = (raw or {}).get("spec", {}).get("signal_ref")
    if not signal_ref:
        raise ParentLineageError(
            f"parent strategy.yaml at {parent_yaml.as_posix()} declares no "
            "spec.signal_ref, so there is nothing to attest against")
    return signal_ref


def verify_parent(spec: dict, root: Path | str) -> None:
    """Refuse unless a declared parent's signal.py still hashes as recorded.

    No-op for the overwhelming majority of specs, which declare no parent.
    Called from chiruta.analyses.make_context (every run) and from the CLI
    lock command, which does not go through make_context.
    """
    parent_dir = spec.get("parent_strategy")
    declared = spec.get("parent_signal_sha256")
    if parent_dir is None and declared is None:
        return
    # The runtime half of the schema's dependentRequired. NOT redundant with
    # jsonschema: nothing validates an installed <strategy>/strategy.yaml
    # against strategy_spec.v2 at runtime, so this pair is enforced here or
    # nowhere.
    if parent_dir is None or declared is None:
        present, absent = (("parent_signal_sha256", "parent_strategy")
                           if parent_dir is None
                           else ("parent_strategy", "parent_signal_sha256"))
        raise ParentLineageError(
            f"spec declares {present!r} without {absent!r}. The two are "
            "required together (strategy_spec.v2 dependentRequired, both "
            "ways): a half-recorded parent asserts lineage while attesting "
            "nothing.")

    root = Path(root)
    parent_yaml = root / parent_dir / "strategy.yaml"
    signal_path = root / _parent_signal_ref(parent_yaml)
    if not signal_path.exists():
        raise ParentLineageError(
            f"parent {parent_dir!r} points signal_ref at "
            f"{signal_path.as_posix()}, which does not exist — the recorded "
            "parent signal cannot be attested against a missing file")

    actual = _signal_sha256(signal_path)
    if actual != declared:
        raise ParentLineageError(
            f"parent signal drift: {signal_path.as_posix()} no longer hashes "
            f"as this spec records.\n"
            f"  recorded : {declared}\n  actual   : {actual}\n"
            "The parent's signal.py changed after this variant was derived "
            "from it, or parent_strategy points at the wrong directory. "
            "Re-recording parent_signal_sha256 is a RE-RUN, not a metadata "
            "touch: it moves spec_hash, which is the join key for "
            "report.discover_stages and find_results_csv, so every stage "
            "result this variant has produced stops joining. If this variant "
            "is locked it also moves the lock hash, so bump 'version' and "
            "re-lock.")
