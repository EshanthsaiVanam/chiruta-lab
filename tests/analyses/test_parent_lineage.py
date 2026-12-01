"""Parent-lineage check for variant strategies.

Toy parent/variant pairs are written to tmp dirs with root=tmp, mirroring the
tests/analyses/test_daily_features.py fixture shape. Most cases call
verify_parent directly; the wiring case goes through make_context, because the
real call site is the whole point.
"""
import copy
import hashlib
from pathlib import Path

import pytest
import yaml

from chiruta.analyses._lineage import ParentLineageError, verify_parent
from chiruta.analyses import make_context
from chiruta.engine import guards
from chiruta.engine.data import SyntheticProvider
from tests.analyses.test_capabilities import STRATEGY_DOC

REPO_ROOT = Path(__file__).resolve().parents[2]

SIG_A = "def generate(setup_bars, daily_ctx, params):\n    return 0, None, None\n"
SIG_B = "def generate(setup_bars, daily_ctx, params):\n    return 1, 100.0, 2.0\n"


def _sha256_lf(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _write_parent(root: Path, name: str = "PARENT", signal_src: str = SIG_A,
                  signal_name: str = "parent_signal.py") -> str:
    """Write a parent strategy dir under root; return its repo-relative path."""
    (root / signal_name).write_bytes(signal_src.encode("utf-8"))
    pdir = root / name
    pdir.mkdir(exist_ok=True)
    doc = copy.deepcopy(STRATEGY_DOC)
    doc["spec"]["name"] = name
    doc["spec"]["signal_ref"] = signal_name
    (pdir / "strategy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    return name


def _variant_spec(parent_dir: str | None, parent_sha: str | None) -> dict:
    spec = copy.deepcopy(STRATEGY_DOC["spec"])
    spec["name"] = "VARIANT"
    if parent_dir is not None:
        spec["parent_strategy"] = parent_dir
    if parent_sha is not None:
        spec["parent_signal_sha256"] = parent_sha
    return spec


# --------------------------------------------------------------- the check

def test_no_parent_fields_is_a_no_op(tmp_path):
    """T1. The overwhelming majority of specs declare no parent."""
    verify_parent(_variant_spec(None, None), tmp_path)


def test_matching_parent_signal_passes(tmp_path):
    """T2."""
    parent = _write_parent(tmp_path)
    spec = _variant_spec(parent, _sha256_lf(SIG_A.encode("utf-8")))
    verify_parent(spec, tmp_path)


def test_drifted_parent_signal_refuses_and_names_both_digests(tmp_path):
    """T3. The parent's signal.py changed after the variant was derived."""
    parent = _write_parent(tmp_path)
    recorded = _sha256_lf(SIG_A.encode("utf-8"))
    spec = _variant_spec(parent, recorded)
    (tmp_path / "parent_signal.py").write_bytes(SIG_B.encode("utf-8"))
    with pytest.raises(ParentLineageError) as exc:
        verify_parent(spec, tmp_path)
    msg = str(exc.value)
    assert recorded in msg
    assert _sha256_lf(SIG_B.encode("utf-8")) in msg
    # The remedy must say what re-recording actually costs.
    assert "RE-RUN" in msg


def test_parent_repointing_its_own_signal_ref_is_caught(tmp_path):
    """T4. The justification for ONE field rather than two.

    The parent's bytes are untouched; only the parent's own signal_ref moves,
    to a different file. A second parent_signal_ref field recorded in the
    VARIANT would still point at the old file and miss this entirely.
    """
    parent = _write_parent(tmp_path)
    spec = _variant_spec(parent, _sha256_lf(SIG_A.encode("utf-8")))
    verify_parent(spec, tmp_path)  # green before the re-point
    (tmp_path / "other_signal.py").write_bytes(SIG_B.encode("utf-8"))
    doc = yaml.safe_load(
        (tmp_path / parent / "strategy.yaml").read_text(encoding="utf-8"))
    doc["spec"]["signal_ref"] = "other_signal.py"
    (tmp_path / parent / "strategy.yaml").write_text(
        yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(ParentLineageError, match="parent signal drift"):
        verify_parent(spec, tmp_path)


@pytest.mark.parametrize("parent_dir,parent_sha", [
    ("PARENT", None),
    (None, "a" * 64),
])
def test_half_recorded_parent_refuses(tmp_path, parent_dir, parent_sha):
    """T5. dependentRequired both ways, enforced at RUNTIME.

    Not redundant with jsonschema: nothing validates an installed
    strategy.yaml against strategy_spec.v2 at runtime, so this pair is
    enforced here or nowhere.
    """
    _write_parent(tmp_path)
    with pytest.raises(ParentLineageError, match="without"):
        verify_parent(_variant_spec(parent_dir, parent_sha), tmp_path)


def test_missing_parent_directory_refuses_naming_the_path(tmp_path):
    """T6a."""
    spec = _variant_spec("NO_SUCH_DIR", "a" * 64)
    with pytest.raises(ParentLineageError, match="no strategy.yaml"):
        verify_parent(spec, tmp_path)


def test_parent_yaml_without_signal_ref_refuses(tmp_path):
    """T6b."""
    pdir = tmp_path / "PARENT"
    pdir.mkdir()
    (pdir / "strategy.yaml").write_text(yaml.safe_dump({"spec": {}}),
                                        encoding="utf-8")
    with pytest.raises(ParentLineageError, match="no spec.signal_ref"):
        verify_parent(_variant_spec("PARENT", "a" * 64), tmp_path)


def test_missing_parent_signal_file_refuses(tmp_path):
    """T6c."""
    parent = _write_parent(tmp_path)
    (tmp_path / "parent_signal.py").unlink()
    with pytest.raises(ParentLineageError, match="does not exist"):
        verify_parent(_variant_spec(parent, "a" * 64), tmp_path)


def test_crlf_parent_signal_hashes_the_same_as_lf(tmp_path):
    """T7. A Windows checkout must not invalidate a recorded parent hash."""
    parent = _write_parent(tmp_path)
    spec = _variant_spec(parent, _sha256_lf(SIG_A.encode("utf-8")))
    verify_parent(spec, tmp_path)
    (tmp_path / "parent_signal.py").write_bytes(
        SIG_A.encode("utf-8").replace(b"\n", b"\r\n"))
    verify_parent(spec, tmp_path)  # same digest, still passes


def test_strategy_lock_hash_is_line_ending_invariant(tmp_path):
    """T8. THE BINDING TEST for the _lineage._signal_sha256 duplicate.

    strategy_lock_hash digests three things and cannot return a signal-only
    digest, so chiruta/analyses/_lineage.py must repeat the engine's CRLF
    normalization (chiruta/engine/guards.py). This asserts that the ENGINE
    ITSELF still normalizes: if it
    ever stops, this goes red and names the duplicate that must follow. A test
    asserting only that the duplicate is self-consistent would attest nothing.

    Nothing else asserts this — tests/core/test_guards.py
    tests the lock hash's SENSITIVITY to signal bytes, never its INVARIANCE to
    line endings.
    """
    spec = copy.deepcopy(STRATEGY_DOC["spec"])
    engine = copy.deepcopy(STRATEGY_DOC["engine"])
    lf, crlf = tmp_path / "lf.py", tmp_path / "crlf.py"
    lf.write_bytes(SIG_A.encode("utf-8"))
    crlf.write_bytes(SIG_A.encode("utf-8").replace(b"\n", b"\r\n"))
    assert lf.read_bytes() != crlf.read_bytes()
    assert (guards.strategy_lock_hash(spec, engine, lf)
            == guards.strategy_lock_hash(spec, engine, crlf))


def test_parent_fields_move_spec_hash_and_lock_hash(tmp_path):
    """T9. The OOS-gate coupling, asserted rather than assumed.

    Both fields are inside spec_hash (whole dict minus 'notes') and therefore
    inside strategy_lock_hash, so editing a recorded parent hash after locking
    makes the gate refuse until 'version' is bumped and the strategy re-locked.
    """
    sig = tmp_path / "s.py"
    sig.write_bytes(SIG_A.encode("utf-8"))
    engine = copy.deepcopy(STRATEGY_DOC["engine"])
    bare = copy.deepcopy(STRATEGY_DOC["spec"])
    withp = _variant_spec("PARENT", "a" * 64)
    withp["name"] = bare["name"]
    edited = copy.deepcopy(withp)
    edited["parent_signal_sha256"] = "b" * 64

    assert guards.spec_hash(bare) != guards.spec_hash(withp)
    assert guards.spec_hash(withp) != guards.spec_hash(edited)
    assert (guards.strategy_lock_hash(bare, engine, sig)
            != guards.strategy_lock_hash(withp, engine, sig))
    assert (guards.strategy_lock_hash(withp, engine, sig)
            != guards.strategy_lock_hash(edited, engine, sig))

    # ... and the gate refuses on that moved hash rather than merely differing.
    manifest = guards.lock_oos(guards.load_manifest(tmp_path / "nope.json"),
                               withp, lock_hash=guards.strategy_lock_hash(
                                   withp, engine, sig))
    _m, allowed, reason = guards.oos_gate(
        manifest, edited,
        lock_hash=guards.strategy_lock_hash(edited, engine, sig))
    assert not allowed
    assert "config hash does not match the lock" in reason


# --------------------------------------------------------------- the wiring

def test_make_context_refuses_a_drifted_parent(tmp_path):
    """T10. The run path (every runner reaches make_context)."""
    parent = _write_parent(tmp_path)
    (tmp_path / "variant_signal.py").write_bytes(SIG_A.encode("utf-8"))
    doc = copy.deepcopy(STRATEGY_DOC)
    doc["spec"]["name"] = "VARIANT"
    doc["spec"]["signal_ref"] = "variant_signal.py"
    doc["spec"]["parent_strategy"] = parent
    doc["spec"]["parent_signal_sha256"] = "c" * 64  # never matches
    sdir = tmp_path / "VARIANT"
    sdir.mkdir()
    (sdir / "strategy.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(ParentLineageError, match="parent signal drift"):
        make_context(sdir, SyntheticProvider(seed=42),
                     results_root=tmp_path / "results", root=tmp_path,
                     timestamp="20260806_000000")
