"""Guards: hash pin, lookahead audit, stage gates, manifest, OOS lock."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chiruta.engine.guards import (
    ENGINE_HASH_FILENAME,
    EngineIntegrityError,
    GuardError,
    LookaheadError,
    OOSLockError,
    StageGateError,
    assert_oos_allowed,
    check_stage_dates,
    compute_engine_hash,
    data_hash,
    load_manifest,
    lock_oos,
    lock_oos_file,
    lookahead_audit,
    oos_gate,
    pin_engine_hash,
    record_oos_run,
    record_stage,
    save_manifest,
    spec_hash,
    strategy_lock_hash,
    verify_or_die,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pin_write_that_alters_bytes_is_caught(tmp_path, monkeypatch):
    """The check is aimed at the ARTIFACT, not at the bytes we meant to write.

    A text-mode writer passes every in-memory check and ships a different
    file, so the writer re-reads from disk and compares. Simulated here by a
    writer that alters what lands.
    """
    core = _fake_core(tmp_path)
    real_write_bytes = Path.write_bytes

    def crlf_writer(self, data):
        return real_write_bytes(self, data.replace(b"\n", b"\r\n"))

    monkeypatch.setattr(Path, "write_bytes", crlf_writer)
    with pytest.raises(GuardError, match="re-read"):
        pin_engine_hash(core)


# -- (a) engine hash ----------------------------------------------------------

def _fake_core(tmp_path, contents=("print(1)\n", "x = 2\n")):
    core = tmp_path / "core"
    core.mkdir(parents=True)
    for i, body in enumerate(contents):
        (core / f"mod{i}.py").write_text(body, encoding="utf-8")
    return core


def test_tampered_core_file_fails_verify(tmp_path):
    core = _fake_core(tmp_path)
    pin_engine_hash(core)
    verify_or_die(core)  # freshly pinned -> passes
    (core / "mod0.py").write_text("print(1)  # tampered\n", encoding="utf-8")
    with pytest.raises(EngineIntegrityError, match="drifted"):
        verify_or_die(core)


def test_missing_pin_fails_verify(tmp_path):
    core = _fake_core(tmp_path)
    with pytest.raises(EngineIntegrityError, match="unpinned"):
        verify_or_die(core)


def test_hash_is_line_ending_invariant(tmp_path):
    a = _fake_core(tmp_path / "a", ("x = 1\ny = 2\n",))
    b = tmp_path / "b" / "core"
    b.mkdir(parents=True)
    (b / "mod0.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    assert compute_engine_hash(a) == compute_engine_hash(b)


def test_repo_engine_hash_is_pinned_and_valid():
    verify_or_die(REPO_ROOT / "chiruta" / "engine")


def test_pin_file_is_written_as_lf_bytes(tmp_path):
    """The pin lands as LF bytes on Windows too.

    `write_text` translates every \\n to \\r\\n on this platform, so the
    convention `compute_engine_hash` applies on the READ path (CRLF
    normalized before hashing) was applied in one direction only. Nothing
    breaks today — `verify_or_die` reads the pin through `.strip()` — so this
    asserts the bytes rather than any behaviour that depends on them.
    """
    core = _fake_core(tmp_path)
    digest = pin_engine_hash(core)
    raw = (core / ENGINE_HASH_FILENAME).read_bytes()
    assert b"\r\n" not in raw
    assert raw == (digest + "\n").encode("utf-8")


def test_spec_hash_excludes_notes_and_tracks_version():
    spec = {"contract": "strategy_spec.v2", "version": 1, "symbol": "SYN"}
    with_notes = {**spec, "notes": "irrelevant commentary"}
    assert spec_hash(spec) == spec_hash(with_notes)
    assert spec_hash(spec) != spec_hash({**spec, "version": 2})
    assert len(spec_hash(spec)) == 64


def test_data_hash_sorted_and_content_sensitive(tmp_path):
    (tmp_path / "a.parquet").write_bytes(b"AAA")
    (tmp_path / "b.parquet").write_bytes(b"BBB")
    files = [tmp_path / "a.parquet", tmp_path / "b.parquet"]
    h1 = data_hash(files, tmp_path)
    h2 = data_hash(list(reversed(files)), tmp_path)  # order-independent
    assert h1 == h2
    (tmp_path / "a.parquet").write_bytes(b"AAX")
    assert data_hash(files, tmp_path) != h1


# -- (b) lookahead audit ------------------------------------------------------

def _day(n_bars=6, seed=3):
    rng = np.random.default_rng(seed)
    base = 100 + np.cumsum(rng.normal(0, 0.2, n_bars))
    return pd.DataFrame({
        "caldt": pd.date_range("2026-01-06 09:30", periods=n_bars, freq="min"),
        "open": base, "high": base + 0.3, "low": base - 0.3,
        "close": base + rng.normal(0, 0.1, n_bars),
        "volume": np.full(n_bars, 5000),
    })


SETUP_N = 2


def _honest_signal(day):
    """Engine-style: slice at setup_n, compute only from the setup window."""
    setup = day.iloc[:SETUP_N]
    side = int(np.sign(setup["close"].iloc[-1] - setup["open"].iloc[0]))
    if side == 0:
        return 0, None, None
    level = setup["low"].min() if side == 1 else setup["high"].max()
    return side, level, None


def _leaky_signal(day):
    """Peeks at the DAY close — exactly the leak the audit must catch."""
    side = int(np.sign(day["close"].iloc[-1] - day["open"].iloc[0]))
    return side, day["low"].min(), None  # min over ALL bars: also leaky


def test_honest_signal_passes_audit():
    lookahead_audit(_day(), _honest_signal, SETUP_N)


def test_leaky_signal_caught_by_audit():
    with pytest.raises(LookaheadError, match="lookahead detected"):
        lookahead_audit(_day(), _leaky_signal, SETUP_N)


def test_stop_trigger_mode_forbids_last_setup_bar_hlc():
    def uses_last_setup_close(day):
        setup = day.iloc[:1]
        return [(1, setup["close"].iloc[0] + 1.0, setup["close"].iloc[0], None)]

    def uses_last_setup_open(day):
        setup = day.iloc[:1]
        o = setup["open"].iloc[0]
        return [(1, o + 1.0, o - 1.0, None)]

    lookahead_audit(_day(), uses_last_setup_open, 1, entry_type="stop_trigger")
    with pytest.raises(LookaheadError):
        lookahead_audit(_day(), uses_last_setup_close, 1,
                        entry_type="stop_trigger")


# -- (c) manifest -------------------------------------------------------------

def test_manifest_roundtrip_and_immutability(tmp_path):
    path = tmp_path / "manifest.json"
    m0 = load_manifest(path, strategy="ORB_SYN")
    assert m0["strategy"] == "ORB_SYN" and m0["stages"] == {}
    m1 = record_stage(m0, "backtest", config_hash="a" * 64,
                      data_hash_value="b" * 64, timestamp="2026-07-12T00:00:00")
    assert m0["stages"] == {}, "record_stage must not mutate its input"
    assert m1["stages"]["backtest"]["config_hash"] == "a" * 64
    save_manifest(path, m1)
    assert load_manifest(path)["stages"]["backtest"]["data_hash"] == "b" * 64


def _one_stage_manifest(path):
    return record_stage(load_manifest(path, strategy="ORB_SYN"), "backtest",
                        config_hash="a" * 64, data_hash_value="b" * 64,
                        timestamp="2026-07-12T00:00:00")


def test_manifest_is_written_as_lf_bytes(tmp_path):
    """`save_manifest` opened its temp file in TEXT mode with no `newline=`,
    so every locked strategy's `manifest.json` carried CRLF on Windows.
    Nothing byte-compares a manifest today (JSON is newline-insensitive), so
    this asserts the bytes — the point is stopping regeneration, not fixing a
    live failure."""
    path = tmp_path / "manifest.json"
    manifest = _one_stage_manifest(path)
    save_manifest(path, manifest)
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert raw == (json.dumps(manifest, indent=2) + "\n").encode("utf-8")


def test_manifest_write_that_alters_bytes_is_caught(tmp_path, monkeypatch):
    """Same precedent as the pin: verify what LANDED, after os.replace."""
    path = tmp_path / "manifest.json"
    manifest = _one_stage_manifest(path)
    real_replace = os.replace

    def altering_replace(src, dst):
        real_replace(src, dst)
        target = Path(dst)
        target.write_bytes(target.read_bytes().replace(b"\n", b"\r\n"))

    monkeypatch.setattr("chiruta.engine.guards.os.replace", altering_replace)
    with pytest.raises(GuardError, match="re-read"):
        save_manifest(path, manifest)


# -- (d) stage gates ----------------------------------------------------------

def test_is_only_stages_refuse_dates_past_is_end():
    check_stage_dates("conditions", "2022-12-30", "2023-01-01")  # inside IS
    check_stage_dates("backtest", "2026-01-01", "2023-01-01")    # not gated
    for stage in ("conditions", "sensitivity"):
        with pytest.raises(StageGateError, match="IS-only"):
            check_stage_dates(stage, "2023-06-01", "2023-01-01")


# -- (e) OOS one-shot lock ----------------------------------------------------

SPEC_V1 = {"contract": "strategy_spec.v2", "name": "ORB_SYN", "version": 1,
           "symbol": "SYN", "params": {"or_candles": 5}}


def test_oos_refused_when_not_locked(tmp_path):
    path = tmp_path / "manifest.json"
    with pytest.raises(OOSLockError, match="not locked"):
        assert_oos_allowed(path, SPEC_V1)
    assert len(load_manifest(path)["oos"]["attempts"]) == 1  # refusal logged


def test_oos_rerun_without_version_bump_raises(tmp_path):
    path = tmp_path / "manifest.json"
    m = lock_oos(load_manifest(path, "ORB_SYN"), SPEC_V1)
    save_manifest(path, m)

    m = assert_oos_allowed(path, SPEC_V1)          # first run allowed
    save_manifest(path, record_oos_run(m, SPEC_V1))

    with pytest.raises(OOSLockError, match="one-shot"):
        assert_oos_allowed(path, SPEC_V1)           # same version -> refused

    attempts = load_manifest(path)["oos"]["attempts"]
    assert [a["allowed"] for a in attempts] == [True, False]


def test_oos_version_bump_flow(tmp_path):
    path = tmp_path / "manifest.json"
    m = lock_oos(load_manifest(path, "ORB_SYN"), SPEC_V1)
    m, allowed, _ = oos_gate(m, SPEC_V1)
    assert allowed
    m = record_oos_run(m, SPEC_V1)
    save_manifest(path, m)

    spec_v2 = {**SPEC_V1, "version": 2, "params": {"or_candles": 6}}
    # Changed config without re-lock: hash no longer matches the lock.
    with pytest.raises(OOSLockError, match="does not match the lock"):
        assert_oos_allowed(path, spec_v2)
    # Re-lock requires the bump (v2 > locked v1) and then permits one run.
    m = lock_oos(load_manifest(path), spec_v2)
    save_manifest(path, m)
    assert_oos_allowed(path, spec_v2)

    # But changing config while KEEPING the version cannot re-lock.
    drifted_same_version = {**spec_v2, "params": {"or_candles": 7}}
    with pytest.raises(OOSLockError, match="version"):
        lock_oos(load_manifest(path), drifted_same_version)


def test_lock_is_idempotent_for_same_config():
    m0 = load_manifest(Path("nonexistent-manifest.json"), "ORB_SYN")
    m1 = lock_oos(m0, SPEC_V1)
    m2 = lock_oos(m1, SPEC_V1)
    assert m2["oos"] == m1["oos"]


# -- adversarial-review regressions -------------------------------------------

def test_oos_shot_burns_at_gate_time(tmp_path):
    """A gate pass burns the shot even if the run aborts before being
    recorded — no unlimited peeks via crash-before-record."""
    path = tmp_path / "manifest.json"
    save_manifest(path, lock_oos(load_manifest(path, "ORB_SYN"), SPEC_V1))
    assert_oos_allowed(path, SPEC_V1)   # gate passes; pretend the run crashed
    with pytest.raises(OOSLockError, match="burned"):
        assert_oos_allowed(path, SPEC_V1)


def test_lock_file_wrapper_logs_refused_attempts(tmp_path):
    path = tmp_path / "manifest.json"
    save_manifest(path, lock_oos(load_manifest(path, "ORB_SYN"), SPEC_V1))
    drifted = {**SPEC_V1, "params": {"or_candles": 9}}
    with pytest.raises(OOSLockError):
        lock_oos_file(path, drifted)
    last = load_manifest(path)["oos"]["attempts"][-1]
    assert last["action"] == "lock" and last["allowed"] is False


def test_strategy_lock_hash_covers_signal_and_engine(tmp_path):
    sig = tmp_path / "signal.py"
    sig.write_text("def generate(s, c, p):\n    return 0, None, None\n")
    h1 = strategy_lock_hash(SPEC_V1, {"risk": 0.01}, sig)
    sig.write_text("def generate(s, c, p):\n    return 1, 99.0, None\n")
    h2 = strategy_lock_hash(SPEC_V1, {"risk": 0.01}, sig)
    h3 = strategy_lock_hash(SPEC_V1, {"risk": 0.02}, sig)
    assert len(h1) == 64 and h1 != h2 and h2 != h3


def test_non_integer_version_refused():
    m = load_manifest(Path("nonexistent-manifest.json"), "X")
    for bad in ("2", 2.0, 0, True, None):
        with pytest.raises(OOSLockError, match="positive integer"):
            lock_oos(m, {**SPEC_V1, "version": bad})


def test_spec_hash_known_answer():
    """Pins the spec-hash canonicalization: any recipe drift fails here."""
    spec = {"contract": "strategy_spec.v2", "name": "ORB_SYN",
            "params": {"or_candles": 5}, "symbol": "SYN", "version": 1}
    assert spec_hash(spec) == (
        "cfc434c39ef095657f5a8d58847599c01a5c9a9e32b12461a1c9ea193d28b972")


def test_threshold_leak_caught_by_structural_trials():
    """1% noise alone misses coarse threshold leaks; truncation must not."""
    day = _day()
    day["close"] = np.linspace(100.0, 110.0, len(day))  # setup ~100, EOD 110
    thresh = 105.0

    def leak(d):
        return (1 if d["close"].iloc[-1] > thresh else -1, 1.0, None)

    with pytest.raises(LookaheadError):
        lookahead_audit(day, leak, SETUP_N)


def test_bar_count_leak_caught():
    def leak(d):
        return (1 if len(d) % 2 == 0 else -1, 1.0, None)

    with pytest.raises(LookaheadError):
        lookahead_audit(_day(6), leak, SETUP_N)  # extension trial flips parity


def test_timestamp_leak_caught():
    def leak(d):
        return (int(pd.Timestamp(d["caldt"].iloc[-1]).minute), 1.0, None)

    with pytest.raises(LookaheadError):
        lookahead_audit(_day(), leak, SETUP_N)


def test_extra_column_leak_caught():
    day = _day()
    day["vwap"] = day["close"].cumsum() / np.arange(1, len(day) + 1)

    def leak(d):
        return (float(d["vwap"].iloc[-1]), 1.0, None)

    with pytest.raises(LookaheadError):
        lookahead_audit(day, leak, SETUP_N)


def test_small_volume_leak_caught():
    day = _day()
    day["volume"] = 10  # tiny volumes defeated the old truncated jitter

    def leak(d):
        return (float(d["volume"].iloc[-1]), 1.0, None)

    with pytest.raises(LookaheadError):
        lookahead_audit(day, leak, SETUP_N)


def test_unknown_entry_type_raises():
    with pytest.raises(GuardError, match="entry_type"):
        lookahead_audit(_day(), _honest_signal, SETUP_N,
                        entry_type="Stop_Trigger")


def test_vacuous_audit_raises():
    with pytest.raises(GuardError, match="vacuous"):
        lookahead_audit(_day(3), _honest_signal, 3)


def test_array_returning_honest_signal_not_flagged():
    def honest_array(d):
        setup = d.iloc[:SETUP_N]
        return np.array([1.0, float(setup["low"].min())])

    lookahead_audit(_day(), honest_array, SETUP_N)  # must pass, not crash


def test_defensive_stop_trigger_signal_not_flagged():
    """Garbled last-setup bar stays coherent, so input-validating honest
    signals (low <= open <= high) are not false-positived."""
    def defensive(d):
        setup = d.iloc[:1]
        o = setup["open"].iloc[0]
        if not (setup["low"].iloc[0] <= o <= setup["high"].iloc[0]):
            return []
        return [(1, o + 1.0, o - 1.0, None)]

    lookahead_audit(_day(), defensive, 1, entry_type="stop_trigger")
