"""Guards: engine hash pin, lookahead audit, manifest state, stage gates,
OOS one-shot lock.

Implements the provenance hash recipes exactly (spec_hash, data_hash) and
the lookahead/stage enforcement hooks. All manifest-mutating functions
return a NEW manifest dict (no in-place mutation); callers persist via
save_manifest.

Hardened against deliberate attempts to defeat it: the OOS shot
burns at gate time, the lock can cover signal bytes + engine section via
strategy_lock_hash, the lookahead audit runs structural trials (large noise,
truncation, extension, timestamp/extra-column garbling), and manifest saves
are atomic.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

ENGINE_HASH_FILENAME = "ENGINE_SHA256"
IS_ONLY_STAGES = ("conditions", "sensitivity")  # hard-refuse dates past is_end
_AUDIT_ENTRY_TYPES = ("next_bar_open", "stop_trigger")
_BAR_COLUMNS = {"caldt", "open", "high", "low", "close", "volume"}


class GuardError(Exception):
    """Base class for every guard refusal."""


class EngineIntegrityError(GuardError):
    """The engine package's hash does not match the pinned ENGINE_SHA256."""


class LookaheadError(GuardError):
    """Signal output changed when post-setup bars were perturbed."""


class StageGateError(GuardError):
    """An IS-only stage was asked to touch dates past is_end."""


class OOSLockError(GuardError):
    """OOS run refused: not locked, config drift, or already used."""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# (a) Engine hash pin
# ---------------------------------------------------------------------------

def _core_py_files(core_dir: Path) -> list[Path]:
    return sorted(p for p in core_dir.rglob("*.py")
                  if "__pycache__" not in p.parts)


def compute_engine_hash(core_dir: Path | str | None = None) -> str:
    """SHA-256 over chiruta/engine/**/*.py: sorted 'relpath:sha256(bytes)'
    lines.

    CRLF is normalized to LF before hashing so git's line-ending conversion
    on Windows checkouts cannot silently change the engine hash. (Known
    narrow collision: a CRLF embedded in a string LITERAL normalizes too —
    accepted deliberately; .gitattributes forces LF to keep the
    working tree canonical.)
    """
    core_dir = Path(core_dir) if core_dir else Path(__file__).resolve().parent
    files = _core_py_files(core_dir)
    if not files:
        raise EngineIntegrityError(f"no *.py files found under {core_dir}")
    lines = []
    for f in files:
        payload = f.read_bytes().replace(b"\r\n", b"\n")
        rel = f.relative_to(core_dir).as_posix()
        lines.append(f"{rel}:{hashlib.sha256(payload).hexdigest()}")
    joined = "\n".join(sorted(lines)).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()


def pin_engine_hash(core_dir: Path | str | None = None) -> str:
    """Regenerate chiruta/engine/ENGINE_SHA256. Re-pin only after reviewing
    the engine diff yourself: the pin is what every later run trusts."""
    core_dir = Path(core_dir) if core_dir else Path(__file__).resolve().parent
    digest = compute_engine_hash(core_dir)
    _write_verified(core_dir / ENGINE_HASH_FILENAME, digest + "\n")
    return digest


def verify_or_die(core_dir: Path | str | None = None) -> None:
    """Called before every run. Raises unless chiruta/engine/**/*.py matches
    the pin."""
    core_dir = Path(core_dir) if core_dir else Path(__file__).resolve().parent
    pin_path = core_dir / ENGINE_HASH_FILENAME
    if not pin_path.exists():
        raise EngineIntegrityError(
            f"{pin_path} missing — engine is unpinned; run "
            "chiruta.engine.guards.pin_engine_hash() to establish the hash")
    pinned = pin_path.read_text(encoding="utf-8").strip()
    actual = compute_engine_hash(core_dir)
    if actual != pinned:
        raise EngineIntegrityError(
            "engine hash mismatch — chiruta/engine/ has drifted from the pin.\n"
            f"  pinned : {pinned}\n  actual : {actual}\n"
            "Every stage fails until you review the diff and re-pin "
            "(chiruta.engine.guards.pin_engine_hash()).")


# ---------------------------------------------------------------------------
# Provenance hashes + lock material
# ---------------------------------------------------------------------------

def spec_hash(spec: dict) -> str:
    """SHA-256 of canonical JSON of the spec, excluding 'notes'."""
    payload = {k: v for k, v in spec.items() if k != "notes"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def data_hash(files: Iterable[Path | str], base_dir: Path | str) -> str:
    """SHA-256 over sorted 'relpath:file-sha256' lines (LF-joined,
    forward slashes, raw stored bytes)."""
    base_dir = Path(base_dir)
    lines = []
    for f in files:
        f = Path(f)
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        rel = f.relative_to(base_dir).as_posix()
        lines.append(f"{rel}:{digest}")
    joined = "\n".join(sorted(lines)).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()


def strategy_lock_hash(spec: dict, engine_section: dict,
                       signal_path: Path | str) -> str:
    """Broad OOS-lock material: spec (minus notes) + the engine
    section + the signal.py bytes. Editing ANY of these after locking makes
    the gate refuse — the narrow spec-only hash let signal/engine edits
    slip through the lock."""
    signal_bytes = Path(signal_path).read_bytes().replace(b"\r\n", b"\n")
    material = {
        "spec": {k: v for k, v in spec.items() if k != "notes"},
        "engine": engine_section,
        "signal_sha256": hashlib.sha256(signal_bytes).hexdigest(),
    }
    canonical = json.dumps(material, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# (b) Lookahead audit
# ---------------------------------------------------------------------------

def _signals_equal(a: Any, b: Any) -> bool:
    if isinstance(a, (np.ndarray, pd.Series)) or isinstance(b, (np.ndarray, pd.Series)):
        try:
            return bool(np.array_equal(np.asarray(a, dtype=float),
                                       np.asarray(b, dtype=float),
                                       equal_nan=True))
        except (TypeError, ValueError):
            return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))):
            return False
        return len(a) == len(b) and all(
            _signals_equal(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    try:
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        return fa == fb
    except (TypeError, ValueError):
        return a == b


def _garble_last_setup_bar(frame: pd.DataFrame, setup_n: int,
                           rng: np.random.Generator) -> None:
    """stop_trigger: perturb the last setup bar's h/l/c COHERENTLY (open
    preserved, bar stays valid: low <= open,close <= high)."""
    last = setup_n - 1
    o = float(frame.loc[last, "open"])
    c = o * (1 + rng.normal(0, 0.05))
    frame.loc[last, "close"] = c
    frame.loc[last, "high"] = max(o, c) * (1 + abs(rng.normal(0, 0.01)))
    frame.loc[last, "low"] = min(o, c) * (1 - abs(rng.normal(0, 0.01)))
    if "volume" in frame.columns:
        frame.loc[last, "volume"] = int(frame.loc[last, "volume"]) * 2 + 1


def _jitter_volume(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Signed jitter with a guaranteed minimum delta of 1 (one-sided or
    truncated-to-zero jitter lets volume leaks through)."""
    v = values.astype(np.int64)
    delta = np.maximum(1, (np.abs(rng.normal(0, 0.05, len(v)))
                           * np.maximum(v, 1)).astype(np.int64))
    sign = rng.choice(np.array([-1, 1]), size=len(v))
    new = np.maximum(0, v + sign * delta)
    unchanged = new == v
    new[unchanged] = v[unchanged] + delta[unchanged]
    return new


def _perturb_post_setup(frame: pd.DataFrame, setup_n: int, scale: float,
                        rng: np.random.Generator) -> None:
    """In-place: garble EVERYTHING about post-setup rows a signal could read:
    OHLC (multiplicative noise, NaNs filled), volume (guaranteed delta),
    caldt (shifted), and every other numeric column (noise + NaN fill)."""
    post = frame.index >= setup_n
    n = int(post.sum())
    if n == 0:
        return
    for col in ("open", "high", "low", "close"):
        vals = frame.loc[post, col].to_numpy(dtype=float)
        nan_mask = np.isnan(vals)
        vals[nan_mask] = rng.normal(100.0, 1.0, int(nan_mask.sum()))
        frame.loc[post, col] = vals * (1 + rng.normal(0, scale, n))
    if "volume" in frame.columns:
        frame.loc[post, "volume"] = _jitter_volume(
            frame.loc[post, "volume"].to_numpy(), rng)
    if "caldt" in frame.columns:
        frame.loc[post, "caldt"] = (
            pd.to_datetime(frame.loc[post, "caldt"])
            + pd.to_timedelta(rng.integers(1, 7, n), unit="m"))
    for col in frame.columns:
        if col in _BAR_COLUMNS or not pd.api.types.is_numeric_dtype(frame[col]):
            continue
        vals = frame.loc[post, col].to_numpy(dtype=float)
        nan_mask = np.isnan(vals)
        vals[nan_mask] = rng.normal(0.0, 1.0, int(nan_mask.sum()))
        frame.loc[post, col] = vals * (1 + rng.normal(0, max(scale, 0.05), n))


def _build_trial(day_data: pd.DataFrame, setup_n: int, entry_type: str,
                 kind: str, scale: float,
                 rng: np.random.Generator) -> pd.DataFrame:
    frame = day_data.copy(deep=True)
    if kind == "truncate":
        frame = frame.iloc[:setup_n].copy()
    elif kind == "extend":
        last = frame.iloc[-1]
        extra_rows = []
        for i in range(1, 4):
            row = last.copy()
            if "caldt" in frame.columns:
                row["caldt"] = pd.Timestamp(last["caldt"]) + pd.Timedelta(minutes=i)
            for col in ("open", "high", "low", "close"):
                row[col] = float(last["close"]) * (1 + rng.normal(0, 0.1))
            extra_rows.append(row)
        frame = pd.concat([frame, pd.DataFrame(extra_rows)], ignore_index=True)
        _perturb_post_setup(frame, setup_n, 0.01, rng)
    else:  # "noise"
        _perturb_post_setup(frame, setup_n, scale, rng)
    if entry_type == "stop_trigger" and setup_n >= 1 and len(frame) >= setup_n:
        _garble_last_setup_bar(frame, setup_n, rng)
    return frame.reset_index(drop=True)


def lookahead_audit(day_data: pd.DataFrame, signal_fn: Callable[[pd.DataFrame], Any],
                    setup_n: int, entry_type: str = "next_bar_open",
                    n_trials: int = 3, noise_scale: float = 0.01,
                    seed: int = 0) -> None:
    """Perturb everything the signal must not see; assert identical output.

    signal_fn(day_data) must be the SAME composed path the engine runs
    (slice at setup_n, build ctx, call generate) and MUST be pure — a
    memoizing wrapper keyed on day identity can defeat any perturbation
    audit. Trials, all of which must leave the signal unchanged:
      1..n_trials : small multiplicative noise on post-setup rows (OHLC,
                    volume with guaranteed delta, shifted caldt, every other
                    numeric column, NaNs filled)
      + large     : 50% noise — catches threshold/quantized leaks
      + truncate  : day cut to the setup window — catches len()/last-bar leaks
      + extend    : synthetic bars appended — catches count/time leaks
    stop_trigger additionally garbles the last setup bar's high/low/close
    coherently (open preserved, bar stays valid).
    Raises LookaheadError on the first differing trial.
    """
    if entry_type not in _AUDIT_ENTRY_TYPES:
        raise GuardError(
            f"unknown entry_type {entry_type!r}; must be one of {_AUDIT_ENTRY_TYPES}")
    day_data = day_data.reset_index(drop=True)
    if entry_type == "next_bar_open" and len(day_data) <= setup_n:
        raise GuardError(
            "lookahead_audit is vacuous: no post-setup bars to perturb "
            f"(setup_n={setup_n}, bars={len(day_data)}) — check setup_n "
            "against the engine config")
    base = signal_fn(day_data)
    rng = np.random.default_rng(seed)
    trials = ([("noise", noise_scale)] * n_trials
              + [("noise", 0.5), ("truncate", 0.0), ("extend", 0.0)])
    for trial_idx, (kind, scale) in enumerate(trials):
        perturbed = _build_trial(day_data, setup_n, entry_type, kind, scale, rng)
        result = signal_fn(perturbed)
        if not _signals_equal(base, result):
            raise LookaheadError(
                f"lookahead detected (trial {trial_idx}, kind={kind}): signal "
                "changed when data past the setup boundary was perturbed.\n"
                f"  base     : {base!r}\n  perturbed: {result!r}")


# ---------------------------------------------------------------------------
# (c) Manifest state
# ---------------------------------------------------------------------------

def _empty_manifest(strategy: str = "") -> dict:
    return {
        "strategy": strategy,
        "stages": {},
        "oos": {"locked": False, "config_hash": None, "version": None,
                "locked_at": None, "locks": [], "runs": [], "attempts": []},
    }


def load_manifest(path: Path | str, strategy: str = "") -> dict:
    path = Path(path)
    if not path.exists():
        return _empty_manifest(strategy)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GuardError(
            f"manifest at {path} is corrupt: {exc}. Do NOT delete it to "
            "recover — that would erase the OOS audit trail; restore it from "
            "git.") from exc
    manifest.setdefault("oos", {}).setdefault("locks", [])
    return manifest


def _verify_written(path: Path, data: bytes) -> None:
    """Re-read from disk and compare. Fatal on disagreement."""
    got = path.read_bytes()
    if got == data:
        return
    raise GuardError(
        f"{path} does not match what was written — intended "
        f"{hashlib.sha256(data).hexdigest()} ({len(data)} bytes), re-read "
        f"{hashlib.sha256(got).hexdigest()} ({len(got)} bytes). The writer "
        "altered the file (line endings are the usual cause).")


def _write_verified(path: Path, text: str) -> None:
    """Write `text` as UTF-8 with LF endings, then verify what LANDED.

    A text-mode writer with no `newline=` turns every \\n into \\r\\n on
    Windows, while the READ paths (compute_engine_hash and
    strategy_lock_hash) normalize CRLF away — the convention would be applied
    in one direction only. The check is aimed at the artifact rather than at
    the intent: a text-mode writer passes every in-memory check and ships a
    different file than the one that was hashed.
    """
    data = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    _verify_written(path, data)


def save_manifest(path: Path | str, manifest: dict) -> None:
    """Atomic write (temp file + os.replace): a crash mid-save cannot corrupt
    the manifest, because corrupt-manifest recovery would reset the lock.

    Binary mode, then verified against what landed — see _write_verified. The
    atomic path cannot use it directly: the bytes go to the temp file and only
    os.replace makes them the manifest, so the re-read has to follow the
    replace.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".manifest.tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
        _verify_written(path, payload)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def record_stage(manifest: dict, stage: str, config_hash: str,
                 data_hash_value: str | None = None,
                 timestamp: str | None = None) -> dict:
    """Return a new manifest with the stage marked complete."""
    m = copy.deepcopy(manifest)
    m["stages"][stage] = {
        "completed_at": timestamp or _utcnow(),
        "config_hash": config_hash,
        "data_hash": data_hash_value,
    }
    return m


# ---------------------------------------------------------------------------
# (d) Stage gates
# ---------------------------------------------------------------------------

def check_stage_dates(stage: str, end_date: str, is_end: str) -> None:
    """conditions/sensitivity hard-refuse any date past is_end."""
    if stage not in IS_ONLY_STAGES:
        return
    if date.fromisoformat(end_date) > date.fromisoformat(is_end):
        raise StageGateError(
            f"stage '{stage}' is IS-only: requested end {end_date} is past "
            f"is_end {is_end}. OOS data is untouchable outside the one-shot "
            "oos stage.")


# ---------------------------------------------------------------------------
# (e) OOS one-shot lock
# ---------------------------------------------------------------------------

def _require_int_version(spec: dict) -> int:
    version = spec.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise OOSLockError(
            f"spec 'version' must be a positive integer, got {version!r} — "
            "the version is the auditable peek counter and must order "
            "unambiguously")
    return version


def lock_oos(manifest: dict, spec: dict, timestamp: str | None = None,
             lock_hash: str | None = None) -> dict:
    """Freeze the config for OOS. Re-locking after a config change requires a
    spec version bump (the auditable peek counter). Pass lock_hash from
    strategy_lock_hash() to cover signal bytes + engine section too — the
    spec-only default leaves those outside the lock."""
    m = copy.deepcopy(manifest)
    version = _require_int_version(spec)
    ch = lock_hash or spec_hash(spec)
    oos = m["oos"]
    if oos["locked"]:
        if oos["config_hash"] == ch:
            return m  # idempotent
        if oos["version"] is not None and version <= oos["version"]:
            raise OOSLockError(
                "config changed after lock: re-locking requires bumping "
                f"'version' in strategy.yaml above {oos['version']} "
                "(auditable peek count).")
    oos.update({"locked": True, "config_hash": ch, "version": version,
                "locked_at": timestamp or _utcnow()})
    oos["locks"].append({"at": oos["locked_at"], "config_hash": ch,
                         "version": version})
    return m


def lock_oos_file(manifest_path: Path | str, spec: dict,
                  timestamp: str | None = None,
                  lock_hash: str | None = None) -> dict:
    """File-level lock: EVERY lock attempt (allowed or refused) is logged to
    the manifest and persisted; refusals then raise."""
    manifest = load_manifest(manifest_path, strategy=spec.get("name", ""))
    ts = timestamp or _utcnow()
    try:
        updated = lock_oos(manifest, spec, ts, lock_hash)
        attempt = {"at": ts, "action": "lock", "allowed": True, "reason": "ok",
                   "version": spec.get("version")}
        updated["oos"]["attempts"].append(attempt)
        save_manifest(manifest_path, updated)
        return updated
    except OOSLockError as exc:
        refused = copy.deepcopy(manifest)
        refused["oos"]["attempts"].append(
            {"at": ts, "action": "lock", "allowed": False, "reason": str(exc),
             "version": spec.get("version")})
        save_manifest(manifest_path, refused)
        raise


def oos_gate(manifest: dict, spec: dict, timestamp: str | None = None,
             lock_hash: str | None = None) -> tuple[dict, bool, str]:
    """Evaluate whether an OOS run may proceed. EVERY attempt is logged into
    the returned manifest, and the shot BURNS AT GATE TIME: a prior allowed
    gate pass for this version refuses, even if that run aborted before
    being recorded (closing the peek-without-record hole)."""
    m = copy.deepcopy(manifest)
    version = _require_int_version(spec)
    ch = lock_hash or spec_hash(spec)
    oos = m["oos"]
    prior_pass = any(a.get("allowed") and a.get("version") == version
                     and a.get("action", "oos") == "oos"
                     for a in oos["attempts"])
    if not oos["locked"]:
        reason = "not locked: run the lock stage first"
    elif oos["config_hash"] != ch:
        reason = ("config hash does not match the lock — config drifted "
                  "after locking; re-lock (version bump required)")
    elif prior_pass or any(r["version"] == version for r in oos["runs"]):
        reason = (f"the OOS set is one-shot and the shot for spec version "
                  f"{version} is already burned (gate passes burn even if "
                  "the run aborted); bump 'version' in strategy.yaml and "
                  "re-lock to justify another look")
    else:
        reason = "ok"
    allowed = reason == "ok"
    oos["attempts"].append({"at": timestamp or _utcnow(), "action": "oos",
                            "config_hash": ch, "version": version,
                            "allowed": allowed, "reason": reason})
    return m, allowed, reason


def assert_oos_allowed(manifest_path: Path | str, spec: dict,
                       timestamp: str | None = None,
                       lock_hash: str | None = None) -> dict:
    """File-level gate: loads, logs the attempt (always persisted), raises on
    refusal, returns the updated manifest when allowed."""
    manifest = load_manifest(manifest_path, strategy=spec.get("name", ""))
    updated, allowed, reason = oos_gate(manifest, spec, timestamp, lock_hash)
    save_manifest(manifest_path, updated)
    if not allowed:
        raise OOSLockError(reason)
    return updated


def record_oos_run(manifest: dict, spec: dict, timestamp: str | None = None,
                   lock_hash: str | None = None) -> dict:
    """Return a new manifest with a successful OOS run recorded."""
    m = copy.deepcopy(manifest)
    m["oos"]["runs"].append({"at": timestamp or _utcnow(),
                             "config_hash": lock_hash or spec_hash(spec),
                             "version": spec["version"]})
    return m
