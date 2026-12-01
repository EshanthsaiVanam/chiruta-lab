"""Export guard: a closed export folder is never rewritten.

Convention: when a study's export is final, write `FROZEN.txt` into it (use
`freeze_export`). Every later write must go to a NEW folder (`export_v2/`,
`export_v3/`, ...) with its own manifest. `assert_writable_export` refuses a
folder that is frozen, or that sits inside a frozen folder.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

FROZEN_MARKER = "FROZEN.txt"
MANIFEST_NAME = "MANIFEST.sha256"


class FrozenExportError(PermissionError):
    """A write into a frozen export was refused."""


def frozen_ancestor(path: Path | str) -> Path | None:
    """The nearest folder at or above `path` that carries FROZEN.txt."""
    p = Path(path).resolve()
    for d in (p, *p.parents):
        if (d / FROZEN_MARKER).exists():
            return d
    return None


def assert_writable_export(path: Path | str) -> Path:
    """Return `path` (created if missing) unless it is frozen."""
    hit = frozen_ancestor(path)
    if hit is not None:
        raise FrozenExportError(
            f"{Path(path).as_posix()} is inside a frozen export ({hit.as_posix()}). "
            "Write a new versioned folder instead (next_export_version).")
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def next_export_version(parent: Path | str, stem: str = "export") -> Path:
    """`<parent>/<stem>_vN` with N one past the highest existing version
    (the unversioned `<stem>` counts as v1)."""
    parent = Path(parent)
    n = 1
    if (parent / stem).exists():
        n = 2
    for d in parent.glob(f"{stem}_v*"):
        suffix = d.name[len(stem) + 2:]
        if suffix.isdigit():
            n = max(n, int(suffix) + 1)
    return parent / f"{stem}_v{n}" if n > 1 else parent / stem


def write_manifest(folder: Path | str) -> Path:
    """sha256 of every file under `folder` (sorted, POSIX paths)."""
    folder = Path(folder)
    lines = []
    for f in sorted(p for p in folder.rglob("*") if p.is_file()
                    and p.name not in (MANIFEST_NAME, FROZEN_MARKER)):
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  "
                     f"{f.relative_to(folder).as_posix()}")
    out = folder / MANIFEST_NAME
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out


def freeze_export(folder: Path | str, note: str = "") -> Path:
    """Write the manifest, then FROZEN.txt. Refuses an already-frozen folder."""
    folder = assert_writable_export(folder)
    manifest = write_manifest(folder)
    marker = folder / FROZEN_MARKER
    marker.write_text(json.dumps({
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "note": note}, indent=2) + "\n", encoding="utf-8")
    return marker


def verify_export(folder: Path | str) -> list[str]:
    """Problems with a frozen export (empty list = intact): files changed or
    missing since the manifest, files ADDED since it, and a manifest that no
    longer matches the hash recorded in FROZEN.txt."""
    folder = Path(folder)
    manifest = folder / MANIFEST_NAME
    bad: list[str] = []
    listed = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        listed[rel] = digest
    for rel, digest in listed.items():
        f = folder / rel
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    present = {p.relative_to(folder).as_posix() for p in folder.rglob("*")
               if p.is_file() and p.name not in (MANIFEST_NAME, FROZEN_MARKER)}
    bad += [f"added: {rel}" for rel in sorted(present - set(listed))]
    marker = folder / FROZEN_MARKER
    if marker.exists():
        recorded = json.loads(marker.read_text(encoding="utf-8")).get("manifest_sha256")
        if recorded != hashlib.sha256(manifest.read_bytes()).hexdigest():
            bad.append(f"{MANIFEST_NAME}: does not match the hash recorded in {FROZEN_MARKER}")
    return bad
