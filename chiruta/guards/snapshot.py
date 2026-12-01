"""Snapshot fingerprinting: detect files that changed during a run.

`fingerprint(roots)` hashes every file under the given folders.
`assert_unchanged(before, roots)` re-hashes and raises `SnapshotChanged`
naming every added, removed or modified file. Use it around any step that
must not touch verified inputs (data caches, frozen exports, other studies).
It detects damage after the fact; it does not prevent it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable


class SnapshotChanged(RuntimeError):
    """Fingerprinted files changed between two snapshots."""


def fingerprint(roots: Iterable[Path | str],
                exclude_dirs: tuple[str, ...] = ("__pycache__",)) -> dict[str, str]:
    out: dict[str, str] = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        for f in files:
            if f.is_file() and not any(part in exclude_dirs for part in f.parts):
                out[f.resolve().as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def diff(before: dict[str, str], after: dict[str, str]) -> dict[str, list[str]]:
    return {
        "added": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "modified": sorted(k for k in set(before) & set(after) if before[k] != after[k]),
    }


def assert_unchanged(before: dict[str, str], roots: Iterable[Path | str]) -> None:
    d = diff(before, fingerprint(roots))
    if any(d.values()):
        lines = [f"  {kind}: {path}" for kind, paths in d.items() for path in paths]
        raise SnapshotChanged("protected files changed during the run:\n" + "\n".join(lines))
