"""Read audit for research runs: record which data files a run opens, and refuse
opens of sealed paths.

`lab script` and `lab run` call `activate()` before user code runs and
`deactivate()` after it. In between, every `open` audit event (built-in `open`,
`io.open`, `io.open_code`, pandas and numpy file readers that go through them)
is checked:

* REFUSED (raises the caller's exception type): any path under another idea's
  folder, and any path under this idea's own `holdout/` folder. The holdout is
  read only by `lab holdout`, which counts the look.
* RECORDED: data-like files (DATA_SUFFIXES) opened from anywhere except this
  idea's own folder, the Python installation and the chiruta package. The list
  goes into run.json as `reads`, so a reader can see what a run looked at.

Scope and limits (read these, as for guards/fence.py):
- It uses `sys.addaudithook`, which cannot be removed. The hook is installed
  once and is inert outside activate()/deactivate().
- It sees this Python process only: not subprocesses, and not C extensions that
  open files without raising Python's `open` audit event.
- Recording is by file suffix. A data file with an unusual suffix is still
  refused if it sits in a sealed folder, but it is not listed in `reads`.
- Directory listings (os.listdir, glob) are not file opens and are not seen.
It is a seatbelt, not a jail.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

DATA_SUFFIXES = frozenset({
    ".csv", ".tsv", ".parquet", ".pq", ".feather", ".arrow", ".h5", ".hdf5",
    ".pkl", ".pickle", ".npz", ".npy", ".json", ".jsonl", ".txt", ".gz", ".zip",
    ".xlsx", ".xls", ".db", ".sqlite", ".zst", ".bz2", ".xz",
})

_STATE: dict = {"active": False}
_INSTALLED: list[bool] = []
_PACKAGE_DIR = Path(__file__).resolve().parents[1]


def _norm(path) -> str:
    """Comparison key: absolute and case-normalised (case-insensitive on Windows)."""
    return os.path.normcase(os.path.abspath(os.fsdecode(path)))


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _hook(event: str, args: tuple) -> None:
    if event != "open" or not _STATE["active"]:
        return
    target = args[0] if args else None
    if target is None or isinstance(target, int):
        return
    try:
        shown = os.path.abspath(os.fsdecode(target))    # spelling kept for the report
    except (TypeError, ValueError):
        return
    path = os.path.normcase(shown)
    st = _STATE
    if _under(path, st["projects"]) and not _under(path, st["own"]):
        st["refused"].append(shown)
        raise st["exc"](f"read refused: {st['rel'](shown)} belongs to another idea. "
                        "Each idea reads only its own folder and shared data.")
    if _under(path, st["holdout"]):
        st["refused"].append(shown)
        raise st["exc"](f"read refused: {st['rel'](shown)} is this idea's holdout. "
                        "Only `lab holdout` reads it, and it counts the look.")
    if _under(path, st["own"]) or any(_under(path, r) for r in st["skip"]):
        return
    if os.path.splitext(path)[1] in DATA_SUFFIXES:
        st["reads"].add(shown)


def activate(project: Path, projects_root: Path, repo_root: Path,
             exc_type: type[Exception] = PermissionError) -> None:
    """Start auditing opens for one idea's run (see the module docstring)."""
    if not _INSTALLED:
        sys.addaudithook(_hook)
        _INSTALLED.append(True)
    repo, repo_key = os.path.abspath(repo_root), _norm(repo_root)

    def rel(p: str) -> str:
        inside = _under(os.path.normcase(p), repo_key)
        return (os.path.relpath(p, repo) if inside else p).replace(os.sep, "/")

    skip = {_norm(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, _PACKAGE_DIR)}
    _STATE.update(active=False, own=_norm(project), holdout=_norm(Path(project) / "holdout"),
                  projects=_norm(projects_root), skip=tuple(sorted(skip)), exc=exc_type,
                  rel=rel, reads=set(), refused=[])
    _STATE["active"] = True


def deactivate() -> dict:
    """Stop auditing. Returns {"reads": [...], "refused": [...]} as repo-relative
    paths where possible, sorted, for run.json."""
    _STATE["active"] = False
    rel = _STATE.get("rel", lambda p: p)
    return {"reads": sorted(rel(p) for p in _STATE.get("reads", ())),
            "refused": sorted({rel(p) for p in _STATE.get("refused", [])})}
