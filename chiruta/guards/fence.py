"""Write fence: refuse file writes outside one project folder.

Call `install_write_fence(project_dir)` FIRST in a study script. From then on,
any open() for writing, mkdir, rename, remove, rmtree, truncate or copy whose
target lies outside the allowed folders raises PermissionError.

Scope and limits (read these):
- It uses `sys.addaudithook`, which cannot be removed once installed: the
  fence lasts for the rest of the process. Run fenced code in its own
  process (the tests do this with a subprocess).
- It DETECTS AND BLOCKS writes made by this Python process. It does not
  sandbox subprocesses, C extensions that bypass Python's audit events, or
  network access. It is a seatbelt, not a jail.
- Temp files, numba and matplotlib caches are redirected into
  `<project_dir>/tmp` so ordinary library behaviour stays inside the fence.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_PATH_EVENTS_FIRST_ARG = ("os.mkdir", "os.remove", "os.rmdir", "shutil.rmtree",
                          "os.truncate", "os.chmod", "os.utime", "os.chown")
_PATH_EVENTS_SECOND_ARG = ("shutil.copyfile", "shutil.copytree", "os.symlink",
                           "os.link")
#: Moving a file removes it from its source, so BOTH ends must be inside.
_PATH_EVENTS_BOTH_ARGS = ("os.rename", "shutil.move")
_installed: list[tuple[str, ...]] = []


class FenceBreach(PermissionError):
    """A write outside the fence was refused."""


def _norm(path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _make_hook(allowed: tuple[str, ...]):
    def inside(path) -> bool:
        if isinstance(path, int):
            return True            # file descriptors
        try:
            p = _norm(os.fsdecode(path))
        except TypeError:
            return False           # unknown path type: fail closed
        return any(p + os.sep == a or p.startswith(a) for a in allowed)

    def hook(event: str, args: tuple) -> None:
        if event == "open":
            path, mode, flags = args[0], args[1], args[2]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and bool(flags & _WRITE_FLAGS))
            if writing and path is not None and not isinstance(path, int) and not inside(path):
                raise FenceBreach(f"write fence: refused write outside the project: {path}")
        elif event in _PATH_EVENTS_FIRST_ARG:
            if args and not inside(args[0]):
                raise FenceBreach(f"write fence: refused {event} outside the project: {args[0]}")
        elif event in _PATH_EVENTS_SECOND_ARG:
            if len(args) > 1 and not inside(args[1]):
                raise FenceBreach(f"write fence: refused {event} outside the project: {args[1]}")
        elif event in _PATH_EVENTS_BOTH_ARGS:
            for path in args[:2]:
                if not inside(path):
                    raise FenceBreach(f"write fence: refused {event} touching {path}")
    return hook


def install_write_fence(project_dir: Path | str, *extra_allowed: Path | str,
                        redirect_caches: bool = True) -> tuple[str, ...]:
    """Install the fence for this process. Returns the allowed prefixes.

    Calling it twice is refused: two fences with different roots would make
    the effective rule the intersection, which is never what was meant.
    """
    if _installed:
        raise RuntimeError(f"a write fence is already installed: {_installed[0]}")
    roots = [Path(project_dir), *map(Path, extra_allowed)]
    allowed = tuple(sorted({_norm(r) + os.sep for r in roots}
                           | {os.path.normcase(os.path.realpath(r)) + os.sep for r in roots}))
    if redirect_caches:
        tmp = Path(project_dir) / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        for k in ("TMP", "TEMP", "TMPDIR"):
            os.environ[k] = str(tmp)
        os.environ["NUMBA_CACHE_DIR"] = str(tmp / "numba")
        os.environ["MPLCONFIGDIR"] = str(tmp / "mpl")
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        sys.dont_write_bytecode = True
        tempfile.tempdir = str(tmp)
    sys.addaudithook(_make_hook(allowed))
    _installed.append(allowed)
    return allowed
