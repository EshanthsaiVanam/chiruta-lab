"""Append-only trial log with a hash chain: one row per evaluated trial, so the number of trials behind any
reported result can be counted and the count cannot be quietly edited down afterwards.

Files (convention; every function takes the paths explicitly, `default_paths(project)` builds them):
    <project>/trial_log/trial_log.csv         the log (columns exactly COLUMNS, in that order)
    <project>/trial_log/trial_log.chain.csv   one checkpoint per append
    <project>/trial_log/trial_log.lock        exists only while a writer holds the lock

Rules enforced:
- One row per evaluated trial; columns exactly COLUMNS. `validate` lists every problem in a batch of rows.
- Append-only. A correction is a NEW row whose `supersedes` names the trial_id it replaces.
- After every append, (n_rows, n_bytes, sha256 of the whole file) is added to the chain file, together with the
  sha256 of the chain bytes before it. `check` re-hashes the first n_bytes of the log for every checkpoint, so
  any edit of an earlier byte is caught, and verifies the chain links, so editing the chain is caught too.
  Rolling back log AND chain together is caught only against an outside record: publish `head()` with results.
- Several processes may append at once: an exclusive lock file serialises writers.

Quoting a count: the log only grows, so a count read "now" can differ from the count a result was computed with.
Quote N together with the pin it was read at (`head()`), and reproduce it with `count_at(log, pin)` /
`count --at N_BYTES:SHA256`, which read only the pinned prefix and refuse if it was edited. `lab run` and
`lab script` record the head of `<idea>/trial_log/` in run.json when that log exists.

CLI (from any directory):
    python -m chiruta.stats.trial_log --dir <project>/trial_log init
    python -m chiruta.stats.trial_log --dir <project>/trial_log add rows.csv
    python -m chiruta.stats.trial_log --dir <project>/trial_log check
    python -m chiruta.stats.trial_log --dir <project>/trial_log count [--at N_BYTES:SHA256]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = ("trial_id", "study", "run", "family_id", "prereg_sha256", "utc_time", "tag", "description",
           "params", "data_window", "n_trades", "mean_bp_or_R", "t_stat", "sharpe", "holdout_opened",
           "verdict", "unit", "source", "supersedes", "counts_for_dsr", "not_counted_reason")
TAGS = frozenset({"REGISTRATION", "REPLICATION", "CONFIRMATORY", "SENSITIVITY", "PLACEBO", "EXPLORATORY"})
UNITS = frozenset({"", "bp", "R", "%", "$", "pips"})
NUM = re.compile(r"^~?[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
SHA = re.compile(r"^[0-9a-f]{64}$")
CHAIN_COLS = ("utc_time", "n_rows", "n_bytes", "sha256", "added_rows", "by", "prev_chain_sha256")

#: Seconds a writer waits for the lock before giving up.
LOCK_WAIT_S = 60.0


class TrialLogError(ValueError):
    pass


def default_paths(project: Path | str) -> tuple[Path, Path, Path]:
    """(log, chain, lock) under <project>/trial_log/ (the convention above)."""
    d = Path(project) / "trial_log"
    return d / "trial_log.csv", d / "trial_log.chain.csv", d / "trial_log.lock"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_csv_bytes(rows: list[dict], header: bool) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    if header:
        w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in COLUMNS})
    return buf.getvalue().encode("utf-8")


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        if tuple(rd.fieldnames or ()) != COLUMNS:
            raise TrialLogError(f"{path}: columns {rd.fieldnames} != {list(COLUMNS)}")
        return [dict(r) for r in rd]


def validate(rows: list[dict], existing_ids: set[str]) -> list[str]:
    """Every problem found, as text. Empty list = valid."""
    errs, seen = [], set()
    for i, r in enumerate(rows, 1):
        tid = r.get("trial_id", "")
        if not tid:
            errs.append(f"row {i}: empty trial_id")
        if tid in existing_ids or tid in seen:
            errs.append(f"row {i}: duplicate trial_id {tid!r}")
        seen.add(tid)
        if not r.get("study"):
            errs.append(f"row {i}: empty study")
        cdsr = r.get("counts_for_dsr", "")
        if cdsr not in ("Y", "N"):
            errs.append(f"row {i}: counts_for_dsr must be Y or N")
        if cdsr == "N" and not r.get("not_counted_reason", "").strip():
            errs.append(f"row {i}: counts_for_dsr N needs a not_counted_reason")
        if cdsr == "Y" and not r.get("family_id", "").strip():
            errs.append(f"row {i}: a counted row needs a family_id")
        tag = r.get("tag", "")
        if tag not in TAGS and not (tag == "" and cdsr == "N"):
            errs.append(f"row {i}: tag {tag!r} not in {sorted(TAGS)} (blank allowed only on not-counted rows)")
        if tag == "REGISTRATION" and cdsr != "N":
            errs.append(f"row {i}: a REGISTRATION row is never counted")
        if r.get("holdout_opened") not in ("y", "n"):
            errs.append(f"row {i}: holdout_opened must be y or n")
        if r.get("unit", "") not in UNITS:
            errs.append(f"row {i}: unit {r.get('unit')!r} not in {sorted(UNITS)}")
        for c in ("n_trades", "mean_bp_or_R", "t_stat", "sharpe"):
            v = r.get(c, "")
            if v and not NUM.match(v):
                errs.append(f"row {i}: {c}={v!r} is not a number (a leading ~ marks an approximation)")
        sha = r.get("prereg_sha256", "")
        if sha and not SHA.match(sha):
            errs.append(f"row {i}: prereg_sha256 is not 64 lowercase hex")
        if r.get("tag") == "REGISTRATION" and not sha:
            errs.append(f"row {i}: a REGISTRATION row needs prereg_sha256")
        try:
            datetime.strptime(r.get("utc_time", ""), "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            errs.append(f"row {i}: utc_time {r.get('utc_time')!r} is not YYYY-MM-DDTHH:MM:SSZ")
        sup = r.get("supersedes", "")
        if sup and sup == tid:
            errs.append(f"row {i}: a row cannot supersede itself")
        elif sup and sup not in existing_ids and sup not in seen:
            errs.append(f"row {i}: supersedes {sup!r}, which is not an earlier trial_id")
    return errs


def _chain_lines(chain_path: Path) -> tuple[list[bytes], list[dict]]:
    """Raw chain lines (to verify the hash links) and the parsed rows."""
    if not chain_path.exists():
        return [], []
    raw = chain_path.read_bytes()
    with open(chain_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return raw.splitlines(keepends=True), rows


def _n_records(log: Path) -> int:
    with open(log, encoding="utf-8", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def _checkpoint(log: Path, chain_path: Path, n_rows: int, added: int, by: str) -> None:
    data = log.read_bytes()
    if not chain_path.exists():
        with open(chain_path, "w", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=CHAIN_COLS, lineterminator="\n").writeheader()
    cp = {"utc_time": _now(), "n_rows": n_rows, "n_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
          "added_rows": added, "by": by, "prev_chain_sha256": hashlib.sha256(chain_path.read_bytes()).hexdigest()}
    with open(chain_path, "a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=CHAIN_COLS, lineterminator="\n").writerow(cp)


def check(log: Path, chain_path: Path) -> list[str]:
    """Every integrity problem found, as text; empty list = intact.

    (1) a log without a chain fails; (2) every chain row links to the hash of the chain bytes before it;
    (3) every checkpoint's byte prefix of the log still hashes to its sha256; (4) the log ends exactly at the
    last checkpoint and holds that many rows."""
    log, chain_path = Path(log), Path(chain_path)
    lines, chain = _chain_lines(chain_path)
    if not log.exists():
        return [] if not chain else [f"{log} missing but the chain has {len(chain)} checkpoints"]
    if not chain:
        return [f"{log} exists but {chain_path.name} is missing or empty: cannot prove it is unedited"]
    errs = []
    for k, cp in enumerate(chain, 1):
        prev = hashlib.sha256(b"".join(lines[:k])).hexdigest()       # header + rows before this one
        if cp.get("prev_chain_sha256") != prev:
            errs.append(f"chain row {k}: link broken (the chain file was edited)")
    data = log.read_bytes()
    for k, cp in enumerate(chain, 1):
        n = int(cp["n_bytes"])
        if len(data) < n:
            errs.append(f"checkpoint {k}: file is {len(data)} bytes, shorter than {n}")
        elif hashlib.sha256(data[:n]).hexdigest() != cp["sha256"]:
            errs.append(f"checkpoint {k} ({cp['utc_time']}): the first {n} bytes changed")
    if len(data) != int(chain[-1]["n_bytes"]):
        errs.append(f"file is {len(data)} bytes but the last checkpoint says {chain[-1]['n_bytes']}: "
                    "something wrote to the log outside append()")
    elif _n_records(log) != int(chain[-1]["n_rows"]):
        errs.append("row count differs from the last checkpoint")
    return errs


def head(chain_path: Path) -> dict:
    """The current head (n_rows, n_bytes, sha256), for recording outside the chain (README, run record)."""
    _, chain = _chain_lines(Path(chain_path))
    return {k: chain[-1][k] for k in ("n_rows", "n_bytes", "sha256")} if chain else {}


def parse_pin(text: str) -> dict:
    """A pin as written on the command line: `N_BYTES:SHA256` or `N_ROWS:N_BYTES:SHA256`."""
    parts = text.strip().split(":")
    if len(parts) not in (2, 3) or not re.fullmatch(r"[0-9a-f]{64}", parts[-1]):
        raise TrialLogError(f"pin {text!r}: expected N_BYTES:SHA256 or N_ROWS:N_BYTES:SHA256 (sha256 lowercase hex)")
    pin = {"n_bytes": int(parts[-2]), "sha256": parts[-1]}
    if len(parts) == 3:
        pin["n_rows"] = int(parts[0])
    return pin


def rows_at(log: Path, pin: dict) -> list[dict]:
    """The log's rows exactly as they were at `pin` (a `head()` dict, or `parse_pin()` output).

    Reads only the first n_bytes and refuses if they no longer hash to the pinned sha256 (the pinned part was
    edited) or, when the pin carries n_rows, if the row count differs. Rows appended after the pin are ignored,
    so a trial count quoted together with its pin reproduces exactly however long the log has grown since."""
    n = int(pin["n_bytes"])
    data = Path(log).read_bytes()
    if len(data) < n:
        raise TrialLogError(f"{log} is {len(data)} bytes, shorter than the pinned {n}: it was truncated")
    prefix = data[:n]
    if hashlib.sha256(prefix).hexdigest() != pin["sha256"]:
        raise TrialLogError(f"{log}: the first {n} bytes no longer match the pinned sha256 (the pinned rows were edited)")
    rd = csv.DictReader(io.StringIO(prefix.decode("utf-8"), newline=""))
    if tuple(rd.fieldnames or ()) != COLUMNS:
        raise TrialLogError(f"{log}: columns {rd.fieldnames} != {list(COLUMNS)}")
    rows = [dict(r) for r in rd]
    if "n_rows" in pin and len(rows) != int(pin["n_rows"]):
        raise TrialLogError(f"{log}: {len(rows)} rows at the pin, the pin says {pin['n_rows']}")
    return rows


def count_at(log: Path, pin: dict) -> dict:
    """`count()` over the rows as they were at `pin`, with the pin echoed for the report."""
    return {**count(rows_at(log, pin)), "pin": {k: pin[k] for k in ("n_rows", "n_bytes", "sha256") if k in pin}}


class Lock:
    """Exclusive writer lock: a file created with O_CREAT | O_EXCL, removed on exit. A second holder waits up
    to wait_s seconds and then raises TrialLogError. A lock left behind by a crashed writer is removed by hand
    once no writer is running."""

    def __init__(self, path: Path, wait_s: float = LOCK_WAIT_S):
        self.path, self.wait_s = Path(path), wait_s
        self._held = False

    def __enter__(self):
        t0 = time.monotonic()
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {_now()}".encode())
                os.close(fd)
                self._held = True
                return self
            except FileExistsError:
                if time.monotonic() - t0 > self.wait_s:
                    raise TrialLogError(f"lock {self.path} held for > {self.wait_s:.1f}s; "
                                        "if no writer is running, remove it by hand") from None
                time.sleep(0.05)

    def __exit__(self, *exc):
        if self._held:
            self.path.unlink(missing_ok=True)
            self._held = False


def init(log: Path, chain_path: Path, lock: Path, by: str = "init") -> dict:
    """Create an empty log (header only) and its chain with a first checkpoint. Refuses if either exists.
    Returns the head."""
    log, chain_path, lock = Path(log), Path(chain_path), Path(lock)
    for p in (log, chain_path, lock):
        p.parent.mkdir(parents=True, exist_ok=True)
    with Lock(lock):
        if log.exists() or chain_path.exists():
            raise TrialLogError(f"{log} or {chain_path} already exists; a log is never re-created")
        with open(log, "wb") as f:
            f.write(to_csv_bytes([], header=True))
        _checkpoint(log, chain_path, 0, 0, by)
    return head(chain_path)


def append(rows: list[dict], by: str, log: Path, chain_path: Path, lock: Path, wait_s: float = LOCK_WAIT_S) -> int:
    """Validate, then append rows and a checkpoint. Returns the new row count.

    Refuses (TrialLogError) when the log fails `check`, when any row is invalid (including a trial_id already
    in the log), or when another writer holds the lock for more than wait_s seconds. An absent log is created
    (as `init` would) on the first append."""
    log, chain_path, lock = Path(log), Path(chain_path), Path(lock)
    for p in (log, chain_path, lock):
        p.parent.mkdir(parents=True, exist_ok=True)
    with Lock(lock, wait_s):
        errs = check(log, chain_path)
        if errs:
            raise TrialLogError("refusing to append, the log failed its check:\n  " + "\n  ".join(errs))
        existing = read_rows(log) if log.exists() else []
        errs = validate(rows, {r["trial_id"] for r in existing})
        if errs:
            raise TrialLogError(f"{len(errs)} invalid rows:\n  " + "\n  ".join(errs[:50]))
        new = to_csv_bytes(rows, header=not log.exists())
        with open(log, "ab") as f:
            f.write(new)
        n_rows = len(existing) + len(rows)
        _checkpoint(log, chain_path, n_rows, len(rows), by)
        return n_rows


def count(rows: list[dict]) -> dict:
    """N_raw = live rows with counts_for_dsr = Y (the number of trials to deflate by); families = distinct
    family_id among them. A row named in a later row's `supersedes` is not live; REGISTRATION rows are never
    counted. Also shown: all live rows and distinct (study, run) pairs, as diagnostics."""
    superseded = {r["supersedes"] for r in rows if r["supersedes"]}
    live = [r for r in rows if r["trial_id"] not in superseded and r["tag"] != "REGISTRATION"]
    counted = [r for r in live if r["counts_for_dsr"] == "Y"]
    return {"n_raw": len(counted), "families": len({r["family_id"] for r in counted}),
            "rows_listed": len(live), "runs_diagnostic": len({(r["study"], r["run"]) for r in live}),
            "studies_counted": len({r["study"] for r in counted}),
            "registrations": sum(r["tag"] == "REGISTRATION" for r in rows),
            "superseded_rows": len(superseded)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m chiruta.stats.trial_log",
                                 description="Append-only trial log with a hash chain.")
    ap.add_argument("--dir", required=True, help="folder holding trial_log.csv (convention: <project>/trial_log)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sub.add_parser("check")
    sub.add_parser("count").add_argument(
        "--at", help="count the log as it was at a pin, N_BYTES:SHA256 (or N_ROWS:N_BYTES:SHA256) from head()")
    sub.add_parser("add").add_argument("rows_csv")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    log, chain, lock = d / "trial_log.csv", d / "trial_log.chain.csv", d / "trial_log.lock"
    if a.cmd == "init":
        print(init(log, chain, lock))
        return 0
    if a.cmd == "check":
        with Lock(lock):
            errs = check(log, chain)
        print("OK" if not errs else "\n".join(errs))
        return 0 if not errs else 1
    if a.cmd == "count":
        if a.at:
            print(count_at(log, parse_pin(a.at)))
        else:
            print(count(read_rows(log)), "head:", head(chain))
        return 0
    n = append(read_rows(Path(a.rows_csv)), by=f"add {Path(a.rows_csv).name}", log=log, chain_path=chain, lock=lock)
    print(f"appended; the log now has {n} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
