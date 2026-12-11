"""Read audit (chiruta/guards/reads.py) and its wiring into `lab script` / `lab run`.

Each test plants the read the guard exists to catch, and the quiet case shows it
stays quiet. The audit hook cannot be removed once installed, so every check runs
in its own subprocess.
"""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def _audited(tmp_path, body: str) -> subprocess.CompletedProcess:
    ws = tmp_path / "ws"
    script = textwrap.dedent(f"""
        import json, sys
        from pathlib import Path
        sys.path.insert(0, {str(REPO_ROOT)!r})
        from chiruta.guards import reads
        WS = Path({str(ws)!r})
        PROJECTS = WS / "research" / "projects"
        reads.activate(PROJECTS / "mine", PROJECTS, WS)
    """) + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          timeout=120)


def _layout(tmp_path) -> None:
    ws = tmp_path / "ws"
    for rel in ("research/projects/mine/holdout/h.csv", "research/projects/mine/scratch/s.csv",
                "research/projects/other/runs/o.csv", "data/D.csv"):
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text("a,b\n1,2\n", encoding="utf-8")


def test_own_holdout_and_other_ideas_are_refused(tmp_path):
    _layout(tmp_path)
    r = _audited(tmp_path, """
        for rel in ("research/projects/mine/holdout/h.csv", "research/projects/other/runs/o.csv"):
            try:
                open(WS / rel).read()
                print("READ", rel)
            except PermissionError as e:
                print("REFUSED", rel)
        print(json.dumps(reads.deactivate()))
    """)
    assert r.returncode == 0, r.stderr
    assert "REFUSED research/projects/mine/holdout/h.csv" in r.stdout
    assert "REFUSED research/projects/other/runs/o.csv" in r.stdout
    assert "READ " not in r.stdout
    rep = json.loads(r.stdout.strip().splitlines()[-1])
    assert rep["refused"] == ["research/projects/mine/holdout/h.csv",
                              "research/projects/other/runs/o.csv"]


def test_pandas_reads_are_seen_too(tmp_path):
    """The planted read goes through pandas, not the built-in open."""
    _layout(tmp_path)
    r = _audited(tmp_path, """
        import pandas as pd
        try:
            pd.read_csv(WS / "research/projects/mine/holdout/h.csv")
            print("READ")
        except PermissionError:
            print("REFUSED")
    """)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "REFUSED"


def test_data_reads_are_recorded_and_own_files_are_quiet(tmp_path):
    _layout(tmp_path)
    r = _audited(tmp_path, """
        open(WS / "data/D.csv").read()
        open(WS / "research/projects/mine/scratch/s.csv").read()
        print(json.dumps(reads.deactivate()))
    """)
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout.strip().splitlines()[-1])
    assert rep == {"reads": ["data/D.csv"], "refused": []}


def test_nothing_read_nothing_reported_and_inert_after_deactivate(tmp_path):
    _layout(tmp_path)
    r = _audited(tmp_path, """
        import pandas  # library imports are not data reads
        print(json.dumps(reads.deactivate()))
        open(WS / "research/projects/mine/holdout/h.csv").read()   # inert now
        print("AFTER_OK")
    """)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.strip().splitlines()
    assert json.loads(lines[0]) == {"reads": [], "refused": []}
    assert lines[1] == "AFTER_OK"


# -- wired into the lab CLI -----------------------------------------------------

def _lab(args, ws) -> subprocess.CompletedProcess:
    env = {**os.environ, "CHIRUTA_ROOT": str(ws), "PYTHONPATH": str(REPO_ROOT)}
    return subprocess.run([sys.executable, "-m", "chiruta.lab", *args], cwd=ws, env=env,
                          capture_output=True, text=True, timeout=600)


def _workspace(ws: Path) -> list[str]:
    """An idea from the built-in ORB template over an example CSV that spans
    its is_end (2023-01-03), so the seal has rows to drop."""
    ws.mkdir(parents=True, exist_ok=True)
    r = _lab(["example-csv", "--out", "data/D.csv", "--start", "2022-11-01",
              "--end", "2023-02-01"], ws)
    assert r.returncode == 0, r.stderr
    assert _lab(["new", "idea", "--from", "orb_demo"], ws).returncode == 0
    return ["--provider", "csv", "--csv", "data/D.csv"]


def _script(ws: Path, name: str, body: str) -> str:
    p = ws / "research" / "projects" / "idea" / "scratch" / name
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return f"scratch/{name}"


def _last_run(ws: Path) -> dict:
    runs = sorted((ws / "research" / "projects" / "idea" / "runs").glob("*/run.json"))
    return json.loads(runs[-1].read_text("utf-8"))


def test_lab_script_refuses_a_holdout_read_and_seals_script_context(tmp_path):
    ws = tmp_path / "ws"
    flags = _workspace(ws)
    hold = ws / "research" / "projects" / "idea" / "holdout"
    hold.mkdir(exist_ok=True)
    (hold / "peek.csv").write_text("x\n1\n", encoding="utf-8")

    # planted: a scratch script opens the idea's holdout folder directly
    peek = _script(ws, "peek.py", """
        open("research/projects/idea/holdout/peek.csv").read()
    """)
    r = _lab(["script", "idea", peek, *flags], ws)
    assert r.returncode == 2, r.stdout + r.stderr
    assert r.stderr.startswith("REFUSED: read refused")
    assert _last_run(ws)["refused_reads"] == ["research/projects/idea/holdout/peek.csv"]

    # planted: script_context would hand the script post-is_end rows
    seal = _script(ws, "seal.py", """
        import lab
        import pandas as pd
        ctx = lab.script_context("base")
        last = pd.to_datetime(ctx.frame["day"]).max()
        assert last < pd.Timestamp(ctx.spec["dates"]["is_end"]), last
        print("SEALED_TO", last.date())
    """)
    r = _lab(["script", "idea", seal, *flags], ws)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rec = _last_run(ws)
    assert rec["holdout_sealed"]["base"]["is_end"] == "2023-01-03"
    assert rec["holdout_sealed"]["base"]["rows_dropped"] > 0
    assert "data/D.csv" in rec["reads"]
    assert "refused_reads" not in rec


def test_lab_run_records_its_data_reads(tmp_path):
    ws = tmp_path / "ws"
    flags = _workspace(ws)
    r = _lab(["run", "idea", "backtest", "--variant", "base", *flags], ws)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rec = _last_run(ws)
    assert "data/D.csv" in rec["reads"]
    assert "refused_reads" not in rec
    md = (ws / "research" / "projects" / "idea" / "runs" / rec["run"] / "run.md").read_text("utf-8")
    assert "Data files read:" in md
    assert pd.Timestamp(rec["started"]) <= pd.Timestamp(rec["finished"])
