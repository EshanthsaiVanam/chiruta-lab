"""`lab script` / `lab run` record the head of the idea's trial log in run.json, so
any trial count a run quotes can be reproduced with trial_log.count_at."""
import json
import os
import subprocess
import sys
from pathlib import Path

from chiruta.stats import trial_log as TL

REPO = Path(__file__).resolve().parents[2]


def _lab(args, ws):
    env = {**os.environ, "CHIRUTA_ROOT": str(ws), "PYTHONPATH": str(REPO)}
    return subprocess.run([sys.executable, "-m", "chiruta.lab", *args], cwd=ws, env=env,
                          capture_output=True, text=True, timeout=600)


def _row(tid):
    return {"trial_id": tid, "study": "idea", "run": "1", "family_id": "fam", "utc_time": "2020-01-02T03:04:05Z",
            "tag": "EXPLORATORY", "description": "synthetic", "holdout_opened": "n", "unit": "R",
            "n_trades": "50", "t_stat": "1.0", "sharpe": "0.1", "counts_for_dsr": "Y"}


def _runs(ws):
    return sorted((ws / "research" / "projects" / "idea" / "runs").glob("*/run.json"))


def test_script_runs_pin_the_trial_log_and_note_their_own_appends(tmp_path):
    ws = tmp_path
    assert _lab(["new", "idea", "--from", "orb_demo"], ws).returncode == 0
    project = ws / "research" / "projects" / "idea"
    scratch = project / "scratch"
    (scratch / "noop.py").write_text("print('nothing to do')\n", encoding="utf-8")

    # quiet case: no trial log, no pin key
    assert _lab(["script", "idea", "scratch/noop.py"], ws).returncode == 0
    assert "trial_log_head" not in json.loads(_runs(ws)[-1].read_text("utf-8"))

    log, chain, lock = TL.default_paths(project)
    TL.init(log, chain, lock)
    TL.append([_row("t1"), _row("t2")], "test", log, chain, lock)
    pin = TL.head(chain)

    # planted: the script appends a counted row while it runs
    (scratch / "adds.py").write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "from chiruta.stats import trial_log as TL\n"
        "log, chain, lock = TL.default_paths('research/projects/idea')\n"
        f"TL.append([{_row('t3')!r}], 'script', log, chain, lock)\n", encoding="utf-8")
    r = _lab(["script", "idea", "scratch/adds.py"], ws)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads(_runs(ws)[-1].read_text("utf-8"))
    assert rec["trial_log_head"] == pin
    assert rec["trial_log_head_end"] == TL.head(chain)
    assert TL.count_at(log, rec["trial_log_head"])["n_raw"] == 2
    assert TL.count_at(log, rec["trial_log_head_end"])["n_raw"] == 3
