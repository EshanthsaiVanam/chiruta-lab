"""End to end: the ORB demo runs on synthetic data and every step's own
assertion holds (freeze, reproduction, cheat caught, placebo quiet, one
holdout look, second look refused)."""
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.e2e
def test_orb_demo_runs_end_to_end(tmp_path):
    r = subprocess.run([sys.executable, str(REPO / "examples" / "orb_demo" / "run_demo.py"),
                        "--workspace", str(tmp_path / "ws")],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = r.stdout
    for marker in ("PASS: final AUM", "PASS: cheat -> fail, real signal -> pass",
                   "PASS: placebo", "look #2 refused", "Verdict: **dead**"):
        assert marker in out, marker
    findings = tmp_path / "ws" / "research" / "projects" / "orb_demo" / "findings.md"
    assert findings.exists()
