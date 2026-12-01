"""Regression tests for defects found in review. Each plants the exact case
the earlier code got wrong."""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chiruta.costs import CostModel
from chiruta.guards.export import freeze_export, verify_export, write_manifest
from chiruta.guards.holdout import HoldoutError, HoldoutLog, assert_before, cut_window
from chiruta.robustness import consistency, kill_bands, shrinkage

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_fence_refuses_moving_an_outside_file_in(tmp_path):
    (tmp_path / "proj").mkdir()
    outside = tmp_path / "victim.txt"
    outside.write_text("keep me")
    script = textwrap.dedent(f"""
        import os, sys
        sys.path.insert(0, {str(REPO_ROOT)!r})
        from chiruta.guards.fence import install_write_fence
        install_write_fence({str(tmp_path / 'proj')!r})
        try:
            os.rename({str(outside)!r}, {str(tmp_path / 'proj' / 'stolen.txt')!r})
        except PermissionError:
            print('BLOCKED')
    """)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert "BLOCKED" in r.stdout, r.stderr
    assert outside.read_text() == "keep me"


def test_verify_export_reports_added_files_and_a_regenerated_manifest(tmp_path):
    exp = tmp_path / "export"
    exp.mkdir()
    (exp / "a.csv").write_text("1\n")
    freeze_export(exp)
    (exp / "extra.csv").write_text("sneaked in\n")
    assert "added: extra.csv" in verify_export(exp)
    (exp / "extra.csv").unlink()
    (exp / "a.csv").write_text("2\n")
    write_manifest(exp)                      # someone "fixes" the manifest after editing
    problems = verify_export(exp)
    assert any("does not match the hash recorded" in p for p in problems)


def test_verify_export_on_an_empty_frozen_folder(tmp_path):
    exp = tmp_path / "empty"
    exp.mkdir()
    freeze_export(exp)
    assert verify_export(exp) == []


def test_holdout_refuses_unparseable_timestamps_and_sanitises_variant(tmp_path):
    df = pd.DataFrame({"t": ["2024-01-02", "not a date"], "x": [1, 2]})
    df["t"] = pd.to_datetime(df["t"], errors="coerce")
    with pytest.raises(HoldoutError):
        assert_before(df, "2024-06-01", col="t")
    with pytest.raises(HoldoutError):
        cut_window(df, "2024-06-01", col="t")
    log = HoldoutLog(tmp_path / "holdout_log.md")
    log.record("base\n| 9 | forged |")
    assert log.looks() == 1


def test_drawdown_band_refuses_a_horizon_longer_than_history():
    with pytest.raises(ValueError):
        kill_bands.drawdown_band(np.zeros(50), horizon=100, q=0.95, n_boot=10, seed=0)


def test_degenerate_inputs_raise_clear_errors():
    with pytest.raises(ValueError, match="non-zero"):
        consistency.win_rate_test(np.zeros(10), 0.5)
    with pytest.raises(ValueError, match="standard error"):
        shrinkage.shrink(np.ones(50), prior_sd=0.1)


@pytest.mark.parametrize("kw", [{"rollover_hour": 25}, {"triple_weekday": 9}])
def test_cost_model_range_checks(kw):
    with pytest.raises(ValueError):
        CostModel(**kw)
