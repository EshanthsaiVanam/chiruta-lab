"""Write fence, export guard, snapshot and holdout guard. Each test plants the
violation the guard exists to catch."""
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from chiruta.guards.export import (FrozenExportError, assert_writable_export,
                                   freeze_export, next_export_version,
                                   verify_export)
from chiruta.guards.holdout import HoldoutError, HoldoutLog, assert_before, cut_window
from chiruta.guards.snapshot import SnapshotChanged, assert_unchanged, fingerprint

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_fenced(tmp_path, body: str) -> subprocess.CompletedProcess:
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(REPO_ROOT)!r})
        from chiruta.guards.fence import install_write_fence
        install_write_fence({str(tmp_path / 'proj')!r})
    """) + textwrap.dedent(body)
    return subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          timeout=120)


def test_fence_allows_writes_inside_and_blocks_outside(tmp_path):
    outside = tmp_path / "outside.txt"
    r = _run_fenced(tmp_path, f"""
        open({str(tmp_path / 'proj' / 'ok.txt')!r}, 'w').write('fine')
        try:
            open({str(outside)!r}, 'w').write('leak')
        except PermissionError as e:
            print('BLOCKED', e)
    """)
    assert r.returncode == 0, r.stderr
    assert "BLOCKED" in r.stdout
    assert (tmp_path / "proj" / "ok.txt").read_text() == "fine"
    assert not outside.exists()


@pytest.mark.parametrize("op", [
    "import os; os.mkdir({p!r})",
    "import shutil; shutil.copyfile(__file__ if '__file__' in dir() else {src!r}, {p!r})",
    "import os; os.rename({src!r}, {p!r})",
])
def test_fence_blocks_mkdir_copy_and_rename_out(tmp_path, op):
    src = tmp_path / "proj" / "src.txt"
    (tmp_path / "proj").mkdir()
    src.write_text("x")
    target = tmp_path / "escaped"
    r = _run_fenced(tmp_path, f"""
        try:
            {op.format(p=str(target), src=str(src))}
        except PermissionError:
            print('BLOCKED')
    """)
    assert "BLOCKED" in r.stdout, r.stderr
    assert not target.exists()


def test_fence_refuses_a_second_install(tmp_path):
    r = _run_fenced(tmp_path, """
        try:
            install_write_fence('.')
        except RuntimeError:
            print('REFUSED')
    """)
    assert "REFUSED" in r.stdout, r.stderr


def test_frozen_export_is_refused_and_versioning_moves_on(tmp_path):
    exp = tmp_path / "export"
    assert_writable_export(exp)
    (exp / "a.csv").write_text("1\n")
    freeze_export(exp, note="final")
    with pytest.raises(FrozenExportError):
        assert_writable_export(exp)
    with pytest.raises(FrozenExportError):
        assert_writable_export(exp / "sub")
    assert next_export_version(tmp_path) == tmp_path / "export_v2"
    assert verify_export(exp) == []
    (exp / "a.csv").write_text("2\n")           # tamper after freezing
    assert verify_export(exp) == ["a.csv"]


def test_snapshot_names_every_kind_of_change(tmp_path):
    (tmp_path / "keep.txt").write_text("a")
    (tmp_path / "edit.txt").write_text("a")
    (tmp_path / "gone.txt").write_text("a")
    before = fingerprint([tmp_path])
    assert_unchanged(before, [tmp_path])
    (tmp_path / "edit.txt").write_text("b")
    (tmp_path / "gone.txt").unlink()
    (tmp_path / "new.txt").write_text("c")
    with pytest.raises(SnapshotChanged) as e:
        assert_unchanged(before, [tmp_path])
    msg = str(e.value)
    assert "added" in msg and "new.txt" in msg
    assert "removed" in msg and "gone.txt" in msg
    assert "modified" in msg and "edit.txt" in msg
    assert "keep.txt" not in msg


def test_holdout_cut_and_assert():
    df = pd.DataFrame({"x": range(6)},
                      index=pd.date_range("2024-03-27", periods=6, freq="D"))
    cut = cut_window(df, "2024-03-30")
    assert cut.index.max() < pd.Timestamp("2024-03-30") and len(cut) == 3
    assert_before(cut, "2024-03-30")
    with pytest.raises(HoldoutError):
        assert_before(df, "2024-03-30")


def test_holdout_cut_works_on_tz_aware_columns():
    df = pd.DataFrame({"t": pd.date_range("2024-03-29 22:00", periods=4, freq="h", tz="UTC")})
    assert len(cut_window(df, "2024-03-30", col="t")) == 2


def test_holdout_second_look_needs_a_reason(tmp_path):
    log = HoldoutLog(tmp_path / "holdout_log.md")
    assert log.record("base") == 1
    with pytest.raises(HoldoutError):
        log.record("tuned")
    assert log.record("tuned", reason="checked a cost fix") == 2
    text = (tmp_path / "holdout_log.md").read_text()
    assert "| 2 |" in text and "| yes |" in text
    assert log.looks() == 2
