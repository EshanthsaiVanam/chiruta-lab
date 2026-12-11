"""The CLI works from an installed package: built-in templates by name, a
clean REFUSED exit, and the demo/example-csv subcommands are wired."""
import pathlib
import subprocess
import sys

import pandas as pd
import pytest

from chiruta.lab import cli

REPO = pathlib.Path(__file__).resolve().parents[2]


def _run(args, ws):
    env = {"CHIRUTA_ROOT": str(ws), "PYTHONPATH": str(REPO), "SYSTEMROOT": "C:\\Windows"}
    import os
    env = {**os.environ, **env}
    return subprocess.run([sys.executable, "-m", "chiruta.lab", *args], cwd=ws, env=env,
                          capture_output=True, text=True, timeout=600)


def test_builtin_template_resolves_by_name_and_by_legacy_path(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    by_name = cli._resolve_source("orb_demo")
    legacy = cli._resolve_source("examples/orb_demo")
    assert (by_name / "strategy.yaml").is_file()
    assert by_name == legacy == (cli.BUILTIN_TEMPLATES / "orb_demo").resolve()


def test_project_template_ships_inside_the_package():
    assert (cli.TEMPLATE / "brief.md").is_file()
    assert cli.TEMPLATE.is_relative_to(pathlib.Path(cli.__file__).resolve().parents[1])


def test_new_from_builtin_then_refused_second_holdout_exits_2(tmp_path):
    r = _run(["example-csv", "--out", "data/D.csv", "--start", "2022-10-03",
              "--end", "2023-02-01"], tmp_path)
    assert r.returncode == 0, r.stderr
    assert len(pd.read_csv(tmp_path / "data" / "D.csv")) > 1000
    assert _run(["new", "idea", "--from", "orb_demo"], tmp_path).returncode == 0
    flags = ["--variant", "base", "--provider", "csv", "--csv", "data/D.csv"]
    first = _run(["holdout", "idea", *flags], tmp_path)
    assert first.returncode == 0, first.stderr[-2000:]
    # v0.1.2: the holdout runs from one warm-up day, so its first day is evaluated.
    import json
    summary = json.loads(next(tmp_path.rglob("holdout/*/summary.json")).read_text("utf-8"))
    assert summary["holdout_first_day_evaluated"] is True
    assert summary["holdout_warm_up_day"] < summary["window"][0]
    second = _run(["holdout", "idea", *flags], tmp_path)
    assert second.returncode == 2
    assert second.stderr.startswith("REFUSED:")
    assert "Traceback" not in second.stderr


@pytest.mark.parametrize("cmd", [["--help"], ["demo", "--help"], ["example-csv", "--help"]])
def test_help_texts(cmd, tmp_path):
    assert _run(cmd, tmp_path).returncode == 0
