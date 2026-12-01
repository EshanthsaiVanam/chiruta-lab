"""The Claude Code plugin in plugin/ stays consistent with the repo: reference
docs are byte-identical copies of docs/, manifests agree on name and version,
and every ${CLAUDE_PLUGIN_ROOT} path the command and skill mention exists."""
import json
import re
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PLUGIN = REPO / "plugin"


@pytest.mark.parametrize("name", ["PROTOCOL", "BIAS_CHECKLIST", "TOOLKIT", "STANDING_RULES",
                                  "CHECK_IDS", "METHODOLOGY"])
def test_reference_docs_are_identical_to_docs(name):
    assert (PLUGIN / "reference" / f"{name}.md").read_bytes() == \
        (REPO / "docs" / f"{name}.md").read_bytes(), \
        f"plugin/reference/{name}.md drifted: copy docs/{name}.md over it"


def test_manifests_agree_with_the_package():
    plugin = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    market = json.loads((REPO / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    version = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    entry = next(p for p in market["plugins"] if p["name"] == plugin["name"])
    assert plugin["version"] == entry["version"] == version
    assert (REPO / entry["source"]).resolve() == PLUGIN.resolve()
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", plugin["name"])


def test_every_plugin_root_path_exists():
    for md in [PLUGIN / "commands" / "ChirutaVS.md", PLUGIN / "skills" / "research-rules" / "SKILL.md"]:
        for rel in re.findall(r"\$\{CLAUDE_PLUGIN_ROOT\}/([\w./-]+\.md)", md.read_text(encoding="utf-8")):
            assert (PLUGIN / rel).is_file(), f"{md.name} points at missing {rel}"
