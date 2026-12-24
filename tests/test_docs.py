"""The docs name every CLI command and public API name, so agents see the whole interface."""

import re
from pathlib import Path

import pytest

import neurolab.jobs

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "job-submission-guide.md"
SKILL = ROOT / "skills" / "neurolab" / "SKILL.md"
README = ROOT / "README.md"
_scripts = (ROOT / "pyproject.toml").read_text().split("[project.scripts]")[1].split("\n[")[0]
COMMANDS = sorted(re.findall(r"^(neurolab-[\w-]+)\s*=", _scripts, re.M))   # tomllib needs 3.11


def test_commands_found():
    assert "neurolab-submit" in COMMANDS and len(COMMANDS) >= 5


@pytest.mark.parametrize("doc", [GUIDE, SKILL, README], ids=lambda p: p.name)
def test_every_cli_command_is_documented(doc):
    text = doc.read_text()
    assert [c for c in COMMANDS if c not in text] == []


def test_every_public_name_is_documented():
    text = GUIDE.read_text() + SKILL.read_text()
    assert [n for n in neurolab.jobs.__all__ if n not in text] == []


def test_skill_has_frontmatter():
    head = SKILL.read_text().split("---")[1]
    assert "name: neurolab" in head and "description:" in head
