"""What `uv sync` installs, without any extra."""

import os
import re
import subprocess

import pytest
from comic_localizer.core.plugin import Drawer
from pages import ROOT

from comic_localizer_config import default_registry

PROJECTS = ["localizer", "config", "cli", "ui"]


def run_uv(project: str, *arguments: str, **env: str):
    return subprocess.run(
        ["uv", *arguments, "--frozen"],
        cwd=ROOT / project,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_both_drawers_are_offered_with_horizontal_first(open_ui):
    drawers = default_registry().subclasses_of(Drawer)
    assert [d.name for d in drawers] == ["HorizontalDrawer", "PolyglyphDrawer"]

    _, app = open_ui()
    assert app["_choices"]("drawer") == [
        ("Horizontal", "HorizontalDrawer"),
        ("Polyglyph", "PolyglyphDrawer"),
    ]


@pytest.mark.parametrize("project", PROJECTS)
def test_a_plain_install_includes_polyglyph(project: str):
    plain = run_uv(project, "export", "--no-dev", "--no-hashes")
    assert plain.returncode == 0, plain.stderr
    packages = re.findall(r"^([\w-]+)==", plain.stdout, re.MULTILINE)
    assert {"polyglyph", "budoux"} <= set(packages)

    extra = run_uv(project, "export", "--no-dev", "--extra", "polyglyph")
    assert extra.returncode != 0
    assert "Extra `polyglyph` is not defined" in extra.stderr


def test_the_install_commands_in_the_readme_work(tmp_path):
    readme = (ROOT / "localizer/README.md").read_text(encoding="utf-8")
    commands = re.findall(r"^uv (sync.*)$", readme, re.MULTILINE)
    assert "sync" in commands
    for command in commands:
        result = run_uv(
            "localizer",
            *command.split(),
            "--dry-run",
            UV_PROJECT_ENVIRONMENT=str(tmp_path / "environment"),
        )
        assert result.returncode == 0, result.stderr
        assert "+ polyglyph==" in result.stderr
