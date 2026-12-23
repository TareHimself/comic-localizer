"""Runs the commands from .charter/config.json on a copy of the project."""

import configparser
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[3]
CONFIG = json.loads((ROOT / ".charter/config.json").read_text(encoding="utf-8"))
COMMANDS = CONFIG["commands"]
STATIC_CHECKS = ["build", "types", "lint", "unused", "size"]
PACKAGE = "localizer/src/comic_localizer"
LONG_FUNCTION = "def pick(x: int) -> int:\n" + "".join(
    f"    if x == {n}:\n        return {n + 1}\n" for n in range(12)
)


@pytest.fixture
def project_copy(tmp_path: Path) -> Path:
    listed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "--", ":!training"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    for name in filter(lambda name: (ROOT / name).is_file(), listed):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return tmp_path


def run_in(project: Path, command: str) -> subprocess.CompletedProcess[str]:
    installed_tools = f'--project "{ROOT / "localizer/tests"}"'
    return subprocess.run(
        command.replace("--project localizer/tests", installed_tools),
        cwd=project,
        env={**os.environ, "PYTHONPATH": str(project / "localizer/src")},
        shell=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def assert_refused(project: Path, check: str, message: str) -> None:
    result = run_in(project, COMMANDS[check])
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert message in output


def test_every_check_passes_from_the_project_root(project_copy: Path):
    commands = [COMMANDS[name] for name in STATIC_CHECKS]
    commands.append(f"{COMMANDS['test']} --collect-only -q")
    with ThreadPoolExecutor() as pool:
        results = pool.map(lambda command: run_in(project_copy, command), commands)
    failed = [r.args + r.stdout + r.stderr for r in results if r.returncode != 0]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("folder", [f"{PACKAGE}/drawing", "localizer/scripts", "cli"])
@pytest.mark.parametrize(
    ("check", "code", "message"),
    [
        ("types", 'size: int = "large"\n', "reportAssignmentType"),
        ("lint", "import os\n", "F401"),
        ("lint", "size = {'large':1}\n", "would be reformatted"),
        ("unused", "def never_called() -> None: ...\n", "never_called"),
        ("size", LONG_FUNCTION, "C901"),
    ],
)
def test_bad_new_code_fails_its_check(
    project_copy: Path, folder: str, check: str, code: str, message: str
):
    (project_copy / folder / "sample.py").write_text(code)
    assert_refused(project_copy, check, message)


def test_new_type_error_in_an_old_file_fails(project_copy: Path):
    with (project_copy / PACKAGE / "drawing/horizontal.py").open("a") as old_file:
        old_file.write('\n\nsize: int = "large"\n')
    assert_refused(project_copy, "types", "reportAssignmentType")


def test_unused_dependency_fails(project_copy: Path):
    manifest = project_copy / "localizer/pyproject.toml"
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(
        text.replace("dependencies = [", 'dependencies = [\n    "colorama",', 1),
        encoding="utf-8",
    )
    assert_refused(project_copy, "unused", "'colorama' defined as a dependency")


def test_stage_importing_another_stage_fails(project_copy: Path):
    (project_copy / PACKAGE / "ocr/sample.py").write_text(
        "from comic_localizer.drawing.get import get_drawers\n\nprint(get_drawers())\n"
    )
    assert_refused(
        project_copy, "lint", "comic_localizer.ocr.sample -> comic_localizer.drawing"
    )


def test_github_runs_the_same_commands():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/checks.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["checks"]["steps"]
    on_github = {step["name"]: step["run"] for step in steps if "run" in step}
    assert on_github == {name: COMMANDS[name] for name in [*STATIC_CHECKS, "test"]}
    # YAML 1.1 reads the key "on" as True
    assert "pull_request" in workflow[True]
    assert workflow[True]["pull_request"] is None


def test_import_linter_has_the_same_folder_map():
    linter = configparser.ConfigParser()
    linter.read(ROOT / ".importlinter", encoding="utf-8")
    forbidden = {
        section["source_modules"]: set(section["forbidden_modules"].split())
        for name, section in linter.items()
        if name.startswith("importlinter:contract:")
    }
    folders = {
        folder["names"][0]: {path.split("/")[-1] for path in folder["mayImport"]}
        for folder in CONFIG["folders"]
        if folder["path"].startswith(f"{PACKAGE}/")
    }
    assert forbidden == {
        name: {
            other
            for other in folders
            if other != name and other.split(".")[-1] not in allowed
        }
        for name, allowed in folders.items()
    }
