"""Runs the commands of every part on a copy of the project."""

import configparser
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parents[3]
TEST_PROJECT = ROOT / "localizer/tests"
PACKAGE = "localizer/src/comic_localizer"
LONG_FUNCTION = "def pick(x: int) -> int:\n" + "".join(
    f"    if x == {n}:\n        return {n + 1}\n" for n in range(12)
)


def read_settings(folder: Path) -> dict[str, Any]:
    return json.loads((folder / ".charter/config.json").read_text(encoding="utf-8"))


PARTS = {
    part["path"]: read_settings(ROOT / part["path"])
    for part in read_settings(ROOT)["parts"]
}


def commands_of(part: str) -> dict[str, str]:
    return {
        check: command
        for check, command in PARTS[part]["commands"].items()
        if isinstance(command, str) and check != "story"
    }


@pytest.fixture
def project_copy(tmp_path: Path) -> Path:
    listed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    for name in filter(lambda name: (ROOT / name).is_file(), listed):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    # Without a repository the linter reads what a build writes at the same time
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    use_installed_packages_for_types(tmp_path)
    return tmp_path


def use_installed_packages_for_types(project: Path) -> None:
    for file in project.glob("*/pyrightconfig.json"):
        settings = json.loads(file.read_text(encoding="utf-8"))
        settings["venvPath"] = str(ROOT / file.parent.name / settings["venvPath"])
        file.write_text(json.dumps(settings), encoding="utf-8")


def run_in(project: Path, part: str, command: str) -> subprocess.CompletedProcess[str]:
    installed_tools = f'--project "{TEST_PROJECT}"'
    return subprocess.run(
        re.sub(r"--project \S*tests", lambda _: installed_tools, command),
        cwd=project / part,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                str(project / part / "src") for part in ("localizer", "config")
            ),
        },
        shell=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def assert_refused(project: Path, part: str, check: str, message: str) -> None:
    result = run_in(project, part, commands_of(part)[check])
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert message in output


def test_every_check_passes_from_its_part(project_copy: Path):
    commands = [
        (part, f"{command} --collect-only -q" if check == "test" else command)
        for part in PARTS
        for check, command in commands_of(part).items()
    ]
    with ThreadPoolExecutor() as pool:
        results = pool.map(lambda command: run_in(project_copy, *command), commands)
    failed = [r.args + r.stdout + r.stderr for r in results if r.returncode != 0]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize(
    "folder",
    [
        f"{PACKAGE}/drawing",
        "localizer/scripts",
        "config/src/comic_localizer_config",
        "cli",
    ],
)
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
    assert_refused(project_copy, folder.split("/")[0], check, message)


def test_new_type_error_in_an_old_file_fails(project_copy: Path):
    with (project_copy / PACKAGE / "drawing/horizontal.py").open("a") as old_file:
        old_file.write('\n\nsize: int = "large"\n')
    assert_refused(project_copy, "localizer", "types", "reportAssignmentType")


@pytest.mark.parametrize(
    ("check", "code", "message"),
    [
        ("lint", "import os\n", "F401"),
        ("lint", "size = {'large':1}\n", "would be reformatted"),
        ("size", LONG_FUNCTION, "C901"),
    ],
)
def test_bad_new_code_in_ui_fails_its_check(
    project_copy: Path, check: str, code: str, message: str
):
    (project_copy / "ui/sample.py").write_text(code)
    assert_refused(project_copy, "ui", check, message)


def test_unused_dependency_fails(project_copy: Path):
    manifest = project_copy / "localizer/pyproject.toml"
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(
        text.replace("dependencies = [", 'dependencies = [\n    "colorama",', 1),
        encoding="utf-8",
    )
    assert_refused(
        project_copy, "localizer", "unused", "'colorama' defined as a dependency"
    )


def test_stage_importing_another_stage_fails(project_copy: Path):
    (project_copy / PACKAGE / "ocr/sample.py").write_text(
        "from comic_localizer.drawing.writing import Direction\n\nprint(Direction)\n"
    )
    assert_refused(
        project_copy,
        "localizer",
        "lint",
        "comic_localizer.ocr.sample -> comic_localizer.drawing",
    )


def test_github_runs_the_commands_of_every_part():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/checks.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["checks"]["steps"]
    on_github = {
        (
            step["working-directory"],
            step["name"].removeprefix(f"{step['working-directory']} "),
        ): step["run"]
        for step in steps
        if "run" in step
    }
    assert on_github == {
        (part, check): command
        for part in PARTS
        for check, command in commands_of(part).items()
    }
    # YAML 1.1 reads the key "on" as True
    assert "pull_request" in workflow[True]
    assert workflow[True]["pull_request"] is None


def test_import_linter_has_the_same_folder_map():
    linter = configparser.ConfigParser()
    linter.read(ROOT / "localizer/.importlinter", encoding="utf-8")
    forbidden = {
        section["source_modules"]: set(section["forbidden_modules"].split())
        for name, section in linter.items()
        if name.startswith("importlinter:contract:")
    }
    folders = {
        folder["names"][0]: {path.split("/")[-1] for path in folder["mayImport"]}
        for folder in PARTS["localizer"]["folders"]
        if folder["path"].startswith("src/comic_localizer/")
    }
    assert forbidden == {
        name: {
            other
            for other in folders
            if other != name and other.split(".")[-1] not in allowed
        }
        for name, allowed in folders.items()
    }
