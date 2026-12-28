"""Plugins from packages that are installed next to comic-localizer."""

import os
import subprocess
import sys

import cv2
import numpy as np
import pytest
from comic_localizer.core.plugin import OCR
from pages import FONT, ROOT, OneBubble, dark_pixels, save_config, white_page

from comic_localizer_config import (
    ConfigError,
    Registry,
    default_registry,
    load_pipeline,
)


def run_cli(installed, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "cli/main.py"), *arguments],
        env={**os.environ, "PYTHONPATH": str(installed)},
        capture_output=True,
        text=True,
        check=False,
    )


async def test_an_installed_plugin_works_in_a_file_and_in_the_ui(
    install, open_ui, monkeypatch, tmp_path
):
    folder = install()
    monkeypatch.syspath_prepend(folder)
    args = {"text": "Hello", "marks": "2"}
    path = save_config(
        tmp_path,
        ocr={"class": "ShoutingOCR", "args": args},
        drawer={
            "class": "HorizontalDrawer",
            "args": {"font_file": FONT, "font_scale": 6},
        },
    )

    pipeline = load_pipeline(path, default_registry())
    assert pipeline.ocr.text == "Hello!!"
    pipeline.detector = OneBubble()
    [page] = await pipeline([white_page()])
    assert dark_pixels(page) > 100

    _, app = open_ui()
    assert ("Shouting", "ShoutingOCR") in app["_choices"]("ocr")
    [shown, *_] = app["_from_yaml"](path, app["_default_config"]())
    assert shown["ocr"] == {"class": "ShoutingOCR", "args": {**args, "marks": 2}}

    picture = tmp_path / "page.png"
    cv2.imwrite(str(picture), np.full((20, 20, 3), 200, np.uint8))
    result = run_cli(folder, "-f", str(picture), "-c", str(path), "-o", str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "Done" in result.stdout


@pytest.mark.parametrize(
    ("code", "problem"),
    [
        ("import missing_module_x", "No module named 'missing_module_x'"),
        ("register = 3", "'int' object is not callable"),
        ("def register(registry): registry.entry('Nope')", 'nothing named "Nope"'),
        (
            "class DebugOCR: ...\ndef register(registry): registry.add(DebugOCR)",
            '"DebugOCR" is already in the registry',
        ),
    ],
)
def test_a_broken_package_is_named(install, open_ui, monkeypatch, code, problem):
    monkeypatch.syspath_prepend(install(code))
    for start in (default_registry, open_ui):
        with pytest.raises(ConfigError) as error:
            start()
        sys.modules.pop("shouting_plugins", None)
        assert "plugin package shouting-plugins could not be added" in str(error.value)
        assert problem in str(error.value)


@pytest.mark.parametrize(
    "error",
    [
        KeyError("MY_KEY"),
        AssertionError(),
        RuntimeError(""),
        StopIteration(),
        OSError(2, "No such file", "weights.bin"),
        ValueError("wrong size"),
        ZeroDivisionError("division by zero"),
        NotImplementedError(),
    ],
    ids=lambda error: type(error).__name__,
)
def test_every_kind_of_failure_shows_its_cause(monkeypatch, error):
    class BrokenPoint:
        name = "mine"
        dist = None

        def load(self):
            raise error

    monkeypatch.setattr(
        "comic_localizer_config.installed.entry_points", lambda group: [BrokenPoint()]
    )
    with pytest.raises(ConfigError) as shown:
        default_registry()
    assert type(error).__name__ in str(shown.value)
    assert str(error) in str(shown.value)
    assert shown.value.__cause__ is error


def test_the_cli_names_a_broken_package(install, tmp_path):
    path = save_config(tmp_path, ocr={"class": "DebugOCR"})
    folder = install("raise RuntimeError('old version')")
    result = run_cli(folder, "-f", "a.png", "-c", str(path), "-o", str(tmp_path))
    assert result.returncode == 1
    assert "shouting-plugins could not be added" in result.stderr
    assert "shouting_plugins.py:1: old version" in result.stderr
    assert "Traceback" not in result.stderr


def test_an_empty_registry_loads_nothing(install, monkeypatch):
    monkeypatch.syspath_prepend(install("raise RuntimeError"))
    assert Registry().subclasses_of(OCR) == []
    assert "shouting_plugins" not in sys.modules
