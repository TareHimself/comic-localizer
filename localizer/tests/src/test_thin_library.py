"""The library alone: no config, no settings forms, and a pipeline that checks its plugins."""

import ast
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from comic_localizer.cleaning.opencv import OpenCvCleaner
from comic_localizer.core.plugin import OCR, Detector
from comic_localizer.ocr.debug import DebugOCR
from comic_localizer.pipelines.image_to_image import STAGES, ImageToImagePipeline

PROJECT = Path(__file__).parents[2]
SOURCES = sorted((PROJECT / "src").rglob("*.py"))


@pytest.mark.parametrize("stage", STAGES)
def test_the_pipeline_refuses_a_plugin_of_another_stage(stage: str):
    wrong = DebugOCR() if stage != "ocr" else OpenCvCleaner()
    name = STAGES[stage].__name__
    message = f"{stage} has to be a {name}, not {type(wrong).__name__}"
    with pytest.raises(TypeError, match=message):
        ImageToImagePipeline(**{stage: wrong})


def test_the_pipeline_takes_own_plugins_and_leaves_out_the_others():
    class MyDetector(Detector):
        pass

    detector = MyDetector()
    pipeline = ImageToImagePipeline(detector=detector)
    assert pipeline.detector is detector
    assert type(pipeline.ocr) is OCR


def test_every_module_works_without_config_and_yaml():
    modules = [
        ".".join(file.relative_to(PROJECT / "src").with_suffix("").parts)
        for file in SOURCES
        if file.name != "main.py"
    ]
    script = (
        "import sys, importlib\n"
        "sys.modules['comic_localizer_config'] = None\n"
        f"for name in {modules!r}: importlib.import_module(name)\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)

    imported = {
        name.split(".")[0]
        for file in SOURCES
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8")))
        if isinstance(node, ast.Import | ast.ImportFrom)
        for name in (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
        )
    }
    assert "torch" in imported
    assert not {"yaml", "comic_localizer_config"} & imported
    project = tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))
    needed = " ".join(project["project"]["dependencies"])
    assert "yaml" not in needed
    assert "comic-localizer-config" not in needed


def test_plugins_have_no_settings_form():
    form = {"get_name", "get_arguments", "is_valid", "PluginArgument", "BasePlugin"}
    for file in SOURCES:
        names = {
            node.name
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8")))
            if isinstance(node, ast.FunctionDef | ast.ClassDef)
        }
        assert not form & names, file
