"""Pipelines from YAML files."""

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from comic_localizer.core.plugin import (
    ColorDetector,
    Detector,
    OcrResult,
    Translator,
    TranslatorResult,
)
from fontTools.ttLib import TTFont
from pages import BUBBLE, FONT, ROOT, OneBubble, dark_pixels, save_config, white_page
from painted_model import GREEN, RED, Paint, painted_page, save_model
from stand_in_hub import Hub, served
from tiny_comic_ocr import save_reader_that_writes

from comic_localizer_config import ConfigError, default_registry, load_pipeline

REGISTRY = default_registry()
JAPANESE = "ああいう時は先に言ってくれないと困るんだけどな"
CLI = str(ROOT / "cli/main.py")


async def translated(folder: Path, drawer: str, **args: object) -> np.ndarray:
    path = save_config(
        folder,
        ocr={"class": "DebugOCR", "args": {"text": "Hello there, captain!"}},
        translator={"class": "PipeTranslator"},
        drawer={"class": drawer, "args": args},
    )
    pipeline = load_pipeline(path, REGISTRY)
    pipeline.detector = OneBubble()
    return (await pipeline([white_page()]))[0]


def test_the_example_config_of_the_cli_builds_its_pipeline(tmp_path, monkeypatch):
    config = yaml.safe_load((ROOT / "cli/example_config.yaml").read_text("utf-8"))
    stages = config["pipeline"]
    paints = [Paint(RED, "bubble"), Paint(GREEN, "text")]
    model = save_model(tmp_path / "model.pt2", paints)
    monkeypatch.setattr(
        "comic_localizer.detection.model_download.hf_hub_download",
        lambda repo, file, revision: str(model),
    )
    stages["drawer"]["args"]["font_file"] = FONT
    assert stages["segmenter"]["args"]["device"] == "cuda"
    stages["detector"]["args"]["device"] = "cpu"
    downloaded = {}
    for module, name in (
        ("segmentation.text_mask", "TextMaskSegmenter"),
        ("ocr.manga_ocr", "MangaOCR"),
    ):
        monkeypatch.setattr(
            f"comic_localizer.{module}.{name}.__init__",
            lambda self, name=name, **args: downloaded.update({name: args}),
        )

    pipeline = load_pipeline(save_config(tmp_path, **stages), REGISTRY)

    assert {
        stage: type(getattr(pipeline, stage)).__name__
        for stage in stages
        if stage != "color_detector"
    } == {
        stage: spec["class"]
        for stage, spec in stages.items()
        if stage != "color_detector"
    }
    assert type(pipeline.color_detector) is ColorDetector
    assert downloaded["TextMaskSegmenter"]["device"] == torch.device("cuda")
    assert downloaded["MangaOCR"] == {"device": torch.device("cuda")}


def test_a_file_picks_some_stages(tmp_path):
    path = save_config(
        tmp_path,
        cleaner={"class": "AllWhiteCleaner"},
        ocr={"class": "DebugOCR", "args": {"text": "hello", "language": "English"}},
        translator={"class": "PipeTranslator", "args": None},
        detector={"class": "Default"},
        drawer=None,
    )
    pipeline = load_pipeline(path, REGISTRY)
    assert type(pipeline.cleaner).__name__ == "AllWhiteCleaner"
    assert (pipeline.ocr.to_write, pipeline.ocr.language) == ("hello", "en")
    assert type(pipeline.translator).__name__ == "PipeTranslator"
    assert type(pipeline.detector) is Detector


@pytest.mark.parametrize(
    ("stages", "message"),
    [
        ({"detector": {"class": "MangaOCR2"}}, 'There is nothing named "MangaOCR2"'),
        ({"painter": {"class": "DebugOCR"}}, "There is no stage painter. Use: detec"),
        (
            {"detector": {"class": "DebugOCR"}},
            "detector has to be a Detector, not DebugOCR",
        ),
        ({"ocr": {"args": {}}}, 'ocr needs "class:"'),
        ({"ocr": "DebugOCR"}, 'ocr needs "class:"'),
        ({"ocr": {"class": "DebugOCR", "args": ["a"]}}, 'The "args:" of ocr'),
        (
            {"ocr": {"class": "DebugOCR", "args": {"txt": "a"}}},
            "DebugOCR has no option txt. It has: text, language",
        ),
        ({"drawer": {"class": "HorizontalDrawer"}}, "HorizontalDrawer needs font_"),
    ],
)
def test_a_wrong_file_says_what_is_wrong(tmp_path, stages, message):
    with pytest.raises(ConfigError) as error:
        load_pipeline(save_config(tmp_path, **stages), REGISTRY)
    assert message in str(error.value)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", 'needs "pipeline:"'),
        ("pipeline:", 'needs "pipeline:"'),
        ("- a", 'needs "pipeline:"'),
        ("a: [", "is not valid YAML"),
    ],
)
def test_a_file_without_a_pipeline(tmp_path, text, message):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match=message):
        load_pipeline(path, REGISTRY)


def test_a_file_that_is_not_utf_8_is_named(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_bytes("pipeline: {ocr: {class: Müller}}".encode("cp1252"))
    with pytest.raises(ConfigError, match=r"config\.yaml is not saved as UTF-8"):
        load_pipeline(path, REGISTRY)

    path.write_text("pipeline: {ocr: {class: Müller}}", encoding="utf-8")
    with pytest.raises(ConfigError, match='nothing named "Müller"'):
        load_pipeline(path, REGISTRY)


def test_the_cli_shows_the_message_and_nothing_else(tmp_path):
    path = save_config(tmp_path, ocr={"class": "DebugOCR", "args": {"txt": "a"}})
    result = subprocess.run(
        [sys.executable, CLI, "-f", "a.png", "-c", str(path), "-o", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert result.stderr.strip().endswith("no option txt. It has: text, language")
    assert "Traceback" not in result.stderr


def test_the_cli_downloads_the_comic_ocr_once_and_then_works_offline(tmp_path):
    hub = Hub()
    save_reader_that_writes(tmp_path / "ocr", "<en>", *"hi you!")
    files = {file.name: file.read_bytes() for file in (tmp_path / "ocr").iterdir()}
    hub.files = {("TareHimself/comic-ocr", "v1"): files}
    detector = save_model(tmp_path / "model.pt2", [Paint(RED, "bubble")])
    page = tmp_path / "page.png"
    cv2.imwrite(
        str(page), painted_page(640, 640, [(RED, (100, 100, 500, 400))])[..., ::-1]
    )
    config = save_config(
        tmp_path,
        detector={
            "class": "ExportedDetector",
            "args": {"model_path": str(detector), "device": "cpu"},
        },
        ocr={"class": "ComicOCR", "args": {"device": "cpu"}},
        translator={"class": "PipeTranslator"},
        drawer={"class": "PolyglyphDrawer", "args": {"font_files": FONT}},
    )

    def drawn(run: str, **settings: str) -> np.ndarray:
        output = tmp_path / run
        subprocess.run(
            [sys.executable, CLI, "-f", str(page), "-c", str(config), "-o", output],
            env={**os.environ, "HF_HUB_CACHE": str(tmp_path / "cache"), **settings},
            check=True,
        )
        return cv2.imread(str(output / "page.png"))

    with served(hub) as address:
        first = drawn("first", HF_ENDPOINT=address)
        assert any("model.safetensors" in request for request in hub.requests)
        hub.requests.clear()
        offline = drawn("offline", HF_ENDPOINT=address, HF_HUB_OFFLINE="1")

    assert dark_pixels(first) > 0
    assert (offline == first).all()
    assert hub.requests == []


async def test_both_drawers_draw_the_translation_on_the_page(tmp_path):
    sizes = {"font_scale": 4, "line_spacing_percent": 15, "margin_percent": 20}
    old = await translated(tmp_path, "HorizontalDrawer", font_file=FONT, **sizes)
    new = await translated(tmp_path, "PolyglyphDrawer", font_files=FONT, **sizes)

    assert dark_pixels(old) > 200
    assert dark_pixels(new) == pytest.approx(dark_pixels(old), rel=0.5)
    x1, y1, x2, y2 = BUBBLE
    new[y1:y2, x1:x2] = 255
    assert (new == 255).all()


async def test_fallback_fonts_and_columns_from_a_file(tmp_path):
    font = TTFont(FONT)
    for table in font["cmap"].tables:
        table.cmap.pop(ord("あ"), None)
    font.save(tmp_path / "main.ttf")

    class ToJapanese(Translator):
        async def translate(self, batch: list[OcrResult]) -> list[TranslatorResult]:
            return [TranslatorResult(JAPANESE, "ja") for _ in batch]

    async def page_with(**settings: object) -> np.ndarray:
        values = REGISTRY.entry("PolyglyphDrawer").values(
            {
                "font_files": f"{tmp_path / 'main.ttf'} ; {FONT}",
                "font_scale": 8,
                **settings,
            }
        )
        path = save_config(
            tmp_path,
            drawer={"class": "PolyglyphDrawer", "args": values},
            ocr={"class": "DebugOCR", "args": {"text": "text"}},
        )
        pipeline = load_pipeline(path, REGISTRY)
        pipeline.detector, pipeline.translator = OneBubble(), ToJapanese()
        return (await pipeline([white_page()]))[0]

    automatic = await page_with()
    rows = await page_with(orientation="rows", hyphenate=False)
    columns = await page_with(orientation="columns", direction="right_to_left")

    assert dark_pixels(automatic) > 200
    assert (automatic == rows).all()
    assert (automatic != columns).any()


def test_the_lock_files_have_the_package():
    for folder in ("localizer/tests", "cli", "ui"):
        lock = tomllib.loads((ROOT / folder / "uv.lock").read_text(encoding="utf-8"))
        names = {package["name"] for package in lock["package"]}
        assert {"comic-localizer", "comic-localizer-config"} <= names


@pytest.mark.parametrize(
    "old", ["max_font_size", "min_font_size", "line_spacing", "margin"]
)
@pytest.mark.parametrize(
    ("name", "font"),
    [("HorizontalDrawer", "font_file"), ("PolyglyphDrawer", "font_files")],
)
def test_an_old_size_setting_is_refused_with_the_new_names(
    tmp_path, name: str, font: str, old: str
):
    path = save_config(tmp_path, drawer={"class": name, "args": {font: FONT, old: 5}})
    with pytest.raises(ConfigError) as error:
        load_pipeline(path, REGISTRY)
    assert str(error.value).startswith(f"{name} has no option {old}. It has: {font}, ")
    new = "font_scale, min_font_size_percent, line_spacing_percent, margin_percent"
    assert new in str(error.value)
