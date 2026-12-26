import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import (
    ColorDetectionResult,
    DetectionResult,
    Detector,
    TranslatorResult,
)
from comic_localizer.drawing.get import get_drawers
from comic_localizer.drawing.horizontal import HorizontalDrawer
from comic_localizer.drawing.polyglyph import PolyglyphDrawer, remove_letters
from comic_localizer.get import (
    construct_image_to_image_pipeline_from_config,
    construct_plugin_by_name,
)
from fontTools.ttLib import TTFont

FONT = str(Path(__file__).parents[3] / "fonts/reiko.ttf")
RED = np.array([255, 0, 0], np.uint8)
BLUE = np.array([0, 0, 255], np.uint8)
BUBBLE = (40, 30, 240, 170)


class OneBubble(Detector):
    async def detect(self, frames):
        return [
            [DetectionResult(DetectionType.TextInBubble, np.array(BUBBLE), 1.0)]
            for _ in frames
        ]


def white(height: int, width: int) -> np.ndarray:
    return np.full((height, width, 3), 255, np.uint8)


def box_polygon(height: int, width: int) -> np.ndarray:
    right, bottom = width - 1, height - 1
    return np.array([[0, 0], [right, 0], [right, bottom], [0, bottom]], np.int32)


def text_colors(outline_size: int) -> ColorDetectionResult:
    return ColorDetectionResult(RED, outline_size, BLUE)


async def translate_page(tmp_path: Path, drawer: str, args: dict) -> np.ndarray:
    config = {
        "pipeline": {
            "ocr": {"class": "DebugOCR", "args": {"text": "Hello there, captain!"}},
            "translator": {"class": "PipeTranslator"},
            "drawer": {"class": drawer, "args": args},
        }
    }
    path = tmp_path / f"{drawer}.yaml"
    path.write_text(yaml.safe_dump(config))
    pipeline = construct_image_to_image_pipeline_from_config(str(path))
    pipeline.detector = OneBubble()
    return (await pipeline([white(200, 300)]))[0]


def dark_pixels(image: np.ndarray) -> int:
    return int((image.max(axis=2) < 100).sum())


async def test_config_and_ui_choice_draws_the_translation_on_the_page(tmp_path: Path):
    assert get_drawers() == [HorizontalDrawer, PolyglyphDrawer]
    ui_values = {a.id: a.get()["default"] for a in PolyglyphDrawer.get_arguments()}

    page = await translate_page(
        tmp_path, "PolyglyphDrawer", {**ui_values, "font_files": FONT}
    )

    x1, y1, x2, y2 = BUBBLE
    assert dark_pixels(page[y1:y2, x1:x2]) > 200
    page[y1:y2, x1:x2] = 255
    assert (page == 255).all()


async def test_horizontal_config_works_after_changing_the_class_and_the_font(
    tmp_path: Path,
):
    args = {
        "max_font_size": 24,
        "min_font_size": 8,
        "line_spacing": 4,
        "margin": 6,
    }
    old = await translate_page(
        tmp_path, "HorizontalDrawer", {**args, "font_file": FONT}
    )
    new = await translate_page(
        tmp_path, "PolyglyphDrawer", {**args, "font_files": FONT}
    )

    assert dark_pixels(old) > 200
    assert dark_pixels(new) == pytest.approx(dark_pixels(old), rel=0.5)


async def test_text_and_outline_have_the_detected_colors():
    drawer = PolyglyphDrawer([FONT], outline_percent=15)
    polygons = [box_polygon(120, 200), box_polygon(90, 260)]
    texts = [TranslatorResult("Hello"), TranslatorResult("Hello")]

    outlined, plain = await drawer.draw(
        polygons, texts, [text_colors(1), text_colors(0)]
    )

    def has(drawn: tuple[np.ndarray, np.ndarray], color: np.ndarray) -> bool:
        picture, mask = drawn
        return bool(((picture == color).all(axis=2) & (mask == 255)).any())

    assert has(outlined, RED)
    assert has(outlined, BLUE)
    assert (plain[0][plain[1] > 0] == RED).all()
    assert [mask.shape for _, mask in (outlined, plain)] == [(120, 200), (90, 260)]


async def test_problems_are_reported_for_each_text(caplog: pytest.LogCaptureFixture):
    drawer = PolyglyphDrawer([FONT])
    texts = [
        "Fine",
        "Far too much text for this",
        "Nope\u0915!",
        "\u0915",
        "Far too much \u0915 text",
    ]
    polygons = [box_polygon(100, 200) for _ in texts]
    polygons[1] = polygons[4] = box_polygon(20, 20)
    translations = [TranslatorResult(text) for text in texts]
    colors = [text_colors(1)] * len(texts)

    with caplog.at_level(logging.WARNING):
        drawn = await drawer.draw(polygons, translations, colors)

    assert caplog.messages == [
        "PolyglyphDrawer: text 2 of 5 not drawn (too_long_at_min_size), "
        'area 20x20: "Far too much text for this"',
        "PolyglyphDrawer: text 3 of 5 drawn without \u0915 U+0915, "
        'area 200x100: "Nope\u0915!"',
        "PolyglyphDrawer: text 4 of 5 not drawn (missing_glyphs: \u0915 U+0915), "
        'area 200x100: "\u0915"',
        "PolyglyphDrawer: text 5 of 5 not drawn without \u0915 U+0915 "
        '(too_long_at_min_size), area 20x20: "Far too much \u0915 text"',
    ]
    assert [bool(mask.any()) for _, mask in drawn] == [True, False, True, False, False]
    in_code = drawer.draw_texts(polygons, translations, colors)
    assert [text.removed_letters for text in in_code] == [
        (),
        (),
        ("\u0915",),
        (),
        ("\u0915",),
    ]


async def test_the_rest_of_a_text_looks_as_if_the_letter_was_never_there():
    drawer = PolyglyphDrawer([FONT])
    polygons, colors = [box_polygon(100, 200)], [text_colors(1)]

    [changed] = await drawer.draw(polygons, [TranslatorResult("Nope\u0915!")], colors)
    [plain] = await drawer.draw(polygons, [TranslatorResult("Nope!")], colors)

    assert (changed[0] == plain[0]).all()


@pytest.fixture
def font_without_hyphen(tmp_path: Path) -> str:
    font = TTFont(FONT)
    for table in font["cmap"].tables:
        table.cmap.pop(ord("-"), None)
    path = tmp_path / "no-hyphen.ttf"
    font.save(path)
    return str(path)


def test_a_font_without_a_hyphen_draws_texts_without_splitting_words(
    font_without_hyphen: str,
):
    drawer = PolyglyphDrawer([font_without_hyphen])
    texts = ["Everyone, run!", "Well-known \u0915"]

    drawn = drawer.draw_texts(
        [box_polygon(200, 300) for _ in texts],
        [TranslatorResult(text) for text in texts],
        [text_colors(1) for _ in texts],
    )

    assert [bool(text.mask.any()) for text in drawn] == [True, True]
    assert [set(text.removed_letters) for text in drawn] == [set(), {"-", "\u0915"}]


@pytest.mark.parametrize(
    ("text", "letters", "expected"),
    [
        ("Wait \u2014 that is not it!", ("\u2014",), "Wait that is not it!"),
        ("Stop\u2014no!", ("\u2014",), "Stop no!"),
        ("I love you\u2665!", ("\u2665",), "I love you!"),
        ("A \u2665 \u2013 B", ("\u2013", "\u2665"), "A B"),
        ("\u2665", ("\u2665",), ""),
    ],
)
def test_removing_letters(text: str, letters: tuple[str, ...], expected: str):
    assert remove_letters(text, letters) == expected


def test_without_polyglyph_the_other_drawer_still_works():
    script = f"""
import sys
sys.modules["polyglyph"] = None
import asyncio
import numpy as np
from comic_localizer.core.plugin import ColorDetectionResult, TranslatorResult
from comic_localizer.drawing.get import get_drawers
from comic_localizer.get import construct_plugin_by_name, get_all
assert [d.__name__ for d in get_drawers()] == ["HorizontalDrawer"]
assert "PolyglyphDrawer" not in get_all()
drawer = construct_plugin_by_name("HorizontalDrawer", {{"font_file": {FONT!r}}})
polygon = np.array([[0, 0], [199, 0], [199, 99], [0, 99]], np.int32)
color = ColorDetectionResult(np.zeros(3, np.uint8), 1)
[(_, mask)] = asyncio.run(drawer.draw([polygon], [TranslatorResult("Hello")], [color]))
assert mask.any()
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "args",
    [
        {"max_font_size": 4, "min_font_size": 5},
        {"min_font_size": 0},
        {"line_spacing": -1},
        {"margin": -1},
        {"outline_percent": -1},
        {"outline_percent": 101},
        {"font_files": ""},
    ],
)
def test_a_value_past_its_limit_is_refused(args: dict):
    with pytest.raises(ValueError):
        construct_plugin_by_name("PolyglyphDrawer", {"font_files": FONT, **args})


async def test_no_texts_draws_nothing():
    assert await PolyglyphDrawer([FONT]).draw([], [], []) == []
