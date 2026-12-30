import logging
from pathlib import Path

import numpy as np
import pytest
from comic_localizer.core.plugin import (
    ColorDetectionResult,
    Drawn,
    NotDrawn,
    TranslatorResult,
)
from comic_localizer.drawing.polyglyph import PolyglyphDrawer, remove_letters
from fontTools.ttLib import TTFont

FONT = str(Path(__file__).parents[3] / "fonts/LXGWMarkerGothic-Regular.ttf")
RED = np.array([255, 0, 0], np.uint8)
BLUE = np.array([0, 0, 255], np.uint8)
BUBBLE = (40, 30, 240, 170)


def white(height: int, width: int) -> np.ndarray:
    return np.full((height, width, 3), 255, np.uint8)


def box_polygon(height: int, width: int) -> np.ndarray:
    right, bottom = width - 1, height - 1
    return np.array([[0, 0], [right, 0], [right, bottom], [0, bottom]], np.int32)


def text_colors(outline_size: int) -> ColorDetectionResult:
    return ColorDetectionResult(RED, outline_size, BLUE)


def dark_pixels(image: np.ndarray) -> int:
    return int((image.max(axis=2) < 100).sum())


async def test_text_and_outline_have_the_detected_colors():
    drawer = PolyglyphDrawer([FONT], outline_percent=15)
    polygons = [box_polygon(120, 200), box_polygon(90, 260)]
    texts = [TranslatorResult("Hello"), TranslatorResult("Hello")]

    outlined, plain = await drawer.draw(
        polygons, texts, [text_colors(1), text_colors(0)], [30, 30]
    )

    assert isinstance(outlined, Drawn) and isinstance(plain, Drawn)

    def has(drawn: Drawn, color: np.ndarray) -> bool:
        is_color = (drawn.picture == color).all(axis=2)
        return bool((is_color & (drawn.mask == 255)).any())

    assert has(outlined, RED)
    assert has(outlined, BLUE)
    assert (plain.picture[plain.mask > 0] == RED).all()
    assert [drawn.mask.shape for drawn in (outlined, plain)] == [(120, 200), (90, 260)]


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

    sizes = [30.0] * len(texts)

    with caplog.at_level(logging.WARNING):
        results = await drawer.draw(polygons, translations, colors, sizes)

    assert caplog.messages == [
        "PolyglyphDrawer: text 3 of 5 drawn without \u0915 U+0915, "
        'area 200x100: "Nope\u0915!"',
    ]
    assert [
        result.reason if isinstance(result, NotDrawn) else None for result in results
    ] == [
        None,
        "too_long_at_min_size",
        None,
        "missing_glyphs: \u0915 U+0915",
        "too_long_at_min_size, even without \u0915 U+0915",
    ]
    in_code = drawer.draw_texts(polygons, translations, colors, sizes)
    assert [text.removed_letters for text in in_code] == [
        (),
        (),
        ("\u0915",),
        (),
        ("\u0915",),
    ]


@pytest.mark.parametrize("text", ["", "  ", "\u200b"])
async def test_a_text_without_visible_letters_is_not_drawn(text: str):
    [result] = await PolyglyphDrawer([FONT]).draw(
        [box_polygon(100, 200)], [TranslatorResult(text)], [text_colors(1)], [30]
    )

    assert isinstance(result, NotDrawn)


def test_the_rest_of_a_text_looks_as_if_the_letter_was_never_there():
    drawer = PolyglyphDrawer([FONT])
    polygons, colors = [box_polygon(100, 200)], [text_colors(1)]

    changed, plain = [
        drawer.draw_texts(polygons, [TranslatorResult(text)], colors, [30])[0]
        for text in ("Nope\u0915!", "Nope!")
    ]

    assert plain.mask.any()
    assert (changed.picture == plain.picture).all()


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
        [30 for _ in texts],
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


@pytest.mark.parametrize(
    "args",
    [
        {"min_font_size_percent": 101},
        {"min_font_size_percent": 0},
        {"line_spacing_percent": -1},
        {"margin_percent": -1},
        {"outline_percent": -1},
        {"outline_percent": 101},
        {"fonts": []},
    ],
)
def test_a_value_past_its_limit_is_refused(args: dict):
    with pytest.raises(ValueError):
        PolyglyphDrawer(**{"fonts": [FONT], **args})


async def test_no_texts_draws_nothing():
    assert await PolyglyphDrawer([FONT]).draw([], [], [], []) == []
