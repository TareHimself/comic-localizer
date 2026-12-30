"""How large the translated text is on the page, and what happens when it does not fit."""

import logging
from collections.abc import Sequence

import numpy as np
import pytest
from comic_localizer.core.plugin import (
    Cleaner,
    ColorDetectionResult,
    Drawer,
    Drawn,
    TranslatorResult,
)
from comic_localizer.drawing.horizontal import HorizontalDrawer
from comic_localizer.drawing.polyglyph import PolyglyphDrawer
from comic_localizer.pipelines.image_to_image import ImageToImagePipeline
from comic_localizer.translation.pipe import PipeTranslator
from PIL import Image, ImageDraw, ImageFont
from test_bubble_shape import (
    BLACK_TEXT,
    DRAWERS,
    FONT,
    Box,
    FixedBoxes,
    FixedReads,
    construct_drawer,
)

SHORT = "HELLO"
SAME_LINES_AT_EVERY_SIZE = "WE ALL LEFT WHEN THE BIG STORM CAME"
LONG = "You should have told me about the well-known expedition before we left!"
USUAL_PAGE = (1600, 1100)
ROUNDING_PER_LINE_PX = 1.5
BUBBLE: Box = (100, 100, 500, 400)
OTHER_BUBBLE: Box = (100, 600, 500, 900)
TINY_BUBBLE: Box = (700, 100, 730, 130)


class WhiteCleaner(Cleaner):
    async def clean(self, frames, masks, segments, detections):
        return [np.full_like(frame, 255) for frame in frames]


def page_with_letters(size: tuple[int, int], boxes: Sequence[Box]) -> np.ndarray:
    page = np.full((*size, 3), 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        page[(y1 + y2) // 2 - 5 : (y1 + y2) // 2 + 5, x1 + 10 : x2 - 10] = 60
    return page


async def translate(
    drawer: Drawer, page: np.ndarray, boxes: list[Box], texts: list[str]
) -> np.ndarray:
    pipeline = ImageToImagePipeline(
        detector=FixedBoxes([boxes]),
        cleaner=WhiteCleaner(),
        ocr=FixedReads(texts),
        translator=PipeTranslator(),
        drawer=drawer,
    )
    [translated] = await pipeline([page])
    return translated


def cut(page: np.ndarray, box: Box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return page[y1:y2, x1:x2]


def ink_height(page: np.ndarray) -> int:
    rows = np.flatnonzero((page.max(axis=2) < 128).any(axis=1))
    return int(rows[-1] - rows[0] + 1)


async def text_height(
    drawer: Drawer, size: tuple[int, int], text: str = SHORT, scale: float = 1
) -> int:
    x1, y1, x2, y2 = (round(side * scale) for side in BUBBLE)
    box = (x1, y1, x2, y2)
    return ink_height(
        await translate(drawer, page_with_letters(size, [box]), [box], [text])
    )


async def shares_of_page(drawer: Drawer, text: str) -> list[float]:
    heights: list[float] = []
    for scale in (0.5, 1, 2):
        size = (round(USUAL_PAGE[0] * scale), round(USUAL_PAGE[1] * scale))
        heights.append(await text_height(drawer, size, text, scale) / size[0])
    return heights


@pytest.mark.parametrize(("text", "lines"), [(SHORT, 1), (SAME_LINES_AT_EVERY_SIZE, 2)])
async def test_horizontal_text_follows_the_resolution(text: str, lines: int):
    half, normal, double = await shares_of_page(HorizontalDrawer(FONT), text)

    rounding = lines * ROUNDING_PER_LINE_PX / (USUAL_PAGE[0] / 2)
    assert half == pytest.approx(normal, abs=rounding)
    assert double == pytest.approx(normal, abs=rounding)


@pytest.mark.parametrize("text", [SHORT, LONG])
async def test_polyglyph_text_follows_the_resolution(text: str):
    half, normal, double = await shares_of_page(PolyglyphDrawer([FONT]), text)

    assert half == pytest.approx(normal, rel=0.08)
    assert double == pytest.approx(normal, rel=0.08)


@pytest.mark.parametrize("drawer", DRAWERS)
async def test_the_largest_text_is_30_px_on_a_page_1600_px_high(drawer: type[Drawer]):
    expected = Image.new("RGB", (200, 100), "white")
    font = ImageFont.truetype(FONT, 30)
    ImageDraw.Draw(expected).text((20, 20), SHORT, "black", font)

    height = await text_height(construct_drawer(drawer), USUAL_PAGE)

    assert height == pytest.approx(ink_height(np.array(expected)), abs=1)


@pytest.mark.parametrize("drawer", DRAWERS)
async def test_a_double_page_has_the_text_size_of_a_single_page(drawer: type[Drawer]):
    height, width = USUAL_PAGE

    single = await text_height(construct_drawer(drawer), (height, width))
    double = await text_height(construct_drawer(drawer), (height, 2 * width))

    assert double == single


@pytest.mark.parametrize("drawer", DRAWERS)
async def test_a_long_strip_counts_as_1_6_times_as_high_as_wide(drawer: type[Drawer]):
    strip = await text_height(construct_drawer(drawer), (6000, 800))

    assert strip == await text_height(construct_drawer(drawer), (1280, 800))
    assert strip < await text_height(construct_drawer(drawer), (1600, 1000))


@pytest.mark.parametrize("drawer", DRAWERS)
async def test_font_scale_makes_short_texts_larger(drawer: type[Drawer]):
    usual = await text_height(construct_drawer(drawer), (3200, 2200))
    scaled = await text_height(construct_drawer(drawer, font_scale=1.2), (3200, 2200))

    assert scaled == pytest.approx(1.2 * usual, abs=1)


async def original_stays(drawer: Drawer) -> None:
    page = page_with_letters(USUAL_PAGE, [TINY_BUBBLE])

    translated = await translate(drawer, page, [TINY_BUBBLE], [LONG])

    assert np.array_equal(translated, page)


async def test_horizontal_keeps_the_original_of_a_text_that_does_not_fit():
    await original_stays(HorizontalDrawer(FONT))


async def test_polyglyph_keeps_the_original_of_a_text_that_does_not_fit():
    await original_stays(PolyglyphDrawer([FONT]))


@pytest.mark.parametrize(
    ("drawer", "reason"),
    [
        (HorizontalDrawer, "does not fit at the smallest font size"),
        (PolyglyphDrawer, "too_long_at_min_size"),
    ],
)
async def test_a_text_not_drawn_gives_one_warning(
    drawer: type[Drawer], reason: str, caplog: pytest.LogCaptureFixture
):
    page = page_with_letters(USUAL_PAGE, [TINY_BUBBLE])

    with caplog.at_level(logging.WARNING, "comic_localizer"):
        await translate(construct_drawer(drawer), page, [TINY_BUBBLE], [LONG])

    [message] = caplog.messages
    assert message.startswith(f"{drawer.__name__}: text not drawn ({reason}), area ")
    assert message.endswith(f': "{LONG}"')


@pytest.mark.parametrize("drawer", DRAWERS)
async def test_other_bubbles_are_translated_when_one_text_was_not_drawn(
    drawer: type[Drawer],
):
    boxes = [BUBBLE, TINY_BUBBLE, OTHER_BUBBLE]
    page = page_with_letters(USUAL_PAGE, boxes)

    translated = await translate(
        construct_drawer(drawer), page, boxes, [SHORT, LONG, SHORT]
    )

    alone = page_with_letters(USUAL_PAGE, [BUBBLE])
    alone = await translate(construct_drawer(drawer), alone, [BUBBLE], [SHORT])
    for box in (BUBBLE, OTHER_BUBBLE):
        assert np.array_equal(cut(translated, box), cut(alone, BUBBLE))
    assert np.array_equal(cut(translated, TINY_BUBBLE), cut(page, TINY_BUBBLE))


async def test_the_default_drawer_leaves_cleaned_bubbles_without_text(
    caplog: pytest.LogCaptureFixture,
):
    page = page_with_letters(USUAL_PAGE, [BUBBLE])

    with caplog.at_level(logging.WARNING, "comic_localizer"):
        translated = await translate(Drawer(), page, [BUBBLE], [SHORT])

    assert (translated == 255).all()
    assert not caplog.messages


@pytest.mark.parametrize("drawer", DRAWERS)
@pytest.mark.parametrize("size", [0, -1, float("nan"), float("inf")])
async def test_a_largest_font_size_that_is_no_size_is_refused(
    drawer: type[Drawer], size: float
):
    polygon = np.array([[0, 0], [99, 0], [99, 99], [0, 99]], np.int32)

    with pytest.raises(ValueError, match="has to be more than 0"):
        await construct_drawer(drawer).draw(
            [polygon], [TranslatorResult(SHORT)], [BLACK_TEXT], [size]
        )


@pytest.mark.parametrize("max_font_size", [15, 60])
def test_the_outline_of_the_horizontal_drawer_keeps_its_pixels(max_font_size: float):
    polygon = np.array([[0, 0], [599, 0], [599, 299], [0, 299]], np.int32)

    def drawn_height(outline_size: int) -> int:
        color = ColorDetectionResult(np.zeros(3, np.uint8), outline_size)
        drawn = HorizontalDrawer(FONT).draw_text(
            polygon, TranslatorResult(SHORT), color, max_font_size
        )
        assert isinstance(drawn, Drawn)
        return int((drawn.mask > 127).any(axis=1).sum())

    assert drawn_height(3) - drawn_height(0) == pytest.approx(6, abs=1)
