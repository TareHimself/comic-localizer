from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pytest
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import (
    ColorDetectionResult,
    DetectionResult,
    Detector,
    Drawer,
    Drawn,
    TranslatorResult,
)
from comic_localizer.drawing.horizontal import HorizontalDrawer
from comic_localizer.drawing.polyglyph import PolyglyphDrawer
from comic_localizer.ocr.debug import DebugOCR
from comic_localizer.pipelines.image_to_image import ImageToImagePipeline
from comic_localizer.translation.pipe import PipeTranslator
from comic_localizer.utils import find_bubble_polygon, max_font_size_for_page

FONT = str(Path(__file__).parents[3] / "fonts/LXGWMarkerGothic-Regular.ttf")
TEXT = "The entrance, huh..."
PAGE_SIZE = (500, 600)
BUBBLE = (40, 60, 280, 240)
HAIR = (380, 60, 480, 340)
BLACK_TEXT = ColorDetectionResult(np.zeros(3, np.uint8), 1)

type Box = tuple[int, int, int, int]


DRAWERS = [HorizontalDrawer, PolyglyphDrawer]


def construct_drawer(drawer: type[Drawer], **settings: float) -> Drawer:
    if drawer is HorizontalDrawer:
        return HorizontalDrawer(FONT, **settings)
    return PolyglyphDrawer([FONT], **settings)


@pytest.fixture(params=DRAWERS)
def drawer(request: pytest.FixtureRequest) -> Drawer:
    return construct_drawer(request.param)


@pytest.fixture(params=DRAWERS)
def drawer_of_large_text(request: pytest.FixtureRequest) -> Drawer:
    return construct_drawer(request.param, font_scale=6, min_font_size_percent=2)


class FixedDetections(Detector):
    def __init__(self, bubbles: list[Box], free_texts: list[Box]) -> None:
        super().__init__()
        self.results = [
            DetectionResult(kind, np.array(box), 1.0)
            for kind, boxes in (
                (DetectionType.TextInBubble, bubbles),
                (DetectionType.TextOnPage, free_texts),
            )
            for box in boxes
        ]

    async def detect(self, frames):
        return [self.results for _ in frames]


class RecordingPipeline(ImageToImagePipeline):
    def composite_drawn_sections(self, sections):
        self.letters = []
        for section, drawn in sections:
            x1, y1, x2, y2 = section.draw_bbox
            letters = np.zeros(PAGE_SIZE, bool)
            letters[y1:y2, x1:x2] = drawn.mask > 0
            self.letters.append(letters)
        super().composite_drawn_sections(sections)


def page_with_art(bubbles: list[Box]) -> np.ndarray:
    page = np.full((*PAGE_SIZE, 3), 150, np.uint8)
    for x in range(-500, 600, 23):
        cv2.line(page, (x, 0), (x + 300, 500), (20, 20, 20), 3)
    for x1, y1, x2, y2 in bubbles:
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        axes = ((x2 - x1) // 2, (y2 - y1) // 2)
        inside = (axes[0] - 4, axes[1] - 4)
        cv2.ellipse(page, center, axes, 0, 0, 360, (0, 0, 0), -1)
        cv2.ellipse(page, center, inside, 0, 0, 360, (255, 255, 255), -1)
    return page


async def draw_letters(
    drawer: Drawer,
    bubbles: list[Box] | None = None,
    free_texts: list[Box] | None = None,
) -> list[np.ndarray]:
    pipeline = RecordingPipeline(
        detector=FixedDetections(bubbles or [], free_texts or []),
        ocr=DebugOCR(TEXT),
        translator=PipeTranslator(),
        drawer=drawer,
    )
    await pipeline([page_with_art(bubbles or [])])
    return pipeline.letters


async def letters_in_shape(drawer: Drawer, shape: np.ndarray) -> np.ndarray:
    corner = shape.min(axis=0)
    [drawn] = await drawer.draw(
        [shape - corner],
        [TranslatorResult(TEXT)],
        [BLACK_TEXT],
        [max_font_size_for_page(*PAGE_SIZE)],
    )
    assert isinstance(drawn, Drawn)
    letters = np.zeros(PAGE_SIZE, bool)
    height, width = drawn.mask.shape
    x, y = corner
    letters[y : y + height, x : x + width] = drawn.mask > 0
    return letters


def assert_apart(letters: list[np.ndarray]) -> None:
    assert all(text.any() for text in letters)
    for first, second in combinations(letters, 2):
        assert not (first & second).any()


async def test_free_text_on_art_is_as_large_as_its_box_allows(drawer: Drawer):
    [letters] = await draw_letters(drawer, free_texts=[HAIR])

    x1, y1, x2, y2 = HAIR
    whole_box = [[x1, y1], [x2 - 1, y1], [x2 - 1, y2 - 1], [x1, y2 - 1]]
    expected = await letters_in_shape(drawer, np.array(whole_box, np.int32))
    assert np.array_equal(letters, expected)


async def test_free_text_that_only_fits_its_whole_box_is_drawn(drawer: Drawer):
    small_box = (380, 60, 420, 80)

    letters = await draw_letters(drawer, free_texts=[small_box])

    assert len(letters) == 1 and letters[0].any()


@pytest.mark.parametrize("left", [270, 230, 190])
async def test_free_text_over_part_of_a_bubble_does_not_overlap_its_text(
    drawer_of_large_text: Drawer, left: int
):
    letters = await draw_letters(drawer_of_large_text, [BUBBLE], [(left, 80, 400, 300)])

    assert len(letters) == 2
    assert_apart(letters)


@pytest.mark.parametrize("gap", [0, 10, 40])
async def test_free_text_between_two_bubbles_is_drawn_apart_from_them(
    drawer_of_large_text: Drawer, gap: int
):
    bubbles = [(60, 80, 300, 320), (300 + gap, 80, 540 + gap, 320)]

    letters = await draw_letters(
        drawer_of_large_text, bubbles, [(212, 140, 388 + gap, 260)]
    )

    assert len(letters) == 3
    assert_apart(letters)


@pytest.mark.parametrize(
    "boxes",
    [
        [(300, 60, 400, 340), (360, 100, 460, 380)],
        [(300, 60, 400, 340), (320, 200, 560, 280)],
        [(300, 60, 400, 340), (350, 100, 450, 380), (400, 60, 500, 340)],
    ],
    ids=["side by side", "crossing", "three"],
)
async def test_free_texts_that_share_part_of_their_boxes_do_not_overlap(
    drawer_of_large_text: Drawer, boxes: list[Box]
):
    letters = await draw_letters(drawer_of_large_text, free_texts=boxes)

    assert len(letters) == len(boxes)
    assert_apart(letters)


async def test_text_in_a_bubble_fills_the_traced_bubble(drawer: Drawer):
    [letters] = await draw_letters(drawer, [BUBBLE])

    x1, y1, x2, y2 = BUBBLE
    bubble = find_bubble_polygon(page_with_art([BUBBLE])[y1:y2, x1:x2]) + np.array(
        [x1, y1]
    )
    expected = await letters_in_shape(drawer, bubble.astype(np.int32))
    assert np.array_equal(letters, expected)
