import logging
import re
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pytest
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import (
    OCR,
    ColorDetectionResult,
    DetectionResult,
    Detector,
    Drawer,
    Drawn,
    NotDrawn,
    OcrResult,
    TranslatorResult,
)
from comic_localizer.drawing.horizontal import HorizontalDrawer
from comic_localizer.drawing.polyglyph import PolyglyphDrawer
from comic_localizer.pipelines import image_to_image
from comic_localizer.pipelines.image_to_image import ImageToImagePipeline
from comic_localizer.translation.pipe import PipeTranslator
from comic_localizer.utils import (
    cut_shared_areas,
    fill_polygon,
    find_bubble_polygon,
    largest_rectangle_inside,
    polygon_size,
)

FONT = str(Path(__file__).parents[3] / "fonts/LXGWMarkerGothic-Regular.ttf")
TEXT = "This is absolutely unbelievable. It was supposed to be impossible!"
DRAWERS = [HorizontalDrawer, PolyglyphDrawer]
BLACK_TEXT = ColorDetectionResult(np.zeros(3, np.uint8), 1)
PAGE_SIZE = (500, 600)

type Box = tuple[int, int, int, int]

TWO_JOINED: list[Box] = [(40, 60, 280, 240), (190, 150, 430, 330)]
THREE_JOINED: list[Box] = [*TWO_JOINED, (330, 40, 560, 230)]
SAME_BUBBLE: list[Box] = [(40, 60, 280, 240), (40, 60, 280, 240), (42, 61, 282, 241)]
APART: list[Box] = [(20, 20, 280, 200), (225, 165, 485, 345)]


def construct_drawer(drawer: type[Drawer], **settings: float) -> Drawer:
    if drawer is HorizontalDrawer:
        return HorizontalDrawer(FONT, **settings)
    return PolyglyphDrawer([FONT], **settings)


class FixedBoxes(Detector):
    def __init__(self, pages: list[list[Box]]) -> None:
        super().__init__()
        self.pages = pages

    async def detect(self, frames):
        return [
            [
                DetectionResult(DetectionType.TextInBubble, np.array(box), 1.0)
                for box in boxes
            ]
            for boxes in self.pages
        ]


class FixedReads(OCR):
    def __init__(self, texts: list[str]) -> None:
        super().__init__()
        self.texts = texts

    async def extract(self, batch):
        return [OcrResult(text) for text in self.texts]


class Recorder(Drawer):
    def __init__(self, drawer: Drawer) -> None:
        super().__init__()
        self.drawer = drawer
        self.polygons: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []

    async def draw(self, polygons, translations, colors, max_font_sizes):
        drawn = await self.drawer.draw(polygons, translations, colors, max_font_sizes)
        self.polygons = polygons
        self.masks = [result.mask for result in drawn]
        return drawn


class RecordingPipeline(ImageToImagePipeline):
    def composite_drawn_sections(self, sections):
        self.text_on_page = []
        for section, drawn in sections:
            x1, y1, x2, y2 = section.draw_bbox
            page_mask = np.zeros(PAGE_SIZE, bool)
            page_mask[y1:y2, x1:x2] = drawn.mask > 0
            self.text_on_page.append(page_mask)
        super().composite_drawn_sections(sections)


def page_of(boxes: list[Box]) -> np.ndarray:
    page = np.full((*PAGE_SIZE, 3), 128, np.uint8)
    for border, shade in ((3, 0), (0, 255)):
        for x1, y1, x2, y2 in boxes:
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            axes = ((x2 - x1) // 2 - 6 + border, (y2 - y1) // 2 - 6 + border)
            cv2.ellipse(page, center, axes, 0, 0, 360, (shade,) * 3, -1)
    return page


def pipeline_for(
    pages: list[list[Box]], drawer: Drawer, texts: list[str] | None = None
) -> RecordingPipeline:
    return RecordingPipeline(
        detector=FixedBoxes(pages),
        ocr=FixedReads(texts or [TEXT for boxes in pages for _ in boxes]),
        translator=PipeTranslator(),
        drawer=drawer,
    )


def ellipse(center: tuple[int, int], axes: tuple[int, int]) -> np.ndarray:
    return cv2.ellipse2Poly(center, axes, 0, 0, 360, 3).astype(np.int32)


def shared_pixels(polygons: list[np.ndarray]) -> list[int]:
    size = polygon_size(np.concatenate(polygons))
    shapes = [fill_polygon(polygon, size) for polygon in polygons]
    return [int((first & second).sum()) for first, second in combinations(shapes, 2)]


def test_text_in_a_round_bubble_is_larger_than_in_the_rectangle_inside_it():
    bubble = ellipse((240, 180), (240, 180))
    x1, y1, x2, y2 = largest_rectangle_inside(bubble)
    rectangle = np.array(
        [[0, 0], [x2 - x1, 0], [x2 - x1, y2 - y1], [0, y2 - y1]], np.int32
    )

    in_bubble, in_rectangle = PolyglyphDrawer([FONT]).draw_texts(
        [bubble, rectangle],
        [TranslatorResult(TEXT)] * 2,
        [BLACK_TEXT] * 2,
        [100] * 2,
    )

    assert in_bubble.result.size > 1.1 * in_rectangle.result.size


@pytest.mark.parametrize("margin", [3, 12])
@pytest.mark.parametrize(
    "polygon",
    [
        ellipse((150, 100), (150, 100)),
        np.array([[150, 0], [300, 260], [0, 260]], np.int32),
        np.array(
            [[0, 0], [100, 0], [100, 150], [300, 150], [300, 260], [0, 260]], np.int32
        ),
    ],
    ids=["round", "triangle", "L"],
)
async def test_text_keeps_the_margin_to_the_edge_of_the_bubble(
    polygon: np.ndarray, margin: int
):
    [drawn] = await PolyglyphDrawer(
        [FONT], min_font_size_percent=5, margin_percent=margin
    ).draw([polygon], [TranslatorResult(TEXT)], [BLACK_TEXT], [100])

    assert isinstance(drawn, Drawn)
    mask = drawn.mask

    shape = np.pad(fill_polygon(polygon, polygon_size(polygon)), 1).astype(np.uint8)
    to_edge = cv2.distanceTransform(shape, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    assert mask.any()
    assert to_edge[1:-1, 1:-1][mask > 0].min() >= margin


def striped_art(size: tuple[int, int]) -> np.ndarray:
    height, width = size
    stripes = np.where(np.arange(height) // 20 % 2 == 0, 20, 120)
    return np.repeat(stripes[:, None], width, axis=1)


@pytest.mark.parametrize(
    ("paper", "opacity"),
    [(255, 1), (150, 1), (10, 1), (255, 0.85), (255, 0.7), (255, 0.5)],
    ids=["white", "grey", "black", "15% clear", "30% clear", "50% clear"],
)
def test_outline_follows_the_bubble_whatever_its_paper(paper: int, opacity: float):
    size = (330, 180)
    art = striped_art(size)
    edge = ellipse((90, 165), (84, 159))
    bubble = fill_polygon(edge, size)
    see_through = paper * opacity + art * (1 - opacity)
    grey = np.where(bubble, see_through, art).astype(np.uint8)
    cv2.polylines(grey, [edge], True, (0 if paper > 100 else 255,), 3)

    outline = find_bubble_polygon(np.repeat(grey[..., None], 3, axis=2))

    found = fill_polygon(outline, size)
    assert (found & bubble).sum() / (found | bubble).sum() > 0.85


@pytest.mark.parametrize("drawer", DRAWERS)
@pytest.mark.parametrize("boxes", [TWO_JOINED, THREE_JOINED], ids=["two", "three"])
async def test_texts_of_joined_bubbles_do_not_overlap(
    drawer: type[Drawer], boxes: list[Box]
):
    page = page_of(boxes)
    outlines = [
        find_bubble_polygon(page[y1:y2, x1:x2]) + np.array([x1, y1], np.int32)
        for x1, y1, x2, y2 in boxes
    ]
    assert shared_pixels(outlines)[0] > 1000
    pipeline = pipeline_for([boxes], construct_drawer(drawer, font_scale=6))

    await pipeline([page])

    assert all(text.any() for text in pipeline.text_on_page)
    for first, second in combinations(pipeline.text_on_page, 2):
        assert not (first & second).any()


async def test_bubbles_that_share_no_area_look_the_same_as_without_the_cut(
    monkeypatch: pytest.MonkeyPatch,
):
    async def draw() -> np.ndarray:
        return (await pipeline_for([APART], HorizontalDrawer(FONT))([page]))[0]

    page = page_of(APART)
    translated = await draw()
    monkeypatch.setattr(image_to_image, "cut_shared_areas", lambda outlines: outlines)

    assert (translated != page).any()
    assert np.array_equal(translated, await draw())


@pytest.mark.parametrize("drawer", DRAWERS)
async def test_a_bubble_that_is_detected_more_than_once_gets_every_text(
    drawer: type[Drawer],
):
    recorder = Recorder(construct_drawer(drawer))

    await pipeline_for([SAME_BUBBLE], recorder)([page_of(SAME_BUBBLE[:1])])

    assert [mask.any() for mask in recorder.masks] == [True] * 3
    areas = [cv2.contourArea(polygon) for polygon in recorder.polygons]
    assert min(areas) > 0.95 * max(areas)


async def test_a_warning_names_the_size_of_the_bubble(
    caplog: pytest.LogCaptureFixture,
):
    drawer = PolyglyphDrawer([FONT], min_font_size_percent=100)
    box = (40, 60, 120, 120)

    with caplog.at_level(logging.WARNING):
        await pipeline_for([[box]], drawer)([page_of([box])])

    [message] = [m for m in caplog.messages if "not drawn" in m]
    width, height = map(int, re.search(r"area (\d+)x(\d+)", message).groups())
    assert 50 < width <= 80 and 40 < height <= 60


async def test_only_drawn_texts_of_the_same_page_take_area_from_each_other():
    first, second = TWO_JOINED
    pages = [page_of(TWO_JOINED), page_of(TWO_JOINED)]
    alone = Recorder(Drawer())
    with_others = Recorder(Drawer())

    await pipeline_for([[first]], alone)(pages[:1])
    await pipeline_for([[first, second], [second]], with_others, [TEXT, "", TEXT])(
        pages
    )

    assert len(with_others.polygons) == 2
    assert np.array_equal(with_others.polygons[0], alone.polygons[0])


def test_the_cut_is_down_the_middle_of_the_shared_area():
    left = np.array([[0, 0], [59, 0], [59, 99], [0, 99]], np.int32)
    right = left + np.array([40, 0], np.int32)

    new_left, new_right = cut_shared_areas([left, right])

    assert new_left.min(axis=0).tolist() == [0, 0]
    assert new_right.max(axis=0).tolist() == [99, 99]
    assert new_left[:, 0].max() == pytest.approx(49.5, abs=1)
    assert new_right[:, 0].min() == new_left[:, 0].max() + 1


@pytest.mark.parametrize("scale", [1, 6])
def test_a_polygon_inside_another_one_stays_whole(scale: int):
    outer = ellipse((120, 90), (120, 90)) * scale
    inner = ellipse((120, 90), (40, 30)) * scale
    almost_the_same = outer + np.array([scale, 0], np.int32)
    polygons = [outer, inner, almost_the_same]

    for before, after in zip(polygons, cut_shared_areas(polygons), strict=True):
        assert np.array_equal(before, after)


@pytest.mark.parametrize(
    "corners",
    [
        [[0, 0], [0, 0], [0, 0]],
        [[0, 0], [0, 50], [0, 25]],
        [[0, 0], [100, 100], [300, 300]],
    ],
)
async def test_a_polygon_without_any_area_is_reported_as_too_small(
    corners: list[list[int]],
):
    [result] = await PolyglyphDrawer([FONT]).draw(
        [np.array(corners, np.int32)], [TranslatorResult(TEXT)], [BLACK_TEXT], [30]
    )

    assert result == NotDrawn("region_too_small")
