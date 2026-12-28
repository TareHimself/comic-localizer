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
from comic_localizer.utils import polygon_size

FONT = str(Path(__file__).parents[3] / "fonts/reiko.ttf")
TEXT = "Hello there, captain!"
GREY, WHITE, BLACK = 128, 255, 0
ROUND_BOX = (20, 30, 221, 171)
SQUARE_BOX = (250, 40, 401, 181)
BLACK_BOX = (60, 210, 281, 371)
DRAWERS = [HorizontalDrawer, PolyglyphDrawer]


def construct_drawer(drawer: type[Drawer], **settings: float) -> Drawer:
    if drawer is HorizontalDrawer:
        return HorizontalDrawer(FONT, **settings)
    return PolyglyphDrawer([FONT], **settings)


class FixedBoxes(Detector):
    def __init__(self, *boxes: tuple[int, int, int, int]) -> None:
        super().__init__()
        self.boxes = boxes

    async def detect(self, frames):
        return [
            [
                DetectionResult(DetectionType.TextInBubble, np.array(box), 1.0)
                for box in self.boxes
            ]
            for _ in frames
        ]


class RecordingDrawer(Drawer):
    async def draw(self, polygons, translations, colors, max_font_sizes):
        self.polygons = polygons
        return await super().draw(polygons, translations, colors, max_font_sizes)


def page_with_bubbles() -> np.ndarray:
    page = np.full((400, 420, 3), GREY, np.uint8)
    for box, fill, border in (
        (ROUND_BOX, WHITE, BLACK),
        (BLACK_BOX, BLACK, WHITE),
    ):
        x1, y1, x2, y2 = box
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        axes = ((x2 - x1) // 2 - 3, (y2 - y1) // 2 - 3)
        cv2.ellipse(page, center, axes, 0, 0, 360, (fill,) * 3, -1)
        cv2.ellipse(page, center, axes, 0, 0, 360, (border,) * 3, 3)
    x1, y1, x2, y2 = SQUARE_BOX
    cv2.rectangle(page, (x1 + 3, y1 + 3), (x2 - 4, y2 - 4), (WHITE,) * 3, -1)
    cv2.rectangle(page, (x1 + 3, y1 + 3), (x2 - 4, y2 - 4), (BLACK,) * 3, 3)
    return page


async def translate(page: np.ndarray, drawer: Drawer, *boxes) -> np.ndarray:
    pipeline = ImageToImagePipeline(
        detector=FixedBoxes(*boxes),
        ocr=DebugOCR(TEXT),
        translator=PipeTranslator(),
        drawer=drawer,
    )
    return (await pipeline([page]))[0]


def text_center(before: np.ndarray, after: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero((before != after).any(axis=2))
    return (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2


def filled(polygon: np.ndarray) -> np.ndarray:
    height, width = polygon_size(polygon)
    shape = np.zeros((height, width), np.uint8)
    cv2.fillPoly(shape, [polygon], 1)
    return shape > 0


async def test_a_drawer_gets_the_shape_of_each_bubble_and_no_page():
    drawer = RecordingDrawer()

    await translate(page_with_bubbles(), drawer, ROUND_BOX, SQUARE_BOX)

    for polygon in drawer.polygons:
        assert polygon.dtype == np.int32
        assert polygon.ndim == 2 and polygon.shape[1] == 2 and len(polygon) >= 3
        assert polygon.min(axis=0).tolist() == [0, 0]
    round_share, square_share = (filled(p).mean() for p in drawer.polygons)
    assert round_share == pytest.approx(np.pi / 4, abs=0.03)
    assert square_share == pytest.approx(1, abs=0.03)


@pytest.mark.parametrize("drawer", DRAWERS)
@pytest.mark.parametrize("scale", [1, 8])
@pytest.mark.parametrize(
    "corners",
    [
        [[100, 0], [200, 180], [0, 180]],
        [[0, 0], [200, 0], [100, 180]],
        [[0, 0], [70, 0], [70, 130], [220, 130], [220, 200], [0, 200]],
    ],
    ids=["triangle", "triangle on its tip", "L"],
)
async def test_text_stays_inside_the_polygon(
    drawer: type[Drawer], scale: int, corners: list[list[int]]
):
    polygon = np.array(corners, np.int32) * scale
    color = ColorDetectionResult(np.zeros(3, np.uint8), 1)

    [drawn] = await construct_drawer(drawer, margin_percent=0).draw(
        [polygon], [TranslatorResult(TEXT)], [color], [30 * scale]
    )

    assert isinstance(drawn, Drawn)
    assert drawn.mask.any()
    assert drawn.picture.shape == (*polygon_size(polygon), 3)
    assert not drawn.mask[~filled(polygon)].any()


@pytest.mark.parametrize(
    ("drawer", "box", "center_with_frames"),
    [
        (HorizontalDrawer, ROUND_BOX, (118, 100.5)),
        (HorizontalDrawer, SQUARE_BOX, (324, 110.5)),
        (HorizontalDrawer, BLACK_BOX, (169, 291)),
        (PolyglyphDrawer, ROUND_BOX, (120, 100.5)),
        (PolyglyphDrawer, SQUARE_BOX, (325.5, 110.5)),
        (PolyglyphDrawer, BLACK_BOX, (170.5, 290.5)),
    ],
)
async def test_text_keeps_the_center_it_had_with_frames(
    drawer: type[Drawer],
    box: tuple[int, int, int, int],
    center_with_frames: tuple[float, float],
):
    page = page_with_bubbles()

    translated = await translate(page, construct_drawer(drawer, font_scale=4), box)

    assert text_center(page, translated) == pytest.approx(center_with_frames, abs=8)


def flat(shade: int) -> np.ndarray:
    return np.full((1500, 1300, 3), shade, np.uint8)


def striped() -> np.ndarray:
    page = flat(BLACK)
    page[:, ::2] = WHITE
    return page


@pytest.mark.parametrize("drawer", DRAWERS)
@pytest.mark.parametrize("box", [(40, 50, 240, 170), (40, 50, 1240, 1450)])
@pytest.mark.parametrize(
    "page",
    [flat(WHITE), flat(GREY), flat(BLACK), striped()],
    ids=["white", "grey", "black", "striped"],
)
async def test_text_without_an_outline_uses_the_whole_detection_box(
    drawer: type[Drawer], box: tuple[int, int, int, int], page: np.ndarray
):
    x1, y1, x2, y2 = box
    recorder = RecordingDrawer()

    await translate(page, recorder, box)
    translated = await translate(page, construct_drawer(drawer), box)

    [polygon] = recorder.polygons
    assert polygon_size(polygon) == (y2 - y1, x2 - x1)
    assert filled(polygon).all()
    box_center = ((x1 + x2) / 2, (y1 + y2) / 2)
    assert text_center(page, translated) == pytest.approx(box_center, abs=8)


@pytest.mark.parametrize(
    ("picture_size", "mask_size"), [((9, 8), (120, 200)), ((120, 200), (9, 8))]
)
async def test_a_result_of_the_wrong_size_is_refused(
    picture_size: tuple[int, int], mask_size: tuple[int, int]
):
    class WrongSize(Drawer):
        async def draw(self, polygons, translations, colors, max_font_sizes):
            picture = np.zeros((*picture_size, 3), np.uint8)
            return [Drawn(picture, np.zeros(mask_size))]

    page = np.full((300, 300, 3), WHITE, np.uint8)

    with pytest.raises(ValueError, match=TEXT) as error:
        await translate(page, WrongSize(), (40, 50, 240, 170))

    assert "8x9" in str(error.value)
    assert "200x120" in str(error.value)
