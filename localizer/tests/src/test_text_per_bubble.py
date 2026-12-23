import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from comic_localizer.cleaning.opencv import OpenCvCleaner
from comic_localizer.cleaning.patched_ai_cleaner import PatchedAiCleaner
from comic_localizer.core.constants import DetectionType, SegmentationType
from comic_localizer.core.plugin import (
    OCR,
    Cleaner,
    DetectionResult,
    Detector,
    OcrResult,
    SegmentationResult,
    Segmenter,
)
from comic_localizer.pipelines.image_to_image import ImageToImagePipeline
from comic_localizer.segmentation import text_mask, yolo
from torch.nn.functional import max_pool2d

type Box = tuple[int, int, int, int]

PAGE_SIZE = (300, 400)
INK = 20
DARK = 100
BRIGHT = 200
MODEL_SIZE = 256
MARGIN = 3


class FixedBoxes(Detector):
    def __init__(self, boxes: list[Box]) -> None:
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


class OcrThatKeepsImages(OCR):
    async def extract(self, batch):
        self.images = [image.copy() for image in batch]
        return [OcrResult("") for _ in batch]


def ink_shapes(page: np.ndarray) -> list[np.ndarray]:
    """The dark shapes with some paper around them, like a real model finds them"""
    dark = (page.max(axis=2) < DARK).astype(np.uint8)
    wider = cv2.dilate(dark, np.ones((2 * MARGIN + 1, 2 * MARGIN + 1), np.uint8))
    shapes, _ = cv2.findContours(wider, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [shape.reshape(-1, 2) for shape in shapes]


class FakeYolo:
    """Stands in for the model: finds each connected dark shape of the page"""

    times_found = 1

    def __init__(self, **_options) -> None:
        pass

    def predict(self, frames, **_options):
        for frame in frames:
            shapes = ink_shapes(frame) * self.times_found
            yield SimpleNamespace(
                masks=SimpleNamespace(
                    xy=[shape.astype(np.float32) for shape in shapes]
                ),
                boxes=SimpleNamespace(conf=torch.full((len(shapes),), 0.9)),
            )


class FakeTextMask:
    """Stands in for the model: finds all dark pixels that are not padding"""

    def eval(self):
        return self

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        brightest = batch.amax(dim=1, keepdim=True)
        is_ink = ((brightest > 0) & (brightest < DARK)).float()
        return max_pool2d(is_ink, 2 * MARGIN + 1, stride=1, padding=MARGIN)


@pytest.fixture(params=["yolo", "text_mask"])
def segmenter(request, monkeypatch, tmp_path) -> Segmenter:
    if request.param == "yolo":
        monkeypatch.setattr(yolo, "YOLO", FakeYolo)
        return yolo.YoloSegmenter("model.pt", torch.device("cpu"))
    meta = tmp_path / "tm_meta.json"
    meta.write_text(json.dumps({"imgsz": MODEL_SIZE}))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *_, **__: str(meta))
    monkeypatch.setattr(text_mask.torch.jit, "load", lambda *_, **__: FakeTextMask())
    return text_mask.TextMaskSegmenter(device=torch.device("cpu"))


def page_with(letters: list[Box]) -> np.ndarray:
    page = np.full((*PAGE_SIZE, 3), 255, np.uint8)
    for x1, y1, x2, y2 in letters:
        page[y1:y2, x1:x2] = INK
    return page


class WhiteFillCleaner(PatchedAiCleaner):
    """Stands in for an AI cleaner: the model paints everything it is told to white"""

    def load_model(self, device):
        return lambda pages, masks: torch.where(masks > 0, 1.0, pages)


def pipeline_with(
    boxes: list[Box],
    segmenter: Segmenter,
    ocr: OCR | None = None,
    cleaner: Cleaner | None = None,
):
    return ImageToImagePipeline(
        detector=FixedBoxes(boxes),
        segmenter=segmenter,
        cleaner=cleaner or OpenCvCleaner(),
        ocr=ocr or OCR(),
    )


async def ocr_images(
    page: np.ndarray, boxes: list[Box], segmenter: Segmenter
) -> list[np.ndarray]:
    ocr = OcrThatKeepsImages()
    await pipeline_with(boxes, segmenter, ocr)([page])
    return ocr.images


def shows(image: np.ndarray, box: Box, letter: Box) -> bool:
    """Whether the letter can be read. Fails if it is only partly there."""
    x, y = box[:2]
    x1, y1, x2, y2 = letter
    ink = image[y1 - y + 2 : y2 - y - 2, x1 - x + 2 : x2 - x - 2]
    assert ink.size > 0
    assert (ink < DARK).all() or (ink > BRIGHT).all()
    return bool(ink.max() < DARK)


TOUCHING: list[Box] = [(40, 40, 160, 240), (160, 60, 300, 260)]
OVERLAPPING: list[Box] = [(40, 40, 200, 240), (150, 60, 330, 260)]
LEFT_LETTERS: list[Box] = [(100, 80, 115, 100), (100, 110, 115, 130)]
RIGHT_LETTERS: list[Box] = [(230, 120, 245, 140), (230, 150, 245, 170)]
LEFT_LETTER_IN_BOTH: Box = (155, 90, 170, 110)
RIGHT_LETTER_IN_BOTH: Box = (181, 160, 196, 180)


@pytest.mark.asyncio
@pytest.mark.parametrize("boxes", [TOUCHING, OVERLAPPING], ids=["touch", "overlap"])
async def test_each_ocr_image_shows_only_the_text_of_its_own_bubble(segmenter, boxes):
    left, right = LEFT_LETTERS.copy(), RIGHT_LETTERS.copy()
    if boxes is OVERLAPPING:
        left.append(LEFT_LETTER_IN_BOTH)
        right.append(RIGHT_LETTER_IN_BOTH)

    images = await ocr_images(page_with(left + right), boxes, segmenter)

    assert all(shows(images[0], boxes[0], letter) for letter in left)
    assert all(shows(images[1], boxes[1], letter) for letter in right)
    if boxes is OVERLAPPING:
        assert not shows(images[0], boxes[0], RIGHT_LETTER_IN_BOTH)
        assert not shows(images[1], boxes[1], LEFT_LETTER_IN_BOTH)


@pytest.mark.asyncio
async def test_text_found_twice_is_read_and_removed(segmenter, monkeypatch):
    monkeypatch.setattr(FakeYolo, "times_found", 2)
    page = page_with([*LEFT_LETTERS, LEFT_LETTER_IN_BOTH, *RIGHT_LETTERS])

    images = await ocr_images(page, OVERLAPPING, segmenter)
    [cleaned] = await pipeline_with(OVERLAPPING, segmenter)([page])

    assert shows(images[0], OVERLAPPING[0], LEFT_LETTER_IN_BOTH)
    assert cleaned.min() > BRIGHT


@pytest.mark.asyncio
async def test_one_shape_over_two_bubbles_is_split_between_them(segmenter, monkeypatch):
    monkeypatch.setitem(globals(), "MARGIN", 15)
    boxes: list[Box] = [(40, 40, 230, 240), (150, 40, 340, 240)]
    left: list[Box] = [(130, 120, 145, 140), (165, 120, 180, 140)]
    right: list[Box] = [(200, 120, 215, 140), (235, 120, 250, 140)]
    page = page_with(left + right)
    assert len(ink_shapes(page)) == 1

    images = await ocr_images(page, boxes, segmenter)

    assert [shows(images[0], boxes[0], letter) for letter in left] == [True, True]
    assert [shows(images[1], boxes[1], letter) for letter in right] == [True, True]
    assert not shows(images[0], boxes[0], right[0])
    assert not shows(images[1], boxes[1], left[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [0, 60], ids=["straight_cut", "slanted_cut"])
async def test_an_ai_cleaner_leaves_nothing_of_a_shape_that_was_split(
    segmenter, offset
):
    boxes: list[Box] = [(40, 40, 230, 240), (150, 40 + offset, 340, 240 + offset)]
    page = page_with([(100, 110, 290, 190)])
    cleaner = WhiteFillCleaner(device=torch.device("cpu"))

    [cleaned] = await pipeline_with(boxes, segmenter, cleaner=cleaner)([page])

    assert cleaned.min() > BRIGHT


@pytest.mark.asyncio
async def test_a_bubble_without_shared_text_keeps_its_letters(segmenter):
    alone: Box = (20, 20, 90, 120)
    letters: list[Box] = [(40, 40, 55, 60), (40, 70, 55, 90)]
    page = page_with([*letters, (200, 160, 215, 180), (260, 160, 275, 180)])
    page[45:55, 45:50] = 60
    boxes: list[Box] = [alone, (150, 100, 250, 260), (190, 100, 330, 260)]

    images = await ocr_images(page, boxes, segmenter)

    ink = page[20:120, 20:90] < DARK
    assert np.array_equal(images[0][ink], page[20:120, 20:90][ink])
    around = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    assert images[0][around].min() > BRIGHT


@pytest.mark.asyncio
async def test_the_image_does_not_depend_on_the_page_outside_the_box(segmenter):
    boxes: list[Box] = [(100, 100, 220, 220), (60, 100, 98, 220)]
    page = page_with([(120, 140, 135, 160), (180, 150, 195, 170)])
    changed = page_with([(80, 140, 90, 160), (150, 232, 170, 250)])
    changed[changed[..., 0] == 255] = (250, 210, 220)
    changed[100:220, 100:220] = page[100:220, 100:220]

    image, _ = await ocr_images(page, boxes, segmenter)
    image_on_changed_page, _ = await ocr_images(changed, boxes, segmenter)

    assert np.array_equal(image, image_on_changed_page)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("paper", "outline"),
    [((255, 235, 190), (240, 40, 60)), ((120, 60, 90), (250, 250, 250))],
    ids=["light_paper", "dark_paper"],
)
async def test_outlined_letters_keep_their_colors_on_the_color_of_the_paper(
    segmenter, paper, outline
):
    box: Box = (60, 60, 240, 220)
    letters: list[Box] = [(120, 100, 140, 120), (120, 150, 140, 170)]
    page = page_with([])
    page[60:220, 60:240] = paper
    for x1, y1, x2, y2 in letters:
        page[y1 - 5 : y2 + 5, x1 - 5 : x2 + 5] = outline
        page[y1:y2, x1:x2] = (90, 10, 40)

    [image] = await ocr_images(page, [box], segmenter)

    for x1, y1, x2, y2 in letters:
        own = slice(y1 - 60, y2 - 60), slice(x1 - 60, x2 - 60)
        assert (image[own] == (90, 10, 40)).all()
    assert (image[:20] == paper).all()
    assert (image[:, 120:] == paper).all()


@pytest.mark.asyncio
async def test_the_text_of_a_neighbor_does_not_change_the_image(segmenter):
    own: Box = (155, 150, 170, 175)
    neighbors: list[Box] = [(181, 150, 196, 175), (181, 185, 196, 205)]

    alone = await ocr_images(page_with([own]), OVERLAPPING, segmenter)
    together = await ocr_images(page_with([own, *neighbors]), OVERLAPPING, segmenter)

    assert np.array_equal(together[0], alone[0])
    assert shows(together[1], OVERLAPPING[1], neighbors[0])


@pytest.mark.asyncio
async def test_a_neighbor_that_covers_most_of_a_box_does_not_give_the_color(segmenter):
    paper = (250, 220, 230)
    boxes: list[Box] = [(100, 60, 200, 240), (110, 60, 340, 240)]
    page = page_with([(115, 70, 330, 230)])
    page[page[..., 0] == 255] = paper

    images = await ocr_images(page, boxes, segmenter)

    assert (images[0] == paper).all()


@pytest.mark.asyncio
async def test_a_box_full_of_text_and_a_box_without_text_give_an_image(segmenter):
    full: Box = (40, 40, 100, 90)
    empty: Box = (200, 100, 330, 260)
    page = page_with([(30, 30, 110, 100)])
    page[100:260, 200:330] = (250, 220, 230)

    images = await ocr_images(page, [full, empty], segmenter)

    assert np.array_equal(images[0], page[40:90, 40:100])
    assert np.array_equal(images[1], page[100:260, 200:330])


@pytest.mark.asyncio
async def test_text_outside_every_bubble_is_not_returned(segmenter):
    page = page_with([LEFT_LETTERS[0], (350, 20, 365, 40)])
    detections = await FixedBoxes(TOUCHING).detect([page])

    [segments] = await segmenter([page], detections)

    assert [len(segment.polygons) for segment in segments] == [1, 0]
    assert segments[1].confidence == 0


class OneResultPerPage(Segmenter):
    async def segment(self, frames, detections):
        return [[SegmentationResult(SegmentationType.Text, [], 1.0)] for _ in frames]


@pytest.mark.asyncio
async def test_a_wrong_number_of_results_stops_the_run():
    with pytest.raises(
        ValueError, match=r"OneResultPerPage: .*2 detections.*one result.*got 1"
    ):
        await ocr_images(page_with(LEFT_LETTERS), TOUCHING, OneResultPerPage())


class ResultsForNoPage(Segmenter):
    async def segment(self, frames, detections):
        return []


@pytest.mark.asyncio
async def test_a_wrong_number_of_pages_stops_the_run():
    with pytest.raises(ValueError, match=r"ResultsForNoPage: 1 frames.*got 0"):
        await ocr_images(page_with(LEFT_LETTERS), TOUCHING, ResultsForNoPage())
