from types import SimpleNamespace

import numpy as np
import pytest
import torch
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import construct_plugin
from comic_localizer.detection import yolo

type Found = tuple[str, tuple[int, int, int, int], float]

BUBBLE: Found = ("bubble", (100, 100, 200, 200), 0.4)


@pytest.fixture
def detect(monkeypatch):
    """Runs a detector that is set up the way a config file does it"""

    async def run(class_names: list[str], found: list[Found], **settings: str | None):
        class FakeYolo:
            def __init__(self, **_options) -> None:
                self.names = dict(enumerate(class_names))

            def predict(self, _frames, **_options):
                names, boxes, confidences = zip(*found, strict=True)
                return [
                    SimpleNamespace(
                        boxes=SimpleNamespace(
                            xyxy=torch.tensor(boxes, dtype=torch.float32),
                            cls=torch.tensor([class_names.index(n) for n in names]),
                            conf=torch.tensor(confidences),
                        )
                    )
                ]

        monkeypatch.setattr(yolo, "YOLO", FakeYolo)
        arguments = {"model_path": "model.pt", "device": "cpu", **settings}
        detector = construct_plugin(yolo.YoloDetector, arguments)
        [results] = await detector([np.zeros((300, 300, 3), np.uint8)])
        return [(result.type, tuple(result.bbox)) for result in results]

    return run


@pytest.mark.asyncio
async def test_free_text_in_a_bubble_is_dropped(detect):
    inside = (120, 120, 180, 180)
    half_inside = (180, 120, 220, 160)
    less_than_half_inside = (181, 120, 221, 160)
    far_away = (10, 10, 50, 50)
    found = [
        ("text", inside, 0.9),
        ("text", half_inside, 0.9),
        BUBBLE,
        ("text", less_than_half_inside, 0.9),
        ("text", far_away, 0.4),
    ]

    results = await detect(["text", "bubble"], found, skip_free_text="false")

    assert results == [
        (DetectionType.TextInBubble, BUBBLE[1]),
        (DetectionType.TextOnPage, less_than_half_inside),
        (DetectionType.TextOnPage, far_away),
    ]


@pytest.mark.asyncio
async def test_free_text_is_skipped_by_default(detect):
    found = [("text", (10, 10, 50, 50), 0.9), BUBBLE]

    results = await detect(["text", "bubble"], found, label_mapping=None)

    assert results == [(DetectionType.TextInBubble, BUBBLE[1])]


@pytest.mark.asyncio
async def test_classes_are_found_by_name(detect):
    bubble, free, face = (100, 100, 200, 200), (10, 10, 50, 50), (210, 10, 290, 90)
    expected = [(DetectionType.TextInBubble, bubble), (DetectionType.TextOnPage, free)]

    for names in (["text_bubble", "text_free"], ["Bubble", "Text"]):
        found = [(names[0], bubble, 0.9), (names[1], free, 0.9)]
        for order in (names, names[::-1]):
            assert await detect(order, found, skip_free_text="false") == expected

    names = ["face", "SFX", "speech"]
    found = [("speech", bubble, 0.9), ("SFX", free, 0.9), ("face", face, 0.9)]
    mapping = "speech=bubble, sfx=free, face=ignore"
    settings = {"skip_free_text": "false", "label_mapping": mapping}
    assert await detect(names, found, **settings) == expected

    with pytest.raises(ValueError, match="face, SFX, speech"):
        await detect(names, found)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mapping", "problem"),
    [
        ("speech=bubble", "No label mapping for: sfx"),
        ("speech=bubble, sfx=free, face=ignore", "do not exist: face"),
        ("speech=balloon, sfx=free", "speech=balloon"),
        ("speech, sfx=free", '"speech" is not name=target'),
        ("speech=bubble, sfx=free,", '"" is not name=target'),
        ("speech=bubble, Speech=free, sfx=free", '"speech" twice'),
    ],
)
async def test_a_wrong_mapping_stops_the_detector(detect, mapping, problem):
    with pytest.raises(ValueError, match=problem) as error:
        await detect(["speech", "sfx"], [], label_mapping=mapping)

    assert "The model has the classes: speech, sfx" in str(error.value)


type InPage = tuple[str, tuple[int, int, int, int]]


@pytest.fixture
def strip_detector(monkeypatch):
    """A detector with a model that sees every object, but only in images up to 640 long"""
    looks: list[list[tuple[int, ...]]] = []

    def build(objects: list[InPage], **settings: str) -> yolo.YoloDetector:
        class FakeYolo:
            def __init__(self, **_options) -> None:
                self.names = {0: "text", 1: "bubble"}

            def predict(self, images, **_options):
                looks.append([image.shape[:2] for image in images])
                return [self.look(image) for image in images]

            def look(self, image):
                height, width = image.shape[:2]
                top = int(image[0, 0, 0]) if height <= 640 else height
                boxes = np.array([box for _, box in objects]) - [0, top, 0, top]
                visible = np.clip(boxes, 0, [width, height, width, height])
                shown = (visible[:, 2:] > visible[:, :2]).all(axis=1)
                classes = np.array([name == "bubble" for name, _ in objects])
                return SimpleNamespace(
                    boxes=SimpleNamespace(
                        xyxy=torch.tensor(visible[shown], dtype=torch.float32),
                        cls=torch.tensor(classes[shown], dtype=torch.float32),
                        conf=torch.full((int(shown.sum()),), 0.5),
                    )
                )

        monkeypatch.setattr(yolo, "YOLO", FakeYolo)
        arguments = {"model_path": "model.pt", "device": "cpu", **settings}
        return construct_plugin(yolo.YoloDetector, arguments)

    build.looks = looks
    return build


def page_of(height: int) -> np.ndarray:
    """Every pixel holds its distance from the top of the page"""
    return np.broadcast_to(np.arange(height)[:, None, None], (height, 200, 3))


async def boxes_on(detector: yolo.YoloDetector, page: np.ndarray):
    [results] = await detector([page])
    return [(result.type, tuple(result.bbox.tolist())) for result in results]


@pytest.mark.asyncio
async def test_page_that_fits_in_one_piece_stays_as_it_was(strip_detector):
    objects: list[InPage] = [("bubble", (10, 500, 90, 640)), ("text", (0, 0, 40, 40))]
    page = page_of(640)

    split = strip_detector(objects, skip_free_text="false")
    whole = strip_detector(objects, skip_free_text="false", split_long_pages="false")

    assert await boxes_on(split, page) == await boxes_on(whole, page)
    assert strip_detector.looks == [[(640, 200)], [(640, 200)]]


@pytest.mark.asyncio
async def test_free_text_in_a_bubble_is_dropped_across_pieces(strip_detector):
    bubble, text = (10, 300, 190, 1000), (50, 700, 150, 760)
    objects: list[InPage] = [("bubble", bubble), ("text", text)]

    detector = strip_detector(objects, skip_free_text="false")

    assert await boxes_on(detector, page_of(1120)) == [
        (DetectionType.TextInBubble, bubble)
    ]


@pytest.mark.asyncio
async def test_splitting_can_be_turned_off(strip_detector):
    objects: list[InPage] = [("bubble", (10, 700, 90, 800))]
    page = page_of(1120)

    by_default = await boxes_on(strip_detector(objects), page)
    turned_on = await boxes_on(strip_detector(objects, split_long_pages="true"), page)
    turned_off = await boxes_on(strip_detector(objects, split_long_pages="false"), page)

    assert by_default == turned_on == [(DetectionType.TextInBubble, objects[0][1])]
    assert turned_off == []
    assert strip_detector.looks == [[(640, 200)] * 2, [(640, 200)] * 2, [(1120, 200)]]


@pytest.mark.asyncio
async def test_page_budget_sets_the_size_of_the_pieces(strip_detector):
    page = page_of(1280)

    for budget in ({}, {"page_budget": "100"}, {"page_budget": 80}):
        await boxes_on(strip_detector([("bubble", (0, 0, 9, 9))], **budget), page)

    assert strip_detector.looks == [[(640, 200)] * 3, [(1280, 200)], [(1280, 200)]]
    with pytest.raises(ValueError, match="page_budget must be at most 640"):
        strip_detector([], page_budget="641")
