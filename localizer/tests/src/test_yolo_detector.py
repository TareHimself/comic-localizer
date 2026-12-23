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
