"""Real detectors on long strips of labelled pages.

Neither is in git. Put them in localizer/tests/.local:
- labelled-pages.cvlabel, a file from the labelling tool
- detectors/*.pt, YOLO models that find bubbles
"""

import json
import random
import zipfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from comic_localizer.core.constants import DetectionType
from comic_localizer.detection.pieces import shared_area
from comic_localizer.detection.yolo import YoloDetector

LOCAL = Path(__file__).parents[1] / ".local"
LABELLED_PAGES = LOCAL / "labelled-pages.cvlabel"
DETECTORS = sorted((LOCAL / "detectors").glob("*.pt"))
STRIP_SERIES = "-ko"
PAGES_AND_SEEDS = [(10, 1), (10, 2), (5, 3), (5, 4)]

type LabelledPage = tuple[np.ndarray, list[np.ndarray]]


def read_series() -> Iterator[list[LabelledPage]]:
    with zipfile.ZipFile(LABELLED_PAGES) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        [bubble] = [x["id"] for x in manifest["labels"] if x["name"] == "Bubble"]
        for task in manifest["tasks"]:
            if STRIP_SERIES in task["name"]:
                yield [
                    (
                        decode(archive.read(sample["imageFile"])),
                        [
                            bounds(annotation["points"])
                            for annotation in sample["annotations"]
                            if annotation["labelId"] == bubble
                        ],
                    )
                    for sample in task["samples"]
                ]


def decode(data: bytes) -> np.ndarray:
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR_RGB)
    assert picture is not None
    return picture


def bounds(points: list[dict[str, float]]) -> np.ndarray:
    corners = np.array([[point["x"], point["y"]] for point in points])
    return np.concatenate([corners.min(axis=0), corners.max(axis=0)]).astype(np.int32)


def stack(pages: list[LabelledPage]) -> LabelledPage:
    tops = np.cumsum([0, *(len(picture) for picture, _ in pages)])
    bubbles = [
        box + np.array([0, top, 0, top], np.int32)
        for top, (_, boxes) in zip(tops, pages, strict=False)
        for box in boxes
    ]
    return np.concatenate([picture for picture, _ in pages]), bubbles


def covers_same_area(box: np.ndarray, other: np.ndarray) -> bool:
    shared = shared_area(box, other)
    both = shared_area(box, box) + shared_area(other, other) - shared
    return shared >= 0.5 * both


@pytest.mark.skipif(
    not (LABELLED_PAGES.is_file() and len(DETECTORS) >= 2),
    reason="needs labelled pages and two detectors in localizer/tests/.local",
)
@pytest.mark.asyncio
async def test_bubbles_on_long_strips_are_found():
    strips = [
        stack(random.Random(seed).sample(series, count))
        for series in read_series()
        for count, seed in PAGES_AND_SEEDS
    ]
    labelled = sum(len(bubbles) for _, bubbles in strips)
    assert labelled == 131

    for model in DETECTORS:
        detector = YoloDetector(str(model), torch.device("cpu"))
        found = 0
        for page, bubbles in strips:
            [results] = await detector([page])
            boxes = [r.bbox for r in results if r.type == DetectionType.TextInBubble]
            found += sum(
                any(covers_same_area(bubble, box) for box in boxes)
                for bubble in bubbles
            )
        assert found >= 120, f"{model.name} found {found} of {labelled}"
