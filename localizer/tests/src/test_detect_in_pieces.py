"""Pages here hold their own coordinates, so a made-up model knows which part it sees."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import DetectionResult, Detector
from comic_localizer.detection.free_text import drop_free_text_in_bubbles
from comic_localizer.detection.pieces import (
    PieceSettings,
    detect_in_pieces,
    split_page,
)

type Box = tuple[int, int, int, int]
type Answer = tuple[DetectionType, Box, float]

BUBBLE = DetectionType.TextInBubble
SMALL = PieceSettings(page_budget=100, piece_length=400, overlap=100)
"""A page of 100 x 1000 becomes three pieces: 0-400, 300-700 and 600-1000"""


@dataclass(frozen=True)
class Drawn:
    box: Box
    scores: tuple[float, ...] = (0.5,)


def page_of(width: int, height: int) -> np.ndarray:
    down, across = np.indices((height, width))
    return np.stack([down, across, down], axis=-1)


def model_that_sees(objects: list[Drawn]):
    seen: dict[Drawn, int] = {}

    def detect(images: list[np.ndarray]) -> list[list[DetectionResult]]:
        return [[*look(image)] for image in images]

    def look(image: np.ndarray):
        top, left = image[0, 0, 0], image[0, 0, 1]
        height, width = image.shape[:2]
        for drawn in objects:
            box = np.array(drawn.box) - [left, top, left, top]
            visible = np.clip(box, 0, [width, height, width, height])
            size = visible[2:] - visible[:2]
            if (size > 0).all():
                score = drawn.scores[seen.get(drawn, 0) % len(drawn.scores)]
                seen[drawn] = seen.get(drawn, 0) + 1
                yield DetectionResult(BUBBLE, visible.astype(np.int32), score)

    return detect


def find(page: np.ndarray, *objects: Drawn) -> list[Answer]:
    [results] = detect_in_pieces([page], model_that_sees([*objects]), SMALL)
    return as_answers(results)


def as_answers(results: list[DetectionResult]) -> list[Answer]:
    answers = [
        (item.type, tuple(item.bbox.tolist()), item.confidence) for item in results
    ]
    return sorted(answers, key=lambda answer: answer[1])


def test_found_whole_in_two_pieces():
    drawn = Drawn((10, 320, 90, 380), scores=(0.6, 0.8))

    assert find(page_of(100, 1000), drawn) == [(BUBBLE, drawn.box, 0.8)]


@pytest.mark.parametrize("box", [(10, 250, 90, 350), (10, 350, 90, 450)])
def test_cut_in_one_piece_and_whole_in_another(box: Box):
    assert find(page_of(100, 1000), Drawn(box)) == [(BUBBLE, box, 0.5)]


def test_halves_are_joined():
    drawn = Drawn((10, 250, 90, 450), scores=(0.6, 0.8))

    assert find(page_of(100, 1000), drawn) == [(BUBBLE, drawn.box, 0.8)]


def test_object_through_three_pieces():
    drawn = Drawn((10, 250, 90, 750), scores=(0.6, 0.8, 0.7))

    assert find(page_of(100, 1000), drawn) == [(BUBBLE, drawn.box, 0.8)]


@pytest.mark.parametrize("shared_width", [2, 20, 30])
@pytest.mark.parametrize(
    ("first_span", "second_span"),
    [
        ((250, 450), (250, 450)),
        ((250, 450), (320, 380)),
        ((320, 380), (330, 390)),
        ((250, 350), (350, 450)),
        ((200, 420), (290, 500)),
    ],
)
def test_overlapping_objects_stay_apart(
    shared_width: int, first_span: tuple[int, int], second_span: tuple[int, int]
):
    first = (0, first_span[0], 50 + shared_width // 2, first_span[1])
    second = (50 - shared_width // 2, second_span[0], 100, second_span[1])

    found = find(page_of(100, 1000), Drawn(first), Drawn(second))

    assert found == [(BUBBLE, first, 0.5), (BUBBLE, second, 0.5)]


def test_page_edges_do_not_cut():
    at_edges = [(10, 0, 90, 60), (10, 940, 90, 1000)]

    found = find(page_of(100, 1000), *map(Drawn, at_edges))

    assert found == [(BUBBLE, box, 0.5) for box in at_edges]


def find_in_first_piece_only(box: Box) -> list[Answer]:
    def detect(images: list[np.ndarray]) -> list[list[DetectionResult]]:
        first, *others = model_that_sees([Drawn(box)])(images)
        return [first, *([] for _ in others)]

    [results] = detect_in_pieces([page_of(100, 1000)], detect, SMALL)
    return as_answers(results)


def test_cut_box_that_leaves_the_shared_strip_is_kept():
    found = find_in_first_piece_only((10, 250, 90, 420))

    assert found == [(BUBBLE, (10, 250, 90, 400), 0.5)]


def test_cut_box_the_neighbour_does_not_see_is_dropped():
    assert find_in_first_piece_only((10, 380, 90, 450)) == []


@pytest.mark.parametrize("length", [401, 402, 700, 701, 999, 1000, 3333, 26000])
@pytest.mark.parametrize("width", [100, 103, 60])
def test_pieces_cover_the_page_evenly(length: int, width: int):
    pieces = np.array(split_page((length, width), SMALL))
    scale = max(1, width / 100)

    starts, ends = pieces[:, 1], pieces[:, 3]
    if length <= round(400 * scale):
        assert pieces.tolist() == [[0, 0, width, length]]
        return
    assert starts[0] == 0
    assert ends[-1] == length
    assert (ends - starts == round(400 * scale)).all()
    assert (ends[:-1] - starts[1:] >= round(100 * scale)).all()
    assert np.ptp(np.diff(starts)) <= 1
    fewer = len(pieces) - 1
    longest_reach = fewer * round(400 * scale) - (fewer - 1) * round(100 * scale)
    assert longest_reach < length


def test_small_page_is_not_scaled_up():
    seen: list[tuple[int, ...]] = []

    def detect(images: list[np.ndarray]) -> list[list[DetectionResult]]:
        seen.extend(image.shape for image in images)
        return [[] for _ in images]

    detect_in_pieces([page_of(50, 400), page_of(50, 700)], detect, SMALL)

    assert seen == [(400, 50, 3), (400, 50, 3), (400, 50, 3)]


def test_wide_page():
    objects = [Drawn((250, 10, 450, 90)), Drawn((900, 5, 1000, 60))]

    found = find(page_of(1000, 100), *objects)

    assert found == [(BUBBLE, drawn.box, 0.5) for drawn in objects]


def test_double_page_is_detected_as_two_halves():
    seen: list[tuple[int, int]] = []

    def detect(images: list[np.ndarray]) -> list[list[DetectionResult]]:
        seen.extend((image[0, 0, 1], image[0, -1, 1] + 1) for image in images)
        return [[] for _ in images]

    detect_in_pieces([page_of(1654, 1170)], detect, PieceSettings())

    assert seen == [(0, 959), (695, 1654)]


@pytest.mark.parametrize(
    ("width", "height", "count"),
    [
        (1200, 1000, 2),
        (1199, 1000, 1),
        (1000, 1200, 1),
        (641, 500, 2),
        (640, 500, 1),
        (3200, 1000, 2),
    ],
)
def test_which_pages_count_as_double(width: int, height: int, count: int):
    assert len(split_page((height, width), PieceSettings())) == count


@pytest.mark.parametrize(
    ("width", "height", "page_budget", "pieces"),
    [
        (827, 1170, 200, [(0, 0, 827, 1170)]),
        (1000, 1000, 200, [(0, 0, 1000, 1000)]),
        (900, 3000, 200, [(0, 0, 900, 2880), (0, 120, 900, 3000)]),
        (800, 3000, 200, [(0, 0, 800, 2560), (0, 440, 800, 3000)]),
        (3000, 800, 200, [(0, 0, 2560, 800), (440, 0, 3000, 800)]),
        (1654, 1170, 640, [(0, 0, 1170, 1170), (484, 0, 1654, 1170)]),
    ],
)
def test_other_pages_are_not_cut_as_double_pages(
    width: int, height: int, page_budget: int, pieces: list[Box]
):
    found = split_page((height, width), PieceSettings(page_budget=page_budget))

    assert [tuple(piece.tolist()) for piece in found] == pieces


def test_random_overlapping_objects_on_double_pages():
    rng = np.random.default_rng(0)
    page = page_of(1000, 800)
    for _ in range(400):
        lefts, tops = rng.integers(0, 900, 5), rng.integers(0, 700, 5)
        rights = np.minimum(lefts + rng.integers(20, 700, 5), 1000)
        bottoms = np.minimum(tops + rng.integers(20, 300, 5), 800)
        boxes = np.stack([lefts, tops, rights, bottoms], axis=1).tolist()
        drawn = [Drawn(tuple(box)) for box in boxes]

        [results] = detect_in_pieces([page], model_that_sees(drawn), PieceSettings())

        assert sorted(tuple(r.bbox.tolist()) for r in results) == sorted(
            item.box for item in drawn
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("page_budget", 0),
        ("page_budget", 641),
        ("piece_length", -1),
        ("overlap", 0),
        ("overlap", 640),
        ("cut_tolerance", -1),
        ("same_area", 0),
        ("same_area", 1.1),
        ("batch_size", 0),
    ],
)
def test_wrong_settings(name: str, value: float):
    with pytest.raises(ValueError, match=name):
        PieceSettings(**{name: value})  # pyright: ignore[reportArgumentType]


def test_pages_of_a_batch_keep_their_own_results():
    objects = [Drawn((10, 250, 90, 450))]
    pages = [page_of(100, 1000), page_of(100, 300), page_of(100, 3000)]
    sizes: list[int] = []

    def detect(images: list[np.ndarray]) -> list[list[DetectionResult]]:
        sizes.append(len(images))
        return model_that_sees(objects)(images)

    settings = PieceSettings(
        page_budget=100, piece_length=400, overlap=100, batch_size=5
    )
    found = [as_answers(r) for r in detect_in_pieces(pages, detect, settings)]

    whole, visible = (10, 250, 90, 450), (10, 250, 90, 300)
    assert found == [[(BUBBLE, box, 0.5)] for box in (whole, visible, whole)]
    assert sizes == [1, 5, 5, 3]


def test_wrong_number_of_results_is_an_error():
    with pytest.raises(ValueError, match="gave 0 results for 1 images"):
        detect_in_pieces([page_of(100, 100)], lambda _images: [], SMALL)


@pytest.mark.asyncio
async def test_example_in_the_architecture_document():
    document = Path(__file__).parents[2] / "ARCHITECTURE.md"
    text = document.read_text(encoding="utf-8")
    [section] = re.findall(r"^## Long pages$(.*?)^## ", text, re.DOTALL | re.MULTILINE)
    [example] = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    names = {
        "np": np,
        "Detector": Detector,
        "DetectionResult": DetectionResult,
        "PieceSettings": PieceSettings,
        "detect_in_pieces": detect_in_pieces,
        "drop_free_text_in_bubbles": drop_free_text_in_bubbles,
    }
    exec(example, names)
    drawn = Drawn((20, 600, 180, 900))

    detector = names["OtherDetector"](model_that_sees([drawn]))
    [results] = await detector([page_of(200, 2000)])

    assert as_answers(results) == [(BUBBLE, drawn.box, 0.5)]
    for setting in ("split_long_pages", "page_budget"):
        assert f"| `{setting}` |" in section


def test_random_pages():
    """Objects in rows that do not touch are each found once, whatever the pieces are"""
    rng = np.random.default_rng(0)
    for _ in range(200):
        settings = PieceSettings(
            page_budget=100,
            piece_length=int(rng.integers(120, 500)),
            overlap=int(rng.integers(20, 110)),
        )
        edges = np.cumsum(rng.integers(6, 300, 12))
        spans = edges.reshape(-1, 2).tolist()
        drawn = [Drawn((10, top, 90, bottom)) for top, bottom in spans]
        page = page_of(100, int(edges[-1]) + int(rng.integers(0, 50)))

        [results] = detect_in_pieces([page], model_that_sees(drawn), settings)

        assert as_answers(results) == [(BUBBLE, item.box, 0.5) for item in drawn]


def test_random_overlapping_objects():
    """However much objects overlap, each one is found once"""
    rng = np.random.default_rng(0)
    for _ in range(400):
        settings = PieceSettings(
            page_budget=100,
            piece_length=int(rng.integers(120, 500)),
            overlap=int(rng.integers(20, 110)),
        )
        around = int(rng.integers(150, 1000))
        lefts, rights = rng.permutation(30)[:5], rng.integers(60, 101, 5)
        tops = around - rng.integers(10, 150, 5)
        bottoms = around + rng.integers(10, 150, 5)
        boxes = np.stack([lefts, tops, rights, bottoms], axis=1).tolist()
        drawn = [
            Drawn(tuple(box), scores=tuple(rng.random(20).tolist())) for box in boxes
        ]

        [results] = detect_in_pieces(
            [page_of(100, 1200)], model_that_sees(drawn), settings
        )

        assert sorted(tuple(r.bbox.tolist()) for r in results) == sorted(
            item.box for item in drawn
        )
