"""Finds objects on long and double pages: split the page, detect in each piece, merge the boxes."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import batched, combinations, islice

import numpy as np
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import DetectionResult
from comic_localizer.core.typing import Vector4i

type Detect = Callable[[list[np.ndarray]], list[list[DetectionResult]]]
type PageSize = tuple[int, int]
"""Height and width"""

DOUBLE_PAGE_RATIO = 1.2
"""Minimum width-to-height ratio of a double page"""
HALF_WIDTH = 0.58
"""Width of each half as a fraction of the page width. Above 0.5, the halves overlap"""


@dataclass(frozen=True)
class PieceSettings:
    """Lengths are in pixels of a page whose short side was shrunk to the budget"""

    page_budget: int = 200
    piece_length: int = 640
    overlap: int = 160
    cut_tolerance: int = 2
    same_area: float = 0.5
    batch_size: int = 16

    def __post_init__(self) -> None:
        for name in ("page_budget", "piece_length", "overlap", "batch_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be more than 0")
        if self.page_budget > self.piece_length:
            raise ValueError(
                f"page_budget must be at most {self.piece_length}, the piece_length"
            )
        if self.overlap >= self.piece_length:
            raise ValueError("overlap must be less than piece_length")
        if self.cut_tolerance < 0:
            raise ValueError("cut_tolerance must be 0 or more")
        if not 0 < self.same_area <= 1:
            raise ValueError("same_area must be more than 0 and at most 1")

    def page_pixels(self, length: int, page_size: PageSize) -> int:
        return round(length * max(1.0, min(page_size) / self.page_budget))


@dataclass(frozen=True, eq=False)
class _Found:
    """A box in page pixels. It is cut where it touches an edge of its piece and the page goes on."""

    result: DetectionResult
    piece: int
    cut_at_start: bool
    cut_at_end: bool

    @property
    def type(self) -> DetectionType:
        return self.result.type

    @property
    def box(self) -> Vector4i:
        return self.result.bbox

    @property
    def is_whole(self) -> bool:
        return not (self.cut_at_start or self.cut_at_end)


def detect_in_pieces(
    pages: list[np.ndarray], detect: Detect, settings: PieceSettings
) -> list[list[DetectionResult]]:
    """Pages that fit in one piece go to `detect` together and unchanged"""
    sizes: list[PageSize] = [(page.shape[0], page.shape[1]) for page in pages]
    split = [split_page(size, settings) for size in sizes]
    short_pages = [
        page for page, pieces in zip(pages, split, strict=True) if len(pieces) == 1
    ]
    crops = [
        page[top:bottom, left:right]
        for page, pieces in zip(pages, split, strict=True)
        if len(pieces) > 1
        for left, top, right, bottom in pieces
    ]
    on_short_pages = iter(_detect_batched(short_pages, detect, len(pages)))
    on_crops = iter(_detect_batched(crops, detect, settings.batch_size))
    return [
        next(on_short_pages)
        if len(pieces) == 1
        else merge_pieces(size, pieces, list(islice(on_crops, len(pieces))), settings)
        for size, pieces in zip(sizes, split, strict=True)
    ]


def split_page(page_size: PageSize, settings: PieceSettings) -> list[Vector4i]:
    """Boxes of the pieces in page pixels"""
    height, width = page_size
    if max(page_size) > settings.page_pixels(settings.piece_length, page_size):
        return _split_strip(page_size, settings)
    if width > settings.piece_length and width >= DOUBLE_PAGE_RATIO * height:
        return _split_double_page(page_size)
    return [np.array([0, 0, width, height], np.int32)]


def _split_strip(page_size: PageSize, settings: PieceSettings) -> list[Vector4i]:
    """Spread evenly along the longer side"""
    height, width = page_size
    piece_length = settings.page_pixels(settings.piece_length, page_size)
    overlap = settings.page_pixels(settings.overlap, page_size)
    length = max(page_size)
    count = math.ceil((length - overlap) / (piece_length - overlap))
    last_start = length - piece_length
    starts = [last_start * index // (count - 1) for index in range(count)]
    if height >= width:
        return [
            np.array([0, start, width, start + piece_length], np.int32)
            for start in starts
        ]
    return [
        np.array([start, 0, start + piece_length, height], np.int32) for start in starts
    ]


def _split_double_page(page_size: PageSize) -> list[Vector4i]:
    height, width = page_size
    half_width = round(width * HALF_WIDTH)
    return [
        np.array([0, 0, half_width, height], np.int32),
        np.array([width - half_width, 0, width, height], np.int32),
    ]


def merge_pieces(
    page_size: PageSize,
    pieces: Sequence[Vector4i],
    results: Sequence[Sequence[DetectionResult]],
    settings: PieceSettings,
) -> list[DetectionResult]:
    """One box per object. Takes the results of each piece in pixels of that piece."""
    found = _place_on_page(page_size, pieces, results, settings)
    return [
        _result_of(same)
        for same in _group_by_object(found, pieces, settings.same_area)
        if len(same) > 1 or not _is_missed_by_neighbour(same[0], page_size, pieces)
    ]


def shared_area(box: Vector4i, other: Vector4i) -> int:
    return _area(_shared_box(box, other))


def _detect_batched(
    images: list[np.ndarray], detect: Detect, batch_size: int
) -> list[list[DetectionResult]]:
    results: list[list[DetectionResult]] = []
    for batch in batched(images, max(1, batch_size)):
        found = detect(list(batch))
        if len(found) != len(batch):
            raise ValueError(
                f"The detector gave {len(found)} results for {len(batch)} images"
            )
        results += found
    return results


def _place_on_page(
    page_size: PageSize,
    pieces: Sequence[Vector4i],
    results: Sequence[Sequence[DetectionResult]],
    settings: PieceSettings,
) -> list[_Found]:
    start, end = _long_side(page_size)
    tolerance = settings.page_pixels(settings.cut_tolerance, page_size)
    found: list[_Found] = []
    for index, (piece, in_piece) in enumerate(zip(pieces, results, strict=True)):
        page_goes_on_before = piece[start] > 0
        page_goes_on_after = piece[end] < max(page_size)
        for result in in_piece:
            box = result.bbox + np.tile(piece[:2], 2)
            found.append(
                _Found(
                    DetectionResult(result.type, box, result.confidence),
                    index,
                    bool(
                        page_goes_on_before and box[start] <= piece[start] + tolerance
                    ),
                    bool(page_goes_on_after and box[end] >= piece[end] - tolerance),
                )
            )
    return found


def _group_by_object(
    found: Sequence[_Found], pieces: Sequence[Vector4i], same_area: float
) -> list[list[_Found]]:
    """Each piece shows an object at most once, and the best match is taken first"""
    pairs = [
        (overlap, first, second)
        for first, second in combinations(found, 2)
        if first.piece != second.piece
        and first.type == second.type
        and (overlap := _overlap_in_view(first, second, pieces)) >= same_area
    ]
    groups = {item: [item] for item in found}
    for _, first, second in sorted(pairs, key=lambda pair: -pair[0]):
        one, other = groups[first], groups[second]
        if {item.piece for item in one}.isdisjoint(item.piece for item in other):
            groups |= dict.fromkeys(one + other, one + other)
    return [group for item, group in groups.items() if item is group[0]]


def _overlap_in_view(
    first: _Found, second: _Found, pieces: Sequence[Vector4i]
) -> float:
    """A cut box is compared only with what its piece can show of the other box"""
    first_box, second_box = first.box, second.box
    if not second.is_whole:
        first_box = _shared_box(first_box, pieces[second.piece])
    if not first.is_whole:
        second_box = _shared_box(second_box, pieces[first.piece])
    return _overlap(first_box, second_box)


def _result_of(same: Sequence[_Found]) -> DetectionResult:
    """The surest whole box, or else the cut boxes joined"""
    whole = [item.result for item in same if item.is_whole]
    if whole:
        return max(whole, key=lambda result: result.confidence)
    boxes = np.array([item.box for item in same])
    return DetectionResult(
        same[0].type,
        np.concatenate([boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)]),
        max(item.result.confidence for item in same),
    )


def _is_missed_by_neighbour(
    item: _Found, page_size: PageSize, pieces: Sequence[Vector4i]
) -> bool:
    """The neighbour shows all of the box, with more around it, and nothing was found"""
    if item.is_whole:
        return False
    start, end = _long_side(page_size)
    before_shows_it = (
        not item.cut_at_start or item.box[end] <= pieces[item.piece - 1][end]
    )
    after_shows_it = (
        not item.cut_at_end or item.box[start] >= pieces[item.piece + 1][start]
    )
    return bool(before_shows_it and after_shows_it)


def _overlap(box: Vector4i, other: Vector4i) -> float:
    """The shared area as a part of the area both cover: 1 for the same box"""
    shared = shared_area(box, other)
    return shared / (_area(box) + _area(other) - shared) if shared else 0.0


def _shared_box(box: Vector4i, other: Vector4i) -> Vector4i:
    return np.concatenate(
        [np.maximum(box[:2], other[:2]), np.minimum(box[2:], other[2:])]
    )


def _area(box: Vector4i) -> int:
    width, height = np.maximum(box[2:] - box[:2], 0).tolist()
    return width * height


def _long_side(page_size: PageSize) -> tuple[int, int]:
    """Where a box holds its start and end along the longer side of the page"""
    height, width = page_size
    return (1, 3) if height >= width else (0, 2)
