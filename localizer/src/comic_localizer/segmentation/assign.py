from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray

from comic_localizer.core.constants import SegmentationType
from comic_localizer.core.plugin import DetectionResult, SegmentationResult
from comic_localizer.core.typing import Polygon

ENOUGH_TO_HOLD = 0.9

type Pixels = NDArray[np.int64]
type Boxes = NDArray[np.int64]


@dataclass(frozen=True)
class FoundText:
    """A text shape as a model found it. Points are page pixels."""

    points: Polygon
    confidence: float


@dataclass(frozen=True)
class TextPiece:
    """Found text that is connected on the page, so text that was found twice is one piece"""

    found: list[FoundText]
    pixels: Pixels

    @property
    def confidence(self) -> float:
        return max(text.confidence for text in self.found)


def assign_text(
    found: list[FoundText],
    detections: list[DetectionResult],
    page_size: tuple[int, int],
) -> list[SegmentationResult]:
    """One result per detection. Every piece of text goes to the nearest box center."""
    results = [SegmentationResult(SegmentationType.Text, [], 0.0) for _ in detections]
    if not found or not detections:
        return results

    boxes = np.array([detection.bbox for detection in detections], np.int64)
    for piece in _connected_pieces(found, page_size):
        for index, polygons in _share_out(piece, boxes).items():
            result = results[index]
            result.polygons.extend(polygons)
            result.confidence = max(result.confidence, piece.confidence)
    return results


def _connected_pieces(
    found: list[FoundText], page_size: tuple[int, int]
) -> Iterator[TextPiece]:
    page = np.zeros(page_size, np.uint8)
    for text in found:
        cv2.fillPoly(page, [text.points], (1,))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(page, connectivity=8)

    members: dict[int, list[FoundText]] = {}
    for text in found:
        label = _label_of(text, labels)
        if label is not None:
            members.setdefault(label, []).append(text)
    for label, texts in members.items():
        x, y, width, height = (int(value) for value in stats[label, :4])
        ys, xs = np.nonzero(labels[y : y + height, x : x + width] == label)
        yield TextPiece(texts, np.column_stack([xs + x, ys + y]))


def _label_of(text: FoundText, labels: MatLike) -> int | None:
    """None if no point of the text is on the page"""
    height, width = labels.shape
    xs, ys = text.points.T
    on_page = (xs >= 0) & (ys >= 0) & (xs < width) & (ys < height)
    if not on_page.any():
        return None
    first = int(np.argmax(on_page))
    return int(labels[ys[first], xs[first]])


def _share_out(piece: TextPiece, boxes: Boxes) -> dict[int, list[Polygon]]:
    """The polygons for each box that gets a part of the piece, by the index of the box"""
    held = _share_inside(piece.pixels, boxes)
    touched = np.flatnonzero(held)
    if len(touched) == 0:
        return {}
    if len(touched) == 1 or held.max() >= ENOUGH_TO_HOLD:
        middle = (piece.pixels.min(axis=0) + piece.pixels.max(axis=0)) / 2
        owner = touched[_nearest_box(middle[None], boxes[touched])[0]]
        return {int(owner): [text.points for text in piece.found]}

    owners = touched[_nearest_box(piece.pixels, boxes[touched])]
    return {
        int(owner): _outlines(piece.pixels[owners == owner])
        for owner in np.unique(owners)
    }


def _share_inside(pixels: Pixels, boxes: Boxes) -> NDArray[np.float64]:
    inside = (pixels[:, None] >= boxes[:, :2]) & (pixels[:, None] < boxes[:, 2:])
    return inside.all(axis=2).mean(axis=0)


def _nearest_box(
    pixels: Pixels | NDArray[np.float64], boxes: Boxes
) -> NDArray[np.intp]:
    """The distance is relative to the box, so its edge is always 1 away from its center"""
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    half_sizes = (boxes[:, 2:] - boxes[:, :2]) / 2
    distances = np.abs((pixels[:, None] + 0.5 - centers) / half_sizes).max(axis=2)
    return distances.argmin(axis=1)


def _outlines(pixels: Pixels) -> list[Polygon]:
    corner = pixels.min(axis=0)
    width, height = pixels.max(axis=0) - corner + 1
    shape = np.zeros((height, width), np.uint8)
    xs, ys = (pixels - corner).T
    shape[ys, xs] = 1
    contours, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [(contour.reshape(-1, 2) + corner).astype(np.int32) for contour in contours]
