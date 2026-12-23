import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray

from comic_localizer.core.typing import Vector3u8

# outlines and glow around letters end within this many pixels of the text mask
CLEAR_OF_TEXT = 3
PAPER_WIDTH = 3
ENOUGH_PAPER = 20

WHITE: Vector3u8 = np.array([255, 255, 255], np.uint8)

type PixelMask = NDArray[np.bool_]


def text_on_flat_color(
    section: np.ndarray, own_text: MatLike, other_text: MatLike
) -> np.ndarray:
    """The pixels of a box that hold its own text, on one color.

    Masks have the size of the section and are 0 where there is no text.
    """
    image = np.empty_like(section)
    image[:] = _background_color(section, own_text, other_text)
    image[own_text > 0] = section[own_text > 0]
    return image


def _background_color(
    section: np.ndarray, own_text: MatLike, other_text: MatLike
) -> Vector3u8:
    free = ~_grow(other_text, CLEAR_OF_TEXT)
    if not own_text.any():
        return _median_color(section, free) if free.any() else WHITE

    paper = (
        _grow(own_text, CLEAR_OF_TEXT + PAPER_WIDTH)
        & ~_grow(own_text, CLEAR_OF_TEXT)
        & free
    )
    if np.count_nonzero(paper) >= ENOUGH_PAPER:
        return _median_color(section, paper)
    return _median_color(section, _inner_edge(own_text))


def _grow(mask: MatLike, pixels: int) -> PixelMask:
    size = 2 * pixels + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask, disk) > 0


def _inner_edge(mask: MatLike) -> PixelMask:
    inside = cv2.erode(mask, np.ones((3, 3), np.uint8), borderValue=(0,))
    return (mask > 0) & (inside == 0)


def _median_color(section: np.ndarray, pixels: PixelMask) -> Vector3u8:
    return np.median(section[pixels], axis=0).astype(np.uint8)
