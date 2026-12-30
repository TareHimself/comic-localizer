import cv2
import numpy as np
from numpy.typing import NDArray

type _Picture = NDArray[np.uint8]


def fit_on_square(picture: _Picture, side: int) -> _Picture:
    """The whole picture in the middle of a square, on the usual color of its edges"""
    height, width = picture.shape[:2]
    scale = min(side / height, side / width)
    wide, high = max(1, round(width * scale)), max(1, round(height * scale))
    scaled = cv2.resize(
        picture,
        (wide, high),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    edges = np.concatenate([picture[0], picture[-1], picture[:, 0], picture[:, -1]])
    square = np.empty((side, side, 3), np.uint8)
    square[:] = np.median(edges, axis=0)
    left, top = (side - wide) // 2, (side - high) // 2
    square[top : top + high, left : left + wide] = scaled
    return square
