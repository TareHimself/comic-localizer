import asyncio
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
import torch
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import (
    DetectionResult,
    Detector,
)
from comic_localizer.detection.free_text import drop_free_text_in_bubbles
from comic_localizer.detection.labels import Label, map_classes
from comic_localizer.detection.model_download import (
    PUBLISHED_REPO,
    PUBLISHED_REVISION,
    download_model,
)
from comic_localizer.detection.model_file import BOX_VALUES, load_detection_model
from comic_localizer.detection.pieces import PieceSettings, detect_in_pieces
from comic_localizer.utils import get_default_torch_device
from numpy.typing import NDArray

type _Picture = NDArray[np.uint8]
type _Values = NDArray[np.float32]

PADDING = 114
SAME_OBJECT = 0.45
"""Shared area as a part of the area both boxes cover"""
DEFAULT_CONFIDENCE = 70
IGNORED = -1


def _fit(image: _Picture, size: int) -> tuple[_Picture, float]:
    """The image at the top left of a square, and how much it was scaled"""
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    scaled = (max(1, int(width * scale)), max(1, int(height * scale)))
    square = np.full((size, size, 3), PADDING, np.uint8)
    square[: scaled[1], : scaled[0]] = cv2.resize(
        image, scaled, interpolation=cv2.INTER_LINEAR
    )
    return square, scale


def _once_per_object(
    boxes: NDArray[np.int32], scores: _Values, kinds: NDArray[np.int64]
):
    """Indices of the boxes to keep, surest first"""
    corners_and_sizes = np.hstack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
    kept = cv2.dnn.NMSBoxesBatched(
        corners_and_sizes.tolist(), scores.tolist(), kinds.tolist(), 0, SAME_OBJECT
    )
    return np.array(kept, np.int64)


class ExportedDetector(Detector):
    def __init__(
        self,
        model_path: str = "",
        device: torch.device | None = None,
        confidence: int = DEFAULT_CONFIDENCE,
        skip_free_text: bool = True,
        label_mapping: Mapping[str, Label] | None = None,
        split_long_pages: bool = True,
        page_budget: int = PieceSettings.page_budget,
        repo: str = PUBLISHED_REPO,
        revision: str = PUBLISHED_REVISION,
    ) -> None:
        super().__init__()
        if not 1 <= confidence <= 100:
            raise ValueError(f"confidence must be from 1 to 100, not {confidence}")
        self.pieces = PieceSettings(page_budget=page_budget)
        self.device = device or get_default_torch_device()
        self.confidence = confidence / 100
        self.skip_free_text = skip_free_text
        self.split_long_pages = split_long_pages
        is_local = bool(model_path.strip())
        path = Path(model_path) if is_local else download_model(repo, revision)
        self.model = load_detection_model(path, self.device)
        labels = map_classes(dict(enumerate(self.model.classes)), label_mapping)
        self.kinds = np.array(
            [IGNORED if label is None else label.value for label in labels.values()]
        )

    def predict(self, batch: list[np.ndarray]) -> list[list[DetectionResult]]:
        found = (
            detect_in_pieces(batch, self._detect_images, self.pieces)
            if self.split_long_pages
            else self._detect_images(batch)
        )
        return [drop_free_text_in_bubbles(results) for results in found]

    def _detect_images(self, images: list[np.ndarray]) -> list[list[DetectionResult]]:
        if not images:
            return []
        fitted = [_fit(image, self.model.input_size) for image in images]
        squares = np.stack([square for square, _ in fitted]).transpose(0, 3, 1, 2)
        with torch.inference_mode():
            outputs = self.model.network(torch.as_tensor(squares, device=self.device))
        return [
            self._read_output(output, scale, image.shape[:2])
            for output, (_, scale), image in zip(
                outputs.float().cpu().numpy(), fitted, images, strict=True
            )
        ]

    def _read_output(
        self, output: _Values, scale: float, page_size: tuple[int, int]
    ) -> list[DetectionResult]:
        kinds = self.kinds[output[:, BOX_VALUES:].argmax(axis=1)]
        scores = output[:, BOX_VALUES:].max(axis=1)
        is_wanted = (scores >= self.confidence) & (kinds != IGNORED)
        kinds, scores = kinds[is_wanted], scores[is_wanted]
        height, width = page_size
        boxes = np.clip(
            output[is_wanted, :BOX_VALUES] / scale, 0, [width, height, width, height]
        ).astype(np.int32)

        results: list[DetectionResult] = []
        for index in _once_per_object(boxes, scores, kinds):
            label = DetectionType(int(kinds[index]))
            is_skipped = label == DetectionType.TextOnPage and self.skip_free_text
            is_on_page = (boxes[index, 2:] > boxes[index, :2]).all()
            if is_on_page and not is_skipped:
                results.append(
                    DetectionResult(label, boxes[index], float(scores[index]))
                )
        return results

    async def detect(self, frames: list[np.ndarray]) -> list[list[DetectionResult]]:
        return await asyncio.to_thread(self.predict, frames)
