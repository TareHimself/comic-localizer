import asyncio
from pathlib import Path

import cv2
import numpy as np
import torch
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import (
    BooleanPluginArgument,
    DetectionResult,
    Detector,
    IntPluginArgument,
    PluginArgument,
    PytorchDevicePluginArgument,
    StringPluginArgument,
)
from comic_localizer.detection.free_text import drop_free_text_in_bubbles
from comic_localizer.detection.labels import map_classes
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


def _blank_if_missing(value: str | None) -> str:
    return value or ""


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
        model_path: str,
        device: torch.device | None = None,
        confidence: int = DEFAULT_CONFIDENCE,
        skip_free_text: bool = True,
        label_mapping: str = "",
        split_long_pages: bool = True,
        page_budget: int = PieceSettings.page_budget,
    ) -> None:
        super().__init__()
        if not 1 <= confidence <= 100:
            raise ValueError(f"confidence must be from 1 to 100, not {confidence}")
        self.pieces = PieceSettings(page_budget=page_budget)
        self.device = device or get_default_torch_device()
        self.confidence = confidence / 100
        self.skip_free_text = skip_free_text
        self.split_long_pages = split_long_pages
        self.model = load_detection_model(Path(model_path), self.device)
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

    @staticmethod
    def get_name() -> str:
        return "Exported Model"

    @staticmethod
    def get_arguments() -> list[PluginArgument]:
        return [
            StringPluginArgument(
                "model_path",
                "Model Path",
                "Path to a .pt2 file saved with torch.export",
            ),
            PytorchDevicePluginArgument("device", "Device"),
            IntPluginArgument(
                "confidence",
                "Confidence",
                "How sure the model has to be about a box, from 1 to 100 percent",
                DEFAULT_CONFIDENCE,
            ),
            BooleanPluginArgument(
                "skip_free_text",
                "Skip Free Text",
                "Only detect text in bubbles",
                True,
            ),
            StringPluginArgument(
                "label_mapping",
                "Label Mapping",
                "What each class of the model means, as name=bubble, name=free or "
                "name=ignore with commas between them. Blank for models that use "
                "text_bubble or bubble, and text_free or text",
                convert_fn=_blank_if_missing,
            ),
            BooleanPluginArgument(
                "split_long_pages",
                "Split Long Pages",
                "Cut long strips into overlapping pieces, so bubbles stay large enough",
                True,
            ),
            IntPluginArgument(
                "page_budget",
                "Page Budget",
                "Pixels that the short side of a page is shrunk to before it is cut "
                f"into pieces, from 1 to {PieceSettings.piece_length}. Larger values "
                "show larger bubbles to the model and make more pieces",
                PieceSettings.page_budget,
            ),
        ]
