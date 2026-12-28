from dataclasses import dataclass

import numpy as np
from comic_localizer.core.typing import Polygon, Vector4i, Vector3u8
from comic_localizer.utils import (
    get_default_language,
    standardize_language_code,
    inverse_luminance_color,
    perf_async,
    polygon_size,
)
from typing import Optional
from .constants import DetectionType, SegmentationType

# from translator.utils import run_in_thread_decorator


class Point:
    def __init__(self, x: int, y: int):
        self.x = x
        self.y = y


class Rect:
    def __init__(self, x: int, y: int, width: int, height: int):
        self.x = x
        self.y = y
        self.width = width
        self.height = height


class OcrResult:
    def __init__(self, text: str = "", language: str = get_default_language()) -> None:
        self._language = language
        self.language = language
        self.text = text

    @property
    def language(self):
        return self._language

    @language.setter
    def language(self, value):
        self._language = standardize_language_code(value)


class OCR:
    """Always outputs \"\""""

    def __init__(self) -> None:
        super().__init__()

    @perf_async(name_override="extract")
    async def __call__(self, batch: list[np.ndarray]) -> list[OcrResult]:
        return await self.extract(batch)

    async def extract(self, batch: list[np.ndarray]):
        """
        Extract text from the images, if an ocr result is empty it will be assumed that no text was in the frame
        :param self: Description
        :param batch: Description
        :type batch: list[np.ndarray]
        """
        return [OcrResult("") for _ in batch]


class TranslatorResult:
    def __init__(self, text: str = "", language: str = get_default_language()) -> None:
        self._language = language
        self.language = language
        self.text = text

    @property
    def language(self):
        return self._language

    @language.setter
    def language(self, value):
        self._language = standardize_language_code(value)


class Translator:
    """Base Class for all Translator classes"""

    def __init__(self) -> None:
        super().__init__()

    @perf_async(name_override="translate")
    async def __call__(self, batch: list[OcrResult]) -> list[TranslatorResult]:
        return await self.translate(batch)

    async def translate(self, batch: list[OcrResult]) -> list[TranslatorResult]:
        return [TranslatorResult(x.text) for x in batch]


class ColorDetectionResult:
    def __init__(
        self,
        text_color: Vector3u8,
        outline_size: int = 0,
        outline_color: Optional[Vector3u8] = None,
    ):
        self.text_color = text_color
        self.outline_size = outline_size
        self.outline_color = (
            inverse_luminance_color(self.text_color)
            if outline_color is None
            else outline_color
        )


class ColorDetector:
    def __init__(self) -> None:
        super().__init__()

    async def detect_color(
        self,
        text: list[np.ndarray],
        cleaned: list[np.ndarray],
        original: list[np.ndarray],
    ) -> list[ColorDetectionResult]:
        return [ColorDetectionResult(np.zeros((3), dtype=np.uint8), 1) for _ in text]

    @perf_async(name_override="detect_color")
    async def __call__(
        self,
        text: list[np.ndarray],
        cleaned: list[np.ndarray],
        original: list[np.ndarray],
    ) -> list[ColorDetectionResult]:
        return await self.detect_color(text, cleaned, original)


@dataclass(frozen=True)
class Drawn:
    """An RGB picture and its mask, both as large as the polygon"""

    picture: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class NotDrawn:
    reason: str


type DrawResult = Drawn | NotDrawn


class Drawer:
    def __init__(self) -> None:
        super().__init__()

    async def draw(
        self,
        polygons: list[Polygon],
        translations: list[TranslatorResult],
        colors: list[ColorDetectionResult],
        max_font_sizes: list[float],
    ) -> list[DrawResult]:
        """`max_font_sizes` has the largest size of each text, in pixels of the page"""
        return [
            Drawn(np.zeros((*size, 3), np.uint8), np.zeros(size, np.uint8))
            for size in map(polygon_size, polygons)
        ]

    @perf_async(name_override="draw")
    async def __call__(
        self,
        polygons: list[Polygon],
        translations: list[TranslatorResult],
        colors: list[ColorDetectionResult],
        max_font_sizes: list[float],
    ) -> list[DrawResult]:
        return await self.draw(polygons, translations, colors, max_font_sizes)


class DetectionResult:
    def __init__(self, type: DetectionType, bbox: Vector4i, confidence: float) -> None:
        self.type = type
        self.bbox = bbox
        self.confidence = confidence


class Detector:
    def __init__(self) -> None:
        super().__init__()

    async def detect(self, frames: list[np.ndarray]) -> list[list[DetectionResult]]:
        return [[] for _ in frames]

    @perf_async(name_override="detect")
    async def __call__(self, frames: list[np.ndarray]) -> list[list[DetectionResult]]:
        return await self.detect(frames)


class SegmentationResult:
    """All text of one detection"""

    def __init__(
        self, type: SegmentationType, polygons: list[Polygon], confidence: float
    ):
        self.type = type
        self.polygons = polygons
        self.confidence = confidence


class Segmenter:
    def __init__(self) -> None:
        super().__init__()

    async def segment(
        self,
        frames: list[np.ndarray],
        detections: list[list[DetectionResult]],
    ) -> list[list[SegmentationResult]]:
        """
        Finds the text of every detection.
        :return: for each frame one result per detection, in the order of the detections.
            A detection without text gets a result without polygons.
        """
        return [
            [SegmentationResult(SegmentationType.Text, [], 0.0) for _ in found]
            for found in detections
        ]

    @perf_async(name_override="segment")
    async def __call__(
        self,
        frames: list[np.ndarray],
        detections: list[list[DetectionResult]],
    ) -> list[list[SegmentationResult]]:
        results = await self.segment(frames, detections)
        self._check_one_result_per_detection(results, detections)
        return results

    def _check_one_result_per_detection(
        self,
        results: list[list[SegmentationResult]],
        detections: list[list[DetectionResult]],
    ) -> None:
        name = type(self).__name__
        if len(results) != len(detections):
            raise ValueError(
                f"{name}: {len(detections)} frames need as many lists of results, "
                f"got {len(results)}"
            )
        for number, (found, expected) in enumerate(
            zip(results, detections, strict=True), start=1
        ):
            if len(found) != len(expected):
                raise ValueError(
                    f"{name}: frame {number} has {len(expected)} detections and needs "
                    f"one result for each, got {len(found)}"
                )


class Cleaner:
    def __init__(self) -> None:
        super().__init__()

    async def clean(
        self,
        frames: list[np.ndarray],
        masks: list[np.ndarray],
        segments: list[list[SegmentationResult]],
        detections: list[list[DetectionResult]],
    ) -> list[np.ndarray]:
        return [frame.copy() for frame in frames]

    @perf_async(name_override="clean")
    async def __call__(
        self,
        frames: list[np.ndarray],
        masks: list[np.ndarray],
        segments: list[list[SegmentationResult]],
        detections: list[list[DetectionResult]],
    ) -> list[np.ndarray]:
        return await self.clean(frames, masks, segments, detections)
