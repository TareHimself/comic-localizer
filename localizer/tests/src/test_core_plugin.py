"""Behavior contracts for base plugin types."""

import numpy as np
import pytest

from comic_localizer.core.constants import DetectionType, SegmentationType
from comic_localizer.core.plugin import (
    Cleaner,
    ColorDetectionResult,
    ColorDetector,
    DetectionResult,
    Detector,
    Drawer,
    Drawn,
    OCR,
    OcrResult,
    Segmenter,
    SegmentationResult,
    Translator,
)


WHITE_PIXEL = np.array([255, 255, 255], dtype=np.uint8)
BLACK_PIXEL = np.array([0, 0, 0], dtype=np.uint8)


@pytest.mark.asyncio
async def test_base_ocr_translator_detector_and_segmenter_contracts():
    """Default OCR/translator/detector/segmenter should satisfy base contract invariants."""
    ocr = OCR()
    translator = Translator()
    detector = Detector()
    segmenter = Segmenter()

    frames = [np.zeros((4, 4, 3), dtype=np.uint8)]

    ocr_results = await ocr(frames)
    assert len(ocr_results) == 1
    assert isinstance(ocr_results[0], OcrResult)
    assert ocr_results[0].text == ""

    translated = await translator(ocr_results)
    assert translated[0].text == ""

    detections = await detector(frames)
    segments = await segmenter(frames, detections)

    assert detections == [[]]
    assert segments == [[]]


@pytest.mark.asyncio
async def test_base_cleaner_drawer_color_detector_contracts():
    """Default cleaner/drawer/color detector should produce structurally valid outputs."""
    cleaner = Cleaner()
    drawer = Drawer()
    color_detector = ColorDetector()

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=np.uint8)

    cleaned = await cleaner([frame], [mask], [[]], [[]])
    assert np.array_equal(cleaned[0], frame)
    assert cleaned[0] is not frame

    colors = await color_detector([frame], [frame], [frame])
    assert len(colors) == 1
    assert isinstance(colors[0], ColorDetectionResult)

    polygon = np.array([[0, 0], [5, 0], [5, 3]], dtype=np.int32)
    [drawn] = await drawer([polygon], [], colors, [30])
    assert isinstance(drawn, Drawn)
    assert drawn.picture.shape == (4, 6, 3)
    assert drawn.mask.shape == (4, 6)
    assert not drawn.mask.any()


def test_color_detection_result_defaults_to_inverse_outline_color():
    """ColorDetectionResult should derive outline color from inverse luminance by default."""
    text_color = WHITE_PIXEL
    result = ColorDetectionResult(text_color=text_color)

    assert result.outline_size == 0
    assert np.array_equal(result.outline_color, BLACK_PIXEL)


def test_detection_and_segmentation_result_objects_store_values():
    """Data containers should preserve constructor values without coercion."""
    detection = DetectionResult(
        DetectionType.TextInBubble,
        np.array([1, 2, 3, 4], dtype=np.int32),
        0.99,
    )
    segmentation = SegmentationResult(
        SegmentationType.Text,
        [np.array([1.0, 2.0], dtype=np.float32)],
        0.9,
    )

    assert detection.type == DetectionType.TextInBubble
    assert detection.confidence == 0.99
    assert np.array_equal(detection.bbox, np.array([1, 2, 3, 4], dtype=np.int32))

    assert segmentation.type == SegmentationType.Text
    assert len(segmentation.polygons) == 1
    assert segmentation.confidence == 0.9
