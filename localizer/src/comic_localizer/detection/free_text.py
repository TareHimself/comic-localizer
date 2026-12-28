from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import DetectionResult
from comic_localizer.core.typing import Vector4i
from comic_localizer.detection.pieces import shared_area

MOSTLY_INSIDE = 0.5


def drop_free_text_in_bubbles(results: list[DetectionResult]) -> list[DetectionResult]:
    """Text found as both is bubble text, whichever of them the model was more sure about"""
    bubbles = [r.bbox for r in results if r.type == DetectionType.TextInBubble]
    return [
        result
        for result in results
        if result.type == DetectionType.TextInBubble
        or not any(_is_mostly_inside(result.bbox, bubble) for bubble in bubbles)
    ]


def _is_mostly_inside(box: Vector4i, other: Vector4i) -> bool:
    shared = shared_area(box, other)
    return shared > 0 and shared >= MOSTLY_INSIDE * shared_area(box, box)
