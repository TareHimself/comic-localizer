from typing import Sequence
from comic_localizer.core.plugin import Detector
from comic_localizer.detection.exported import ExportedDetector

_detection_data = list(
    filter(
        lambda a: a.is_valid(),
        [ExportedDetector],
    )
)


def get_detectors() -> Sequence[type[Detector]]:
    return _detection_data
