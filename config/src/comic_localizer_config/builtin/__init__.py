from comic_localizer_config.builtin.cleaning import add_cleaners
from comic_localizer_config.builtin.color_detection import add_color_detectors
from comic_localizer_config.builtin.detection import add_detectors
from comic_localizer_config.builtin.drawing import add_drawers
from comic_localizer_config.builtin.ocr import add_ocrs
from comic_localizer_config.builtin.segmentation import add_segmenters
from comic_localizer_config.builtin.translation import add_translators
from comic_localizer_config.registry import Registry


def add_builtin(registry: Registry) -> None:
    add_cleaners(registry)
    add_detectors(registry)
    add_segmenters(registry)
    add_translators(registry)
    add_ocrs(registry)
    add_drawers(registry)
    add_color_detectors(registry)
