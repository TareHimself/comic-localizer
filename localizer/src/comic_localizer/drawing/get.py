from importlib.util import find_spec
from typing import Sequence
from comic_localizer.core.plugin import Drawer
from comic_localizer.drawing.horizontal import HorizontalDrawer

_drawers: list[type[Drawer]] = [HorizontalDrawer]
if find_spec("polyglyph") is not None:
    from comic_localizer.drawing.polyglyph import PolyglyphDrawer

    _drawers.append(PolyglyphDrawer)

_drawing_data = list(filter(lambda a: a.is_valid(), _drawers))


def get_drawers() -> Sequence[type[Drawer]]:
    return _drawing_data
