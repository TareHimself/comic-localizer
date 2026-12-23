import asyncio
import logging
import os
import unicodedata
from dataclasses import dataclass, replace
from itertools import accumulate
from pathlib import Path
from typing import override

import cv2
import numpy as np
import polyglyph as pg
from numpy.typing import NDArray

from comic_localizer.core.plugin import (
    ColorDetectionResult,
    Drawer,
    IntPluginArgument,
    PluginArgument,
    StringPluginArgument,
    TranslatorResult,
)
from comic_localizer.core.typing import Polygon, Vector3u8
from comic_localizer.utils import largest_rectangle_inside, polygon_size

Image = NDArray[np.uint8]

logger = logging.getLogger(__name__)

MAX_THREADS = 8
HYPHEN = "-"


@dataclass(frozen=True)
class DrawnText:
    picture: Image
    mask: Image
    result: pg.Layout | pg.DrawError
    removed_letters: tuple[str, ...]


@dataclass(frozen=True)
class PlacedText:
    text: str
    polygon: Polygon
    top: int
    color: ColorDetectionResult
    splits_words: bool = True


class PolyglyphDrawer(Drawer):
    """Draws horizontal text with Polyglyph"""

    def __init__(
        self,
        font_file: str | None = None,
        max_font_size: float = 30,
        min_font_size: float = 5,
        line_spacing: float = 2,
        margin: float = 3,
        outline_percent: float = 5,
    ) -> None:
        super().__init__()
        if not font_file:
            raise ValueError("PolyglyphDrawer needs a font_file (see fonts/FONTS.md)")
        self.font = pg.Font.from_bytes(Path(font_file).read_bytes())
        self.pool = pg.ThreadPool(min(MAX_THREADS, os.cpu_count() or 1))

        def options(has_outline: bool, splits_words: bool) -> pg.FitOptions:
            return pg.FitOptions(
                min_size=min_font_size,
                max_size=max_font_size,
                line_gap=line_spacing,
                inset=margin,
                outline=outline_percent if has_outline else 0,
                hyphenate="en" if splits_words else None,
            )

        self.options = {
            (has_outline, splits_words): options(has_outline, splits_words)
            for has_outline in (True, False)
            for splits_words in (True, False)
        }

    def draw_texts(
        self,
        polygons: list[Polygon],
        translations: list[TranslatorResult],
        colors: list[ColorDetectionResult],
    ) -> list[DrawnText]:
        """Stacks all texts on one canvas, because one call for all texts is fastest."""
        if not polygons:
            return []
        sizes = [polygon_size(polygon) for polygon in polygons]
        tops = list(accumulate((height for height, _ in sizes), initial=0))
        width = max(width for _, width in sizes)
        text = np.zeros((tops[-1], width, 3), np.uint8)
        mask = np.zeros((tops[-1], width), np.uint8)
        canvas = pg.Canvas(text, mask, pool=self.pool)
        placed = [
            PlacedText(translation.text, polygon, top, color)
            for translation, polygon, top, color in zip(
                translations, polygons, tops[:-1], colors, strict=True
            )
        ]

        results = list(pg.draw(canvas, [self._text_area(item) for item in placed]))
        shortened = _without_missing_letters(placed, results)
        retried = pg.draw(
            canvas, [self._text_area(item) for item in shortened.values()]
        )
        removed = {
            index: tuple(
                letter
                for letter in _missing_letters(results[index])
                if letter in placed[index].text
            )
            for index in shortened
        }
        for index, result in zip(shortened, retried, strict=True):
            results[index] = result

        return [
            _cut_out(item, text, mask, result, removed.get(index, ()))
            for index, (item, result) in enumerate(zip(placed, results, strict=True))
        ]

    def _text_area(self, item: PlacedText) -> pg.TextArea:
        color = item.color
        return pg.TextArea(
            pg.Region.from_polygon(_corners(item.polygon) + np.array([0, item.top])),
            item.text,
            self.font,
            self.options[color.outline_size > 0, item.splits_words],
            pg.Colors(_channels(color.text_color), _channels(color.outline_color)),
        )

    @override
    async def draw(
        self,
        polygons: list[Polygon],
        translations: list[TranslatorResult],
        colors: list[ColorDetectionResult],
    ) -> list[tuple[Image, Image]]:
        drawn = await asyncio.to_thread(self.draw_texts, polygons, translations, colors)
        for number, (text, polygon, translation) in enumerate(
            zip(drawn, polygons, translations, strict=True), start=1
        ):
            problem = describe_problem(text)
            if problem is not None:
                height, width = polygon_size(polygon)
                logger.warning(
                    'PolyglyphDrawer: text %d of %d %s, area %dx%d: "%s"',
                    number,
                    len(drawn),
                    problem,
                    width,
                    height,
                    translation.text,
                )
        return [(text.picture, text.mask) for text in drawn]

    @staticmethod
    @override
    def get_arguments() -> list[PluginArgument]:
        return [
            StringPluginArgument(
                id="font_file",
                name="Font File",
                description="The font file to draw with",
                default="",
            ),
            IntPluginArgument(
                id="max_font_size",
                name="Max Font Size",
                description="The largest font size, in pixels",
                default=30,
            ),
            IntPluginArgument(
                id="min_font_size",
                name="Min Font Size",
                description="The smallest font size, in pixels",
                default=5,
            ),
            IntPluginArgument(
                id="line_spacing",
                name="Line Spacing",
                description="Space between lines, in pixels",
                default=2,
            ),
            IntPluginArgument(
                id="margin",
                name="Margin",
                description="Space between the text and the edge of the bubble, in pixels",
                default=3,
            ),
            IntPluginArgument(
                id="outline_percent",
                name="Outline",
                description="Outline width on each side of a letter, in percent of the font size",
                default=5,
            ),
        ]

    @staticmethod
    @override
    def get_name() -> str:
        return "Polyglyph"


def _corners(polygon: Polygon) -> NDArray[np.floating]:
    """The polygon through its pixel centers. One without any area keeps its pixels instead."""
    if cv2.contourArea(polygon) > 0:
        return polygon + 0.5
    x1, y1, x2, y2 = largest_rectangle_inside(polygon)
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)


def _missing_letters(result: pg.Layout | pg.DrawError) -> tuple[str, ...]:
    return result.missing_glyphs if isinstance(result, pg.DrawError) else ()


def _without_missing_letters(
    placed: list[PlacedText], results: list[pg.Layout | pg.DrawError]
) -> dict[int, PlacedText]:
    """The texts worth another try, by their index. Splitting words needs a hyphen."""
    shortened = {
        index: replace(
            item,
            text=remove_letters(item.text, _missing_letters(result)),
            splits_words=HYPHEN not in _missing_letters(result),
        )
        for index, (item, result) in enumerate(zip(placed, results, strict=True))
        if _missing_letters(result)
    }
    return {index: item for index, item in shortened.items() if _is_visible(item.text)}


def remove_letters(text: str, letters: tuple[str, ...]) -> str:
    """Turns a dash into a space, so that the words around it stay apart"""
    for letter in letters:
        is_dash = unicodedata.category(letter[0]) == "Pd"
        text = text.replace(letter, " " if is_dash else "")
    return " ".join(text.split())


def _is_visible(text: str) -> bool:
    return any(unicodedata.category(character)[0] not in "ZCM" for character in text)


def _cut_out(
    item: PlacedText,
    text: Image,
    mask: Image,
    result: pg.Layout | pg.DrawError,
    removed_letters: tuple[str, ...],
) -> DrawnText:
    height, width = polygon_size(item.polygon)
    own_area = np.s_[item.top : item.top + height, :width]
    return DrawnText(
        picture=text[own_area],
        mask=mask[own_area],
        result=result,
        removed_letters=removed_letters,
    )


def _channels(color: Vector3u8) -> tuple[int, int, int]:
    first, second, third = (int(channel) for channel in color)
    return first, second, third


def describe_problem(text: DrawnText) -> str | None:
    without = f"without {_name(text.removed_letters)}" if text.removed_letters else ""
    if isinstance(text.result, pg.Layout):
        return f"drawn {without}" if without else None
    reason = text.result.reason
    if text.result.missing_glyphs:
        reason = f"{reason}: {_name(text.result.missing_glyphs)}"
    return f"not drawn {without} ({reason})" if without else f"not drawn ({reason})"


def _name(letters: tuple[str, ...]) -> str:
    """Adds the codes, for consoles that cannot print the letters"""
    return ", ".join(
        f"{letter} {' '.join(f'U+{ord(character):04X}' for character in letter)}"
        for letter in letters
    )
