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
    Drawn,
    DrawResult,
    NotDrawn,
    TranslatorResult,
)
from comic_localizer.core.typing import Polygon, Vector3u8
from comic_localizer.drawing.phrases import uncut_texts
from comic_localizer.drawing.sizes import (
    NO_VISIBLE_LETTERS,
    SizeSettings,
    TextSizes,
)
from comic_localizer.drawing.writing import (
    Direction,
    Flow,
    Orientation,
    check_combination,
    choose_flow,
    hyphenation_language,
    parse_setting,
)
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
    language: str
    polygon: Polygon
    top: int
    color: ColorDetectionResult
    sizes: TextSizes
    flow: Flow
    hyphenate: str | None


class PolyglyphDrawer(Drawer):
    """Draws text in rows or columns with Polyglyph"""

    def __init__(
        self,
        font_files: list[str] | None = None,
        font_scale: float = 1,
        min_font_size_percent: float = 17,
        line_spacing_percent: float = 7,
        margin_percent: float = 10,
        outline_percent: float = 5,
        orientation: str = Orientation.AUTOMATIC,
        direction: str = Direction.AUTOMATIC,
        hyphenate: bool = True,
    ) -> None:
        super().__init__()
        self.orientation = parse_setting(Orientation, orientation)
        self.direction = parse_setting(Direction, direction)
        check_combination(self.orientation, self.direction)
        self.hyphenate = hyphenate
        self.font = _load_fonts(font_files)
        self.pool = pg.ThreadPool(min(MAX_THREADS, os.cpu_count() or 1))
        self.size_settings = SizeSettings(
            font_scale, min_font_size_percent, line_spacing_percent, margin_percent
        )
        self.outline_percent = outline_percent
        # A wrong value is refused here, not at the first page
        pg.FitOptions(min_size=1, max_size=1, outline=outline_percent)

    def draw_texts(
        self,
        polygons: list[Polygon],
        translations: list[TranslatorResult],
        colors: list[ColorDetectionResult],
        max_font_sizes: list[float],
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
            self._place(*given)
            for given in zip(
                translations, polygons, tops[:-1], colors, max_font_sizes, strict=True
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

    def _place(
        self,
        translation: TranslatorResult,
        polygon: Polygon,
        top: int,
        color: ColorDetectionResult,
        max_font_size: float,
    ) -> PlacedText:
        language = translation.language
        return PlacedText(
            translation.text,
            language,
            polygon,
            top,
            color,
            self.size_settings.sizes_for(max_font_size),
            flow=choose_flow(
                self.orientation, self.direction, language, polygon_size(polygon)
            ),
            hyphenate=hyphenation_language(language) if self.hyphenate else None,
        )

    def _text_area(self, item: PlacedText) -> pg.TextArea:
        color = item.color
        area = pg.TextArea(
            pg.Region.from_polygon(_corners(item.polygon) + np.array([0, item.top])),
            item.text,
            self.font,
            pg.FitOptions(
                min_size=item.sizes.smallest,
                max_size=item.sizes.largest,
                line_gap=item.sizes.line_spacing,
                inset=item.sizes.margin,
                outline=self.outline_percent if color.outline_size > 0 else 0,
                hyphenate=item.hyphenate,
                direction=item.flow,
            ),
            pg.Colors(_channels(color.text_color), _channels(color.outline_color)),
        )
        return _with_uncut_words(area, item.language)

    @override
    async def draw(
        self,
        polygons: list[Polygon],
        translations: list[TranslatorResult],
        colors: list[ColorDetectionResult],
        max_font_sizes: list[float],
    ) -> list[DrawResult]:
        drawn = await asyncio.to_thread(
            self.draw_texts, polygons, translations, colors, max_font_sizes
        )
        results = [draw_result(text) for text in drawn]
        for number, (text, result, polygon, translation) in enumerate(
            zip(drawn, results, polygons, translations, strict=True), start=1
        ):
            if text.removed_letters and isinstance(result, Drawn):
                height, width = polygon_size(polygon)
                logger.warning(
                    'PolyglyphDrawer: text %d of %d drawn without %s, area %dx%d: "%s"',
                    number,
                    len(drawn),
                    name_letters(text.removed_letters),
                    width,
                    height,
                    translation.text,
                )
        return results


def _load_fonts(font_files: list[str] | None) -> pg.FontPack:
    if not font_files:
        raise ValueError("PolyglyphDrawer needs font_files (see fonts/FONTS.md)")
    main, *fallbacks = map(_load_font, font_files)
    return pg.FontPack(main, fallbacks)


def _load_font(font_file: str) -> pg.Font:
    if not font_file:
        raise ValueError("font_files has an empty entry")
    path = Path(font_file)
    if not path.is_file():
        raise ValueError(f'font_files: "{font_file}" does not exist')
    try:
        return pg.Font.from_bytes(path.read_bytes())
    except ValueError as error:
        raise ValueError(f'font_files: "{font_file}" is not a font') from error


def _corners(polygon: Polygon) -> NDArray[np.floating]:
    """The polygon through its pixel centers. One without any area keeps its pixels instead."""
    if cv2.contourArea(polygon) > 0:
        return polygon + 0.5
    x1, y1, x2, y2 = largest_rectangle_inside(polygon)
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)


def _with_uncut_words(area: pg.TextArea, language: str) -> pg.TextArea:
    uncut = uncut_texts(area.text, language)
    usual = _measure(area) if uncut else None
    if usual is None or len(usual.lines) == 1:
        return area
    for candidate in uncut:
        uncut_area = pg.TextArea(
            area.region, candidate.text, area.font, area.options, area.colors
        )
        layout = _measure(uncut_area)
        if layout and layout.size >= usual.size * candidate.smallest_share:
            return uncut_area
    return area


def _measure(area: pg.TextArea) -> pg.Layout | None:
    """None if the text cannot be drawn. Drawing it reports why."""
    try:
        return pg.fit(area.region, area.text, area.font, area.options)
    except pg.FitError:
        return None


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
            hyphenate=None if HYPHEN in _missing_letters(result) else item.hyphenate,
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


def draw_result(text: DrawnText) -> DrawResult:
    if isinstance(text.result, pg.DrawError):
        return NotDrawn(_describe_error(text.result, text.removed_letters))
    if not text.mask.any():
        return NotDrawn(NO_VISIBLE_LETTERS)
    return Drawn(text.picture, text.mask)


def _describe_error(error: pg.DrawError, removed_letters: tuple[str, ...]) -> str:
    reason = error.reason
    if error.missing_glyphs:
        reason = f"{reason}: {name_letters(error.missing_glyphs)}"
    if removed_letters:
        reason = f"{reason}, even without {name_letters(removed_letters)}"
    return reason


def name_letters(letters: tuple[str, ...]) -> str:
    """Adds the codes, for consoles that cannot print the letters"""
    return ", ".join(
        f"{letter} {' '.join(f'U+{ord(character):04X}' for character in letter)}"
        for letter in letters
    )
