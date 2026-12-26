import asyncio
import logging
import os
import unicodedata
from dataclasses import dataclass, replace
from functools import partial
from itertools import accumulate
from pathlib import Path
from typing import override

import cv2
import numpy as np
import polyglyph as pg
from numpy.typing import NDArray

from comic_localizer.core.plugin import (
    BooleanPluginArgument,
    ColorDetectionResult,
    Drawer,
    IntPluginArgument,
    PluginArgument,
    PluginSelectArgumentOption,
    SelectPluginArgument,
    StringPluginArgument,
    TranslatorResult,
)
from comic_localizer.core.typing import Polygon, Vector3u8
from comic_localizer.drawing.phrases import uncut_texts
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
FONT_SEPARATOR = ";"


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
    flow: Flow
    hyphenate: str | None


class PolyglyphDrawer(Drawer):
    """Draws text in rows or columns with Polyglyph"""

    def __init__(
        self,
        font_files: list[str] | None = None,
        max_font_size: float = 30,
        min_font_size: float = 5,
        line_spacing: float = 2,
        margin: float = 3,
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
        self.fit_options = partial(
            pg.FitOptions,
            min_size=min_font_size,
            max_size=max_font_size,
            line_gap=line_spacing,
            inset=margin,
        )
        self.outline_percent = outline_percent
        # A wrong value is refused here, not at the first page
        self.fit_options(outline=outline_percent)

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
            self._place(translation, polygon, top, color)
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

    def _place(
        self,
        translation: TranslatorResult,
        polygon: Polygon,
        top: int,
        color: ColorDetectionResult,
    ) -> PlacedText:
        language = translation.language
        return PlacedText(
            translation.text,
            language,
            polygon,
            top,
            color,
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
            self.fit_options(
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
                id="font_files",
                name="Font Files",
                description=(
                    f'The font files to draw with, with "{FONT_SEPARATOR}" between them. '
                    "A letter that the first one lacks comes from the next one that has it"
                ),
                default="",
                convert_fn=split_font_files,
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
            SelectPluginArgument(
                id="orientation",
                name="Orientation",
                description=(
                    "Rows or columns. Automatic uses columns for Japanese and Chinese "
                    "in bubbles with a height of at least 85% of the width"
                ),
                options=[
                    PluginSelectArgumentOption(
                        "Automatic", Orientation.AUTOMATIC.value
                    ),
                    PluginSelectArgumentOption("Rows", Orientation.ROWS.value),
                    PluginSelectArgumentOption("Columns", Orientation.COLUMNS.value),
                ],
                default=Orientation.AUTOMATIC.value,
            ),
            SelectPluginArgument(
                id="direction",
                name="Direction",
                description=(
                    "The side where reading starts. Automatic follows the language. "
                    "Columns cannot go from left to right"
                ),
                options=[
                    PluginSelectArgumentOption("Automatic", Direction.AUTOMATIC.value),
                    PluginSelectArgumentOption(
                        "Left to right", Direction.LEFT_TO_RIGHT.value
                    ),
                    PluginSelectArgumentOption(
                        "Right to left", Direction.RIGHT_TO_LEFT.value
                    ),
                ],
                default=Direction.AUTOMATIC.value,
            ),
            BooleanPluginArgument(
                id="hyphenate",
                name="Hyphenate",
                description=(
                    "Split long words by the rules of the target language, "
                    "or by English rules if it has none"
                ),
                default=True,
            ),
        ]

    @staticmethod
    @override
    def get_name() -> str:
        return "Polyglyph"


def split_font_files(font_files: object) -> list[str]:
    if font_files is None:
        return []
    if not isinstance(font_files, str):
        raise ValueError(
            f'font_files has to be one text, with "{FONT_SEPARATOR}" between the files'
        )
    if not font_files.strip():
        return []
    return [file.strip() for file in font_files.split(FONT_SEPARATOR)]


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
