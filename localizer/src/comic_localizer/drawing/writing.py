"""How a text is written: which way it runs, and by whose rules its words are split."""

from enum import StrEnum
from typing import Literal

import langcodes
import polyglyph as pg

type Flow = Literal["left_to_right", "right_to_left", "columns"]

COLUMN_SCRIPTS = frozenset({"Jpan", "Hans", "Hant"})
# Real manga pages have columns at 0.88 and rows at 0.78
SMALLEST_HEIGHT_TO_WIDTH_FOR_COLUMNS = 0.85
RIGHT_TO_LEFT_SCRIPTS = frozenset({"Arab", "Aran", "Hebr"})
FALLBACK_HYPHENATION = "en"


class Orientation(StrEnum):
    AUTOMATIC = "automatic"
    ROWS = "rows"
    COLUMNS = "columns"


class Direction(StrEnum):
    AUTOMATIC = "automatic"
    LEFT_TO_RIGHT = "left_to_right"
    RIGHT_TO_LEFT = "right_to_left"


def parse_setting[Setting: StrEnum](kind: type[Setting], value: str) -> Setting:
    if value not in kind:
        raise ValueError(
            f'{kind.__name__.lower()} "{value}" is not one of: {", ".join(kind)}'
        )
    return kind(value)


def check_combination(orientation: Orientation, direction: Direction) -> None:
    if orientation is Orientation.COLUMNS and direction is Direction.LEFT_TO_RIGHT:
        raise ValueError(
            f'orientation "{orientation}" does not work with direction "{direction}"'
        )


def choose_flow(
    orientation: Orientation, direction: Direction, language: str, size: tuple[int, int]
) -> Flow:
    """`size` is the height and width of the bubble"""
    script = script_of(language)
    if _is_in_columns(orientation, direction, script, size):
        return "columns"
    match direction:
        case Direction.LEFT_TO_RIGHT:
            return "left_to_right"
        case Direction.RIGHT_TO_LEFT:
            return "right_to_left"
        case Direction.AUTOMATIC:
            is_right_to_left = script in RIGHT_TO_LEFT_SCRIPTS
            return "right_to_left" if is_right_to_left else "left_to_right"


def _is_in_columns(
    orientation: Orientation,
    direction: Direction,
    script: str | None,
    size: tuple[int, int],
) -> bool:
    if orientation is not Orientation.AUTOMATIC:
        return orientation is Orientation.COLUMNS
    height, width = size
    return (
        direction is not Direction.LEFT_TO_RIGHT
        and script in COLUMN_SCRIPTS
        and height / width >= SMALLEST_HEIGHT_TO_WIDTH_FOR_COLUMNS
    )


def hyphenation_language(language: str) -> str:
    code = langcodes.Language.get(language).language
    if code is None or not pg.supports_hyphenation(code):
        return FALLBACK_HYPHENATION
    has_the_script_of_the_rules = script_of(language) == script_of(code)
    return code if has_the_script_of_the_rules else FALLBACK_HYPHENATION


def script_of(language: str) -> str | None:
    return langcodes.Language.get(language).maximize().script
