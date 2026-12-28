from importlib.util import find_spec

from comic_localizer.drawing.horizontal import HorizontalDrawer

from comic_localizer_config.options import (
    Choice,
    Decimal,
    Integer,
    Option,
    Text,
    Toggle,
)
from comic_localizer_config.registry import Registry

FONT_SEPARATOR = ";"


def add_drawers(registry: Registry) -> None:
    registry.add(
        HorizontalDrawer,
        label="Horizontal",
        options=[
            Text("font_file", "Font File", "The font file to draw with"),
            *_size_options(),
        ],
    )
    if find_spec("polyglyph") is not None:
        _add_polyglyph(registry)


def _size_options() -> list[Option]:
    return [
        Decimal(
            "font_scale",
            "Font Scale",
            "Makes the largest text bigger or smaller. At 1 it is 30 pixels on a page "
            "that is 1600 pixels high, and it follows the size of the page",
            1,
        ),
        Integer(
            "min_font_size_percent",
            "Min Font Size",
            "The smallest font size, in percent of the largest one",
            17,
        ),
        Integer(
            "line_spacing_percent",
            "Line Spacing",
            "Space between lines, in percent of the largest font size",
            7,
        ),
        Integer(
            "margin_percent",
            "Margin",
            "Space around the text, in percent of the largest font size",
            10,
        ),
    ]


def _add_polyglyph(registry: Registry) -> None:
    from comic_localizer.drawing.polyglyph import PolyglyphDrawer
    from comic_localizer.drawing.writing import Direction, Orientation

    registry.add(
        PolyglyphDrawer,
        label="Polyglyph",
        options=[
            Text(
                "font_files",
                "Font Files",
                f'The font files to draw with, with "{FONT_SEPARATOR}" between them. '
                "A letter that the first one lacks comes from the next one that has it",
                read=split_font_files,
            ),
            *_size_options(),
            Integer(
                "outline_percent",
                "Outline",
                "Outline width on each side of a letter, in percent of the font size",
                5,
            ),
            Choice(
                "orientation",
                "Orientation",
                "Rows or columns. Automatic uses columns for Japanese and Chinese in "
                "bubbles with a height of at least 85% of the width",
                Orientation.AUTOMATIC.value,
                choices=[
                    ("Automatic", Orientation.AUTOMATIC.value),
                    ("Rows", Orientation.ROWS.value),
                    ("Columns", Orientation.COLUMNS.value),
                ],
            ),
            Choice(
                "direction",
                "Direction",
                "The side where reading starts. Automatic follows the language. "
                "Columns cannot go from left to right",
                Direction.AUTOMATIC.value,
                choices=[
                    ("Automatic", Direction.AUTOMATIC.value),
                    ("Left to right", Direction.LEFT_TO_RIGHT.value),
                    ("Right to left", Direction.RIGHT_TO_LEFT.value),
                ],
            ),
            Toggle(
                "hyphenate",
                "Hyphenate",
                "Split long words by the rules of the target language, "
                "or by English rules if it has none",
                True,
            ),
        ],
    )


def split_font_files(font_files: object) -> list[str]:
    if not isinstance(font_files, str):
        raise ValueError(
            f'has to be one text, with "{FONT_SEPARATOR}" between the files'
        )
    return [file.strip() for file in font_files.split(FONT_SEPARATOR)]
