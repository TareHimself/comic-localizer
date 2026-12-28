from importlib.util import find_spec

from comic_localizer.drawing.horizontal import HorizontalDrawer

from comic_localizer_config.options import Choice, Integer, Text, Toggle
from comic_localizer_config.registry import Registry

FONT_SEPARATOR = ";"


def add_drawers(registry: Registry) -> None:
    registry.add(
        HorizontalDrawer,
        label="Horizontal",
        options=[
            Text("font_file", "Font File", "The font file to draw with"),
            Integer(
                "max_font_size",
                "Max Font Size",
                "The max font size for the sizing algorithm",
                30,
            ),
            Integer(
                "min_font_size",
                "Min Font Size",
                "The min font size for the sizing algorithm",
                5,
            ),
            Integer("line_spacing", "Line Spacing", "Space between lines", 2),
            Integer("margin", "Margin", default=3),
        ],
    )
    if find_spec("polyglyph") is not None:
        _add_polyglyph(registry)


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
            Integer(
                "max_font_size", "Max Font Size", "The largest font size, in pixels", 30
            ),
            Integer(
                "min_font_size", "Min Font Size", "The smallest font size, in pixels", 5
            ),
            Integer(
                "line_spacing", "Line Spacing", "Space between lines, in pixels", 2
            ),
            Integer(
                "margin",
                "Margin",
                "Space between the text and the edge of the bubble, in pixels",
                3,
            ),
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
