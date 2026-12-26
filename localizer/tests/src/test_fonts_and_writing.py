import logging
from pathlib import Path

import numpy as np
import polyglyph as pg
import pytest
import yaml
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import (
    ColorDetectionResult,
    DetectionResult,
    Detector,
    Drawer,
    OcrResult,
    Translator,
    TranslatorResult,
)
from comic_localizer.drawing.phrases import NO_LINE_END
from comic_localizer.drawing.polyglyph import DrawnText, PolyglyphDrawer
from comic_localizer.get import (
    construct_image_to_image_pipeline_from_config,
    construct_plugin_by_name,
)
from fontTools.ttLib import TTFont

FONT = str(Path(__file__).parents[3] / "fonts/reiko.ttf")
TALL, SQUARE, WIDE = (220, 130), (160, 160), (130, 220)
NEARLY_SQUARE = (136, 160)
BLACK_TEXT = ColorDetectionResult(np.zeros(3, np.uint8), 1)

JAPANESE = "ああいう時は先に言ってくれないと困るんだけどな"
CHINESE = "今天我去学校他們明天來那里"
ARABIC = "مرحبا"
HEBREW = "אשלום"
KOREAN = "정말 여기까지 왔어?"
GERMAN = "Geburtstagsüberraschung"
INDONESIAN = "Mempertanggungjawabkan"
SERBIAN = "Prestolonaslednikovica"


def save_font(font: TTFont, path: Path) -> str:
    font.save(path)
    return str(path)


def font_without(letters: str, path: Path) -> str:
    font = TTFont(FONT)
    for table in font["cmap"].tables:
        for letter in letters:
            table.cmap.pop(ord(letter), None)
    return save_font(font, path)


def make_world_font(path: Path) -> str:
    """Shows Arabic, Hebrew and Korean letters with the shapes of Japanese ones"""
    font = TTFont(FONT)
    letters = sorted(set(ARABIC + HEBREW + KOREAN) - set(" ?"))
    for table in font["cmap"].tables:
        if table.isUnicode():
            for index, letter in enumerate(letters):
                table.cmap[ord(letter)] = font.getBestCmap()[ord("あ") + index]
    return save_font(font, path)


@pytest.fixture
def world_font(tmp_path: Path) -> str:
    return make_world_font(tmp_path / "world.ttf")


def draw_one(
    drawer: PolyglyphDrawer, text: str, language: str, size: tuple[int, int] = WIDE
) -> DrawnText:
    height, width = size
    corners = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    [drawn] = drawer.draw_texts(
        [np.array(corners, np.int32)], [TranslatorResult(text, language)], [BLACK_TEXT]
    )
    return drawn


def layout_of(drawn: DrawnText) -> pg.Layout:
    assert isinstance(drawn.result, pg.Layout), drawn.result
    assert drawn.mask.any()
    return drawn.result


def line_texts(drawn: DrawnText) -> list[str]:
    return [line.text.replace(NO_LINE_END, "") for line in layout_of(drawn).lines]


def is_in_columns(drawn: DrawnText) -> bool:
    glyphs = max(layout_of(drawn).lines, key=lambda line: len(line.glyphs)).glyphs
    xs, ys = [glyph.x for glyph in glyphs], [glyph.y for glyph in glyphs]
    return max(ys) - min(ys) > max(xs) - min(xs)


def positions(drawn: DrawnText, font_file: str, letters: str) -> list[float]:
    font = TTFont(font_file)
    [line] = layout_of(drawn).lines
    by_glyph = {glyph.id: glyph.x for glyph in line.glyphs}
    names = font.getBestCmap()
    return [by_glyph[font.getGlyphID(names[ord(letter)])] for letter in letters]


def test_a_letter_comes_from_the_next_font_that_has_it(tmp_path: Path):
    without_q = font_without("q", tmp_path / "1.ttf")
    also_without_q = font_without("qz", tmp_path / "2.ttf")
    drawer = PolyglyphDrawer([without_q, also_without_q, FONT, FONT])

    drawn = draw_one(drawer, "The quiz", "en")

    used = [glyph.font for line in layout_of(drawn).lines for glyph in line.glyphs]
    assert used == [0, 0, 0, 2, 2, 2, 2]
    assert drawn.removed_letters == ()


async def test_a_letter_that_no_font_has_is_removed_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    drawer = PolyglyphDrawer([font_without("q", tmp_path / "1.ttf"), FONT])
    corners = np.array([[0, 0], [219, 0], [219, 129], [0, 129]], np.int32)

    with caplog.at_level(logging.WARNING):
        [(_, mask)] = await drawer.draw(
            [corners], [TranslatorResult("The \u0915quiz")], [BLACK_TEXT]
        )

    warnings = [r.getMessage() for r in caplog.records if "comic_localizer" in r.name]
    assert warnings == [
        "PolyglyphDrawer: text 1 of 1 drawn without \u0915 U+0915, "
        'area 220x130: "The \u0915quiz"'
    ]
    assert (mask == draw_one(drawer, "The quiz", "en").mask).all()


@pytest.mark.parametrize(
    ("language", "word"), [("ar", ARABIC), ("he", HEBREW), ("fa", ARABIC)]
)
def test_arabic_and_hebrew_run_from_right_to_left(
    world_font: str, language: str, word: str
):
    drawn = draw_one(PolyglyphDrawer([world_font]), f"{word} Tom!", language, (60, 300))

    first, last, name, mark = positions(drawn, world_font, f"{word[0]}{word[-1]}T!")
    assert first > last > name > mark


@pytest.mark.parametrize("size", [TALL, WIDE])
@pytest.mark.parametrize(
    ("language", "text"), [("ja", JAPANESE), ("zh-CN", CHINESE), ("zh-TW", CHINESE)]
)
def test_japanese_and_chinese_break_without_spaces(
    language: str, text: str, size: tuple[int, int]
):
    lines = line_texts(draw_one(PolyglyphDrawer([FONT]), text, language, size))

    assert len(lines) > 1
    assert "".join(lines) == text


JAPANESE_AND_CHINESE = pytest.mark.parametrize(
    ("language", "text"), [("ja", JAPANESE), ("zh-CN", CHINESE), ("zh-TW", CHINESE)]
)


@pytest.mark.parametrize("size", [TALL, SQUARE, NEARLY_SQUARE])
@JAPANESE_AND_CHINESE
def test_automatic_uses_columns_from_85_percent_of_the_width(
    language: str, text: str, size: tuple[int, int]
):
    drawn = draw_one(PolyglyphDrawer([FONT]), text, language, size)

    assert is_in_columns(drawn)
    first, *_, last = layout_of(drawn).lines
    assert first.glyphs[0].x > last.glyphs[0].x


@pytest.mark.parametrize("size", [(135, 160), WIDE, (50, 160)])
@JAPANESE_AND_CHINESE
def test_automatic_uses_rows_in_flatter_bubbles(
    language: str, text: str, size: tuple[int, int]
):
    drawn = draw_one(PolyglyphDrawer([FONT]), text, language, size)

    assert not is_in_columns(drawn)


@pytest.mark.parametrize(
    "settings", [{"orientation": "rows"}, {"direction": "left_to_right"}]
)
@JAPANESE_AND_CHINESE
def test_a_setting_keeps_rows_in_a_nearly_square_bubble(
    language: str, text: str, settings: dict[str, str]
):
    drawer = PolyglyphDrawer([FONT], **settings)

    assert not is_in_columns(draw_one(drawer, text, language, NEARLY_SQUARE))


@pytest.mark.parametrize(
    ("language", "text"),
    [("en", "Hello"), ("ko", KOREAN), ("ar", ARABIC), ("he", HEBREW)],
)
def test_other_languages_have_rows_in_a_nearly_square_bubble(
    world_font: str, language: str, text: str
):
    drawn = draw_one(PolyglyphDrawer([world_font]), text, language, NEARLY_SQUARE)

    assert not is_in_columns(drawn)


@pytest.mark.parametrize("orientation", ["rows", "columns"])
@pytest.mark.parametrize("size", [TALL, WIDE])
def test_a_set_orientation_applies_to_every_language(
    world_font: str, orientation: str, size: tuple[int, int]
):
    drawer = PolyglyphDrawer([world_font], orientation=orientation)

    for language, text in [
        ("ja", JAPANESE),
        ("en", "Hello"),
        ("ar", ARABIC),
        ("ko", KOREAN),
    ]:
        drawn = draw_one(drawer, text, language, size)
        assert is_in_columns(drawn) is (orientation == "columns"), language


@pytest.mark.parametrize("direction", ["left_to_right", "right_to_left"])
def test_a_set_direction_applies_to_every_language_in_rows(
    world_font: str, direction: str
):
    drawer = PolyglyphDrawer([world_font], direction=direction)

    for language, word in [("en", "Tom"), ("he", HEBREW), ("ja", "ああ")]:
        drawn = draw_one(drawer, f"{word}!", language, (60, 300))
        letter, mark = positions(drawn, world_font, f"{word[0]}!")
        assert (letter < mark) is (direction == "left_to_right"), language


def test_left_to_right_keeps_japanese_in_rows():
    drawer = PolyglyphDrawer([FONT], direction="left_to_right")

    assert not is_in_columns(draw_one(drawer, JAPANESE, "ja", TALL))


@pytest.mark.parametrize("language", ["de", "de-DE"])
def test_german_words_split_by_german_rules(language: str):
    lines = line_texts(draw_one(PolyglyphDrawer([FONT]), GERMAN, language, SQUARE))

    assert lines == ["Geburts-", "tagsüber-", "raschung"]


@pytest.mark.parametrize(
    ("language", "word"),
    [("id", INDONESIAN), ("sr-Latn", SERBIAN), ("sh", SERBIAN)],
)
def test_words_without_own_rules_split_by_english_rules(language: str, word: str):
    drawer = PolyglyphDrawer([FONT])

    lines = line_texts(draw_one(drawer, word, language, SQUARE))

    assert len(lines) > 1
    assert lines == line_texts(draw_one(drawer, word, "en", SQUARE))


@pytest.mark.parametrize(
    ("language", "word"),
    [("de", GERMAN), ("id", INDONESIAN), ("en", "Incomprehensible"), ("ko", KOREAN)],
)
def test_without_hyphenation_no_word_is_split(
    world_font: str, language: str, word: str
):
    drawer = PolyglyphDrawer([world_font], hyphenate=False)

    lines = line_texts(draw_one(drawer, f"{word} well-known", language, SQUARE))

    assert " ".join(lines) == f"{word} well-known"


@pytest.mark.parametrize(
    ("args", "problem"),
    [
        ({"font_files": f"{FONT}; missing.ttf"}, 'font_files: "missing.ttf"'),
        ({"font_files": f"{FONT};;{FONT}"}, "font_files has an empty entry"),
        ({"font_files": f"{FONT};"}, "font_files has an empty entry"),
        ({"font_files": [FONT]}, "font_files has to be one text"),
        ({"font_files": __file__}, "font_files: .* is not a font"),
        ({"font_files": " "}, "needs font_files"),
        ({"font_files": None}, "needs font_files"),
        ({"font_file": FONT}, "needs font_files"),
    ],
)
def test_wrong_font_files_are_refused(args: dict[str, object], problem: str):
    with pytest.raises(ValueError, match=problem):
        construct_plugin_by_name("PolyglyphDrawer", args)


@pytest.mark.parametrize("setting", ["orientation", "direction"])
def test_an_unknown_orientation_or_direction_is_refused(setting: str):
    with pytest.raises(ValueError, match=f'{setting} "diagonal" is not one of: auto'):
        construct_plugin_by_name(
            "PolyglyphDrawer", {"font_files": FONT, setting: "diagonal"}
        )


def test_columns_from_left_to_right_are_refused():
    with pytest.raises(
        ValueError, match=r'orientation "columns" .* direction "left_to_right"'
    ):
        construct_plugin_by_name(
            "PolyglyphDrawer",
            {
                "font_files": FONT,
                "orientation": "columns",
                "direction": "left_to_right",
            },
        )


# Measured with the version before columns and fallback fonts
BEFORE = [
    (
        "en",
        "You should have told me about the well-known expedition!",
        (130, 220),
        26.044,
        ["You should have", "told me about the", "well-known", "expedition!"],
    ),
    (
        "en",
        "Incomprehensible!",
        (160, 110),
        30.000,
        ["Incom-", "pre-", "hensi-", "ble!"],
    ),
    ("ko", "정말 여기까지 왔어?", (220, 130), 30.000, ["정말", "여기까지", "왔어?"]),
    ("ko", "정말 여기까지 왔어?", (60, 110), 16.699, ["정말 여기까지", "왔어?"]),
]


@pytest.mark.parametrize(("language", "text", "size", "font_size", "lines"), BEFORE)
def test_english_and_korean_look_as_before(
    world_font: str,
    language: str,
    text: str,
    size: tuple[int, int],
    font_size: float,
    lines: list[str],
):
    drawn = draw_one(PolyglyphDrawer([world_font]), text, language, size)

    assert layout_of(drawn).size == pytest.approx(font_size, abs=0.01)
    assert line_texts(drawn) == lines
    assert not is_in_columns(drawn)


class OneTallBubble(Detector):
    async def detect(self, frames):
        return [
            [
                DetectionResult(
                    DetectionType.TextInBubble, np.array([20, 20, 121, 221]), 1
                )
            ]
            for _ in frames
        ]


class ToJapanese(Translator):
    async def translate(self, batch: list[OcrResult]) -> list[TranslatorResult]:
        return [TranslatorResult(JAPANESE, "ja") for _ in batch]


def chosen_in_ui(cls: type[Drawer], **changes: object) -> dict[str, object]:
    """What the UI saves: the default of every argument, or a choice that it offers"""
    arguments = {argument.id: argument.get() for argument in cls.get_arguments()}
    for name, value in changes.items():
        options = arguments[name].get("options")
        assert options is None or value in [option["value"] for option in options]
    return {name: meta["default"] for name, meta in arguments.items()} | changes


async def test_the_settings_work_from_a_config_file_and_from_the_ui(tmp_path: Path):
    async def page_with(**settings: object) -> np.ndarray:
        args = chosen_in_ui(
            PolyglyphDrawer,
            font_files=f"{font_without('あ', tmp_path / 'main.ttf')} ; {FONT}",
            **settings,
        )
        path = tmp_path / "config.yaml"
        drawer = {"class": "PolyglyphDrawer", "args": args}
        ocr = {"class": "DebugOCR", "args": {"text": "text"}}
        path.write_text(yaml.safe_dump({"pipeline": {"drawer": drawer, "ocr": ocr}}))
        pipeline = construct_image_to_image_pipeline_from_config(str(path))
        pipeline.detector = OneTallBubble()
        pipeline.translator = ToJapanese()
        return (await pipeline([np.full((240, 140, 3), 255, np.uint8)]))[0]

    automatic = await page_with()
    columns = await page_with(orientation="columns", direction="right_to_left")
    rows = await page_with(orientation="rows", hyphenate=False)

    assert (automatic < 100).any()
    assert (automatic == columns).all()
    assert (automatic != rows).any()
    assert (rows == await page_with(direction="left_to_right")).all()
