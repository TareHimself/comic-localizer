import logging
import sys
import unicodedata
from pathlib import Path

import numpy as np
import polyglyph as pg
import pytest
import regex
from comic_localizer.core.plugin import TranslatorResult
from comic_localizer.drawing.phrases import NO_LINE_END, uncut_texts
from comic_localizer.drawing.polyglyph import DrawnText, PolyglyphDrawer
from test_fonts_and_writing import (
    ARABIC,
    BLACK_TEXT,
    FONT,
    GERMAN,
    HEBREW,
    KOREAN,
    draw_one,
    font_without,
    layout_of,
    line_texts,
    make_world_font,
)

IDIOT = "生徒会長はアホだ"
GHOST = "絶対に安全な怪異なんていないんだからな"
MISSING = "\u0915"


@pytest.fixture(scope="module")
def rows() -> PolyglyphDrawer:
    return PolyglyphDrawer([FONT], orientation="rows")


def draw_anywhere(
    drawer: PolyglyphDrawer, text: str, size: tuple[int, int]
) -> DrawnText:
    """Korean ends its lines at spaces, so the drawer leaves the words alone"""
    return draw_one(drawer, text, "ko", size)


def share_of_usual_size(
    drawer: PolyglyphDrawer, text: str, language: str, size: tuple[int, int]
) -> float:
    whole = layout_of(draw_one(drawer, text, language, size)).size
    return whole / layout_of(draw_anywhere(drawer, text, size)).size


@pytest.mark.parametrize(
    ("orientation", "size"),
    [("rows", (60, 150)), ("rows", (100, 150)), ("columns", (150, 60))],
)
def test_japanese_lines_end_between_phrases(orientation: str, size: tuple[int, int]):
    drawer = PolyglyphDrawer([FONT], orientation=orientation)

    assert "生徒会長は" not in line_texts(draw_anywhere(drawer, IDIOT, size))
    assert line_texts(draw_one(drawer, IDIOT, "ja", size)) == ["生徒会長は", "アホだ"]
    assert share_of_usual_size(drawer, IDIOT, "ja", size) >= 0.9


def test_japanese_lines_end_between_words_if_phrases_are_too_long(
    rows: PolyglyphDrawer,
):
    size = (100, 100)

    assert line_texts(draw_anywhere(rows, GHOST, size)) == [
        "絶対に安全",
        "な怪異なん",
        "ていないん",
        "だからな",
    ]
    assert line_texts(draw_one(rows, GHOST, "ja", size)) == [
        "絶対に安全な",
        "怪異なんて",
        "いないんだ",
        "からな",
    ]
    assert 0.8 <= share_of_usual_size(rows, GHOST, "ja", size) < 0.9


@pytest.mark.parametrize(
    ("language", "text", "cut", "whole"),
    [
        (
            "zh-CN",
            "我不相信你明天会来学校",
            ["我不相信你明", "天会来学校"],
            ["我不相信你", "明天会来学校"],
        ),
        (
            "zh-TW",
            "我不相信你明天會來學校",
            ["我不相信你明", "天會來學校"],
            ["我不相信你", "明天會來學校"],
        ),
    ],
)
def test_chinese_lines_end_between_words(
    rows: PolyglyphDrawer, language: str, text: str, cut: list[str], whole: list[str]
):
    size = (60, 150)

    assert line_texts(draw_anywhere(rows, text, size)) == cut
    assert line_texts(draw_one(rows, text, language, size)) == whole
    assert share_of_usual_size(rows, text, language, size) >= 0.8


def test_words_are_cut_as_usual_if_the_text_would_get_much_smaller(
    rows: PolyglyphDrawer,
):
    size = (100, 60)
    usual = draw_anywhere(rows, IDIOT, size)

    drawn = draw_one(rows, IDIOT, "ja", size)

    assert line_texts(usual) == ["生徒", "会長", "はア", "ホだ"]
    assert line_texts(drawn) == line_texts(usual)
    assert layout_of(drawn).size == layout_of(usual).size
    assert (drawn.mask == usual.mask).all()


@pytest.mark.parametrize(
    ("language", "text"),
    [("ja", IDIOT), ("ja", GHOST), ("zh-CN", "我不相信你明天会来学校")],
)
def test_a_text_that_fits_is_never_left_out_or_much_smaller(
    rows: PolyglyphDrawer, language: str, text: str
):
    fitting = 0
    for height in range(10, 130, 15):
        for width in range(10, 130, 15):
            usual = draw_anywhere(rows, text, (height, width)).result
            whole = draw_one(rows, text, language, (height, width)).result
            if isinstance(usual, pg.Layout):
                fitting += 1
                assert isinstance(whole, pg.Layout), (height, width)
                assert whole.size >= usual.size * 0.8, (height, width)
    assert fitting > 10


@pytest.mark.parametrize(
    ("language", "text", "direction"),
    [
        ("en", "You should have told me!", "left_to_right"),
        ("de", GERMAN, "left_to_right"),
        ("ko", KOREAN, "left_to_right"),
        ("ar", ARABIC, "right_to_left"),
        ("he", HEBREW, "right_to_left"),
    ],
)
def test_other_languages_are_drawn_as_without_whole_words(
    tmp_path: Path, language: str, text: str, direction: str
):
    world_font = make_world_font(tmp_path / "world.ttf")
    height, width = 100, 110
    picture = np.zeros((height, width, 3), np.uint8)
    mask = np.zeros((height, width), np.uint8)
    corners = [(0.5, 0.5), (109.5, 0.5), (109.5, 99.5), (0.5, 99.5)]
    options = pg.FitOptions(
        min_size=5,
        max_size=30,
        line_gap=2,
        inset=3,
        outline=5,
        hyphenate="de" if language == "de" else "en",
        direction=direction,
    )
    font = pg.Font.from_bytes(Path(world_font).read_bytes())
    area = pg.TextArea(
        pg.Region.from_polygon(np.array(corners)),
        text,
        font,
        options,
        pg.Colors((0, 0, 0), (0, 0, 0)),
    )
    pg.draw(pg.Canvas(picture, mask), [area])

    drawn = draw_one(PolyglyphDrawer([world_font]), text, language, (height, width))

    assert not any(NO_LINE_END in line.text for line in layout_of(drawn).lines)
    assert (drawn.mask == mask).all()


def test_words_stay_whole_when_a_letter_is_missing(rows: PolyglyphDrawer):
    text = IDIOT.replace("は", f"は{MISSING}")

    drawn = draw_one(rows, text, "ja", (60, 150))

    assert drawn.removed_letters == (MISSING,)
    assert line_texts(drawn) == ["生徒会長は", "アホだ"]
    assert (drawn.mask == draw_one(rows, IDIOT, "ja", (60, 150)).mask).all()


async def test_warnings_show_the_text_without_marks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    drawer = PolyglyphDrawer([font_without("ホ", tmp_path / "1.ttf")])
    small, tiny = (
        np.array([[0, 0], [w, 0], [w, h], [0, h]], np.int32)
        for w, h in ((149, 59), (3, 3))
    )

    with caplog.at_level(logging.WARNING):
        await drawer.draw(
            [small, tiny], [TranslatorResult(IDIOT, "ja")] * 2, [BLACK_TEXT] * 2
        )

    without, not_drawn = [
        r.getMessage() for r in caplog.records if "comic_localizer" in r.name
    ]
    assert without == (
        f'PolyglyphDrawer: text 1 of 2 drawn without ホ U+30DB, area 150x60: "{IDIOT}"'
    )
    assert "text 2 of 2 not drawn" in not_drawn
    assert not_drawn.endswith(f'"{IDIOT}"')
    assert NO_LINE_END not in not_drawn
    [drawn] = drawer.draw_texts([small], [TranslatorResult(IDIOT, "ja")], [BLACK_TEXT])
    assert drawn.removed_letters == ("ホ",)


def test_an_english_word_in_japanese_keeps_its_hyphens(rows: PolyglyphDrawer):
    text, size = "これはinternationalization", (100, 110)

    drawn = draw_one(rows, text, "ja", size)

    assert line_texts(drawn) == ["これはin-", "ternation-", "alization"]


@pytest.mark.parametrize("first", ["か", "ﾊ", "漢", "가", "👩", "👩\u200d"])
def test_no_mark_goes_inside_a_letter(first: str):
    """Tries everything that the Unicode version of this Python can add to a letter"""
    one_letter = regex.compile(r"\X")
    added = [
        character
        for character in map(chr, range(0x20, sys.maxunicode + 1))
        if unicodedata.category(character) != "Cn"
        and not character.isspace()
        and one_letter.fullmatch(first + character)
    ]
    assert len(added) > 1000

    cut = [
        character
        for character in added
        for uncut in uncut_texts(first + character, "ja")
        if NO_LINE_END in uncut.text
    ]

    assert cut == []


def test_a_face_stays_in_one_piece():
    for uncut in uncut_texts("え￣ー￣え", "zh-TW"):
        assert NO_LINE_END.join("￣ー￣") in uncut.text
