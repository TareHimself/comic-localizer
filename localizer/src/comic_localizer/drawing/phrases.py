"""Where a line of Japanese or Chinese may end without cutting a word."""

import json
import re
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from itertools import pairwise

import budoux

from comic_localizer.drawing.writing import script_of

NO_LINE_END = "\u2060"
LETTER_PARTS = re.compile(
    "[\uff9e\uff9f\u0e33\u0eb3\u1100-\u11ff\ua960-\ua97f\ud7b0-\ud7ff\U0001f3fb-\U0001f3ff]"
)
WHOLE_PHRASES_SHARE = 0.9
WHOLE_WORDS_SHARE = 0.8


@dataclass(frozen=True)
class UncutText:
    """`smallest_share` is the part of the usual font size that it has to keep"""

    text: str
    smallest_share: float


def uncut_texts(text: str, language: str) -> list[UncutText]:
    """The best one comes first. Empty if lines of the language end at spaces."""
    match script_of(language):
        case "Jpan":
            phrases = set(_japanese_phrases().parse_boundaries(text))
            words = phrases.union(_japanese_words().parse_boundaries(text))
            return [
                UncutText(_mark(text, phrases), WHOLE_PHRASES_SHARE),
                UncutText(_mark(text, words), WHOLE_WORDS_SHARE),
            ]
        case "Hans":
            words = _simplified_chinese().parse_boundaries(text)
            return [UncutText(_mark(text, words), WHOLE_WORDS_SHARE)]
        case "Hant":
            words = _traditional_chinese().parse_boundaries(text)
            return [UncutText(_mark(text, words), WHOLE_WORDS_SHARE)]
        case _:
            return []


def _mark(text: str, line_ends: Collection[int]) -> str:
    marked = text[:1]
    for index, (before, after) in enumerate(pairwise(text), start=1):
        if index not in line_ends and _needs_mark(before, after):
            marked += NO_LINE_END
        marked += after
    return marked


def _needs_mark(before: str, after: str) -> bool:
    """Not inside a Latin word, which keeps its hyphens, or inside one letter"""
    if before.isspace() or after.isspace() or _is_one_letter(before, after):
        return False
    return _is_east_asian(before) or _is_east_asian(after)


def _is_one_letter(before: str, after: str) -> bool:
    """True for accents, joined emoji, skin tones and the parts of Korean letters"""
    return (
        unicodedata.category(before) == "Cf"
        or unicodedata.category(after) in {"Mn", "Mc", "Me", "Cf"}
        or LETTER_PARTS.match(after) is not None
    )


def _is_east_asian(letter: str) -> bool:
    return unicodedata.east_asian_width(letter) in {"W", "F", "H"}


_japanese_phrases = cache(budoux.load_default_japanese_parser)
_simplified_chinese = cache(budoux.load_default_simplified_chinese_parser)
_traditional_chinese = cache(budoux.load_default_traditional_chinese_parser)


@cache
def _japanese_words() -> budoux.Parser:
    model = files(budoux).joinpath("models/ja_word.json").read_text(encoding="utf-8")
    return budoux.Parser(json.loads(model))
