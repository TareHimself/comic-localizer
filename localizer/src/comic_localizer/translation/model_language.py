"""The languages of a multilingual translation model, in the codes of that model."""

import re
from collections.abc import Sequence
from typing import Any

from langcodes import Language, tag_distance

from comic_localizer.utils import standardize_language_code

# langcodes reads these as other languages than "ko" and "ps".
STANDARD_TAGS = {"ko-Hang": "ko", "pbt-Arab": "ps"}
# Between the two codes of Norwegian, no and nb. Similar languages are 5 or more apart.
SAME_LANGUAGE = 1
# Such as ja, ja_XX and jpn_Jpan.
LANGUAGE_CODE = re.compile(r"[a-z]{2,3}(_[A-Z]{2}|_[A-Z][a-z]{3})?")


def known_languages(tokenizer: Any) -> list[str] | None:
    """None for a model with a fixed language pair"""
    if not hasattr(tokenizer, "_build_translation_inputs"):
        return None
    if hasattr(tokenizer, "lang_code_to_id"):
        tokens = tokenizer.lang_code_to_id
    else:
        tokens = tokenizer.all_special_tokens
    return [token for token in tokens if LANGUAGE_CODE.fullmatch(token)]


def find_language(setting: str, language: str, codes: Sequence[str]) -> str:
    """The code that means `language`. `setting` is named in the error."""
    wanted = _standard_tag(language)
    same = [code for code in codes if _same_language(_standard_tag(code), wanted)]
    if not same:
        raise ValueError(
            f"{setting}: the model does not know {language}. "
            f"It knows: {', '.join(codes) or 'no language with a usual code'}"
        )
    # Twi and Akan are 0 apart, so the distance alone does not decide.
    return min(
        same,
        key=lambda code: (
            tag_distance(wanted, tag := _standard_tag(code)),
            _without_country(tag) != _without_country(wanted),
        ),
    )


def _same_language(tag: str, other: str) -> bool:
    return _script(tag) == _script(other) and (
        tag_distance(_without_country(tag), _without_country(other)) <= SAME_LANGUAGE
    )


def _without_country(tag: str) -> Language:
    return Language.make(language=Language.get(tag).language)


def _standard_tag(code: str) -> str:
    tag = standardize_language_code(code)
    return STANDARD_TAGS.get(tag, tag)


def _script(tag: str) -> str | None:
    return Language.get(tag).maximize().script
