"""Local translators name languages the way the loaded model does."""

import asyncio
from types import SimpleNamespace

import ctranslate2
import pytest
import tiny_models
import torch
from comic_localizer.core.plugin import OcrResult
from comic_localizer.translation import ctranslate as ctranslate_module
from comic_localizer.translation.ctranslate import CTranslateTranslator
from comic_localizer.translation.huggingface import HuggingFaceTranslator
from comic_localizer.translation.model_language import (
    find_language,
    known_languages,
)
from comic_localizer.utils import standardize_language_code
from langcodes import Language, tag_distance
from transformers import AutoTokenizer

# The distance between its two codes, no and nb. Other pairs are at least 5 apart.
NORWEGIAN = 1
CPU = torch.device("cpu")
MODELS = {
    "nllb": tiny_models.save_nllb,
    "mbart50": tiny_models.save_mbart50,
    "m2m100": tiny_models.save_m2m100,
}
# The tokens that stand for Japanese and English.
JAPANESE_AND_ENGLISH = [
    ("nllb", "jpn_Jpan", "eng_Latn"),
    ("mbart50", "ja_XX", "en_XX"),
    ("m2m100", "__ja__", "__en__"),
]


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    folders = {name: tmp_path_factory.mktemp(name) for name in MODELS}
    for name, save in MODELS.items():
        save(folders[name])
    return folders


@pytest.fixture(scope="module")
def languages(folders):
    return {
        name: known_languages(AutoTokenizer.from_pretrained(folder))
        for name, folder in folders.items()
    }


class RecordingEngine:
    """Stands in for ctranslate2, which cannot convert every tiny model."""

    def __init__(self, folder, device):
        pass

    def translate_batch(self, sources, target_prefix):
        self.sources, self.target_prefix = sources, target_prefix
        return [
            SimpleNamespace(hypotheses=[[*prefix, "</s>"]]) for prefix in target_prefix
        ]


def tokens_given_to_the_model(translator, monkeypatch):
    given = {}
    generate = translator.model.generate

    def record(**arguments):
        given.update(arguments)
        return generate(**arguments)

    monkeypatch.setattr(translator.model, "generate", record)
    translator.predict([OcrResult("時間", "ja")])
    name = translator.tokenizer.convert_ids_to_tokens
    return name(given["input_ids"][0].tolist()), name(given["forced_bos_token_id"])


@pytest.mark.parametrize(("name", "japanese", "english"), JAPANESE_AND_ENGLISH)
def test_the_model_gets_its_own_codes(folders, monkeypatch, name, japanese, english):
    translator = HuggingFaceTranslator(str(folders[name]), "ja", "en", CPU)
    source, target = tokens_given_to_the_model(translator, monkeypatch)
    assert source[0] == japanese
    assert target == english


@pytest.mark.parametrize(("name", "japanese", "english"), JAPANESE_AND_ENGLISH)
def test_a_converted_model_gets_its_own_codes(
    folders, monkeypatch, name, japanese, english
):
    monkeypatch.setattr(ctranslate_module.ctranslate2, "Translator", RecordingEngine)
    translator = CTranslateTranslator(str(folders[name]), "ja", "en", CPU)

    texts = translator.predict([OcrResult("時間", "ja")])

    assert translator.translator.sources[0][0] == japanese
    assert translator.translator.target_prefix == [[english]]
    assert texts == [""]


def test_a_really_converted_model_translates_like_the_original(folders, tmp_path):
    folder = folders["nllb"]
    tokenizer = ["tokenizer.json", "tokenizer_config.json", "sentencepiece.bpe.model"]
    converter = ctranslate2.converters.TransformersConverter(
        str(folder), copy_files=tokenizer
    )
    converted = converter.convert(str(tmp_path / "converted"))
    line = [OcrResult("時間", "ja")]

    texts = CTranslateTranslator(converted, "ja", "fr", CPU).predict(line)

    assert texts == HuggingFaceTranslator(str(folder), "ja", "fr", CPU).predict(line)


@pytest.mark.parametrize(("name", "_", "english"), JAPANESE_AND_ENGLISH)
def test_the_default_output_language_works(folders, monkeypatch, name, _, english):
    translator = HuggingFaceTranslator(str(folders[name]), device=CPU)
    assert translator.output_language == "en-US"
    assert tokens_given_to_the_model(translator, monkeypatch)[1] == english


@pytest.mark.parametrize("name", MODELS)
def test_every_language_of_a_model_gives_itself(languages, name):
    codes = languages[name]
    assert len(codes) == {"nllb": 202, "mbart50": 52, "m2m100": 100}[name]
    assert [find_language("x", code, codes) for code in codes] == codes
    from_a_config = [standardize_language_code(code) for code in codes]
    assert [find_language("x", tag, codes) for tag in from_a_config] == codes


@pytest.mark.parametrize(
    ("name", "language", "code"),
    [
        ("nllb", "ko", "kor_Hang"),
        ("nllb", "ps", "pbt_Arab"),
        ("nllb", "no", "nob_Latn"),
        ("nllb", "ar", "arb_Arab"),
        ("nllb", "pt-BR", "por_Latn"),
        ("nllb", "twi", "twi_Latn"),
        ("nllb", "ak", "aka_Latn"),
        ("nllb", "Japanese", "jpn_Jpan"),
        ("mbart50", "sw", "sw_KE"),
        ("m2m100", "nb", "no"),
        ("m2m100", "fil", "tl"),
    ],
)
def test_common_names_find_the_code(languages, name, language, code):
    assert find_language("x", language, languages[name]) == code


@pytest.mark.parametrize(
    ("name", "language"),
    [
        ("mbart50", "ca"),
        ("mbart50", "bs"),
        ("mbart50", "da"),
        ("m2m100", "nn"),
        ("m2m100", "ku"),
        ("nllb", "sr-Latn"),
        ("nllb", "tlh"),
    ],
)
def test_a_similar_language_is_not_used_instead(languages, name, language):
    with pytest.raises(ValueError, match=f"does not know {language}"):
        find_language("x", language, languages[name])


COUNTRIES = ["BA", "HR", "RS", "DE", "AT", "NO", "ES", "BR", "IN", "PK", "TW", "US"]


@pytest.mark.parametrize("name", MODELS)
def test_a_country_never_turns_a_language_into_another(languages, name):
    codes = languages[name]
    turned = []
    for language in {Language.get(code).language for code in languages["nllb"]}:
        for country in COUNTRIES:
            try:
                found = find_language("x", f"{language}-{country}", codes)
            except ValueError:
                continue
            if tag_distance(language, Language.get(found).language) > NORWEGIAN:
                turned.append((language, country, found))
    assert turned == []


@pytest.mark.parametrize(
    ("name", "language", "code"),
    [
        ("nllb", "hr-BA", "hrv_Latn"),
        ("nllb", "bs-HR", "bos_Latn"),
        ("m2m100", "hr-BA", "hr"),
        ("m2m100", "lb-DE", "lb"),
        ("nllb", "nb-SE", "nob_Latn"),
        ("nllb", "fr-CA", "fra_Latn"),
    ],
)
def test_a_country_may_differ(languages, name, language, code):
    assert find_language("x", language, languages[name]) == code


def test_a_model_whose_tokenizer_names_a_fixed_pair_takes_any_setting(tmp_path):
    tiny_models.save_fsmt(tmp_path)
    line = [OcrResult("ab a", "en")]
    texts = [
        HuggingFaceTranslator(str(tmp_path), source, target, CPU).predict(line)
        for source, target in (("en", "de"), ("ja", "en-US"))
    ]
    assert texts[0] == texts[1]


def test_other_special_tokens_are_not_taken_for_languages(folders, tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(folders["nllb"])
    expected = known_languages(tokenizer)
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                *expected,
                "<sep2>",
                "__mt__",
                "[NAME]",
                "<2en>",
                "madeupword1",
                "»",
            ]
        }
    )
    assert "<sep2>" in tokenizer.all_special_tokens
    codes = known_languages(tokenizer)
    assert codes == expected
    assert find_language("x", "en", codes) == "eng_Latn"
    with pytest.raises(ValueError, match=r"^x: the model does not know tlh"):
        find_language("x", "tlh", codes)


@pytest.mark.parametrize("translator", [HuggingFaceTranslator, CTranslateTranslator])
@pytest.mark.parametrize("setting", ["input_language", "output_language"])
def test_an_unknown_language_stops_before_the_weights_load(
    tmp_path, translator, setting
):
    tiny_models.save_mbart50(tmp_path)
    (tmp_path / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="does not know ca") as shown:
        translator(str(tmp_path), device=CPU, **{setting: "ca"})
    assert str(shown.value).startswith(f"{setting}: ")
    assert "ar_AR, cs_CZ, de_DE, en_XX" in str(shown.value)


def test_both_kinds_of_chinese_are_told_apart(languages):
    nllb = languages["nllb"]
    for simplified in ("zh", "zh-CN", "zh-Hans", "zh-SG"):
        assert find_language("x", simplified, nllb) == "zho_Hans"
        assert find_language("x", simplified, languages["mbart50"]) == "zh_CN"
    for traditional in ("zh-TW", "zh-Hant", "zh-HK"):
        assert find_language("x", traditional, nllb) == "zho_Hant"
        for name in ("mbart50", "m2m100"):
            with pytest.raises(ValueError, match="does not know zh-"):
                find_language("x", traditional, languages[name])


def test_a_model_for_one_language_pair_takes_any_setting(tmp_path):
    tiny_models.save_marian(tmp_path)
    line = [OcrResult("時間がない", "ja")]
    for source, target in (("ja", "en"), ("fr", "zh-TW")):
        translator = HuggingFaceTranslator(str(tmp_path), source, target, CPU)
        assert translator.predict(line) == ["wgogogowgogogogogo"]


@pytest.mark.parametrize(
    ("language", "carried"), [("ar", "ar"), ("zh-TW", "zh-TW"), ("Japanese", "ja")]
)
def test_the_result_carries_the_language_of_the_setting(folders, language, carried):
    translator = HuggingFaceTranslator(str(folders["nllb"]), "en", language, CPU)
    [result] = asyncio.run(translator.translate([OcrResult("time", "en")]))
    assert result.language == carried
