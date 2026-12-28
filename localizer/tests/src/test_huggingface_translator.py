"""HuggingFaceTranslator writes what transformers 4.57.3's translation pipeline wrote."""

import asyncio

import pytest
import tiny_models
import torch
from comic_localizer.core.plugin import OcrResult
from comic_localizer.translation.huggingface import HuggingFaceTranslator

BATCH = ["時間がない", "hello world", "", "今日は time"]


@pytest.mark.parametrize(
    ("save_model", "source", "target", "texts"),
    [
        (
            tiny_models.save_marian,
            "ja",
            "en",
            ["wgogogowgogogogogo", "oggggggggg", "wwwwwwwwww", "w日w日日日日w日w"],
        ),
        (
            tiny_models.save_m2m100,
            "ja",
            "en",
            [
                "__en__" + "__gl__" * 10,
                "__en__" + "__gl__" * 10,
                "__en__" + "__gl__" + "__lv__" * 9,
                "__en__すねががががががががが",
            ],
        ),
        (
            tiny_models.save_m2m100,
            "en",
            "ja",
            [
                "__ja__" + "__ca__" + "__gl__" * 9,
                "__ja__" * 5 + "__ca__" + "__gl__" * 5,
                "__ja__" + "__fa__" * 10,
                "__ja__" + "__fa__" * 10,
            ],
        ),
        (tiny_models.save_nllb, "jpn_Jpan", "en", ["こ", "間すねd", "", ""]),
    ],
)
def test_it_translates_a_batch(save_model, source, target, texts, tmp_path):
    save_model(tmp_path)
    translator = HuggingFaceTranslator(
        str(tmp_path), source, target, torch.device("cpu")
    )

    results = asyncio.run(translator.translate([OcrResult(x, source) for x in BATCH]))

    assert [x.text for x in results] == texts
    assert {x.language for x in results} == {target}
