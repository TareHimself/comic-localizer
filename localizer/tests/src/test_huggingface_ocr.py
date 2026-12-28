"""HuggingFaceOCR reads what transformers 4.57.3's image-to-text pipeline read."""

import asyncio

import numpy as np
import pytest
import tiny_models
import torch
from comic_localizer.ocr.huggingface import HuggingFaceOCR
from test_manga_ocr import save_model_that_reads

WHITE = np.full((32, 32, 3), 255, np.uint8)
HALF_BLACK = np.concatenate([np.zeros((16, 32, 3), np.uint8), WHITE[:16]])
GRAYSCALE = np.full((40, 20), 90, np.uint8)


def read(folder, batch):
    ocr = HuggingFaceOCR(str(folder), device=torch.device("cpu"))
    return asyncio.run(ocr.extract(batch))


@pytest.mark.parametrize(
    ("save_model", "texts"),
    [
        (
            tiny_models.save_japanese_reader,
            ["", "時 時 時 時 時 時 時 時 時 時", "時 時 時 時 時 時 時 時 時 時 時"],
        ),
        (tiny_models.save_roberta_reader, [" b b b b b b", " b", ""]),
    ],
)
def test_it_reads_a_batch(save_model, texts, tmp_path):
    save_model(tmp_path)

    results = read(tmp_path, [WHITE, HALF_BLACK, GRAYSCALE])

    assert [x.text for x in results] == texts
    assert {x.language for x in results} == {"ja"}


def test_a_model_without_a_maximum_length_stops_after_256_tokens(tmp_path):
    save_model_that_reads("時", tmp_path)

    [result] = read(tmp_path, [WHITE])

    assert result.text.split() == ["時"] * 256
