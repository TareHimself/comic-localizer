"""MangaOCR loads a model whose files are laid out like kha-white/manga-ocr-base."""

import asyncio
import json

import numpy as np
import torch
from comic_localizer.ocr.manga_ocr import MangaOCR
from transformers import (
    BertConfig,
    VisionEncoderDecoderConfig,
    VisionEncoderDecoderModel,
    ViTConfig,
    ViTImageProcessor,
)

VOCABULARY = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "時", "間"]
TOKENIZER = {
    "tokenizer_class": "BertJapaneseTokenizer",
    "do_lower_case": False,
    "word_tokenizer_type": "mecab",
    "subword_tokenizer_type": "character",
    "mecab_kwargs": {"mecab_dic": "unidic_lite"},
}
SMALL = {
    "hidden_size": 16,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "intermediate_size": 16,
}


def save_model_that_reads(character, folder):
    config = VisionEncoderDecoderConfig.from_encoder_decoder_configs(
        ViTConfig(image_size=32, patch_size=16, **SMALL),
        BertConfig(vocab_size=len(VOCABULARY), **SMALL),
    )
    config.decoder_start_token_id = VOCABULARY.index("[CLS]")
    config.pad_token_id = VOCABULARY.index("[PAD]")
    config.eos_token_id = VOCABULARY.index("[SEP]")
    model = VisionEncoderDecoderModel(config)
    with torch.no_grad():
        model.decoder.cls.predictions.bias[VOCABULARY.index(character)] = 1000
    model.save_pretrained(folder)
    ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(folder)
    (folder / "vocab.txt").write_text("\n".join(VOCABULARY), encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps(TOKENIZER))


def test_it_loads_the_model_and_reads_text(tmp_path):
    save_model_that_reads("時", tmp_path)
    ocr = MangaOCR(str(tmp_path), device=torch.device("cpu"))

    [result] = asyncio.run(ocr.extract([np.full((40, 20, 3), 255, np.uint8)]))

    assert set(result.text) == {"時"}
    assert result.language == "ja"
