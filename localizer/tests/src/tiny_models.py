"""Tiny models with made-up weights, saved the way real ones are on Hugging Face."""

import json

import numpy as np
import sentencepiece
import torch
from test_manga_ocr import SMALL, TOKENIZER, VOCABULARY
from transformers import (
    BertConfig,
    FSMTConfig,
    FSMTForConditionalGeneration,
    M2M100Config,
    M2M100ForConditionalGeneration,
    MarianConfig,
    MarianMTModel,
    MBart50Tokenizer,
    MBartConfig,
    MBartForConditionalGeneration,
    NllbTokenizer,
    VisionEncoderDecoderConfig,
    VisionEncoderDecoderModel,
    ViTConfig,
    ViTImageProcessor,
)

SENTENCES = [
    "時間がない早く行こう",
    "今日は天気がいいですね",
    "hello world",
    "time to go",
]
SMALL_TRANSLATOR = {
    "d_model": 16,
    "num_hidden_layers": 1,
    "encoder_layers": 1,
    "decoder_layers": 1,
    "encoder_attention_heads": 2,
    "decoder_attention_heads": 2,
    "encoder_ffn_dim": 16,
    "decoder_ffn_dim": 16,
}


def save_with_made_up_weights(model, folder):
    random = np.random.RandomState(3)
    with torch.no_grad():
        for weight in model.parameters():
            if weight.dim() > 1:
                weight.copy_(torch.from_numpy(random.normal(size=weight.shape)))
    model.generation_config.max_length = 12
    model.save_pretrained(folder)


def save_japanese_reader(folder):
    save_reader(folder, VOCABULARY, start="[CLS]", end="[SEP]", padding="[PAD]")
    (folder / "vocab.txt").write_text("\n".join(VOCABULARY), encoding="utf-8")
    write_json(folder / "tokenizer_config.json", TOKENIZER)


def save_roberta_reader(folder):
    """Laid out like microsoft/trocr-base-printed, without a tokenizer.json."""
    vocabulary = ["<s>", "<pad>", "</s>", "<unk>", "a", "b", "c", "Ġa", "Ġb", "ab"]
    save_reader(folder, vocabulary, start="</s>", end="</s>", padding="<pad>")
    write_json(folder / "vocab.json", numbered(vocabulary))
    (folder / "merges.txt").write_text("#version: 0.2\na b\n")
    write_json(
        folder / "tokenizer_config.json", {"tokenizer_class": "RobertaTokenizer"}
    )


def save_reader(folder, vocabulary, start, end, padding):
    config = VisionEncoderDecoderConfig.from_encoder_decoder_configs(
        ViTConfig(image_size=32, patch_size=16, **SMALL),
        BertConfig(vocab_size=len(vocabulary), **SMALL),
    )
    config.decoder_start_token_id = vocabulary.index(start)
    config.eos_token_id = vocabulary.index(end)
    config.pad_token_id = vocabulary.index(padding)
    save_with_made_up_weights(VisionEncoderDecoderModel(config), folder)
    ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(folder)


def save_marian(folder):
    pieces = train_sentencepiece(folder / "source.spm")
    (folder / "target.spm").write_bytes((folder / "source.spm").read_bytes())
    vocabulary = ["</s>", "<unk>", *pieces, "<pad>"]
    write_json(folder / "vocab.json", numbered(vocabulary))
    write_json(
        folder / "tokenizer_config.json", {"source_lang": "ja", "target_lang": "en"}
    )
    padding = len(vocabulary) - 1
    config = MarianConfig(
        vocab_size=len(vocabulary),
        pad_token_id=padding,
        decoder_start_token_id=padding,
        eos_token_id=0,
        forced_eos_token_id=0,
        **SMALL_TRANSLATOR,
    )
    save_with_made_up_weights(MarianMTModel(config), folder)


def save_fsmt(folder):
    """Laid out like facebook/wmt19-en-de."""
    vocabulary = ["<s>", "<pad>", "</s>", "<unk>", "a", "a</w>", "b", "b</w>", "ab</w>"]
    for side in ("src", "tgt"):
        write_json(folder / f"vocab-{side}.json", numbered(vocabulary))
    (folder / "merges.txt").write_text("a b</w> 1\n")
    write_json(
        folder / "tokenizer_config.json",
        {"tokenizer_class": "FSMTTokenizer", "langs": ["en", "de"]},
    )
    config = FSMTConfig(
        langs=["en", "de"],
        src_vocab_size=len(vocabulary),
        tgt_vocab_size=len(vocabulary),
        **SMALL_TRANSLATOR,
    )
    save_with_made_up_weights(FSMTForConditionalGeneration(config), folder)


def save_m2m100(folder):
    pieces = train_sentencepiece(folder / "sentencepiece.bpe.model")
    vocabulary = numbered(["<s>", "<pad>", "</s>", "<unk>", *pieces])
    write_json(folder / "vocab.json", vocabulary)
    write_json(folder / "tokenizer_config.json", {"tokenizer_class": "M2M100Tokenizer"})
    languages_and_spares = 108
    save_multilingual(folder, len(vocabulary) + languages_and_spares)


def save_nllb(folder):
    pieces = train_sentencepiece(folder / "sentencepiece.bpe.model")
    NllbTokenizer.from_pretrained(folder).save_pretrained(folder)
    write_json(folder / "tokenizer_config.json", {"tokenizer_class": "NllbTokenizer"})
    specials_languages_and_mask = 4 + 202 + 1
    save_multilingual(folder, len(pieces) + specials_languages_and_mask)


def save_mbart50(folder):
    pieces = train_sentencepiece(folder / "sentencepiece.bpe.model")
    MBart50Tokenizer.from_pretrained(folder).save_pretrained(folder)
    write_json(
        folder / "tokenizer_config.json", {"tokenizer_class": "MBart50Tokenizer"}
    )
    specials_languages_and_mask = 4 + 52 + 1
    config = MBartConfig(
        vocab_size=len(pieces) + specials_languages_and_mask,
        tokenizer_class="MBart50Tokenizer",
        **SMALL_TRANSLATOR,
    )
    save_with_made_up_weights(MBartForConditionalGeneration(config), folder)


def save_multilingual(folder, vocabulary_size):
    config = M2M100Config(vocab_size=vocabulary_size, **SMALL_TRANSLATOR)
    save_with_made_up_weights(M2M100ForConditionalGeneration(config), folder)


def train_sentencepiece(file):
    """Returns the pieces, without the three special ones."""
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(SENTENCES),
        model_prefix=str(file.with_suffix("")),
        model_type="bpe",
        vocab_size=50,
        hard_vocab_limit=False,
        minloglevel=2,
    )
    trained = file.with_suffix(".model")
    if trained != file:
        trained.rename(file)
    processor = sentencepiece.SentencePieceProcessor(model_file=str(file))
    return [processor.id_to_piece(i) for i in range(3, processor.get_piece_size())]


def numbered(vocabulary):
    return {piece: number for number, piece in enumerate(vocabulary)}


def write_json(file, content):
    file.write_text(json.dumps(content), encoding="utf-8")
