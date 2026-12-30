"""A tiny model whose files are laid out like TareHimself/comic-ocr."""

import torch
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    Dinov2Config,
    GPT2Config,
    PreTrainedTokenizerFast,
    VisionEncoderDecoderConfig,
    VisionEncoderDecoderModel,
)

END, START = "<end>", "<start>"
LANGUAGES = ["<ja>", "<en>", "<es>", "<ko>", "<zh>"]
VOCABULARY = [END, START, *LANGUAGES, *"abcdefghijklmnopqrstuvwxyz ,!?時間안녕你好"]
LONGEST = 12


def save_reader_of_colors(folder):
    """Made-up weights: what it writes depends on the picture."""
    torch.manual_seed(5)
    model = _small_model()
    with torch.no_grad():
        for weight in model.parameters():
            if weight.dim() > 1:
                weight.normal_()
    _save(model, folder)


def save_reader_that_writes(folder, *wanted):
    """Whatever the picture is, the likeliest tokens are the wanted ones."""
    model = _small_model()
    decoder = model.decoder
    with torch.no_grad():
        for name, weight in decoder.named_parameters():
            if "ln_f" not in name:
                weight.zero_()
        decoder.lm_head.weight.copy_(torch.eye(len(VOCABULARY)))
        for place, token in enumerate([*wanted, END]):
            decoder.transformer.wpe.weight[place, VOCABULARY.index(token)] = 1
    _save(model, folder)


def _small_model():
    decoder = GPT2Config(
        vocab_size=len(VOCABULARY),
        n_positions=LONGEST,
        n_embd=len(VOCABULARY),
        n_layer=1,
        n_head=1,
        add_cross_attention=True,
        is_decoder=True,
        tie_word_embeddings=False,
    )
    encoder = Dinov2Config(
        image_size=28,
        patch_size=14,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        mlp_ratio=1,
    )
    config = VisionEncoderDecoderConfig.from_encoder_decoder_configs(encoder, decoder)
    config.decoder_start_token_id = VOCABULARY.index(START)
    config.eos_token_id = config.pad_token_id = VOCABULARY.index(END)
    return VisionEncoderDecoderModel(config)


def _save(model, folder):
    model.generation_config.max_length = LONGEST
    model.save_pretrained(folder)
    letters = Tokenizer(
        models.WordLevel({token: at for at, token in enumerate(VOCABULARY)}, END)
    )
    letters.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    letters.decoder = decoders.Fuse()
    PreTrainedTokenizerFast(
        tokenizer_object=letters,
        bos_token=START,
        eos_token=END,
        pad_token=END,
        extra_special_tokens=LANGUAGES,
    ).save_pretrained(folder)
