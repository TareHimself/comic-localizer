import os
import asyncio
from typing import Any

import ctranslate2
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from comic_localizer.core.plugin import (
    Translator,
    TranslatorResult,
    OcrResult,
)
from comic_localizer.translation.model_language import find_language, known_languages
from comic_localizer.utils import (
    get_default_language,
    get_default_torch_device,
    standardize_language_code,
)


class CTranslateTranslator(Translator):
    """Translates using CTranslate2-converted models for fast CPU/GPU inference"""

    def __init__(
        self,
        model_url: str = "gaudi/opus-mt-ja-en-ctranslate2",
        input_language: str = "ja",
        output_language: str = get_default_language(),
        device: torch.device = get_default_torch_device(),
    ) -> None:
        super().__init__()
        model_dir = (
            model_url if os.path.isdir(model_url) else snapshot_download(model_url)
        )
        # ctranslate2 only supports cpu/cuda, unlike the pytorch device picker
        # which can also offer mps.
        ct2_device = "cuda" if device.type == "cuda" else "cpu"
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model_dir)  # pyright: ignore[reportUnknownMemberType]
        self.output_language = standardize_language_code(output_language)
        self._target_prefix_token = None
        codes = known_languages(self.tokenizer)  # pyright: ignore[reportUnknownMemberType]
        if codes is not None:
            self.tokenizer.src_lang = find_language(
                "input_language", input_language, codes
            )
            target = find_language("output_language", output_language, codes)
            self._target_prefix_token = getattr(
                self.tokenizer, "lang_code_to_token", {}
            ).get(target, target)
        self.translator: Any = ctranslate2.Translator(model_dir, device=ct2_device)  # pyright: ignore[reportUnknownMemberType]

    def predict(self, batch: list[OcrResult]):
        sources = [
            self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(x.text))
            for x in batch
        ]

        kwargs = (
            {"target_prefix": [[self._target_prefix_token] for _ in sources]}
            if self._target_prefix_token is not None
            else {}
        )
        results = self.translator.translate_batch(sources, **kwargs)

        texts = []
        for result in results:
            tokens = result.hypotheses[0]
            if tokens[:1] == [self._target_prefix_token]:
                tokens = tokens[1:]
            texts.append(
                self.tokenizer.decode(
                    self.tokenizer.convert_tokens_to_ids(tokens),
                    skip_special_tokens=True,
                )
            )
        return texts

    async def translate(self, batch: list[OcrResult]):
        results = await asyncio.to_thread(self.predict, batch)

        return [
            TranslatorResult(text, language=self.output_language) for text in results
        ]
