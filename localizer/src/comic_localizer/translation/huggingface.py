import asyncio
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from comic_localizer.core.plugin import (
    OcrResult,
    Translator,
    TranslatorResult,
)
from comic_localizer.generation import length_limit
from comic_localizer.utils import (
    get_default_language,
    get_default_torch_device,
    standardize_language_code,
)


class HuggingFaceTranslator(Translator):
    """Translates using hugging face models"""

    def __init__(
        self,
        model_url: str = "Helsinki-NLP/opus-mt-ja-en",
        input_language: str = "ja",
        output_language: str = get_default_language(),
        device: torch.device = get_default_torch_device(),
    ) -> None:
        super().__init__()
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model_url)  # pyright: ignore[reportUnknownMemberType]
        self.model: Any = AutoModelForSeq2SeqLM.from_pretrained(model_url).to(device)  # pyright: ignore[reportUnknownMemberType]
        self.input_language = input_language
        self.output_language = standardize_language_code(output_language)

    def _tokenize(self, text: str) -> Any:
        # Only tokenizers of multilingual models (mBART, M2M100, NLLB) have this.
        if hasattr(self.tokenizer, "_build_translation_inputs"):
            return self.tokenizer._build_translation_inputs(
                text,
                return_tensors="pt",
                src_lang=self.input_language,
                tgt_lang=self.output_language,
            )
        return self.tokenizer(text, return_tensors="pt")

    def _translate_text(self, text: str) -> str:
        inputs = self._tokenize(text).to(self.model.device)
        inputs.pop("token_type_ids", None)
        [tokens] = self.model.generate(
            **inputs,
            num_beams=4,
            **length_limit(self.model.generation_config.max_length),
        )
        return self.tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def predict(self, batch: list[OcrResult]) -> list[str]:
        with torch.inference_mode():
            return [self._translate_text(x.text) for x in batch]

    async def translate(self, batch: list[OcrResult]):
        texts = await asyncio.to_thread(self.predict, batch)
        return [TranslatorResult(x, language=self.output_language) for x in texts]
