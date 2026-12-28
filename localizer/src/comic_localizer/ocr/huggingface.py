import asyncio
from typing import Any

import numpy as np
import torch
import transformers
from comic_localizer.core.plugin import (
    OCR,
    OcrResult,
)
from comic_localizer.generation import length_limit
from comic_localizer.utils import cv2_to_pil, get_default_torch_device
from transformers import (
    AutoImageProcessor,
    AutoModelForImageTextToText,
    AutoTokenizer,
)
from transformers.models.auto.tokenization_auto import (
    get_tokenizer_config,  # pyright: ignore[reportUnknownVariableType]
)


def _load_tokenizer(model_url: str, model_type: str, trust_remote_code: bool) -> Any:
    # For this type AutoTokenizer ignores the class named in the model files.
    if model_type == "vision-encoder-decoder":
        named_class = get_tokenizer_config(model_url).get("tokenizer_class") or ""
        if hasattr(transformers, named_class):
            return getattr(transformers, named_class).from_pretrained(model_url)
    return AutoTokenizer.from_pretrained(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        model_url, trust_remote_code=trust_remote_code
    )


class HuggingFaceOCR(OCR):
    """Ocr using hugging face models that need only an image, without a prompt"""

    def __init__(
        self,
        model_url: str,
        output_language: str = "ja",
        device: torch.device = get_default_torch_device(),
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__()
        self.image_processor: Any = AutoImageProcessor.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
            model_url, trust_remote_code=trust_remote_code
        )
        self.model: Any = AutoModelForImageTextToText.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
            model_url, trust_remote_code=trust_remote_code
        )
        self.model.to(device)
        self.tokenizer = _load_tokenizer(
            model_url, self.model.config.model_type, trust_remote_code
        )
        self.output_language = output_language

    def _read(self, image: np.ndarray) -> str:
        inputs = self.image_processor(
            images=cv2_to_pil(image).convert("RGB"), return_tensors="pt"
        ).to(self.model.device, self.model.dtype)
        [tokens] = self.model.generate(
            **inputs, **length_limit(self.model.generation_config.max_length)
        )
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def extract_with_model(self, batch: list[np.ndarray]):
        with torch.inference_mode():
            return [
                OcrResult(text=self._read(image), language=self.output_language)
                for image in batch
            ]

    async def extract(self, batch: list[np.ndarray]):
        return await asyncio.to_thread(self.extract_with_model, batch)
