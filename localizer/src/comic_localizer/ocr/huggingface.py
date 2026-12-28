import numpy as np
import torch
from transformers import pipeline
from comic_localizer.core.plugin import (
    OCR,
    OcrResult,
)
from comic_localizer.utils import cv2_to_pil, get_default_torch_device
import asyncio


class HuggingFaceOCR(OCR):
    """Ocr using hugging face models"""

    def __init__(
        self,
        model_url: str,
        output_language: str = "ja",
        device: torch.device = get_default_torch_device(),
        trust_remote_code=False,
    ) -> None:
        super().__init__()
        self.pipeline = pipeline(
            "image-to-text",
            model=model_url,
            device=device,
            trust_remote_code=trust_remote_code,
        )
        self.output_language = output_language

    def extract_with_model(self, batch: list[np.ndarray]):
        result = self.pipeline([cv2_to_pil(x) for x in batch])
        # should explore using more than just the first element in the future
        return [
            OcrResult(text=x[0]["generated_text"], language=self.output_language)
            for x in result
        ]

    async def extract(self, batch: list[np.ndarray]):
        return await asyncio.to_thread(self.extract_with_model, batch)
