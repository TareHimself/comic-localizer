import numpy as np
from comic_localizer.core.plugin import (
    OCR,
    OcrResult,
)
from comic_localizer.utils import get_default_language


class DebugOCR(OCR):
    """Outputs the specified text"""

    def __init__(self, text="", language=get_default_language()) -> None:
        super().__init__()
        self.to_write = text
        self.language = language

    async def extract(self, batch: list[np.ndarray]):
        return [OcrResult(text=self.to_write, language=self.language) for _ in batch]
