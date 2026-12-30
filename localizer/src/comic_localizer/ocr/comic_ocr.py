import asyncio
import json
import re
from itertools import batched
from pathlib import Path
from typing import Any, cast

import langcodes
import numpy as np
import torch
from comic_localizer.core.plugin import OCR, OcrResult
from comic_localizer.ocr.comic_picture import fit_on_square
from comic_localizer.utils import get_default_torch_device
from transformers import (
    AutoTokenizer,
    LogitsProcessor,
    PretrainedConfig,
    VisionEncoderDecoderModel,
)
from transformers.utils.hub import (
    cached_file,  # pyright: ignore[reportUnknownVariableType]
)

PUBLISHED_REPO = "TareHimself/comic-ocr"
PUBLISHED_REVISION = "v1"
NEWEST = "main"
CROPS_AT_ONCE = 32
LANGUAGE_TOKEN = re.compile(r"<([a-z]{2,3}(?:-\w+)*)>")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_SPREAD = (0.229, 0.224, 0.225)


class ComicOcrModelError(ValueError):
    pass


class _LanguageFirst(LogitsProcessor):
    """After the start sign, the model may only write one of its languages."""

    def __init__(self, languages: list[int]) -> None:
        self.languages = languages

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if input_ids.shape[1] > 1:
            return scores
        allowed = torch.full_like(scores, -torch.inf)
        allowed[:, self.languages] = scores[:, self.languages]
        return allowed


class ComicOCR(OCR):
    """Reads Japanese, English, Spanish, Korean and Chinese, and says which one it is"""

    def __init__(
        self,
        model_path: str = "",
        device: torch.device | None = None,
        repo: str = PUBLISHED_REPO,
        revision: str = PUBLISHED_REVISION,
    ) -> None:
        super().__init__()
        self.device = device or get_default_torch_device()
        folder = model_path.strip()
        self.model, self.tokenizer = (
            _load_folder(folder) if folder else _load_published(repo, revision.strip())
        )
        self.model.to(self.device)

    def predict(self, batch: list[np.ndarray]) -> list[OcrResult]:
        with torch.inference_mode():
            return [
                result
                for crops in batched(batch, CROPS_AT_ONCE)
                for result in self._read(crops)
            ]

    def _read(self, crops: tuple[np.ndarray, ...]) -> list[OcrResult]:
        side = self.model.config.encoder.image_size
        languages = self.tokenizer.extra_special_tokens
        squares = np.stack([fit_on_square(crop, side) for crop in crops])
        seen = self.model.encoder(self._normalized(squares))
        written = self.model.generate(
            encoder_outputs=seen,
            attention_mask=torch.ones(
                seen.last_hidden_state.shape[:2], device=self.device
            ),
            decoder_attention_mask=torch.ones((len(crops), 1), device=self.device),
            max_length=self.model.config.decoder.max_position_embeddings + 1,
            logits_processor=[
                _LanguageFirst(self.tokenizer.convert_tokens_to_ids(languages))
            ],
        )
        return [
            OcrResult(
                text=self.tokenizer.decode(tokens[2:], skip_special_tokens=True),
                language=self.tokenizer.convert_ids_to_tokens(int(tokens[1])).strip(
                    "<>"
                ),
            )
            for tokens in written.cpu()
        ]

    def _normalized(self, squares: np.ndarray) -> torch.Tensor:
        pictures = torch.as_tensor(squares, device=self.device).permute(0, 3, 1, 2)
        mean, spread = (
            torch.tensor(values, device=self.device)[:, None, None]
            for values in (IMAGENET_MEAN, IMAGENET_SPREAD)
        )
        return (pictures / 255 - mean) / spread

    async def extract(self, batch: list[np.ndarray]) -> list[OcrResult]:
        return await asyncio.to_thread(self.predict, batch)


def _load_folder(folder: str) -> tuple[Any, Any]:
    if not Path(folder).is_dir():
        raise ComicOcrModelError(f"There is no model folder at {folder}")
    return _load(folder, NEWEST, folder)


def _load_published(repo: str, revision: str) -> tuple[Any, Any]:
    version = f"version {revision}" if revision else "the newest version"
    return _load(repo, revision or NEWEST, f'"{repo}", {version}')


def _load(source: str, revision: str, name: str) -> tuple[Any, Any]:
    try:
        is_comic_ocr = _is_comic_ocr(source, revision)
    except Exception as error:
        raise _not_loaded(name, error) from error
    if not is_comic_ocr:
        raise ComicOcrModelError(
            f"{name} is not a comic OCR model. ARCHITECTURE.md says what one needs"
        )
    try:
        return _load_parts(source, revision)
    except Exception as error:
        raise _not_loaded(name, error) from error


def _is_comic_ocr(source: str, revision: str) -> bool:
    model, _ = PretrainedConfig.get_config_dict(  # pyright: ignore[reportUnknownMemberType]
        source, revision=revision
    )
    if model.get("model_type") != "vision-encoder-decoder":
        return False
    file = cached_file(source, "tokenizer_config.json", revision=revision)
    letters: Any = json.loads(Path(str(file)).read_text("utf-8"))
    tokens = letters.get("extra_special_tokens")
    return (
        isinstance(model["encoder"].get("image_size"), int)
        and isinstance(tokens, list)
        and tokens != []
        and all(_is_language(token) for token in cast("list[str]", tokens))
    )


def _is_language(token: str) -> bool:
    found = LANGUAGE_TOKEN.fullmatch(token)
    return found is not None and langcodes.tag_is_valid(found[1])


def _load_parts(source: str, revision: str) -> tuple[Any, Any]:
    tokenizer: Any = cast(
        "Any",
        AutoTokenizer.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
            source, revision=revision
        ),
    )
    model, report = cast(
        "tuple[Any, dict[str, Any]]",
        VisionEncoderDecoderModel.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
            source, revision=revision, output_loading_info=True
        ),
    )
    if report["missing_keys"]:
        raise ValueError(f"{len(report['missing_keys'])} weights are missing")
    if len(tokenizer) > model.config.decoder.vocab_size:
        raise ValueError("the tokenizer has more letters than the model")
    return model, tokenizer


def _not_loaded(name: str, error: Exception) -> ComicOcrModelError:
    reason = f"{type(error).__name__}: {error}"
    return ComicOcrModelError(
        f"The OCR model could not be loaded from {name}: {reason}"
    )
