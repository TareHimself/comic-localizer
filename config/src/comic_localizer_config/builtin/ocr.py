from comic_localizer.ocr.comic_ocr import (
    PUBLISHED_REPO,
    PUBLISHED_REVISION,
    ComicOCR,
)
from comic_localizer.ocr.debug import DebugOCR
from comic_localizer.ocr.google_cloud import GoogleCloudOCR
from comic_localizer.ocr.huggingface import HuggingFaceOCR
from comic_localizer.ocr.manga_ocr import MangaOCR
from comic_localizer.ocr.minstral import MinstralOCR
from comic_localizer.ocr.openai import OpenAiOCR

from comic_localizer_config.builtin.openai_models import openai_model
from comic_localizer_config.options import Device, Integer, Language, Text
from comic_localizer_config.registry import Registry


def add_ocrs(registry: Registry) -> None:
    registry.add(
        DebugOCR,
        label="Debug",
        options=[
            Text("text", "Debug Text", "What to output", ""),
            Language("language", "Output Language", "The language the output text is"),
        ],
    )
    registry.add(
        HuggingFaceOCR,
        label="Hugging Face",
        options=[
            Text(
                "model_url",
                "Model",
                "The Hugging Face ocr model to use",
                "TareHimself/manga-ocr-base",
            ),
            Device("device", "Device"),
        ],
    )
    registry.add(
        ComicOCR,
        label="Comic",
        options=[
            Text(
                "model_path",
                "Model Path",
                "Local folder with the model files. Leave blank to download from the "
                "Hub.",
                "",
            ),
            Text(
                "repo",
                "Model Repo",
                "HuggingFace repo id (used when Model Path is blank)",
                PUBLISHED_REPO,
            ),
            Text(
                "revision",
                "Revision",
                "Tag / branch / commit (blank = latest, used when Model Path is blank)",
                PUBLISHED_REVISION,
            ),
            Device("device", "Device"),
        ],
    )
    registry.add(
        MangaOCR, label="Manga (by kha white)", options=[Device("device", "Device")]
    )
    registry.add(
        OpenAiOCR,
        label="Open AI",
        options=[
            Text("api_key", "API Key", "Your api Key"),
            openai_model(OpenAiOCR.MODELS),
        ],
    )
    registry.add(
        MinstralOCR,
        label="Minstral OCR",
        options=[
            Text("api_key", "API Key", "Your api key"),
            Text("model", "Model", "The Minstral model to use", "mistral-ocr-latest"),
        ],
    )
    registry.add(
        GoogleCloudOCR,
        label="Google Cloud OCR",
        options=[
            Text("api_key", "API Key", "Google cloud Vision API key"),
            Integer(
                "bin_size",
                "Composite Size",
                "Target width/height (px) of each packed composite image sent to Vision",
                1536,
            ),
            Integer(
                "padding",
                "Crop Padding",
                "Gap (px) enforced between crops packed into the same composite",
                32,
            ),
            Integer(
                "byte_cap",
                "Composite Byte Cap",
                "Max estimated raw bytes per composite before it's split further",
                7 * 1024 * 1024,
            ),
        ],
    )
