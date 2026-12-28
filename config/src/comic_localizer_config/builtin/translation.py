from comic_localizer.translation.ctranslate import CTranslateTranslator
from comic_localizer.translation.debug import DebugTranslator
from comic_localizer.translation.deepl import DeepLTranslator
from comic_localizer.translation.huggingface import HuggingFaceTranslator
from comic_localizer.translation.openai import OpenAiTranslator
from comic_localizer.translation.pipe import PipeTranslator

from comic_localizer_config.builtin.openai_models import openai_model
from comic_localizer_config.options import Device, Language, Option, Text
from comic_localizer_config.registry import Registry


def add_translators(registry: Registry) -> None:
    registry.add(
        DebugTranslator,
        label="Custom Text",
        options=[
            Text("text", "Debug Text", "What to write", ""),
            Language("language", "Output Language", "The language the output text is"),
        ],
    )
    registry.add(
        CTranslateTranslator,
        label="CTranslate2",
        options=[
            Text(
                "model_url",
                "Model",
                "The Hugging Face repo id (or local path) of a CTranslate2-converted "
                "translation model",
                "gaudi/opus-mt-ja-en-ctranslate2",
            ),
            *_local_model_options(),
        ],
    )
    registry.add(
        DeepLTranslator,
        label="DeepL",
        options=[
            Text("auth_key", "Auth Token", "DeepL Api Auth Key"),
            Language(
                "language",
                "Target Language",
                "The language to translate to (confirm support here "
                "https://developers.deepl.com/docs/getting-started/supported-languages)",
            ),
        ],
    )
    registry.add(
        HuggingFaceTranslator,
        label="Hugging Face",
        options=[
            Text(
                "model_url",
                "Model",
                "The Hugging Face translation model to use",
                "Helsinki-NLP/opus-mt-ja-en",
            ),
            *_local_model_options(),
        ],
    )
    registry.add(
        OpenAiTranslator,
        label="Open AI",
        options=[
            Text("api_key", "API Key", "Your api Key"),
            Language("language", "Target Language", "The language to translate to"),
            openai_model(OpenAiTranslator.MODELS),
        ],
    )
    registry.add(PipeTranslator, label="Pipe")


def _local_model_options() -> list[Option]:
    return [
        Language(
            "input_language",
            "Input Language",
            "The language to translate from. The model has to know it",
            "ja",
        ),
        Language(
            "output_language",
            "Output Language",
            "The language to translate to. The model has to know it",
        ),
        Device("device", "Device"),
    ]
