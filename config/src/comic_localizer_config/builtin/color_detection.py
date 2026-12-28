from comic_localizer.color_detection.basic import BasicColorDetector
from comic_localizer.color_detection.openai import OpenAiColorDetector

from comic_localizer_config.builtin.openai_models import openai_model
from comic_localizer_config.options import Text
from comic_localizer_config.registry import Registry


def add_color_detectors(registry: Registry) -> None:
    registry.add(BasicColorDetector, label="Basic")
    registry.add(
        OpenAiColorDetector,
        label="Open AI",
        options=[
            Text("api_key", "API Key", "Your api Key"),
            openai_model(OpenAiColorDetector.MODELS),
        ],
    )
