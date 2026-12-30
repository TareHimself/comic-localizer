import pytest
from comic_localizer.color_detection.openai import OpenAiColorDetector
from comic_localizer.ocr.openai import OpenAiOCR
from comic_localizer.translation.openai import OpenAiTranslator


@pytest.mark.parametrize("plugin", [OpenAiColorDetector, OpenAiOCR, OpenAiTranslator])
def test_a_missing_key_is_refused_at_the_start(plugin: type):
    with pytest.raises(ValueError, match=f"{plugin.__name__} needs an OpenAI API key"):
        plugin(api_key="")
