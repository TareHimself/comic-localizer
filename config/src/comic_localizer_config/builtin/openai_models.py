from collections.abc import Sequence

from comic_localizer_config.options import Choice


def openai_model(models: Sequence[tuple[str, str]]) -> Choice:
    """`models` are pairs of a label and a model name, the default first"""
    return Choice(
        "model", "Model", "The model to use", default=models[0][1], choices=models
    )
