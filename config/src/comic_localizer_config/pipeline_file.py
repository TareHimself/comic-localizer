from pathlib import Path
from typing import Any, cast

import yaml
from comic_localizer.pipelines.image_to_image import STAGES, ImageToImagePipeline

from comic_localizer_config.errors import ConfigError
from comic_localizer_config.registry import LEFT_OUT, Registry

type Spec = dict[str, Any]


def load_pipeline(path: str | Path, registry: Registry) -> ImageToImagePipeline:
    plugins = {stage: registry.build(spec) for stage, spec in read_stages(path).items()}
    try:
        return ImageToImagePipeline(**plugins)
    except TypeError as error:
        raise ConfigError(str(error)) from error


def read_stages(path: str | Path) -> dict[str, Spec]:
    """The class and args of every stage in the file that is not left out"""
    try:
        content = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except UnicodeDecodeError as error:
        raise ConfigError(f"{path} is not saved as UTF-8: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    pipeline = _mapping(_mapping(content).get("pipeline"))
    if not pipeline:
        raise ConfigError(f'{path} needs "pipeline:" with the stages below it')
    unknown = [str(stage) for stage in pipeline if stage not in STAGES]
    if unknown:
        raise ConfigError(
            f"There is no stage {', '.join(unknown)}. Use: {', '.join(STAGES)}"
        )
    specs = {stage: _spec(stage, value) for stage, value in pipeline.items() if value}
    return {stage: spec for stage, spec in specs.items() if spec["class"] != LEFT_OUT}


def _spec(stage: str, value: object) -> Spec:
    spec = _mapping(value)
    if not isinstance(spec.get("class"), str):
        raise ConfigError(f'{stage} needs "class:" with a name')
    if spec.get("args") and not _mapping(spec["args"]):
        raise ConfigError(f'The "args:" of {stage} have to be name: value')
    return spec


def _mapping(value: object) -> dict[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}
