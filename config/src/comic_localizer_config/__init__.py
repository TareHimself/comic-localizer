from comic_localizer_config.builtin import add_builtin
from comic_localizer_config.errors import ConfigError
from comic_localizer_config.installed import add_installed
from comic_localizer_config.options import (
    Choice,
    Decimal,
    Device,
    Integer,
    Language,
    Option,
    Text,
    Toggle,
)
from comic_localizer_config.pipeline_file import load_pipeline, read_stages
from comic_localizer_config.registry import Entry, Registry

__all__ = [
    "Choice",
    "ConfigError",
    "Decimal",
    "Device",
    "Entry",
    "Integer",
    "Language",
    "Option",
    "Registry",
    "Text",
    "Toggle",
    "default_registry",
    "load_pipeline",
    "read_stages",
]


def default_registry() -> Registry:
    """The plugins of comic-localizer and of every installed plugin package"""
    registry = Registry()
    add_builtin(registry)
    add_installed(registry)
    return registry
