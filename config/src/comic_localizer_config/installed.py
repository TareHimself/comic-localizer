from importlib.metadata import entry_points
from traceback import extract_tb

from comic_localizer_config.errors import ConfigError
from comic_localizer_config.registry import Registry

GROUP = "comic_localizer.plugins"


def add_installed(registry: Registry) -> None:
    """Calls the function that each installed plugin package announces"""
    for point in sorted(entry_points(group=GROUP), key=lambda point: point.name):
        try:
            point.load()(registry)
        except Exception as error:
            package = point.dist.name if point.dist else point.name
            place = extract_tb(error.__traceback__)[-1]
            raise ConfigError(
                f"The plugin package {package} could not be added. Repair or uninstall "
                f"it. {type(error).__name__} in {place.filename}:{place.lineno}: {error}"
            ) from error
