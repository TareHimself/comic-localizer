from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from comic_localizer_config.errors import ConfigError
from comic_localizer_config.options import Option, is_blank

LEFT_OUT = "Default"
"""The class name that leaves a stage out of the pipeline"""


@dataclass(frozen=True)
class Entry:
    name: str
    label: str
    cls: type
    options: tuple[Option, ...]
    build: Callable[..., Any]

    def values(self, given: Mapping[str, Any]) -> dict[str, Any]:
        """The value of every option: the given one or its default, not read yet"""
        names = [option.name for option in self.options]
        unknown = [str(name) for name in given if name not in names]
        if unknown:
            raise ConfigError(
                f"{self.name} has no option {', '.join(unknown)}. "
                f"It has: {', '.join(names) or 'none'}"
            )
        return {
            option.name: given.get(option.name, option.shown_default)
            for option in self.options
        }

    def form_values(self, given: Mapping[str, Any]) -> dict[str, Any]:
        """The value of every option as a form shows it"""
        values = self.values(given)
        return {
            option.name: self._read(option, option.form_value, values[option.name])
            for option in self.options
        }

    def create(self, given: Mapping[str, Any]) -> Any:
        values = self.values(given)
        return self.build(
            **{
                option.name: self._argument(option, values[option.name])
                for option in self.options
            }
        )

    def _argument(self, option: Option, value: Any) -> Any:
        if option.is_needed and is_blank(value):
            raise ConfigError(f"{self.name} needs {option.name}")
        return self._read(option, option.argument_from, value)

    def _read(self, option: Option, read: Callable[[Any], Any], value: Any) -> Any:
        try:
            return read(value)
        except ValueError as error:
            raise ConfigError(f"{self.name}: {option.name} {error}") from error


class Registry:
    """Builds objects from a class name and options, as they stand in YAML."""

    def __init__(self) -> None:
        self._entries: dict[str, Entry] = {}

    def add(
        self,
        cls: type,
        options: Sequence[Option] = (),
        *,
        name: str | None = None,
        label: str | None = None,
        build: Callable[..., Any] | None = None,
    ) -> None:
        name = name or cls.__name__
        if name == LEFT_OUT:
            raise ConfigError(f'"{LEFT_OUT}" is taken: it leaves a stage out')
        if name in self._entries:
            taken_by = self._entries[name].cls
            raise ConfigError(
                f'"{name}" is already in the registry, for '
                f"{taken_by.__module__}.{taken_by.__qualname__}"
            )
        option_names = [option.name for option in options]
        if len(set(option_names)) < len(option_names):
            raise ConfigError(f"{name} has two options with the same name")
        self._entries[name] = Entry(
            name, label or name, cls, tuple(options), build or cls
        )

    def entry(self, name: str) -> Entry:
        if name not in self._entries:
            raise ConfigError(
                f'There is nothing named "{name}". '
                f"Use one of: {', '.join(sorted(self._entries)) or 'none'}"
            )
        return self._entries[name]

    def subclasses_of(self, base: type) -> list[Entry]:
        return [e for e in self._entries.values() if issubclass(e.cls, base)]

    def build(self, spec: Mapping[str, Any]) -> Any:
        """`spec` is like {"class": "MyDetector", "args": {"size": 3}}"""
        return self.entry(spec["class"]).create(spec.get("args") or {})
