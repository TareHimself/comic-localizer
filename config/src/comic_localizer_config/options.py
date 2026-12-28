from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Any, override

import torch
from comic_localizer.utils import (
    get_available_pytorch_devices,
    get_default_language,
    standardize_language_code,
)


class _Needed(Enum):
    NEEDED = "needed"


NEEDED = _Needed.NEEDED
BLANK = ""

TRUE_WORDS = ("1", "true", "yes", "on")
FALSE_WORDS = ("0", "false", "no", "off")


def is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _shown(value: object) -> str:
    return "blank" if is_blank(value) else f'"{value}"'


@dataclass(frozen=True)
class Option:
    """One argument of a class, as YAML and forms show it. Without a default it is needed.

    `read` turns the given value into the argument. It raises ValueError when it cannot,
    with a message that continues "ClassName: option_name ...".
    """

    name: str
    label: str
    description: str = ""
    default: Any = NEEDED
    read: Callable[[Any], Any] | None = None

    @property
    def is_needed(self) -> bool:
        return self.default is NEEDED

    @property
    def shown_default(self) -> Any:
        return BLANK if self.is_needed else self.default

    def argument_from(self, value: Any) -> Any:
        return self.read_value(value) if self.read is None else self.read(value)

    def read_value(self, value: Any) -> Any:
        return value

    def form_value(self, value: Any) -> Any:
        """The given value as a form field takes it"""
        return value


@dataclass(frozen=True)
class Text(Option):
    @override
    def read_value(self, value: Any) -> str:
        if value is None:
            return BLANK
        if isinstance(value, bool) or not isinstance(value, str | int | float):
            raise ValueError(f"has to be text, not {_shown(value)}. Put it in quotes")
        return str(value)


@dataclass(frozen=True)
class Integer(Option):
    @override
    def read_value(self, value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"has to be a whole number, not {_shown(value)}"
            ) from error

    @override
    def form_value(self, value: Any) -> int | None:
        return None if is_blank(value) else self.read_value(value)


@dataclass(frozen=True)
class Decimal(Option):
    @override
    def read_value(self, value: Any) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"has to be a number, not {_shown(value)}") from error
        if not isfinite(number):
            raise ValueError(f"has to be a number, not {_shown(value)}")
        return number

    @override
    def form_value(self, value: Any) -> float | None:
        return None if is_blank(value) else self.read_value(value)


@dataclass(frozen=True)
class Toggle(Option):
    @override
    def read_value(self, value: Any) -> bool:
        if isinstance(value, bool | int | float):
            return bool(value)
        word = str(value).strip().lower()
        if word not in TRUE_WORDS + FALSE_WORDS:
            raise ValueError(f"has to be true or false, not {_shown(value)}")
        return word in TRUE_WORDS

    @override
    def form_value(self, value: Any) -> bool | None:
        return None if is_blank(value) else self.read_value(value)


@dataclass(frozen=True)
class Choice(Option):
    """Forms offer `choices`, pairs of a label and a value. The class refuses wrong values,
    so a config can name a model that is newer than the list."""

    choices: Sequence[tuple[str, str]] = field(kw_only=True)


@dataclass(frozen=True)
class Language(Option):
    default: Any = field(default_factory=get_default_language)

    @override
    def read_value(self, value: Any) -> str:
        try:
            return standardize_language_code("" if is_blank(value) else str(value))
        except LookupError as error:
            raise ValueError(
                f'has to be a language, such as "en" or "Japanese", not {_shown(value)}'
            ) from error


def _device_choices() -> list[tuple[str, str]]:
    return [(label, name) for name, label in get_available_pytorch_devices()]


def _best_device() -> str:
    names = [name for name, _ in get_available_pytorch_devices()]
    return names[1] if len(names) > 1 else names[0]


@dataclass(frozen=True)
class Device(Choice):
    description: str = "The pytorch device to use"
    default: Any = field(default_factory=_best_device)
    choices: Sequence[tuple[str, str]] = field(
        kw_only=True, default_factory=_device_choices
    )

    @override
    def read_value(self, value: Any) -> torch.device:
        if value in ("cuda", "cuda:0"):
            return torch.device("cuda")
        names = [name for _, name in self.choices]
        if value not in names:
            raise ValueError(
                f"cannot be {_shown(value)}. This computer has: {', '.join(names)}"
            )
        return torch.device(value)
