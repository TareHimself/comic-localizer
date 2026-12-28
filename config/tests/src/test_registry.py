"""Adding classes to a registry and building them from names and options."""

import datetime
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from comic_localizer_config import (
    Choice,
    ConfigError,
    Device,
    Integer,
    Language,
    Registry,
    Text,
    Toggle,
)

DEVICES = [("CPU", "cpu"), ("First card", "cuda"), ("Metal", "mps")]


@dataclass
class Everything:
    path: str
    count: int
    is_on: bool
    mode: str
    language: str
    device: torch.device


@pytest.fixture
def registry() -> Registry:
    registry = Registry()
    registry.add(
        Everything,
        options=[
            Text("path", "Path"),
            Integer("count", "Count", default=70),
            Toggle("is_on", "On", default=True),
            Choice("mode", "Mode", default="fast", choices=[("Fast", "fast")]),
            Language("language", "Language", default="ja"),
            Device("device", "Device", default="cpu", choices=DEVICES),
        ],
    )
    return registry


def build(registry: Registry, **args: Any) -> Everything:
    return registry.build({"class": "Everything", "args": {"path": "a", **args}})


def test_text_becomes_the_type_that_the_class_takes(registry: Registry):
    built = build(
        registry,
        path=7,
        count="80",
        is_on="no",
        mode="newer than the list",
        language="English",
        device="mps",
    )
    assert built == Everything(
        "7", 80, False, "newer than the list", "en", torch.device("mps")
    )


@pytest.mark.parametrize(
    ("name", "given", "expected"),
    [
        ("count", 2.0, 2),
        ("count", " 5 ", 5),
        ("is_on", "true", True),
        ("is_on", "OFF", False),
        ("is_on", 0, False),
        ("is_on", False, False),
        ("language", "fr-FR", "fr-FR"),
        ("device", "cuda", torch.device("cuda")),
        ("device", "cuda:0", torch.device("cuda")),
    ],
)
def test_ways_to_write_a_value(registry: Registry, name: str, given: Any, expected):
    value = getattr(build(registry, **{name: given}), name)
    assert (type(value), value) == (type(expected), expected)


def test_a_missing_option_gets_its_default(registry: Registry):
    expected = Everything("a", 70, True, "fast", "ja", torch.device("cpu"))
    assert build(registry) == expected


def test_own_build_function_and_name():
    registry = Registry()
    registry.add(
        dict,
        [Integer("size", "Size")],
        name="Sized",
        label="With a size",
        build=lambda size: {"size": size + 1},
    )
    assert registry.build({"class": "Sized", "args": {"size": "1"}}) == {"size": 2}
    assert registry.entry("Sized").label == "With a size"


def test_a_name_is_taken_once_and_registries_are_apart(registry: Registry):
    class Other:
        pass

    with pytest.raises(ConfigError, match=r'"Everything" is already .*Everything'):
        registry.add(Other, name="Everything")
    assert registry.entry("Everything").cls is Everything
    with pytest.raises(ConfigError, match="leaves a stage out"):
        registry.add(Other, name="Default")
    with pytest.raises(ConfigError, match="two options with the same name"):
        registry.add(Other, [Text("a", "A"), Text("a", "B")])

    another = Registry()
    another.add(Other, name="Everything")
    assert another.entry("Everything").cls is Other
    with pytest.raises(ConfigError, match='nothing named "Other"'):
        registry.entry("Other")


def test_entries_are_found_by_what_they_subclass():
    class Base: ...

    class First(Base): ...

    class Second(Base): ...

    registry = Registry()
    for cls in (Second, Everything, First):
        registry.add(cls)
    assert [entry.cls for entry in registry.subclasses_of(Base)] == [Second, First]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"pth": 1}, "Everything has no option pth. It has: path, count, is_on, mode"),
        ({"path": None}, "Everything needs path"),
        ({"path": "  "}, "Everything needs path"),
        ({"path": ["a"]}, "Everything: path has to be text"),
        ({"path": True}, "Everything: path has to be text"),
        ({"path": datetime.date(2026, 1, 1)}, "Everything: path has to be text"),
        ({"count": "many"}, 'Everything: count has to be a whole number, not "many"'),
        ({"count": None}, "Everything: count has to be a whole number, not blank"),
        ({"count": float("inf")}, "Everything: count has to be a whole number"),
        ({"is_on": "maybe"}, 'Everything: is_on has to be true or false, not "maybe"'),
        ({"is_on": None}, "Everything: is_on has to be true or false, not blank"),
        ({"language": "zzzz zzzz"}, "Everything: language has to be a language"),
        ({"language": None}, "Everything: language has to be a language"),
        ({"language": False}, "Everything: language has to be a language"),
        (
            {"device": "cuda:3"},
            'Everything: device cannot be "cuda:3". This computer has: cpu, cuda, mps',
        ),
        ({"device": None}, "Everything: device cannot be blank. This computer has"),
        ({"device": ["cpu"]}, "Everything: device cannot be"),
    ],
)
def test_wrong_options_name_the_class_and_what_is_allowed(
    registry: Registry, args: dict[str, Any], message: str
):
    with pytest.raises(ConfigError) as error:
        build(registry, **args)
    assert message in str(error.value)


def test_an_unknown_class_lists_the_names(registry: Registry):
    with pytest.raises(ConfigError, match=r'nothing named "Nothing".*Everything'):
        registry.build({"class": "Nothing"})
    with pytest.raises(ConfigError, match="Everything needs path"):
        registry.build({"class": "Everything"})
    with pytest.raises(ConfigError, match="Use one of: none"):
        Registry().build({"class": "Nothing"})
