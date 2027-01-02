"""The plugins of comic-localizer as the default registry offers them."""

import inspect
import subprocess
import sys
from typing import Any

import pytest
import torch
from comic_localizer.core.constants import DetectionType
from comic_localizer.detection.exported import ExportedDetector
from comic_localizer.pipelines.image_to_image import STAGES
from comic_localizer.segmentation.text_mask import TextMaskSegmenter
from pages import FONT

from comic_localizer_config import Choice, ConfigError, Device, Registry
from comic_localizer_config.builtin import add_builtin
from comic_localizer_config.builtin.detection import read_label_mapping

REGISTRY = Registry()
add_builtin(REGISTRY)
ENTRIES = REGISTRY.subclasses_of(object)

PATCHES = {
    "inpaint_patches": True,
    "patch_padding": 4,
    "device": "cpu",
    "grouping_bucket_size": 512,
    "max_group_pixels": 16777216,
}
FONT_SIZES = {
    "font_scale": 1,
    "min_font_size_percent": 17,
    "line_spacing_percent": 7,
    "margin_percent": 10,
}
GPT = "gpt-5-nano-2025-08-07"
# The state before the options moved out of comic-localizer
OFFERED: dict[str, dict[str, tuple[str, dict[str, Any]]]] = {
    "cleaner": {
        "AllWhiteCleaner": ("Fill White", {}),
        "OpenCvCleaner": ("OpenCV", {"radius": 1, "mask_after_inpaint": False}),
        "LamaCleaner": (
            "Lama",
            {
                "model_path": "",
                "repo": "TareHimself/AnimeMangaInpainting-torchscript",
                "filename": "anime_manga_lama.pt",
                "revision": "v1",
                **PATCHES,
            },
        ),
    },
    "detector": {
        "ExportedDetector": (
            "Exported Model",
            {
                "model_path": "",
                "repo": "TareHimself/comic-detector",
                "revision": "v1.1",
                "device": "cpu",
                "confidence": 70,
                "skip_free_text": True,
                "label_mapping": "",
                "split_long_pages": True,
                "page_budget": 200,
            },
        )
    },
    "segmenter": {
        "TextMaskSegmenter": (
            "Text Mask",
            {
                "repo": "TareHimself/comic-text-mask",
                "revision": "v4",
                "device": "cpu",
                "batch_size": 16,
            },
        )
    },
    "translator": {
        "DebugTranslator": ("Custom Text", {"text": "", "language": "en-US"}),
        "CTranslateTranslator": (
            "CTranslate2",
            {
                "model_url": "gaudi/opus-mt-ja-en-ctranslate2",
                "input_language": "ja",
                "output_language": "en-US",
                "device": "cpu",
            },
        ),
        "DeepLTranslator": ("DeepL", {"auth_key": "", "language": "en-US"}),
        "HuggingFaceTranslator": (
            "Hugging Face",
            {
                "model_url": "Helsinki-NLP/opus-mt-ja-en",
                "input_language": "ja",
                "output_language": "en-US",
                "device": "cpu",
            },
        ),
        "OpenAiTranslator": (
            "Open AI",
            {"api_key": "", "language": "en-US", "model": GPT},
        ),
        "PipeTranslator": ("Pipe", {}),
    },
    "ocr": {
        "DebugOCR": ("Debug", {"text": "", "language": "en-US"}),
        "HuggingFaceOCR": (
            "Hugging Face",
            {"model_url": "TareHimself/manga-ocr-base", "device": "cpu"},
        ),
        "ComicOCR": (
            "Comic",
            {
                "model_path": "",
                "repo": "TareHimself/comic-ocr",
                "revision": "v1",
                "device": "cpu",
            },
        ),
        "MangaOCR": ("Manga (by kha white)", {"device": "cpu"}),
        "OpenAiOCR": ("Open AI", {"api_key": "", "model": GPT}),
        "MinstralOCR": ("Minstral OCR", {"api_key": "", "model": "mistral-ocr-latest"}),
        "GoogleCloudOCR": (
            "Google Cloud OCR",
            {"api_key": "", "bin_size": 1536, "padding": 32, "byte_cap": 7340032},
        ),
    },
    "drawer": {
        "HorizontalDrawer": ("Horizontal", {"font": "", **FONT_SIZES}),
        "PolyglyphDrawer": (
            "Polyglyph",
            {
                "fonts": "",
                **FONT_SIZES,
                "outline_percent": 5,
                "orientation": "automatic",
                "direction": "automatic",
                "hyphenate": True,
            },
        ),
    },
    "color_detector": {
        "BasicColorDetector": ("Basic", {}),
        "OpenAiColorDetector": ("Open AI", {"api_key": "", "model": GPT}),
    },
}
CHOICES = {
    "model": [GPT, "gpt-5-mini-2025-08-07", "gpt-5.1-2025-11-13"],
    "orientation": ["automatic", "rows", "columns"],
    "direction": ["automatic", "left_to_right", "right_to_left"],
}
WITHOUT_OPTION = {
    "TextMaskSegmenter": {"threshold", "pad", "min_area"},
    "HuggingFaceOCR": {"output_language", "trust_remote_code"},
    "MangaOCR": {"model_url"},
    "MinstralOCR": {"detectable_languages"},
    "HorizontalDrawer": {"hyphenator"},
}
OTHER_DEFAULT_IN_CODE = {
    ("TextMaskSegmenter", "revision"): "",
}


def test_every_plugin_is_offered_with_its_options():
    offered = {
        stage: {
            entry.name: (
                entry.label,
                {
                    option.name: "cpu"
                    if isinstance(option, Device)
                    else option.shown_default
                    for option in entry.options
                },
            )
            for entry in REGISTRY.subclasses_of(base)
        }
        for stage, base in STAGES.items()
    }
    assert offered == OFFERED
    assert {stage: list(entries) for stage, entries in offered.items()} == {
        stage: list(entries) for stage, entries in OFFERED.items()
    }

    for option in (option for entry in ENTRIES for option in entry.options):
        assert option.label
        if isinstance(option, Choice) and not isinstance(option, Device):
            assert [value for _, value in option.choices] == CHOICES[option.name]


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda entry: entry.name)
def test_options_match_the_arguments_of_the_class(entry):
    arguments = inspect.signature(entry.cls).parameters
    names = {option.name for option in entry.options}
    assert arguments.keys() - names == WITHOUT_OPTION.get(entry.name, set())
    assert names <= arguments.keys()

    for option in entry.options:
        in_code = arguments[option.name].default
        if (entry.name, option.name) in OTHER_DEFAULT_IN_CODE:
            assert in_code == OTHER_DEFAULT_IN_CODE[entry.name, option.name]
        elif not option.is_needed and in_code is not inspect.Parameter.empty:
            is_same = option.argument_from(option.default) == in_code
            assert is_same or isinstance(option, Device)


def test_an_option_left_out_gets_the_default_of_the_ui(monkeypatch):
    revisions = []
    monkeypatch.setattr(
        TextMaskSegmenter,
        "__init__",
        lambda self, repo, revision, device, batch_size: revisions.append(revision),
    )
    for args in ({}, {"revision": None}, {"revision": ""}):
        REGISTRY.build({"class": "TextMaskSegmenter", "args": args})
    assert revisions == ["v4", "", ""]


def test_split_long_pages_says_that_it_cuts_double_pages():
    options = {
        option.name: option for option in REGISTRY.entry("ExportedDetector").options
    }
    assert "strips and double pages" in options["split_long_pages"].description


def test_the_detector_says_when_its_model_settings_count(monkeypatch):
    options = {
        option.name: option for option in REGISTRY.entry("ExportedDetector").options
    }
    assert "Leave blank to download" in options["model_path"].description
    for name, label in (("repo", "Model Repo"), ("revision", "Revision")):
        assert options[name].label == label
        assert "used when Model Path is blank" in options[name].description

    built = []
    monkeypatch.setattr(
        ExportedDetector,
        "__init__",
        lambda self, model_path, repo, revision, **_: built.append(
            (model_path, repo, revision)
        ),
    )
    ours = "TareHimself/comic-detector"
    for blank in (None, ""):
        args = {"model_path": blank, "revision": blank}
        REGISTRY.build({"class": "ExportedDetector", "args": args})
    REGISTRY.build({"class": "ExportedDetector"})
    assert built == [*[("", ours, "")] * 2, ("", ours, "v1.1")]


@pytest.mark.parametrize(
    ("name", "option"),
    [
        (entry.name, option.name)
        for entry in ENTRIES
        for option in entry.options
        if option.is_needed
    ],
)
def test_a_needed_option_stops_the_start(name: str, option: str):
    for args in (None, {option: None}, {option: " "}):
        with pytest.raises(ConfigError, match=f"^{name} needs {option}$"):
            REGISTRY.build({"class": name, "args": args})


def test_label_mapping():
    assert read_label_mapping(None) is None
    assert read_label_mapping("  ") is None
    assert read_label_mapping("Speech = Bubble, sfx=free, a=b=ignore") == {
        "Speech": DetectionType.TextInBubble,
        "sfx": DetectionType.TextOnPage,
        "a=b": None,
    }


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("speech=balloon, sfx=free", '"speech=balloon" is not name=target'),
        ("speech, sfx=free", '"speech" is not name=target'),
        ("speech=bubble, sfx=free,", '"" is not name=target'),
        ("=bubble", '"=bubble" is not name=target.*bubble, free, ignore'),
        ("speech=bubble, Speech=free", 'has "Speech" twice'),
    ],
)
def test_a_wrong_label_mapping_stops_before_the_model_loads(text: str, problem: str):
    args = {"model_path": "missing.pt2", "label_mapping": text}
    with pytest.raises(ConfigError, match=f"ExportedDetector: label_mapping {problem}"):
        REGISTRY.build({"class": "ExportedDetector", "args": args})


@pytest.mark.parametrize(
    ("fonts", "problem"),
    [
        ([FONT], "fonts has to be one text"),
        (f"{FONT}; missing.ttf", 'The font "missing.ttf" does not exist'),
        (f"{FONT};;{FONT}", "fonts has an empty entry"),
        (f"{FONT};", "fonts has an empty entry"),
    ],
)
def test_wrong_fonts(fonts: object, problem: str):
    with pytest.raises(ValueError, match=problem):
        REGISTRY.build({"class": "PolyglyphDrawer", "args": {"fonts": fonts}})


def test_without_polyglyph_the_other_drawer_is_offered():
    script = f"""
import sys
sys.modules["polyglyph"] = None
from comic_localizer.core.plugin import Drawer
from comic_localizer_config import default_registry
registry = default_registry()
assert [e.name for e in registry.subclasses_of(Drawer)] == ["HorizontalDrawer"]
registry.build({{"class": "HorizontalDrawer", "args": {{"font": {FONT!r}}}}})
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_the_default_device_is_the_first_card(monkeypatch):
    cards = {"is_available": lambda: True, "device_count": lambda: 2}
    for name, answer in cards.items():
        monkeypatch.setattr(torch.cuda, name, answer)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"Card {index}")
    device = Device("device", "Device")
    assert device.default == "cuda:0"
    assert [name for _, name in device.choices][:3] == ["cpu", "cuda:0", "cuda:1"]
    assert device.argument_from("cuda:1") == torch.device("cuda:1")


@pytest.mark.parametrize("name", ["HuggingFaceTranslator", "CTranslateTranslator"])
def test_local_translators_say_that_the_model_has_to_know_the_language(name: str):
    options = {option.name: option for option in REGISTRY.entry(name).options}
    for setting in ("input_language", "output_language"):
        assert options[setting].description.endswith("The model has to know it")


DRAWER_FONTS = {"HorizontalDrawer": "font", "PolyglyphDrawer": "fonts"}


@pytest.mark.parametrize("name", DRAWER_FONTS)
@pytest.mark.parametrize("scale", [0, -1.5])
def test_a_font_scale_that_is_not_more_than_0_is_refused(name: str, scale: float):
    args = {DRAWER_FONTS[name]: FONT, "font_scale": scale}
    with pytest.raises(ValueError, match="font_scale has to be more than 0"):
        REGISTRY.build({"class": name, "args": args})
