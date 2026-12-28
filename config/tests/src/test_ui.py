"""The UI offers what the registry has, and saves and loads config files."""

from pathlib import Path

import pytest
import yaml
from comic_localizer.core.plugin import OCR
from comic_localizer.pipelines.image_to_image import STAGES
from conftest import ShownError
from pages import FONT, save_config

from comic_localizer_config import (
    Choice,
    ConfigError,
    Decimal,
    Device,
    Integer,
    Language,
    Registry,
    Text,
    Toggle,
    default_registry,
    load_pipeline,
)
from comic_localizer_config.options import NEEDED

REGISTRY = default_registry()
UI_STAGES = ["detector", "segmenter", "cleaner", "ocr", "translator", "drawer"]


def test_the_ui_offers_every_plugin_and_option(open_ui):
    gradio, app = open_ui()
    config = app["_default_config"]()
    assert list(config) == UI_STAGES
    for stage in UI_STAGES:
        entries = REGISTRY.subclasses_of(STAGES[stage])
        assert app["_choices"](stage) == [(e.label, e.name) for e in entries]
        first = entries[0]
        assert config[stage] == {"class": first.name, "args": first.values({})}

    show = app["_option_component"]
    gradio.reset_mock()
    options = {o.name: o for o in REGISTRY.entry("PolyglyphDrawer").options}
    show(options["font_files"], "a.ttf")
    show(options["margin_percent"], 10)
    show(options["hyphenate"], True)
    show(options["direction"], "automatic")
    assert gradio.Textbox.call_args.kwargs["value"] == "a.ttf"
    assert gradio.Number.call_args.kwargs["label"] == "Margin"
    assert gradio.Checkbox.call_args.kwargs["value"] is True
    [offered] = gradio.Dropdown.call_args.args
    assert ("Right to left", "right_to_left") in offered


def test_a_saved_config_loads_in_the_ui_and_in_the_cli(open_ui):
    _, app = open_ui()
    config = app["_default_config"]()
    config["detector"] = {"class": "Default", "args": {}}
    config["segmenter"] = {"class": "Default", "args": {}}
    config["drawer"] = {
        "class": "HorizontalDrawer",
        "args": REGISTRY.entry("HorizontalDrawer").values(
            {"font_file": FONT, "margin_percent": 9}
        ),
    }
    saved = app["_to_yaml"](config, "Translate")

    [loaded, *updates] = app["_from_yaml"](saved, app["_default_config"]())
    assert loaded["drawer"] == config["drawer"]
    assert len(updates) == len(UI_STAGES)
    assert load_pipeline(saved, REGISTRY).drawer.size_settings.margin_percent == 9

    cleaned = app["_to_yaml"](config, "Clean")
    stages = yaml.safe_load(Path(cleaned).read_text(encoding="utf-8"))["pipeline"]
    assert list(stages) == UI_STAGES[:3]


def test_the_form_shows_quoted_numbers_and_toggles_as_they_are_meant(open_ui, tmp_path):
    _, app = open_ui()
    args = {"radius": "5", "mask_after_inpaint": "false"}
    path = save_config(tmp_path, cleaner={"class": "OpenCvCleaner", "args": args})
    [loaded, *_] = app["_from_yaml"](path, app["_default_config"]())
    assert loaded["cleaner"]["args"] == {"radius": 5, "mask_after_inpaint": False}

    args["radius"] = "wide"
    path = save_config(tmp_path, cleaner={"class": "OpenCvCleaner", "args": args})
    with pytest.raises(ShownError, match="OpenCvCleaner: radius has to be a whole"):
        app["_from_yaml"](path, {})


@pytest.mark.parametrize(
    "kind", [Text, Integer, Decimal, Toggle, Choice, Language, Device]
)
def test_the_form_shows_every_kind_of_option_that_is_still_blank(kind):
    class Plugin(OCR): ...

    registry = Registry()
    extra = {"choices": [("A", "a")]} if kind is Choice else {}
    registry.add(Plugin, [kind("size", "Size", default=NEEDED, **extra)])
    entry = registry.entry("Plugin")

    assert not entry.form_values({})["size"]
    for blank in (None, "", " "):
        assert entry.form_values({"size": blank})["size"] in (None, blank)
    with pytest.raises(ConfigError, match=r"^Plugin needs size$"):
        entry.create(entry.form_values({}))


def test_a_config_saved_with_a_cleared_number_loads_again(open_ui):
    _, app = open_ui()
    config = app["_default_config"]()
    config["cleaner"] = {
        "class": "OpenCvCleaner",
        "args": {"radius": None, "mask_after_inpaint": True},
    }
    saved = app["_to_yaml"](config, "Clean")
    [loaded, *_] = app["_from_yaml"](saved, app["_default_config"]())
    assert loaded["cleaner"] == config["cleaner"]


@pytest.mark.parametrize("skipped", [None, {}, {"class": "Default"}])
def test_a_stage_left_out_keeps_what_the_ui_shows(open_ui, tmp_path, skipped):
    _, app = open_ui()
    cleaner = {"class": "OpenCvCleaner", "args": {"radius": 5}}
    path = save_config(
        tmp_path, drawer=skipped, color_detector=skipped, cleaner=cleaner
    )
    before = app["_default_config"]()

    [after, *_] = app["_from_yaml"](path, before)

    assert after["cleaner"]["args"] == {"radius": 5, "mask_after_inpaint": False}
    assert after["drawer"] == before["drawer"]


@pytest.mark.parametrize("stage", UI_STAGES)
def test_the_ui_shows_what_is_wrong(open_ui, tmp_path, stage):
    gradio, app = open_ui()
    launch = gradio.Blocks.return_value.__enter__.return_value.launch
    assert launch.call_args.kwargs["show_error"] is True

    other = "OpenCvCleaner" if stage != "cleaner" else "DebugOCR"
    for spec, message in (
        ({"class": "YoloPlugin"}, f"no {stage} named YoloPlugin"),
        ({"class": other}, f"no {stage} named {other}"),
        (
            {"class": REGISTRY.subclasses_of(STAGES[stage])[-1].name, "args": {"x": 1}},
            "has no option x",
        ),
        ({"args": {}}, 'needs "class:"'),
    ):
        path = save_config(tmp_path, **{stage: spec})
        with pytest.raises(ShownError, match=message):
            app["_from_yaml"](path, {})


def test_the_ui_takes_a_font_scale_with_decimals(open_ui):
    gradio, app = open_ui()
    entry = REGISTRY.entry("HorizontalDrawer")
    [scale] = [option for option in entry.options if option.name == "font_scale"]

    app["_option_component"](scale, 1)
    assert "precision" not in gradio.Number.call_args.kwargs

    config = app["_default_config"]()
    config["detector"] = config["segmenter"] = {"class": "Default", "args": {}}
    args = entry.form_values({"font_file": FONT, "font_scale": 1.2})
    config["drawer"] = {"class": "HorizontalDrawer", "args": args}
    saved = app["_to_yaml"](config, "Translate")
    [loaded, *_] = app["_from_yaml"](saved, app["_default_config"]())
    assert loaded["drawer"]["args"]["font_scale"] == 1.2
    assert load_pipeline(saved, REGISTRY).drawer.size_settings.font_scale == 1.2
