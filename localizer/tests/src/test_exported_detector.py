"""The detector as a config file sets it up, with a real file made by torch.export."""

import random
import re
import runpy
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import yaml
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import construct_plugin
from comic_localizer.detection.exported import ExportedDetector
from comic_localizer.detection.get import get_detectors
from comic_localizer.detection.model_file import ModelFileError, load_detection_model
from comic_localizer.get import construct_image_to_image_pipeline_from_config
from comic_localizer.segmentation.get import get_segmenters
from comic_localizer.segmentation.text_mask import TextMaskSegmenter
from painted_model import BLUE, GREEN, RED, Box, Paint, painted_page, save_model
from torch._export.serde.schema import SCHEMA_VERSION
from torch._export.serde.serialize import serialize

ROOT = Path(__file__).parents[3]
IN_BUBBLE, FREE = DetectionType.TextInBubble, DetectionType.TextOnPage
BUBBLE, TEXT = Paint(RED, "bubble"), Paint(GREEN, "text")


@pytest.fixture
def detector_with(tmp_path):
    def build(paints: list[Paint], classes=None, smallest=1, **settings):
        path = save_model(tmp_path / "model.pt2", paints, classes, smallest)
        arguments = {"model_path": str(path), "device": "cpu", **settings}
        return construct_plugin(ExportedDetector, arguments)

    return build


async def found_on(detector: ExportedDetector, page: np.ndarray):
    [results] = await detector([page])
    return [(result.type, tuple(result.bbox.tolist())) for result in results]


def assert_near(boxes: list[Box], expected: list[Box], pixels: float) -> None:
    assert np.array(boxes).shape == np.array(expected).shape
    assert np.abs(np.array(boxes) - np.array(expected)).max() <= pixels


@pytest.mark.parametrize(
    ("width", "height"), [(640, 640), (1600, 900), (900, 1600), (120, 90), (37, 1900)]
)
async def test_boxes_are_in_pixels_of_the_page(detector_with, width, height):
    box = (width // 4, height // 3, width // 2, height * 2 // 3)
    detector = detector_with([BUBBLE], split_long_pages="false")

    [(kind, found)] = await found_on(
        detector, painted_page(width, height, [(RED, box)])
    )

    assert kind == IN_BUBBLE
    assert_near([found], [box], 1 + 1.5 * max(width, height) / 640)


async def test_pages_of_different_sizes_in_one_call(detector_with):
    pages = [
        painted_page(640, 640, [(RED, (10, 20, 110, 220))]),
        painted_page(1400, 700, [(RED, (900, 100, 1300, 600))]),
        painted_page(300, 200, []),
        painted_page(200, 1300, [(RED, (20, 900, 180, 1200))]),
    ]
    detector = detector_with([BUBBLE])

    together = await detector(pages)

    assert [len(results) for results in together] == [1, 1, 0, 1]
    for page, results in zip(pages, together, strict=True):
        alone = await found_on(detector, page)
        assert alone == [(r.type, tuple(r.bbox.tolist())) for r in results]
    assert await detector([]) == []


async def test_classes_come_from_the_file(detector_with):
    bubble, text, face = (100, 100, 300, 300), (10, 10, 60, 60), (400, 400, 500, 500)
    page = painted_page(640, 640, [(RED, bubble), (GREEN, text), (BLUE, face)])
    expected = {(IN_BUBBLE, bubble), (FREE, text)}

    for names in (["text_bubble", "text_free"], ["Bubble", "Text"]):
        paints = [Paint(RED, names[0]), Paint(GREEN, names[1])]
        for order in (names, names[::-1]):
            detector = detector_with(paints, order, skip_free_text="false")
            assert set(await found_on(detector, page)) == expected

    paints = [Paint(RED, "speech"), Paint(GREEN, "SFX"), Paint(BLUE, "face")]
    settings = {"skip_free_text": "false"}
    mapping = "speech=bubble, sfx=free, face=ignore"
    detector = detector_with(paints, **settings, label_mapping=mapping)
    assert set(await found_on(detector, page)) == expected

    with pytest.raises(ValueError, match="SFX, face, speech"):
        detector_with(paints, **settings)


@pytest.mark.parametrize(
    ("mapping", "problem"),
    [
        ("speech=bubble", "No label mapping for: sfx"),
        ("speech=bubble, sfx=free, face=ignore", "do not exist: face"),
        ("speech=balloon, sfx=free", "speech=balloon"),
        ("speech, sfx=free", '"speech" is not name=target'),
        ("speech=bubble, sfx=free,", '"" is not name=target'),
        ("speech=bubble, Speech=free, sfx=free", '"speech" twice'),
    ],
)
def test_a_wrong_mapping_stops_the_detector(detector_with, mapping, problem):
    paints = [Paint(RED, "speech"), Paint(GREEN, "sfx")]

    with pytest.raises(ValueError, match=problem) as error:
        detector_with(paints, ["speech", "sfx"], label_mapping=mapping)

    assert "The model has the classes: speech, sfx" in str(error.value)


async def test_free_text(detector_with):
    bubble = (100, 100, 300, 300)
    places = {
        "inside": (150, 150, 250, 250),
        "half inside": (250, 150, 350, 250),
        "less than half inside": (260, 150, 360, 250),
        "far away": (400, 400, 500, 500),
    }
    for place, text in places.items():
        # Nothing is painted over the bubble's edge, so its box stays whole
        areas = [(RED, bubble), (GREEN, text), (RED, (298, 100, 300, 300))]
        page = painted_page(640, 640, areas)
        skipping = detector_with([BUBBLE, TEXT], label_mapping=None)
        keeping = detector_with([BUBBLE, TEXT], skip_free_text="false")

        assert await found_on(skipping, page) == [(IN_BUBBLE, bubble)]
        is_kept = place in ("less than half inside", "far away")
        assert ((FREE, text) in await found_on(keeping, page)) == is_kept, place
        assert (IN_BUBBLE, bubble) in await found_on(keeping, page)


async def test_an_object_marked_twice_is_returned_once(detector_with):
    box = (100, 100, 300, 300)
    detector = detector_with([Paint(RED, "bubble", (0.8, 0.95, 0.75))])

    [[result]] = await detector([painted_page(640, 640, [(RED, box)])])

    assert tuple(result.bbox.tolist()) == box
    assert result.confidence == pytest.approx(0.95)


def _with_entry(source: Path, target: Path, changed: str, content: bytes | None):
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w") as new:
        for name in old.namelist():
            if name != changed:
                new.writestr(name, old.read(name))
            elif content is not None:
                new.writestr(name, content)


def _save_as_torch_2_7(program: torch.export.ExportedProgram, path: Path) -> None:
    parts = serialize(program)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("version", ".".join(map(str, SCHEMA_VERSION)))
        archive.writestr("serialized_exported_program.json", parts.exported_program)
        archive.writestr("serialized_state_dict.pt", parts.state_dict)
        archive.writestr("serialized_constants.pt", parts.constants)
        archive.writestr("serialized_example_inputs.pt", parts.example_inputs)
        archive.writestr("extra_files/detector.json", "{}")


def test_every_wrong_file_is_refused_with_its_cause(tmp_path):
    good = save_model(tmp_path / "good.pt2", [BUBBLE])
    content = good.read_bytes()
    wrong = tmp_path / "wrong.pt2"

    def problem() -> str | None:
        try:
            load_detection_model(wrong, torch.device("cpu"))
        except ModelFileError as error:
            assert str(wrong) in str(error)
            return str(error)
        return None

    _save_as_torch_2_7(torch.export.load(good), wrong)
    assert "was saved with PyTorch 2.7 or older" in str(problem())

    torch.jit.save(torch.jit.script(torch.nn.ReLU()), wrong)
    assert "is not a model saved with torch.export" in str(problem())

    with zipfile.ZipFile(good) as archive:
        names = archive.namelist()
    for name in names:
        for replacement in (None, b"", b"not what belongs here"):
            _with_entry(good, wrong, name, replacement)
            is_needed = name.endswith(("detector.json", "archive_format", "model.json"))
            assert problem() or not is_needed, (name, replacement)

    for part in range(1, 20):
        wrong.write_bytes(content[: len(content) * part // 20])
        assert "or it is damaged" in str(problem())

    description = content.index(b'{"classes"')
    wrong.write_bytes(content[:description] + b"XXXX" + content[description + 4 :])
    assert "or it is damaged" in str(problem())

    weights = zipfile.ZipFile(good).read("good/data/weights/weight_0")
    place = content.index(weights)
    wrong.write_bytes(content[:place] + b"XXXX" + content[place + 4 :])
    assert "is damaged, in its part" in str(problem())

    list_of_entries = content.index(b"PK\x01\x02")
    for place in random.Random(1).sample(range(list_of_entries, len(content)), 60):
        damaged = bytearray(content)
        damaged[place] ^= 0xFF
        wrong.write_bytes(damaged)
        problem()


class _Answers(torch.nn.Module):
    def __init__(self, answer) -> None:
        super().__init__()
        self.answer = answer

    def forward(self, pictures: torch.Tensor):
        boxes = pictures.float().mean(dim=(1, 2, 3))[:, None, None].expand(-1, 7, 5)
        return self.answer(boxes)


@pytest.mark.parametrize(
    ("example_pages", "answer", "problem"),
    [
        (1, lambda boxes: boxes, "does not take 2 pictures of 640 x 640"),
        (2, lambda boxes: boxes, "does not take 1 pictures of 640 x 640"),
        (None, lambda boxes: (boxes, boxes), "gives a tuple"),
        (None, lambda boxes: [boxes], "gives a list"),
        (None, lambda boxes: {"boxes": boxes}, "gives a dict"),
        (None, lambda boxes: boxes[0], "gives the shape (7, 5)"),
        (None, lambda boxes: boxes[..., :4], "gives the shape (1, 7, 4)"),
        (None, lambda boxes: boxes.transpose(1, 2), "gives the shape (1, 5, 7)"),
        (None, lambda boxes: boxes[:1], "gives the shape (1, 7, 5)"),
    ],
)
def test_a_model_of_another_form_stops_the_detector(
    tmp_path, example_pages, answer, problem
):
    path = tmp_path / "model.pt2"
    pictures = torch.zeros((example_pages or 2, 3, 640, 640), dtype=torch.uint8)
    pages = {} if example_pages else {0: torch.export.Dim("pages")}
    program = torch.export.export(
        _Answers(answer), (pictures,), dynamic_shapes=(pages,)
    )
    description = '{"classes": ["bubble"], "input_size": 640}'
    torch.export.save(program, path, extra_files={"detector.json": description})

    with pytest.raises(ValueError) as error:
        construct_plugin(ExportedDetector, {"model_path": str(path), "device": "cpu"})

    assert str(path) in str(error.value)
    assert problem in str(error.value)


class _ShownError(Exception):
    pass


@pytest.fixture
def ui(monkeypatch):
    """The app with a stand-in for Gradio, which the test project does not install"""
    gradio = MagicMock(Error=_ShownError)
    monkeypatch.setitem(sys.modules, "gradio", gradio)
    monkeypatch.setitem(sys.modules, "dotenv", MagicMock())
    return gradio, runpy.run_path(str(ROOT / "ui/gradio_app.py"), run_name="__main__")


@pytest.mark.parametrize("stage", ["detector", "segmenter", "cleaner", "ocr", "drawer"])
def test_the_ui_shows_what_is_wrong(ui, tmp_path, stage):
    gradio, app = ui
    launch = gradio.Blocks.return_value.__enter__.return_value.launch
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"pipeline": {stage: {"class": "YoloPlugin"}}}))

    with pytest.raises(_ShownError, match=f"no {stage} named YoloPlugin"):
        app["_from_yaml"](config, app["_default_config"]())
    assert launch.call_args.kwargs["show_error"] is True


@pytest.mark.parametrize("skipped", [None, {}, {"class": "Default"}])
def test_the_ui_loads_a_config_with_a_stage_left_out(ui, tmp_path, skipped):
    _, app = ui
    config = tmp_path / "config.yaml"
    cleaner = {"class": "OpenCvCleaner"}
    stages = {"drawer": skipped, "color_detector": skipped, "cleaner": cleaner}
    config.write_text(yaml.safe_dump({"pipeline": stages}))
    before = app["_default_config"]()

    [after, *_] = app["_from_yaml"](config, before)

    assert after["cleaner"]["class"] == "OpenCvCleaner"
    assert after["drawer"] == before["drawer"]


async def test_classes_with_one_meaning_give_one_box(detector_with):
    box = (100, 100, 300, 300)
    paints = [Paint(RED, "speech", (0.8,)), Paint(RED, "thought", (0.9,))]
    detector = detector_with(paints, label_mapping="speech=bubble, thought=bubble")

    assert await found_on(detector, painted_page(640, 640, [(RED, box)])) == [
        (IN_BUBBLE, box)
    ]


async def test_confidence(detector_with):
    paints = [
        Paint(RED, "bubble", (0.75,)),
        Paint(GREEN, "bubble", (0.65,)),
        Paint(BLUE, "bubble", (0.05,)),
    ]
    boxes = [(10, 10, 100, 100), (200, 200, 300, 300), (400, 400, 500, 500)]
    page = painted_page(640, 640, list(zip((RED, GREEN, BLUE), boxes, strict=True)))

    for settings, count in (
        ({}, 1),
        ({"confidence": "60"}, 2),
        ({"confidence": 1}, 3),
        ({"confidence": 100}, 0),
    ):
        found = await found_on(detector_with(paints, **settings), page)
        assert [box for _, box in found] == boxes[:count]

    for wrong in (0, 101, "-5"):
        with pytest.raises(ValueError, match="confidence must be from 1 to 100"):
            detector_with(paints, confidence=wrong)


async def test_long_strips(detector_with):
    """The model misses bubbles that it sees smaller than 50 pixels"""
    bubble, text = (20, 500, 180, 1100), (60, 800, 140, 900)
    page = painted_page(200, 3000, [(RED, bubble), (GREEN, text)])
    paints = [BUBBLE, Paint(GREEN, "text", (0.95,))]

    for settings, is_found in (
        ({}, True),
        ({"split_long_pages": "true"}, True),
        ({"split_long_pages": "false"}, False),
        ({"page_budget": "100"}, True),
        ({"page_budget": 43}, False),
    ):
        detector = detector_with(
            paints, smallest=50, skip_free_text="false", **settings
        )
        found = await found_on(detector, page)
        assert [kind for kind, _ in found] == [IN_BUBBLE] * is_found, settings
        for _, box in found:
            assert_near([box], [bubble], 4)

    with pytest.raises(ValueError, match="page_budget must be at most 640"):
        detector_with(paints, page_budget="641")


def test_a_wrong_file_stops_the_detector(tmp_path):
    def message(path: Path) -> str:
        with pytest.raises(ValueError) as error:
            construct_plugin(
                ExportedDetector, {"model_path": str(path), "device": "cpu"}
            )
        assert str(path) in str(error.value)
        return str(error.value)

    assert "There is no model file" in message(tmp_path / "missing.pt2")
    assert "There is no model file" in message(tmp_path)

    yolo = tmp_path / "yolo.pt"
    torch.save({"model": torch.zeros(3)}, yolo)
    text = tmp_path / "text.pt2"
    text.write_text("not a model")
    for path in (yolo, text):
        assert "is not a model saved with torch.export" in message(path)

    old = tmp_path / "old.pt2"
    with zipfile.ZipFile(old, "w") as archive:
        archive.writestr("version", "8.8")
        archive.writestr("serialized_exported_program.json", "{}")
        archive.writestr("extra_files/detector.json", "{}")
    assert "was saved with PyTorch 2.7 or older" in message(old)

    path = tmp_path / "model.pt2"
    whole = save_model(path, [BUBBLE]).read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    assert "or it is damaged" in message(path)

    save_model(path, [BUBBLE], description="")
    assert "has no detector.json" in message(path)
    for wrong in ("{", "{}", '{"classes": [], "input_size": 640}'):
        save_model(path, [BUBBLE], description=wrong)
        assert "detector.json in" in message(path)

    save_model(
        path, [BUBBLE], description='{"classes": ["bubble", "text"], "input_size": 640}'
    )
    assert "2 classes need (1, boxes, 6)" in message(path)
    save_model(path, [BUBBLE], description='{"classes": ["bubble"], "input_size": 320}')
    assert "does not take 1 pictures of 320 x 320" in message(path)


def test_the_plugins_that_are_offered():
    assert list(get_detectors()) == [ExportedDetector]
    assert list(get_segmenters()) == [TextMaskSegmenter]
    app = (ROOT / "ui/gradio_app.py").read_text(encoding="utf-8")
    assert '"detector": get_detectors' in app
    assert '"segmenter": get_segmenters' in app


def test_example_config_of_the_cli(tmp_path, monkeypatch):
    config = yaml.safe_load((ROOT / "cli/example_config.yaml").read_text("utf-8"))
    stages = config["pipeline"]
    assert stages["detector"]["class"] == "ExportedDetector"
    assert stages["segmenter"]["class"] == "TextMaskSegmenter"

    stages["detector"]["args"]["model_path"] = str(
        save_model(tmp_path / "model.pt2", [BUBBLE, TEXT])
    )
    stages["drawer"]["args"]["font_file"] = str(ROOT / "fonts/reiko.ttf")
    for stage in stages.values():
        if stage.get("args") and "device" in stage["args"]:
            stage["args"]["device"] = "cpu"
    for plugin in (
        "segmentation.text_mask.TextMaskSegmenter",
        "ocr.manga_ocr.MangaOCR",
    ):
        monkeypatch.setattr(f"comic_localizer.{plugin}.__init__", accept_settings)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))

    pipeline = construct_image_to_image_pipeline_from_config(str(path))

    assert isinstance(pipeline.detector, ExportedDetector)
    assert isinstance(pipeline.segmenter, TextMaskSegmenter)


def accept_settings(_plugin, **_settings) -> None:
    """These plugins download their models"""


def test_nothing_needs_ultralytics():
    for folder in ("localizer", "localizer/tests", "cli", "ui"):
        lock = tomllib.loads((ROOT / folder / "uv.lock").read_text(encoding="utf-8"))
        names = {package["name"] for package in lock["package"]}
        assert "comic-localizer" in names
        assert not {"ultralytics", "ultralytics-thop", "opencv-python"} & names

    without = (
        "import sys; sys.modules['ultralytics'] = None; import comic_localizer.get"
    )
    subprocess.run([sys.executable, "-c", without], check=True)
    subprocess.run(
        [sys.executable, str(ROOT / "cli/main.py"), "--help"],
        check=True,
        capture_output=True,
    )


def test_documents_describe_the_file():
    architecture = (ROOT / "localizer/ARCHITECTURE.md").read_text(encoding="utf-8")
    [section] = re.findall(
        r"^## Model files$(.*?)^## ", architecture, re.DOTALL | re.MULTILINE
    )
    for word in (
        "detector.json",
        "classes",
        "input_size",
        "torch.export",
        "RGB",
        "114",
    ):
        assert word in section
    arguments = {argument.id for argument in ExportedDetector.get_arguments()}
    for argument in arguments - {"device"}:
        assert f"`{argument}`" in architecture

    repair = "uv sync --reinstall-package opencv-python-headless"
    assert repair in (ROOT / "localizer/README.md").read_text(encoding="utf-8")
    for document in ("README.md", "localizer/README.md", "localizer/ARCHITECTURE.md"):
        assert "YoloDetector" not in (ROOT / document).read_text(encoding="utf-8")


def test_example_export_in_the_architecture_document(tmp_path, monkeypatch):
    architecture = (ROOT / "localizer/ARCHITECTURE.md").read_text(encoding="utf-8")
    [example] = re.findall(r"```python\n(import json.*?)```", architecture, re.DOTALL)
    monkeypatch.chdir(tmp_path)

    class Answers(torch.nn.Module):
        def forward(self, pictures: torch.Tensor) -> torch.Tensor:
            return pictures.float().mean(dim=(1, 2, 3))[:, None, None].expand(-1, 5, 6)

    exec(example, {"model": Answers()})

    construct_plugin(ExportedDetector, {"model_path": "model.pt2", "device": "cpu"})
