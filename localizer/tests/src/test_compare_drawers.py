import importlib.util
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import DetectionResult, Detector, Segmenter

ROOT = Path(__file__).parents[3]
FONT = ROOT / "fonts/reiko.ttf"
SIZE = (400, 300)


class BubblesOnMarkedPages(Detector):
    """Stands in for the model: a black first pixel means the page has text"""

    def __init__(self, model_path: str) -> None:
        super().__init__()

    async def detect(self, frames):
        boxes = [(20, 20, 280, 200), (20, 220, 45, 245)]
        found = [
            DetectionResult(DetectionType.TextInBubble, np.array(box), 1.0)
            for box in boxes
        ]
        return [found if frame[0, 0, 0] < 50 else [] for frame in frames]


class NoSegments(Segmenter):
    def __init__(self, model_path: str) -> None:
        super().__init__()


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch):
    path = ROOT / "localizer/scripts/compare_drawers.py"
    spec = importlib.util.spec_from_file_location("compare_drawers", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "YoloDetector", BubblesOnMarkedPages)
    monkeypatch.setattr(module, "YoloSegmenter", NoSegments)
    return module


def write_page(path: Path, has_text: bool) -> None:
    page = np.full((*SIZE, 3), 255, np.uint8)
    if has_text:
        page[:5, :5] = 0
    path.write_bytes(cv2.imencode(".png", page)[1].tobytes())


@pytest.fixture
def pages(tmp_path: Path) -> Path:
    folder = tmp_path / "pages"
    folder.mkdir()
    write_page(folder / "2.png", True)
    write_page(folder / "10.png", True)
    write_page(folder / "3.png", False)
    return folder


def run(script, pages: Path, output: Path) -> None:
    script.main(
        [
            *("--pages", str(pages), "--font", str(FONT)),
            *("--detector", "detector.pt", "--segmenter", "segmenter.pt"),
            *("--output", str(output)),
        ]
    )


def test_command_prints_times_sizes_and_problems(
    script,
    pages: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    too_long = "I told you not to come here alone."
    monkeypatch.setattr(script, "LINES", ["What\u0915?!", too_long])
    run(script, pages, tmp_path / "out")

    printed = capsys.readouterr().out
    assert printed.startswith("# HorizontalDrawer and PolyglyphDrawer")
    assert "2 pages, 4 texts" in printed
    assert "Mean time per page" in printed
    assert "Mean font size" in printed
    assert "Pages without text: 3.png" in printed
    assert printed.index("| 2.png") < printed.index("| 10.png")
    assert (
        "| 2: I told you not to come here alone. | 25x25 "
        "| not drawn (does not fit, no message) | not drawn (too_long_at_min_size) |"
    ) in printed
    assert re.search(
        r"\| 1: What\u0915\?! \| \d+x\d+ \| size [\d.]+ "
        r"\| size [\d.]+, drawn without \u0915 U\+0915 \|",
        printed,
    )
    assert (tmp_path / "out/report.md").read_text(encoding="utf-8") in printed


def test_command_saves_each_page_side_by_side(script, pages: Path, tmp_path: Path):
    run(script, pages, tmp_path / "out")

    assert {p.name for p in (tmp_path / "out").glob("*.png")} == {
        "2.png.png",
        "10.png.png",
    }
    picture = cv2.imread(str(tmp_path / "out/2.png.png"))
    height, width = SIZE
    assert picture.shape[1] == 2 * width
    bubbles = picture[-height:][20:200]
    for half in (bubbles[:, :width], bubbles[:, width:]):
        assert (half < 100).sum() > 200


def test_folder_without_pages_is_refused(script, tmp_path: Path):
    with pytest.raises(ValueError, match="has no pages"):
        run(script, tmp_path, tmp_path / "out")
