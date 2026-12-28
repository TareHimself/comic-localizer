import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pages import ROOT

PLUGIN = """
from comic_localizer.core.plugin import OCR, OcrResult
from comic_localizer_config import Integer, Text


class ShoutingOCR(OCR):
    def __init__(self, text: str, marks: int) -> None:
        super().__init__()
        self.text = text + "!" * marks

    async def extract(self, batch):
        return [OcrResult(self.text, "en") for _ in batch]


def register(registry):
    registry.add(
        ShoutingOCR,
        label="Shouting",
        options=[Text("text", "Text"), Integer("marks", "Marks", default=3)],
    )
"""


class ShownError(Exception):
    pass


@pytest.fixture
def install(tmp_path):
    """Lays out a package as pip installs it and returns the folder to search in"""

    def lay_out(code: str = PLUGIN) -> Path:
        folder = tmp_path / "installed"
        info = folder / "shouting_plugins-1.0.dist-info"
        info.mkdir(parents=True)
        (folder / "shouting_plugins.py").write_text(code)
        (info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: shouting-plugins\nVersion: 1.0\n"
        )
        (info / "entry_points.txt").write_text(
            "[comic_localizer.plugins]\nshouting = shouting_plugins:register\n"
        )
        return folder

    yield lay_out
    sys.modules.pop("shouting_plugins", None)


@pytest.fixture
def open_ui(monkeypatch):
    """Runs the app with a stand-in for Gradio, which the test project does not install"""

    def run():
        gradio = MagicMock(Error=ShownError)
        monkeypatch.setitem(sys.modules, "gradio", gradio)
        monkeypatch.setitem(sys.modules, "dotenv", MagicMock())
        app = runpy.run_path(str(ROOT / "ui/gradio_app.py"), run_name="__main__")
        return gradio, app

    return run
