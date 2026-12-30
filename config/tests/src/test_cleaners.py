import pytest
from pages import ROOT, save_config

from comic_localizer_config import ConfigError, default_registry, read_stages

CLEANERS = [
    ("Fill White", "AllWhiteCleaner"),
    ("OpenCV", "OpenCvCleaner"),
    ("Lama", "LamaCleaner"),
]


def test_a_removed_cleaner_is_refused_with_the_ones_that_exist(tmp_path):
    removed = {"class": "DeepFillV2Cleaner", "args": {"model_path": "deepfill.pt"}}
    path = save_config(tmp_path, cleaner=removed)

    with pytest.raises(ConfigError, match='nothing named "DeepFillV2Cleaner"') as error:
        default_registry().build(read_stages(path)["cleaner"])

    for _, name in CLEANERS:
        assert name in str(error.value)


def test_the_ui_offers_the_three_cleaners(open_ui):
    _, app = open_ui()
    assert app["_choices"]("cleaner") == CLEANERS


@pytest.mark.parametrize("document", ["README.md", "localizer/ARCHITECTURE.md"])
def test_the_documents_only_name_cleaners_that_exist(document: str):
    assert "deepfill" not in (ROOT / document).read_text(encoding="utf-8").lower()
