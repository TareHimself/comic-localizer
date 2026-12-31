import re
from pathlib import Path

LOCALIZER = Path(__file__).parents[2]
PACKAGE = LOCALIZER / "src/comic_localizer"
DOCUMENT = (LOCALIZER / "ARCHITECTURE.md").read_text(encoding="utf-8")
NAMES_IN_CODE = set(
    re.findall(
        r"\w+",
        "\n".join(path.read_text(encoding="utf-8") for path in PACKAGE.rglob("*.py")),
    )
)
FOLDERS = {path.name for path in PACKAGE.iterdir() if path.is_dir()}
HUGGING_FACE_NAMES = {
    "decoder_start_token_id",
    "eos_token_id",
    "n_positions",
    "pad_token_id",
    "save_pretrained",
}


def names_like_code() -> set[str]:
    """Quoted names such as `cut_shared_areas` or `FrameSection`"""
    names = set(re.findall(r"`([A-Za-z]\w*)`", DOCUMENT))
    return {name for name in names if "_" in name or re.search(r"[a-z][A-Z]", name)}


def test_the_package_layout_lists_every_folder_and_module():
    listed = re.findall(r"^[├└]── ([\w.]+)", DOCUMENT, re.MULTILINE)
    present = [
        path.name
        for path in PACKAGE.iterdir()
        if not path.name.startswith("__")
        and (path.suffix == ".py" or any(path.glob("*.py")))
    ]
    assert sorted(listed) == sorted(present)


def test_every_module_of_the_pipelines_is_explained():
    for module in (PACKAGE / "pipelines").glob("[!_]*.py"):
        assert f"`pipelines/{module.name}`" in DOCUMENT


def test_every_module_the_document_names_exists():
    for name in set(re.findall(r"`([\w/]+\.py)`", DOCUMENT)):
        folders = (LOCALIZER, LOCALIZER.parent, PACKAGE, LOCALIZER / "tests/src")
        assert any((folder / name).exists() for folder in folders), name


def test_every_name_the_document_quotes_is_in_the_code():
    assert len(names_like_code()) > 50
    assert not names_like_code() - NAMES_IN_CODE - FOLDERS - HUGGING_FACE_NAMES
