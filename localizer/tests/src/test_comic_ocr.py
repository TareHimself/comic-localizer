"""ComicOCR gets its model from a folder, or a stand-in for Hugging Face on this computer."""

import asyncio
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from comic_localizer.ocr.comic_ocr import (
    CROPS_AT_ONCE,
    ComicOCR,
    ComicOcrModelError,
)
from comic_localizer.ocr.comic_picture import fit_on_square
from huggingface_hub import constants
from safetensors.torch import save_file
from tiny_comic_ocr import LONGEST, save_reader_of_colors, save_reader_that_writes
from tiny_models import save_japanese_reader

ROOT = Path(__file__).parents[3]
CPU = torch.device("cpu")
OURS = "TareHimself/comic-ocr"
CROP = np.full((40, 20, 3), 255, np.uint8)


def read(ocr, *crops):
    return [
        (result.language, result.text) for result in asyncio.run(ocr.extract([*crops]))
    ]


@pytest.fixture
def model_that_writes(tmp_path):
    def files_of(*wanted):
        folder = tmp_path / "-".join(wanted).strip("<>").replace(">", "")
        save_reader_that_writes(folder, *wanted)
        return {file.name: file.read_bytes() for file in folder.iterdir()}

    return files_of


@pytest.mark.parametrize(
    ("wanted", "language", "text"),
    [
        (["<ja>", "時", "間"], "ja", "時間"),
        (["<en>", "h", "i", " ", "y", "o", "u", "!"], "en", "hi you!"),
        (["<es>", "s", "i"], "es", "si"),
        (["<ko>", "안", "녕"], "ko", "안녕"),
        (["<zh>", "你", "好"], "zh", "你好"),
        (["<zh>"], "zh", ""),
    ],
)
def test_it_reads_the_text_and_says_the_language(tmp_path, wanted, language, text):
    save_reader_that_writes(tmp_path, *wanted)
    assert read(ComicOCR(str(tmp_path), CPU), CROP) == [(language, text)]


def test_a_model_that_wants_to_start_with_a_letter_still_says_a_language(tmp_path):
    save_reader_that_writes(tmp_path, "a", "b")
    [(language, text)] = read(ComicOCR(str(tmp_path), CPU), CROP)
    assert language in {"ja", "en", "es", "ko", "zh"}
    assert text == "b"


@pytest.mark.parametrize("size", [(1, 1), (3, 900), (900, 3), (28, 28), (500, 700)])
def test_crops_of_any_size_work_and_none_give_no_texts(tmp_path, size):
    save_reader_that_writes(tmp_path, "<en>", "o", "k")
    crop = np.random.default_rng(1).integers(0, 256, (*size, 3), np.uint8)
    ocr = ComicOCR(str(tmp_path), CPU)
    assert read(ocr, crop) == [("en", "ok")]
    assert read(ocr) == []


def test_a_crop_is_shown_whole_on_the_color_of_its_edges():
    crop = np.full((10, 40, 3), (200, 30, 60), np.uint8)
    crop[3:7, 10:30] = 0
    square = fit_on_square(crop, 80)
    assert square.shape == (80, 80, 3)
    assert (square[:30] == (200, 30, 60)).all()
    assert (square[50:] == (200, 30, 60)).all()
    assert (square[38:42, 24:56] == 0).all()


def test_every_text_belongs_to_its_crop(tmp_path):
    save_reader_of_colors(tmp_path)
    ocr = ComicOCR(str(tmp_path), CPU)
    colors = np.random.default_rng(2).integers(0, 256, (2 * CROPS_AT_ONCE + 5, 3))
    crops = [np.full((30, 30, 3), color, np.uint8) for color in colors]

    alone = [read(ocr, crop)[0] for crop in crops]

    assert len(set(alone)) > 5
    assert read(ocr, *crops) == alone


def test_the_published_model_of_the_default_version_is_used(hub, model_that_writes):
    hub.files = {
        (OURS, "v1"): model_that_writes("<en>", "o", "n", "e"),
        (OURS, "main"): model_that_writes("<en>", "n", "e", "w"),
    }
    assert read(ComicOCR(device=CPU), CROP) == [("en", "one")]


def test_repo_and_revision_choose_another_model(hub, model_that_writes):
    hub.files = {
        (OURS, "v2"): model_that_writes("<en>", "t", "w", "o"),
        (OURS, "main"): model_that_writes("<en>", "n", "e", "w"),
        ("me/mine", "v1"): model_that_writes("<ko>", "안"),
    }
    assert read(ComicOCR(device=CPU, revision="v2"), CROP) == [("en", "two")]
    assert read(ComicOCR(device=CPU, repo="me/mine"), CROP) == [("ko", "안")]
    for blank in ("", " "):
        ocr = ComicOCR(blank, CPU, revision=blank)
        assert read(ocr, CROP) == [("en", "new")]


def test_an_own_folder_is_used_without_a_download(hub, tmp_path):
    save_reader_that_writes(tmp_path, "<en>", "m", "y")
    ocr = ComicOCR(str(tmp_path), CPU, repo="not/there", revision="v9")
    assert read(ocr, CROP) == [("en", "my")]
    assert hub.requests == []


def test_a_downloaded_model_works_offline(hub, model_that_writes, monkeypatch):
    hub.files = {(OURS, "v1"): model_that_writes("<en>", "o", "k")}
    ComicOCR(device=CPU)
    hub.requests.clear()
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert read(ComicOCR(device=CPU), CROP) == [("en", "ok")]
    assert hub.requests == []


@pytest.mark.parametrize(
    ("asked", "name"),
    [
        ({"repo": "not/there"}, 'from "not/there", version v1: '),
        ({"revision": "v9"}, f'from "{OURS}", version v9: '),
        ({"repo": "a b", "revision": ""}, 'from "a b", the newest version: '),
        ({"model_path": "my-model"}, "no model folder at my-model"),
    ],
)
def test_a_model_that_does_not_exist_is_named(hub, model_that_writes, asked, name):
    hub.files = {(OURS, "v1"): model_that_writes("<en>", "o", "k")}
    with pytest.raises(ComicOcrModelError, match=re.escape(name)):
        ComicOCR(device=CPU, **asked)


def test_the_config_of_the_model_sets_the_longest_text(tmp_path):
    save_reader_that_writes(tmp_path, "<en>", *"abcdefghijklmnop"[: LONGEST - 2])
    (tmp_path / "generation_config.json").unlink()
    ocr = ComicOCR(str(tmp_path), CPU)
    assert read(ocr, CROP) == [("en", "abcdefghij")]


def test_offline_without_the_model_names_it(hub, monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(ComicOcrModelError, match=f'"{OURS}", version v1'):
        ComicOCR(device=CPU)


def test_a_model_of_another_kind_is_refused(hub, tmp_path):
    save_japanese_reader(tmp_path)
    hub.files = {
        ("some/detector", "v1"): {"model.pt2": b"a detector"},
        ("some/translator", "v1"): {"config.json": b'{"model_type": "t5"}'},
    }
    with pytest.raises(ComicOcrModelError, match="is not a comic OCR model") as error:
        ComicOCR(str(tmp_path), CPU)
    assert str(tmp_path) in str(error.value)
    for repo in ("some/detector", "some/translator"):
        with pytest.raises(ComicOcrModelError, match=f'"{repo}".*not a comic OCR'):
            ComicOCR(device=CPU, repo=repo)


NEEDED_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
]
DAMAGE = {
    "missing": lambda content: None,
    "empty": lambda content: b"",
    "cut off": lambda content: content[: len(content) // 2],
    "other JSON": lambda content: b"{}",
    "a list": lambda content: b"[]",
    "a web page": lambda content: b"<!DOCTYPE html><title>Not found</title>",
}


@pytest.mark.parametrize("lost", NEEDED_FILES)
@pytest.mark.parametrize("is_offline", [True, False])
def test_a_download_that_stopped_is_not_blamed_on_the_model(
    hub, model_that_writes, monkeypatch, lost, is_offline
):
    hub.files = {(OURS, "v1"): model_that_writes("<en>", "o", "k")}
    ComicOCR(device=CPU)
    for cached in Path(constants.HF_HUB_CACHE).rglob(f"snapshots/*/{lost}"):
        cached.unlink()
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", is_offline)
    hub.refusal = 403

    with pytest.raises(ComicOcrModelError, match=f'"{OURS}", version v1') as error:
        ComicOCR(device=CPU)

    assert "not a comic OCR model" not in str(error.value)


@pytest.mark.parametrize("damage", DAMAGE)
@pytest.mark.parametrize("file", NEEDED_FILES)
def test_a_damaged_file_stops_loading_and_the_folder_is_named(tmp_path, file, damage):
    save_reader_that_writes(tmp_path, "<en>", "o", "k")
    content = DAMAGE[damage]((tmp_path / file).read_bytes())
    (tmp_path / file).unlink()
    if content is not None:
        (tmp_path / file).write_bytes(content)
    with pytest.raises(ComicOcrModelError) as error:
        ComicOCR(str(tmp_path), CPU)
    assert str(tmp_path) in str(error.value)


@pytest.mark.parametrize(
    "tokens", [[], ["<s_iitcdip>"], ["<ja>", "<sep_token>"], ["ja"], {"a": "<ja>"}]
)
def test_tokens_that_are_not_languages_are_refused(tmp_path, tokens):
    save_reader_that_writes(tmp_path, "<en>", "o", "k")
    change(tmp_path / "tokenizer_config.json", extra_special_tokens=tokens)
    with pytest.raises(ComicOcrModelError, match="not a comic OCR model"):
        ComicOCR(str(tmp_path), CPU)


def test_a_model_for_pictures_that_are_not_square_is_refused(tmp_path):
    save_reader_that_writes(tmp_path, "<en>", "o", "k")
    encoder = json.loads((tmp_path / "config.json").read_text("utf-8"))["encoder"]
    change(tmp_path / "config.json", encoder=encoder | {"image_size": [28, 56]})
    with pytest.raises(ComicOcrModelError, match="not a comic OCR model"):
        ComicOCR(str(tmp_path), CPU)


def test_weights_of_another_model_are_refused(tmp_path):
    save_reader_that_writes(tmp_path, "<en>", "o", "k")
    save_file(
        {"other": torch.zeros(2)}, tmp_path / "model.safetensors", {"format": "pt"}
    )
    with pytest.raises(ComicOcrModelError, match="weights are missing"):
        ComicOCR(str(tmp_path), CPU)


def test_letters_that_the_model_does_not_know_are_refused(tmp_path):
    save_reader_that_writes(tmp_path, "<en>", "o", "k")
    change(tmp_path / "tokenizer_config.json", extra_special_tokens=["<ja>", "<fr>"])
    with pytest.raises(ComicOcrModelError, match="more letters than the model"):
        ComicOCR(str(tmp_path), CPU)


def change(file, **values):
    described = json.loads(file.read_text("utf-8"))
    file.write_text(json.dumps(described | values), encoding="utf-8")


def test_documents_say_how_to_use_the_ocr_and_an_own_model():
    readme = (ROOT / "README.md").read_text("utf-8")
    assert OURS in readme[readme.index("## Models Included") :]
    guide = (ROOT / "localizer/README.md").read_text("utf-8")
    [section] = re.findall(r"^## Comic OCR$(.*?)^## ", guide, re.DOTALL | re.MULTILINE)
    for word in ("`ComicOCR`", OURS, "`revision`", "`repo`", "`model_path`"):
        assert word in section
    architecture = (ROOT / "localizer/ARCHITECTURE.md").read_text("utf-8")
    for word in (*NEEDED_FILES, "n_positions"):
        assert f"`{word}`" in architecture
