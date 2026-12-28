"""Loads detection models that were saved with torch.export. ARCHITECTURE.md describes the format."""

import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from pydantic import BaseModel, Field, ValidationError
from torch.export.passes import move_to_device_pass

DESCRIPTION = "detector.json"
BOX_VALUES = 4
PROGRAM_BEFORE_TORCH_2_8 = "serialized_exported_program.json"
CHECKED_PAGE_COUNTS = (1, 2)


class ModelFileError(ValueError):
    pass


class _Description(BaseModel):
    classes: list[str] = Field(min_length=1)
    input_size: int = Field(gt=0)


@dataclass(frozen=True)
class DetectionModel:
    network: Callable[[torch.Tensor], torch.Tensor]
    classes: tuple[str, ...]
    input_size: int


def load_detection_model(path: Path, device: torch.device) -> DetectionModel:
    description = _read_description(path)
    try:
        with path.open("rb") as file:
            program = torch.export.load(file)
        network = move_to_device_pass(program, device).module()
    except Exception as error:
        raise ModelFileError(f"{path} could not be loaded: {error}") from error
    for pages in CHECKED_PAGE_COUNTS:
        _check_output(path, network, description, device, pages)
    return DetectionModel(network, tuple(description.classes), description.input_size)


def _read_description(path: Path) -> _Description:
    if not path.is_file():
        raise ModelFileError(f"There is no model file at {path}")
    try:
        with zipfile.ZipFile(path) as archive:
            content = _find_description(path, archive)
            damaged_entry = archive.testzip()
    except (ModelFileError, PermissionError):
        raise
    except Exception as error:
        raise ModelFileError(_not_exported(path)) from error
    if damaged_entry is not None:
        raise ModelFileError(f"{path} is damaged, in its part {damaged_entry}")
    try:
        return _Description.model_validate_json(content)
    except ValidationError as error:
        raise ModelFileError(f"{DESCRIPTION} in {path} is wrong: {error}") from error


def _find_description(path: Path, archive: zipfile.ZipFile) -> bytes:
    if PROGRAM_BEFORE_TORCH_2_8 in archive.namelist():
        raise ModelFileError(
            f"{path} was saved with PyTorch 2.7 or older. "
            "Save it again with PyTorch 2.8 or newer"
        )
    entries = {name.partition("/")[2]: name for name in archive.namelist()}
    if "archive_format" not in entries:
        raise ModelFileError(_not_exported(path))
    entry = entries.get(f"extra/{DESCRIPTION}")
    if entry is None:
        raise ModelFileError(
            f"{path} has no {DESCRIPTION}, which names the classes and the input "
            "size. Save it with torch.export.save(..., extra_files=...)"
        )
    return archive.read(entry)


def _not_exported(path: Path) -> str:
    return (
        f"{path} is not a model saved with torch.export, or it is damaged. "
        "YOLO .pt files have to be exported first"
    )


def _check_output(
    path: Path,
    network: Callable[[torch.Tensor], object],
    description: _Description,
    device: torch.device,
    pages: int,
) -> None:
    size = description.input_size
    blank = torch.zeros((pages, 3, size, size), dtype=torch.uint8, device=device)
    try:
        with torch.inference_mode():
            output = network(blank)
    except Exception as error:
        raise ModelFileError(
            f"{path} does not take {pages} pictures of {size} x {size}: {error}"
        ) from error
    if not isinstance(output, torch.Tensor):
        raise ModelFileError(
            f"{path} gives a {type(output).__name__}, but it has to give one tensor"
        )
    columns = BOX_VALUES + len(description.classes)
    if output.ndim != 3 or output.shape[0] != pages or output.shape[2] != columns:
        raise ModelFileError(
            f"{path} gives the shape {tuple(output.shape)}, but {len(description.classes)} "
            f"classes need ({pages}, boxes, {columns})"
        )
