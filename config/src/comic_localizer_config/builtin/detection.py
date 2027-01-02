from comic_localizer.core.constants import DetectionType
from comic_localizer.detection.exported import DEFAULT_CONFIDENCE, ExportedDetector
from comic_localizer.detection.model_download import (
    PUBLISHED_REPO,
    PUBLISHED_REVISION,
)
from comic_localizer.detection.pieces import PieceSettings

from comic_localizer_config.options import Device, Integer, Text, Toggle, is_blank
from comic_localizer_config.registry import Registry

TARGETS = {
    "bubble": DetectionType.TextInBubble,
    "free": DetectionType.TextOnPage,
    "ignore": None,
}


def add_detectors(registry: Registry) -> None:
    registry.add(
        ExportedDetector,
        label="Exported Model",
        options=[
            Text(
                "model_path",
                "Model Path",
                "Local .pt2 file saved with torch.export. Leave blank to download from "
                "the Hub.",
                "",
            ),
            Text(
                "repo",
                "Model Repo",
                "HuggingFace repo id (used when Model Path is blank)",
                PUBLISHED_REPO,
            ),
            Text(
                "revision",
                "Revision",
                "Tag / branch / commit (blank = latest, used when Model Path is blank)",
                PUBLISHED_REVISION,
            ),
            Device("device", "Device"),
            Integer(
                "confidence",
                "Confidence",
                "How sure the model has to be about a box, from 1 to 100 percent",
                DEFAULT_CONFIDENCE,
            ),
            Toggle(
                "skip_free_text", "Skip Free Text", "Only detect text in bubbles", True
            ),
            Text(
                "label_mapping",
                "Label Mapping",
                "What each class of the model means, as name=bubble, name=free or "
                "name=ignore with commas between them. Blank for models that use "
                "text_bubble or bubble, and text_free or text",
                "",
                read=read_label_mapping,
            ),
            Toggle(
                "split_long_pages",
                "Split Long Pages",
                "Cut long strips and double pages into overlapping pieces, so the "
                "model sees the text larger",
                True,
            ),
            Integer(
                "page_budget",
                "Page Budget",
                "Pixels that the short side of a page is shrunk to before it is cut "
                f"into pieces, from 1 to {PieceSettings.piece_length}. Larger values "
                "show larger bubbles to the model and make more pieces",
                PieceSettings.page_budget,
            ),
        ],
    )


def read_label_mapping(text: object) -> dict[str, DetectionType | None] | None:
    """Reads "speech=bubble, sound=ignore". Blank means the names that models often use."""
    if is_blank(text):
        return None
    mapping: dict[str, DetectionType | None] = {}
    for entry in str(text).split(","):
        name, equals, target = (part.strip() for part in entry.rpartition("="))
        if not equals or not name or target.casefold() not in TARGETS:
            raise ValueError(
                f'"{entry.strip()}" is not name=target, with one of these targets: '
                f"{', '.join(TARGETS)}"
            )
        if name.casefold() in (known.casefold() for known in mapping):
            raise ValueError(f'has "{name}" twice')
        mapping[name] = TARGETS[target.casefold()]
    return mapping
