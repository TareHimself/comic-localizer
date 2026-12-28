"""A small model, saved with torch.export, that finds areas painted in one color."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

WHITE = 255
SIZE = 640

type Color = tuple[int, int, int]
type Box = tuple[int, int, int, int]

RED: Color = (250, 0, 0)
GREEN: Color = (0, 250, 0)
BLUE: Color = (0, 0, 250)


@dataclass(frozen=True)
class Paint:
    """What the model says about an area of this color, once for each score"""

    color: Color
    name: str
    scores: tuple[float, ...] = (0.9,)


class _FindsPaint(torch.nn.Module):
    def __init__(self, classes: list[str], paints: list[Paint], smallest: int) -> None:
        super().__init__()
        answers = [(p.color, p.name, score) for p in paints for score in p.scores]
        colors = torch.tensor([color for color, _, _ in answers], dtype=torch.float32)
        scores = [[s if c == name else 0.0 for c in classes] for _, name, s in answers]
        self.register_buffer("colors", colors[None, :, :, None, None])
        self.register_buffer("scores", torch.tensor(scores)[None])
        self.register_buffer("places", torch.arange(SIZE, dtype=torch.float32))
        self.smallest = smallest

    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        distance = (pictures.float()[:, None] - self.colors).abs().sum(dim=2)
        painted = distance < 150
        left, right = self._ends(painted.any(dim=2))
        top, bottom = self._ends(painted.any(dim=3))
        is_seen = (right - left >= self.smallest).float()[..., None]
        boxes = torch.stack([left, top, right, bottom], dim=-1)
        return torch.cat([boxes, self.scores * is_seen], dim=-1)

    def _ends(self, used: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        first = torch.where(used, self.places, float(SIZE)).amin(dim=-1)
        last = torch.where(used, self.places + 1, 0.0).amax(dim=-1)
        return first, last


def save_model(
    path: Path,
    paints: list[Paint],
    classes: list[str] | None = None,
    smallest: int = 1,
    description: str | None = None,
) -> Path:
    classes = classes or sorted({paint.name for paint in paints})
    example = torch.zeros((2, 3, SIZE, SIZE), dtype=torch.uint8)
    program = torch.export.export(
        _FindsPaint(classes, paints, smallest),
        (example,),
        dynamic_shapes=({0: torch.export.Dim("pages")},),
    )
    if description is None:
        description = json.dumps({"classes": classes, "input_size": SIZE})
    extra = {"detector.json": description} if description else {}
    torch.export.save(program, path, extra_files=extra)
    return path


def painted_page(width: int, height: int, areas: list[tuple[Color, Box]]) -> np.ndarray:
    page = np.full((height, width, 3), WHITE, np.uint8)
    for color, (left, top, right, bottom) in areas:
        page[top:bottom, left:right] = color
    return page
