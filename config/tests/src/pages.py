from pathlib import Path

import numpy as np
import yaml
from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import DetectionResult, Detector

ROOT = Path(__file__).parents[3]
FONT = str(ROOT / "fonts/LXGWMarkerGothic-Regular.ttf")
BUBBLE = (40, 30, 240, 170)


class OneBubble(Detector):
    async def detect(self, frames):
        return [
            [DetectionResult(DetectionType.TextInBubble, np.array(BUBBLE), 1.0)]
            for _ in frames
        ]


def white_page() -> np.ndarray:
    return np.full((200, 300, 3), 255, np.uint8)


def save_config(folder: Path, **stages: object) -> Path:
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump({"pipeline": stages}), encoding="utf-8")
    return path


def dark_pixels(image: np.ndarray) -> int:
    return int((image.max(axis=2) < 100).sum())
