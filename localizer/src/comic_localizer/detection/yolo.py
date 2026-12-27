import numpy as np

from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import (
    Detector,
    DetectionResult,
    BooleanPluginArgument,
    IntPluginArgument,
    PluginArgument,
    StringPluginArgument,
    PytorchDevicePluginArgument,
)
from comic_localizer.core.typing import Vector4i
from comic_localizer.detection.labels import map_classes
from comic_localizer.detection.pieces import (
    PieceSettings,
    detect_in_pieces,
    shared_area,
)
from ultralytics import YOLO
import torch
import asyncio
from comic_localizer.utils import get_default_torch_device


MOSTLY_INSIDE = 0.5


def drop_free_text_in_bubbles(results: list[DetectionResult]) -> list[DetectionResult]:
    """Text found as both is bubble text, whichever of them the model was more sure about"""
    bubbles = [r.bbox for r in results if r.type == DetectionType.TextInBubble]
    return [
        result
        for result in results
        if result.type == DetectionType.TextInBubble
        or not any(_is_mostly_inside(result.bbox, bubble) for bubble in bubbles)
    ]


def _blank_if_missing(value: str | None) -> str:
    return value or ""


def _is_mostly_inside(box: Vector4i, other: Vector4i) -> bool:
    shared = shared_area(box, other)
    return shared > 0 and shared >= MOSTLY_INSIDE * shared_area(box, box)


class YoloDetector(Detector):
    def __init__(
        self,
        model_path: str,
        device: torch.device = get_default_torch_device(),
        confidence=0.3,
        iou=0.3,
        skip_free_text=True,
        label_mapping: str = "",
        split_long_pages: bool = True,
        page_budget: int = PieceSettings.page_budget,
    ):

        super().__init__()
        self.model = YOLO(model=model_path, verbose=False)
        self.device = device
        self.confidence = confidence
        self.iou = iou
        self.skip_free_text = skip_free_text
        self.labels = map_classes(self.model.names, label_mapping)
        self.split_long_pages = split_long_pages
        self.pieces = PieceSettings(page_budget=page_budget)

    def predict(self, batch: list[np.ndarray]) -> list[list[DetectionResult]]:
        found = (
            detect_in_pieces(batch, self._detect_images, self.pieces)
            if self.split_long_pages
            else self._detect_images(batch)
        )
        return [drop_free_text_in_bubbles(results) for results in found]

    def _detect_images(self, images: list[np.ndarray]) -> list[list[DetectionResult]]:
        with torch.inference_mode():
            results = []
            for prediction in self.model.predict(
                [
                    x[..., ::-1] for x in images
                ],  # flip RGB to BGR since ultralytics expects BGR
                device=self.device,
                verbose=False,
                conf=self.confidence,
                iou=self.iou,
            ):
                result: list[DetectionResult] = []
                if prediction.boxes is None:
                    results.append(result)
                    continue
                boxes = prediction.boxes.xyxy.cpu().int().numpy()  # type: ignore[union-attr]
                classes = prediction.boxes.cls.cpu().int()  # type: ignore[union-attr]
                confidence = prediction.boxes.conf.cpu()  # type: ignore[union-attr]

                for bbox, cls, conf in zip(boxes, classes, confidence):
                    label = self.labels[int(cls.item())]
                    if label is None:
                        continue
                    if label == DetectionType.TextOnPage and self.skip_free_text:
                        continue
                    result.append(DetectionResult(label, bbox, conf.item()))

                results.append(result)

            return results

    async def detect(self, frames: list[np.ndarray]) -> list[list[DetectionResult]]:
        return await asyncio.to_thread(self.predict, frames)

    @staticmethod
    def get_name() -> str:
        return "Yolo"

    @staticmethod
    def get_arguments() -> list[PluginArgument]:
        return [
            StringPluginArgument("model_path", "Model Path", "Path to the yolo model"),
            PytorchDevicePluginArgument("device", "Device"),
            BooleanPluginArgument(
                "skip_free_text",
                "Skip Free Text",
                "Only detect text in bubbles",
                True,
            ),
            StringPluginArgument(
                "label_mapping",
                "Label Mapping",
                "What each class of the model means, as name=bubble, name=free or "
                "name=ignore with commas between them. Blank for models that use "
                "text_bubble or bubble, and text_free or text",
                convert_fn=_blank_if_missing,
            ),
            BooleanPluginArgument(
                "split_long_pages",
                "Split Long Pages",
                "Cut long strips into overlapping pieces, so bubbles stay large enough",
                True,
            ),
            IntPluginArgument(
                "page_budget",
                "Page Budget",
                "Pixels that the short side of a page is shrunk to before it is cut "
                f"into pieces, from 1 to {PieceSettings.piece_length}. Larger values "
                "show larger bubbles to the model and make more pieces",
                PieceSettings.page_budget,
            ),
        ]
