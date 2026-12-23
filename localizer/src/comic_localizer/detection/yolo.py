import numpy as np

from comic_localizer.core.constants import DetectionType
from comic_localizer.core.plugin import (
    Detector,
    DetectionResult,
    BooleanPluginArgument,
    PluginArgument,
    StringPluginArgument,
    PytorchDevicePluginArgument,
)
from comic_localizer.core.typing import Vector4i
from comic_localizer.detection.labels import map_classes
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
    start = np.maximum(box[:2], other[:2])
    end = np.minimum(box[2:], other[2:])
    if (end <= start).any():
        return False
    return bool(np.prod(end - start) >= MOSTLY_INSIDE * np.prod(box[2:] - box[:2]))


class YoloDetector(Detector):
    def __init__(
        self,
        model_path: str,
        device: torch.device = get_default_torch_device(),
        confidence=0.3,
        iou=0.3,
        skip_free_text=True,
        label_mapping: str = "",
    ):

        super().__init__()
        self.model = YOLO(model=model_path, verbose=False)
        self.device = device
        self.confidence = confidence
        self.iou = iou
        self.skip_free_text = skip_free_text
        self.labels = map_classes(self.model.names, label_mapping)

    def predict(self, batch: list[np.ndarray]):
        with torch.inference_mode():
            results = []
            for prediction in self.model.predict(
                [
                    x[..., ::-1] for x in batch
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

                results.append(drop_free_text_in_bubbles(result))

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
        ]
