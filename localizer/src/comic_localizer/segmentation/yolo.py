import numpy as np

from comic_localizer.core.plugin import (
    DetectionResult,
    PluginArgument,
    PytorchDevicePluginArgument,
    StringPluginArgument,
    Segmenter,
    SegmentationResult,
)
from comic_localizer.segmentation.assign import FoundText, assign_text
from ultralytics import YOLO
import torch
import asyncio
from comic_localizer.utils import get_default_torch_device


class YoloSegmenter(Segmenter):
    def __init__(
        self, model_path: str, device: torch.device = get_default_torch_device()
    ):

        super().__init__()
        self.model = YOLO(model=model_path, verbose=False)
        self.device = device

    def predict(
        self, batch: list[np.ndarray], detections: list[list[DetectionResult]]
    ) -> list[list[SegmentationResult]]:
        with torch.inference_mode():
            results: list[list[FoundText]] = []
            for prediction in self.model.predict(
                [
                    x[..., ::-1] for x in batch
                ],  # flip RGB to BGR since ultralytics expects BGR
                conf=0.1,
                device=self.device,
                verbose=False,
            ):
                result: list[FoundText] = []

                if prediction.masks is not None and prediction.boxes is not None:
                    confidence: list[float] = prediction.boxes.conf.tolist()  # type: ignore[union-attr]
                    masks = prediction.masks.xy

                    result = [
                        FoundText(mask.astype(np.int32), conf)
                        for mask, conf in zip(masks, confidence)
                        if len(mask) > 0
                    ]

                results.append(result)

            return [
                assign_text(found, frame_detections, frame.shape[:2])
                for found, frame_detections, frame in zip(
                    results, detections, batch, strict=True
                )
            ]

    async def segment(
        self,
        frames: list[np.ndarray],
        detections: list[list[DetectionResult]],
    ) -> list[list[SegmentationResult]]:
        return await asyncio.to_thread(self.predict, frames, detections)

    @staticmethod
    def get_name() -> str:
        return "Yolo"

    @staticmethod
    def get_arguments() -> list[PluginArgument]:
        return [
            StringPluginArgument("model_path", "Model Path", "Path to the yolo model"),
            PytorchDevicePluginArgument("device", "Device"),
        ]
