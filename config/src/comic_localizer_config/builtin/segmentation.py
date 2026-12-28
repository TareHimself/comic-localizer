from comic_localizer.segmentation.text_mask import TextMaskSegmenter

from comic_localizer_config.options import Device, Integer, Text
from comic_localizer_config.registry import Registry


def add_segmenters(registry: Registry) -> None:
    registry.add(
        TextMaskSegmenter,
        label="Text Mask",
        options=[
            Text(
                "repo",
                "Model Repo",
                "HuggingFace model repo id",
                "TareHimself/comic-text-mask",
            ),
            Text(
                "revision", "Revision", "Tag / branch / commit (blank = latest)", "v3"
            ),
            Device("device", "Device"),
            Integer("batch_size", "Batch Size", "Crops per forward pass", 16),
        ],
    )
