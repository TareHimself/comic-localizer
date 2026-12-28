from comic_localizer.cleaning.all_white_cleaner import AllWhiteCleaner
from comic_localizer.cleaning.deepfillv2 import DeepFillV2Cleaner
from comic_localizer.cleaning.lama import LamaCleaner
from comic_localizer.cleaning.opencv import OpenCvCleaner

from comic_localizer_config.options import Device, Integer, Option, Text, Toggle
from comic_localizer_config.registry import Registry


def add_cleaners(registry: Registry) -> None:
    registry.add(AllWhiteCleaner, label="Fill White")
    registry.add(
        OpenCvCleaner,
        label="OpenCV",
        options=[
            Integer("radius", "Radius", "Inpainting radius", 1),
            Toggle("mask_after_inpaint", "Mask After Inpaint", default=False),
        ],
    )
    registry.add(
        DeepFillV2Cleaner,
        label="DeepFillV2",
        options=[
            Text("model_path", "Model Path", "Path to the torchscript model"),
            *_patch_options(),
        ],
    )
    registry.add(
        LamaCleaner,
        label="Lama",
        options=[
            Text(
                "model_path",
                "Model Path",
                "Local torchscript file. Leave blank to download from the Hub.",
                "",
            ),
            Text(
                "repo",
                "Model Repo",
                "HuggingFace repo id (used when Model Path is blank)",
                "TareHimself/AnimeMangaInpainting-torchscript",
            ),
            Text(
                "filename", "Model File", "File within the repo", "anime_manga_lama.pt"
            ),
            Text(
                "revision", "Revision", "Tag / branch / commit (blank = latest)", "v1"
            ),
            *_patch_options(),
        ],
    )


def _patch_options() -> list[Option]:
    return [
        Toggle(
            "inpaint_patches",
            "InPaint Patches",
            "True to inpaint patches instead of the whole image",
            True,
        ),
        Integer(
            "patch_padding",
            "Patch Padding",
            "Padding to apply to patches for inpainting context",
            4,
        ),
        Device("device", "Device"),
        Integer(
            "grouping_bucket_size",
            "Grouping Bucket Size",
            "Pixel bucket size for grouping",
            512,
        ),
        Integer(
            "max_group_pixels",
            "Max Pixels Per Group",
            "Maximum number of pixels in a group "
            "(i.e. sum([width * height for image in group]))",
            2048 * 2048 * 4,
        ),
    ]
