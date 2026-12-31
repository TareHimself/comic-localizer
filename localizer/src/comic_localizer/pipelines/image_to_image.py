from comic_localizer.core.constants import DetectionType
from comic_localizer.core.pipeline import Pipeline
from comic_localizer.core.plugin import (
    DetectionResult,
    Translator,
    Detector,
    Segmenter,
    SegmentationResult,
    Cleaner,
    Drawer,
    DrawResult,
    Drawn,
    NotDrawn,
    OCR,
    ColorDetector,
    TranslatorResult,
)
import numpy as np
import cv2
import asyncio
import logging
from comic_localizer.core.typing import Polygon, Vector4i
from comic_localizer.pipelines.ocr_image import text_on_flat_color
from comic_localizer.utils import (
    cut_shared_areas,
    find_bubble_polygon,
    max_font_size_for_page,
    perf_async,
    polygon_size,
)

logger = logging.getLogger(__name__)


class FrameSection:
    def __init__(
        self,
        source_index: int,
        source: np.ndarray,
        section: np.ndarray,
        cleaned_section: np.ndarray,
        mask: np.ndarray,
        text: np.ndarray,
        bbox: Vector4i,
        polygon: Polygon,
        draw_bbox: Vector4i,
    ):
        self.source_index = source_index
        self.source = source
        self.section = section
        self.cleaned_section = cleaned_section
        self.mask = mask
        self.text = text
        self.bbox = bbox
        self.polygon = polygon
        self.draw_bbox = draw_bbox


class TranslatableFrame:
    def __init__(
        self,
        index: int,
        frame: np.ndarray,
        detections: list[DetectionResult],
        segments: list[SegmentationResult],
    ):
        self.index = index
        self.frame = frame
        self.detections = detections
        self.segments = segments


def place_on_page(outline: Polygon) -> tuple[Polygon, Vector4i]:
    """Moves an outline in page pixels to 0, 0 and returns it with its box on the page"""
    x, y = outline.min(axis=0)
    polygon = outline - outline.min(axis=0)
    height, width = polygon_size(polygon)
    return polygon, np.array([x, y, x + width, y + height], np.int32)


def find_text_outline(cleaned_frame: np.ndarray, detection: DetectionResult) -> Polygon:
    """The shape a text may fill, in page pixels"""
    x1, y1, x2, y2 = detection.bbox
    if detection.type == DetectionType.TextOnPage:
        right, bottom = x2 - 1, y2 - 1
        return np.array(
            [[x1, y1], [right, y1], [right, bottom], [x1, bottom]], np.int32
        )
    outline = find_bubble_polygon(cleaned_frame[y1:y2, x1:x2])
    return outline + np.array([x1, y1], outline.dtype)


def describe_size(shape: tuple[int, ...]) -> str:
    height, width, *channels = shape
    return "x".join(str(size) for size in (width, height, *channels))


STAGES: dict[str, type] = {
    "detector": Detector,
    "segmenter": Segmenter,
    "translator": Translator,
    "cleaner": Cleaner,
    "drawer": Drawer,
    "ocr": OCR,
    "color_detector": ColorDetector,
}


def check_stage(stage: str, plugin: object) -> None:
    base = STAGES[stage]
    if not isinstance(plugin, base):
        raise TypeError(
            f"{stage} has to be a {base.__name__}, not {type(plugin).__name__}"
        )


class ImageToImagePipeline(Pipeline):
    def __init__(
        self,
        detector: Detector = Detector(),
        segmenter: Segmenter = Segmenter(),
        translator: Translator = Translator(),
        cleaner: Cleaner = Cleaner(),
        drawer: Drawer = Drawer(),
        ocr: OCR = OCR(),
        color_detector: ColorDetector = ColorDetector(),
    ):
        super().__init__()
        self.translator = translator
        self.detector = detector
        self.segmenter = segmenter
        self.cleaner = cleaner
        self.drawer = drawer
        self.ocr = ocr
        self.color_detector = color_detector
        for stage in STAGES:
            check_stage(stage, getattr(self, stage))

    def make_mask(self, frame: np.ndarray, segments: list[SegmentationResult]):
        h, w = frame.shape[:2]
        result = np.zeros((h, w), dtype=np.uint8)

        # one call per polygon, because one call for all of them empties areas covered twice
        for polygon in (p for s in segments for p in s.polygons):
            cv2.fillPoly(result, [polygon], (255,))

        return result

    # not sure if we could still optimize here ?
    def extract_detected_sections(
        self,
        index: int,
        frame: np.ndarray,
        cleaned_frame: np.ndarray,
        mask: np.ndarray,
        detection: list[DetectionResult],
        segments: list[SegmentationResult],
    ) -> list[FrameSection]:
        sections = []

        for result, segment in zip(detection, segments, strict=True):
            x1, y1, x2, y2 = result.bbox
            own_mask = self.make_mask(frame, [segment])[y1:y2, x1:x2]
            other_mask = cv2.subtract(mask[y1:y2, x1:x2], own_mask)
            polygon, draw_bbox = place_on_page(find_text_outline(cleaned_frame, result))

            sections.append(
                FrameSection(
                    index,
                    frame,
                    frame[y1:y2, x1:x2],
                    cleaned_frame[y1:y2, x1:x2],
                    own_mask,
                    text_on_flat_color(frame[y1:y2, x1:x2], own_mask, other_mask),
                    result.bbox.copy(),
                    polygon,
                    draw_bbox,
                )
            )

        return sections

    @perf_async
    async def extract_detected_sections_batched(
        self,
        frames: list[np.ndarray],
        cleaned_frames: list[np.ndarray],
        masks: list[np.ndarray],
        detections: list[list[DetectionResult]],
        segments: list[list[SegmentationResult]],
    ) -> list[FrameSection]:
        result = []
        for sections in await asyncio.gather(
            *[
                asyncio.to_thread(
                    self.extract_detected_sections,
                    x,
                    frame,
                    cleaned_frame,
                    mask,
                    detection,
                    frame_segments,
                )
                for x, (
                    frame,
                    cleaned_frame,
                    mask,
                    detection,
                    frame_segments,
                ) in enumerate(
                    zip(
                        frames,
                        cleaned_frames,
                        masks,
                        detections,
                        segments,
                        strict=True,
                    )
                )
            ]
        ):
            result += sections

        return result

    def clean_frame_using_masks_and_detections(
        self,
        frame: np.ndarray,
        cleaned_frame: np.ndarray,
        mask: np.ndarray,
        frame_detections: list[DetectionResult],
    ) -> np.ndarray:

        # make a mask of the detection boxes
        detections_mask = np.zeros_like(mask)
        for detection in frame_detections:
            x1, y1, x2, y2 = detection.bbox
            cv2.rectangle(detections_mask, (x1, y1), (x2, y2), 255, thickness=-1)

        # composite the frame with the cleaned frame using the detection mask
        a = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(detections_mask))
        b = cv2.bitwise_and(cleaned_frame, cleaned_frame, mask=detections_mask)
        return cv2.add(a, b)

    @perf_async
    async def clean_frames_using_masks_and_detections(
        self,
        frames: list[np.ndarray],
        cleaned_frames: list[np.ndarray],
        masks: list[np.ndarray],
        detections: list[list[DetectionResult]],
    ) -> list[np.ndarray]:
        return await asyncio.gather(
            *[
                asyncio.to_thread(self.clean_frame_using_masks_and_detections, *args)
                for args in zip(frames, cleaned_frames, masks, detections)
            ]
        )

    def keep_polygons_apart(self, sections: list[FrameSection]):
        outlines = [section.polygon + section.draw_bbox[:2] for section in sections]
        for section, outline in zip(sections, cut_shared_areas(outlines), strict=True):
            section.polygon, section.draw_bbox = place_on_page(outline)

    @perf_async
    async def keep_polygons_apart_batched(self, sections: list[FrameSection]):
        pages: dict[int, list[FrameSection]] = {}
        for section in sections:
            pages.setdefault(section.source_index, []).append(section)
        await asyncio.gather(
            *[
                asyncio.to_thread(self.keep_polygons_apart, page_sections)
                for page_sections in pages.values()
            ]
        )

    def check_drawn_size(
        self, section: FrameSection, translation: TranslatorResult, drawn: Drawn
    ):
        size = polygon_size(section.polygon)
        picture, mask = drawn.picture, drawn.mask
        if picture.shape != (*size, 3) or mask.shape != size:
            raise ValueError(
                f'{type(self.drawer).__name__}: text "{translation.text}" needs a '
                f"{describe_size(size)} RGB picture and a mask of the same size, got "
                f"picture {describe_size(picture.shape)}, mask {describe_size(mask.shape)}"
            )

    def warn_not_drawn(
        self, section: FrameSection, translation: TranslatorResult, reason: str
    ):
        logger.warning(
            '%s: text not drawn (%s), area %s: "%s"',
            type(self.drawer).__name__,
            reason,
            describe_size(polygon_size(section.polygon)),
            translation.text,
        )

    def keep_drawn_sections(
        self,
        sections: list[FrameSection],
        translations: list[TranslatorResult],
        results: list[DrawResult],
    ) -> list[tuple[FrameSection, Drawn]]:
        """Warns about every other section, and its original text stays on the page"""
        kept: list[tuple[FrameSection, Drawn]] = []
        for section, translation, result in zip(
            sections, translations, results, strict=True
        ):
            if isinstance(result, NotDrawn):
                self.warn_not_drawn(section, translation, result.reason)
            else:
                self.check_drawn_size(section, translation, result)
                kept.append((section, result))
        return kept

    def composite_drawn_sections(self, sections: list[tuple[FrameSection, Drawn]]):
        for section, _ in sections:
            section.section[:] = section.cleaned_section

        for section, drawn in sections:
            x1, y1, x2, y2 = section.draw_bbox

            cleaned = section.source[y1:y2, x1:x2]

            alpha = drawn.mask.astype(np.float32) / 255
            alpha = alpha[..., None]  # from (h,w) to (h,w,1)
            section.source[y1:y2, x1:x2] = np.clip(
                drawn.picture * alpha + cleaned * (1.0 - alpha), 0, 255
            ).astype(np.uint8)

    @perf_async
    async def __call__(self, batch: list[np.ndarray]) -> list[np.ndarray]:
        # """
        # Expects all images in batch to be RGB

        # :param self: this instance
        # :param batch: batch of images
        # :type batch: list[np.ndarray]
        # :return: The translated images
        # :rtype: list[np.ndarray]
        # """

        detections = await self.detector(batch)

        results: list[np.ndarray] = []

        translatable_frames: list[TranslatableFrame] = []

        # translate only input with detections
        for i in range(len(batch)):
            if len(detections[i]) == 0:
                # print(f"Skipping {i}, no detections")
                results.append(batch[i])
                continue

            frame = batch[i].copy()
            results.append(frame)
            translatable_frames.append(TranslatableFrame(i, frame, detections[i], []))

        # if no detections no work
        if len(translatable_frames) == 0:
            return results

        # prep for other plugins
        raw_translatable_frames = [item.frame for item in translatable_frames]
        detections = [item.detections for item in translatable_frames]
        segments = await self.segmenter(raw_translatable_frames, detections)

        for item, item_segments in zip(translatable_frames, segments):
            item.segments = item_segments

        # produce segmentation masks that will be used for inpainting (Maybe we push this to the cleaner)
        # create 1d segmentation masks for inpainting
        masks = await asyncio.gather(
            *[
                asyncio.to_thread(self.make_mask, item.frame, item.segments)
                for item in translatable_frames
            ]
        )

        # Produce cleaned frames
        cleaned_frames = await self.cleaner(
            raw_translatable_frames, masks, segments, detections
        )

        final_cleaned_frames = await self.clean_frames_using_masks_and_detections(
            raw_translatable_frames, cleaned_frames, masks, detections
        )

        cleaned_frames = final_cleaned_frames

        # if the default class is passed in, assume we just want the images cleaned
        if type(self.ocr) is OCR:
            for i in range(len(cleaned_frames)):
                results[translatable_frames[i].index] = cleaned_frames[i]

            return results

        # Removed because we only want to clean as much as we need to
        # for i in range(len(cleaned_frames)):
        #     results[translatable_frames[i].index] = cleaned_frames[i].copy()

        # each detection is a section so this is a flat list of all detections (maybe we do some kind of grouping here to help paralelism) in the future
        sections = await self.extract_detected_sections_batched(
            raw_translatable_frames, cleaned_frames, masks, detections, segments
        )

        # perform ocr on each detection
        ocr_results = await self.ocr([section.text for section in sections])

        # no point in working on frames with no text detected
        valid_ocr_indices = [
            i for i in range(len(ocr_results)) if len(ocr_results[i].text.strip()) > 0
        ]

        resize_sections = False

        # Reduce ocr results to only valid ones
        if len(valid_ocr_indices) != len(ocr_results):
            x = [ocr_results[i] for i in valid_ocr_indices]
            ocr_results = x
            resize_sections = True

        # if no ocr we can't translate anything
        if len(valid_ocr_indices) > 0:
            translation_results = await self.translator(ocr_results)

            valid_translation_indices = [
                i
                for i in range(len(translation_results))
                if len(translation_results[i].text.strip()) > 0
            ]

            # Reduce translation results and ocr_indices to only valid ones
            if len(valid_translation_indices) != len(translation_results):
                x = [translation_results[i] for i in valid_translation_indices]
                translation_results = x
                resize_sections = True

            if len(valid_translation_indices) > 0:
                if resize_sections:
                    x = [
                        sections[valid_ocr_indices[i]]
                        for i in valid_translation_indices
                    ]
                    sections = x

                # only do color detection on valid ocr and translation results
                color_detection_results = await self.color_detector(
                    [x.text for x in sections],
                    [x.cleaned_section for x in sections],
                    [x.section for x in sections],
                )

                await self.keep_polygons_apart_batched(sections)

                drawn_results = await self.drawer(
                    [section.polygon for section in sections],
                    translation_results,
                    color_detection_results,
                    [
                        max_font_size_for_page(*section.source.shape[:2])
                        for section in sections
                    ],
                )

                frame_sections = [[] for _ in range(len(raw_translatable_frames))]

                for section, drawn in self.keep_drawn_sections(
                    sections, translation_results, drawn_results
                ):
                    frame_sections[section.source_index].append((section, drawn))

                await asyncio.gather(
                    *[
                        asyncio.to_thread(
                            self.composite_drawn_sections, frame_sections[i]
                        )
                        for i in range(len(raw_translatable_frames))
                    ]
                )

        return results
