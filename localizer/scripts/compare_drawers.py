"""Draws the same texts on real pages with HorizontalDrawer and PolyglyphDrawer and compares them."""

import argparse
import asyncio
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from statistics import mean, median
from typing import override

import cv2
import numpy as np
import polyglyph as pg
from comic_localizer.cleaning.opencv import OpenCvCleaner
from comic_localizer.color_detection.basic import BasicColorDetector
from comic_localizer.core.plugin import (
    ColorDetectionResult,
    Detector,
    Drawer,
    OcrResult,
    Segmenter,
    Translator,
    TranslatorResult,
)
from comic_localizer.core.typing import Polygon
from comic_localizer.detection.yolo import YoloDetector
from comic_localizer.drawing.horizontal import HorizontalDrawer
from comic_localizer.drawing.polyglyph import (
    DrawnText,
    PolyglyphDrawer,
    describe_problem,
)
from comic_localizer.ocr.debug import DebugOCR
from comic_localizer.pipelines.image_to_image import (
    FrameSection,
    ImageToImagePipeline,
    describe_size,
)
from comic_localizer.segmentation.yolo import YoloSegmenter
from comic_localizer.utils import (
    find_best_font_size,
    largest_rectangle_inside,
    natural_sort_key,
    polygon_size,
)
from numpy.typing import NDArray

Image = NDArray[np.uint8]

DEFAULT_OUTPUT = Path(__file__).parents[1] / ".local" / "drawer-comparison"
PAGE_ENDINGS = {".jpg", ".jpeg", ".png", ".webp"}
ROUNDS = 5
MAX_FONT_SIZE = 30
MIN_FONT_SIZE = 5
LINE_SPACING = 2
MARGIN = 3
HORIZONTAL_START_SIZE = 20
TITLE_HEIGHT = 40
LINES = [
    "What?!",
    "I told you not to come here alone.",
    "So that is the power of the seventh division...",
    "Run!",
    "Do you really think that you can defeat me with something like that?",
    "Hmph.",
    "Wait \u2014 that is not what I meant!",
    "Everyone, get behind the barrier right now!",
    "Incomprehensible!",
    "I'm sorry. I couldn't protect her.",
    "This is absolutely unbelievable. The transformation was supposed to be impossible!",
    "Yes, captain.",
]
KNOWN_DIFFERENCES = """\
## Why the drawers differ

- `HorizontalDrawer` fits the text into the largest rectangle inside the bubble. `PolyglyphDrawer` fills the shape of the bubble.
- `HorizontalDrawer` draws a placeholder for a letter the font does not have. `PolyglyphDrawer` removes the letter and reports it.
- `HorizontalDrawer` leaves out a text that does not fit without a message.
- `HorizontalDrawer` takes the line height from the letters in the line. Polyglyph takes it from the font, so its lines are further apart.
- `HorizontalDrawer` adds the outline once per letter when it estimates a line's width, so it breaks lines earlier.
- `HorizontalDrawer` splits a word at most once, so a long word gets a small font size.
- `HorizontalDrawer` ignores the empty space above the letters, so its text sits lower.
- `HorizontalDrawer` tries whole font sizes only.
"""


@dataclass(frozen=True)
class DrawerInput:
    polygons: list[Polygon]
    translations: list[TranslatorResult]
    colors: list[ColorDetectionResult]


@dataclass(frozen=True)
class PreparedPage:
    name: str
    image: Image
    sections: list[FrameSection]
    drawer_input: DrawerInput


@dataclass(frozen=True)
class NotDrawn:
    reason: str


type FontSize = float | NotDrawn


@dataclass(frozen=True)
class ComparedText:
    text: str
    area: str
    horizontal: FontSize
    polyglyph: FontSize
    polyglyph_problem: str | None


@dataclass(frozen=True)
class ComparedPage:
    name: str
    texts: list[ComparedText]
    horizontal_ms: float
    polyglyph_ms: float


class FixedTexts(Translator):
    """Hands out the fixed lines in turn, so that no paid translation is needed"""

    def __init__(self) -> None:
        super().__init__()
        self.lines: Iterator[str] = cycle(LINES)

    @override
    async def translate(self, batch: list[OcrResult]) -> list[TranslatorResult]:
        return [TranslatorResult(next(self.lines)) for _ in batch]


class InputRecorder(Drawer):
    """Keeps what a drawer is given and draws nothing"""

    def __init__(self) -> None:
        super().__init__()
        self.recorded: DrawerInput | None = None

    @override
    async def draw(
        self,
        polygons: list[Polygon],
        translations: list[TranslatorResult],
        colors: list[ColorDetectionResult],
    ) -> list[tuple[Image, Image]]:
        self.recorded = DrawerInput(polygons, translations, colors)
        return await super().draw(polygons, translations, colors)


class PagePreparation(ImageToImagePipeline):
    """Runs every stage before drawing, once per page"""

    def __init__(self, detector: Detector, segmenter: Segmenter) -> None:
        self.recorder = InputRecorder()
        self.sections: list[FrameSection] = []
        super().__init__(
            detector=detector,
            segmenter=segmenter,
            translator=FixedTexts(),
            cleaner=OpenCvCleaner(),
            drawer=self.recorder,
            ocr=DebugOCR("text"),
            color_detector=BasicColorDetector(),
        )

    @override
    def composite_drawn_sections(
        self, sections: list[tuple[FrameSection, Image, Image]]
    ) -> None:
        self.sections = [section for section, _, _ in sections]

    async def prepare(self, name: str, image: Image) -> PreparedPage | None:
        self.recorder.recorded = None
        await self([image])
        if self.recorder.recorded is None:
            return None
        return PreparedPage(name, image, self.sections, self.recorder.recorded)


def read_page(path: Path) -> Image:
    image = cv2.imdecode(
        np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR_RGB
    )
    if image is None:
        raise ValueError(f"{path} is not a readable picture")
    return image.astype(np.uint8)


def find_pages(folder: Path) -> list[Path]:
    pages = [path for path in folder.iterdir() if path.suffix.lower() in PAGE_ENDINGS]
    if not pages:
        raise ValueError(f"{folder} has no pages ({', '.join(sorted(PAGE_ENDINGS))})")
    return sorted(pages, key=lambda path: natural_sort_key(path.name))


def put_on_page(page: PreparedPage, drawn: list[tuple[Image, Image]]) -> Image:
    result = page.image.copy()

    def on_result(section: FrameSection) -> FrameSection:
        x1, y1, x2, y2 = section.bbox
        return FrameSection(
            section.source_index,
            result,
            result[y1:y2, x1:x2],
            section.cleaned_section,
            section.mask,
            section.text,
            section.bbox,
            section.polygon,
            section.draw_bbox,
        )

    ImageToImagePipeline().composite_drawn_sections(
        [
            (on_result(section), picture, mask)
            for section, (picture, mask) in zip(page.sections, drawn, strict=True)
        ]
    )
    return result


def with_title(image: Image, title: str) -> Image:
    strip = np.full((TITLE_HEIGHT, image.shape[1], 3), 255, np.uint8)
    cv2.putText(strip, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return np.vstack([strip, image])


def save_side_by_side(path: Path, horizontal: Image, polyglyph: Image) -> None:
    picture = np.hstack(
        [
            with_title(horizontal, "HorizontalDrawer"),
            with_title(polyglyph, "PolyglyphDrawer"),
        ]
    )
    encoded = cv2.imencode(".png", cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))[1]
    path.write_bytes(encoded.tobytes())


async def time_drawing(drawer: Drawer, given: DrawerInput) -> float:
    start = time.perf_counter()
    await drawer.draw(given.polygons, given.translations, given.colors)
    return (time.perf_counter() - start) * 1000


async def time_both(
    horizontal: HorizontalDrawer, polyglyph: PolyglyphDrawer, given: DrawerInput
) -> tuple[float, float]:
    logging.disable(logging.WARNING)
    try:
        rounds = [
            (
                await time_drawing(horizontal, given),
                await time_drawing(polyglyph, given),
            )
            for _ in range(ROUNDS)
        ]
    finally:
        logging.disable(logging.NOTSET)
    return median(first for first, _ in rounds), median(second for _, second in rounds)


def rectangle_size(polygon: Polygon) -> tuple[int, int]:
    """Width and height of the rectangle that HorizontalDrawer fits the text into"""
    x1, y1, x2, y2 = map(int, largest_rectangle_inside(polygon))
    return x2 - x1, y2 - y1


def horizontal_font_size(
    drawer: HorizontalDrawer,
    font: Path,
    rectangle: tuple[int, int],
    translation: TranslatorResult,
    color: ColorDetectionResult,
) -> FontSize:
    """Repeats the search in HorizontalDrawer.draw_text, which does not report its result"""
    width, height = rectangle
    fit = find_best_font_size(
        translation.text,
        str(font),
        (width - 2 * MARGIN, height - 2 * MARGIN),
        HORIZONTAL_START_SIZE,
        max_font_size=MAX_FONT_SIZE,
        min_font_size=MIN_FONT_SIZE,
        line_spacing=LINE_SPACING,
        hyphenator=drawer.hyphenator,
        outline_size=color.outline_size,
    )
    return (
        NotDrawn("not drawn (does not fit, no message)")
        if fit is None
        else fit.font_size
    )


def polyglyph_font_size(text: DrawnText) -> FontSize:
    if isinstance(text.result, pg.DrawError):
        return NotDrawn(describe_problem(text) or text.result.reason)
    return text.result.size


class Comparison:
    def __init__(self, font: Path, output: Path) -> None:
        self.font = font
        self.output = output
        self.horizontal = HorizontalDrawer(
            str(font),
            max_font_size=MAX_FONT_SIZE,
            min_font_size=MIN_FONT_SIZE,
            line_spacing=LINE_SPACING,
            margin=MARGIN,
        )
        self.polyglyph = PolyglyphDrawer(
            [str(font)],
            max_font_size=MAX_FONT_SIZE,
            min_font_size=MIN_FONT_SIZE,
            line_spacing=LINE_SPACING,
            margin=MARGIN,
        )

    async def compare(self, page: PreparedPage) -> ComparedPage:
        given = page.drawer_input
        inputs = (given.polygons, given.translations, given.colors)
        save_side_by_side(
            self.output / f"{page.name}.png",
            put_on_page(page, await self.horizontal.draw(*inputs)),
            put_on_page(page, await self.polyglyph.draw(*inputs)),
        )
        horizontal_ms, polyglyph_ms = await time_both(
            self.horizontal, self.polyglyph, given
        )
        return ComparedPage(
            page.name, self.compare_texts(given), horizontal_ms, polyglyph_ms
        )

    def compare_texts(self, given: DrawerInput) -> list[ComparedText]:
        drawn = self.polyglyph.draw_texts(
            given.polygons, given.translations, given.colors
        )
        return [
            ComparedText(
                translation.text,
                describe_size(polygon_size(polygon)),
                horizontal_font_size(
                    self.horizontal,
                    self.font,
                    rectangle_size(polygon),
                    translation,
                    color,
                ),
                polyglyph_font_size(text),
                describe_problem(text),
            )
            for polygon, translation, color, text in zip(
                given.polygons, given.translations, given.colors, drawn, strict=True
            )
        ]


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines) + "\n"


def show(size: FontSize) -> str:
    return size.reason if isinstance(size, NotDrawn) else f"size {size:.1f}"


def show_polyglyph(text: ComparedText) -> str:
    if isinstance(text.polyglyph, NotDrawn) or text.polyglyph_problem is None:
        return show(text.polyglyph)
    return f"{show(text.polyglyph)}, {text.polyglyph_problem}"


def mean_sizes(texts: list[ComparedText]) -> list[str]:
    drawn_by_both = [
        (text.horizontal, text.polyglyph)
        for text in texts
        if not isinstance(text.horizontal, NotDrawn)
        and not isinstance(text.polyglyph, NotDrawn)
    ]
    if not drawn_by_both:
        return ["none", "none"]
    return [f"{mean(sizes):.1f}" for sizes in zip(*drawn_by_both, strict=True)]


def write_report(pages: list[ComparedPage], pages_without_text: list[str]) -> str:
    texts = [text for page in pages for text in page.texts]
    missed_by_horizontal = sum(isinstance(text.horizontal, NotDrawn) for text in texts)
    missed_by_polyglyph = sum(isinstance(text.polyglyph, NotDrawn) for text in texts)
    changed = sum(
        text.polyglyph_problem is not None and not isinstance(text.polyglyph, NotDrawn)
        for text in texts
    )
    horizontal_size, polyglyph_size = mean_sizes(texts)
    summary = table(
        ["", "HorizontalDrawer", "PolyglyphDrawer"],
        [
            [
                "Mean time per page",
                f"{mean(page.horizontal_ms for page in pages):.1f} ms",
                f"{mean(page.polyglyph_ms for page in pages):.1f} ms",
            ],
            ["Mean font size, texts drawn by both", horizontal_size, polyglyph_size],
            ["Texts not drawn", str(missed_by_horizontal), str(missed_by_polyglyph)],
            ["Texts drawn without a missing letter", "not reported", str(changed)],
        ],
    )
    per_page = table(
        [
            "Page",
            "Texts",
            "Horizontal ms",
            "Polyglyph ms",
            "Horizontal size",
            "Polyglyph size",
        ],
        [
            [
                page.name,
                str(len(page.texts)),
                f"{page.horizontal_ms:.1f}",
                f"{page.polyglyph_ms:.1f}",
                *mean_sizes(page.texts),
            ]
            for page in pages
        ],
    )
    missed = table(
        ["Page", "Text", "Bubble", "HorizontalDrawer", "PolyglyphDrawer"],
        [
            [
                page.name,
                f"{number}: {text.text}",
                text.area,
                show(text.horizontal),
                show_polyglyph(text),
            ]
            for page in pages
            for number, text in enumerate(page.texts, start=1)
            if isinstance(text.horizontal, NotDrawn)
            or text.polyglyph_problem is not None
        ],
    )
    return "\n".join(
        [
            "# HorizontalDrawer and PolyglyphDrawer",
            "",
            f"{len(pages)} pages, {len(texts)} texts, {ROUNDS} rounds. "
            f"Font size {MIN_FONT_SIZE} to {MAX_FONT_SIZE}, line spacing {LINE_SPACING}, "
            f"margin {MARGIN}. The time of a page is the median round.",
            "",
            summary,
            f"Pages without text: {', '.join(pages_without_text) or 'none'}",
            "",
            "## Pages",
            "",
            per_page,
            "## Texts not drawn or changed",
            "",
            missed,
            KNOWN_DIFFERENCES,
        ]
    )


async def compare_folder(
    preparation: PagePreparation, comparison: Comparison, folder: Path
) -> str:
    compared: list[ComparedPage] = []
    without_text: list[str] = []
    for path in find_pages(folder):
        page = await preparation.prepare(path.name, read_page(path))
        if page is None:
            without_text.append(path.name)
        else:
            compared.append(await comparison.compare(page))
    if not compared:
        raise ValueError(f"no page in {folder} has text")
    return write_report(compared, without_text)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=Path, required=True, help="folder of pages")
    parser.add_argument("--font", type=Path, required=True, help="font file")
    parser.add_argument("--detector", required=True, help="YOLO detection model")
    parser.add_argument("--segmenter", required=True, help="YOLO segmentation model")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    options = parser.parse_args(arguments)

    options.output.mkdir(parents=True, exist_ok=True)
    report = asyncio.run(
        compare_folder(
            PagePreparation(
                YoloDetector(options.detector), YoloSegmenter(options.segmenter)
            ),
            Comparison(options.font, options.output),
            options.pages,
        )
    )
    (options.output / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Pictures and report: {options.output}")


if __name__ == "__main__":
    main()
