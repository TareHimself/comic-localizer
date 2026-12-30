from typing import Optional
import numpy as np
from PIL import Image, ImageDraw
import pyphen
import asyncio
from comic_localizer.core.plugin import (
    ColorDetectionResult,
    Drawer,
    DrawResult,
    Drawn,
    NotDrawn,
    TranslatorResult,
)
from comic_localizer.core.typing import Polygon
from comic_localizer.drawing.font_source import local_font
from comic_localizer.drawing.sizes import NO_VISIBLE_LETTERS, SizeSettings
from comic_localizer.utils import (
    FontFitResult,
    find_best_font_size,
    largest_rectangle_inside,
    load_font,
    pil_to_cv2,
    polygon_size,
)

SEARCH_START_SHARE = 2 / 3
DOES_NOT_FIT = "does not fit at the smallest font size"


class HorizontalDrawer(Drawer):
    """Draws text horizontaly"""

    def __init__(
        self,
        font: Optional[str] = None,  # required; see fonts/FONTS.md
        font_scale: float = 1,
        min_font_size_percent: float = 17,
        line_spacing_percent: float = 7,
        hyphenator: Optional[pyphen.Pyphen] = pyphen.Pyphen(lang="en"),
        margin_percent: float = 10,
    ) -> None:
        super().__init__()
        if not font:
            raise ValueError("HorizontalDrawer needs a font (see fonts/FONTS.md)")
        self.font_file = str(local_font(font, search_installed=True))
        self.size_settings = SizeSettings(
            font_scale, min_font_size_percent, line_spacing_percent, margin_percent
        )
        self.hyphenator = hyphenator

    def fit_text(
        self,
        polygon: Polygon,
        translation: TranslatorResult,
        color: ColorDetectionResult,
        max_font_size: float,
    ) -> FontFitResult | None:
        x1, y1, x2, y2 = map(int, largest_rectangle_inside(polygon))
        sizes = self.size_settings.sizes_for(max_font_size)
        largest = max(1, round(sizes.largest))
        smallest = max(1, round(sizes.smallest))
        margin = round(sizes.margin)
        return find_best_font_size(
            translation.text,
            self.font_file,
            (x2 - x1 - margin * 2, y2 - y1 - margin * 2),
            max(smallest, round(largest * SEARCH_START_SHARE)),
            max_font_size=largest,
            min_font_size=smallest,
            line_spacing=round(sizes.line_spacing),
            hyphenator=self.hyphenator,
            outline_size=color.outline_size,
        )

    # TODO make this whole function better
    def draw_text(
        self,
        polygon: Polygon,
        translation: TranslatorResult,
        color: ColorDetectionResult,
        max_font_size: float,
    ) -> DrawResult:
        size = polygon_size(polygon)
        picture = np.zeros((*size, 3), np.uint8)
        mask = np.zeros(size, np.uint8)

        x1, y1, x2, y2 = largest_rectangle_inside(polygon)
        area_w, area_h = int(x2 - x1), int(y2 - y1)

        fit_result = self.fit_text(polygon, translation, color, max_font_size)

        if fit_result is None:
            return NotDrawn(DOES_NOT_FIT)

        # the color at the edge of a letter, so that soft edges do not mix with another one
        edge_color = color.outline_color if color.outline_size > 0 else color.text_color
        as_pil = Image.new("RGB", (area_w, area_h), tuple(map(int, edge_color)))
        mask_as_pil = Image.new("L", (area_w, area_h))

        pen = ImageDraw.Draw(as_pil)

        mask_pen = ImageDraw.Draw(mask_as_pil)

        font = load_font(self.font_file, size=fit_result.font_size)
        text_bounds = np.array(fit_result.wrap.bounds)
        available_space_y = area_h
        centering_offset_y = (available_space_y - text_bounds[1]) / 2

        for i in range(len(fit_result.wrap.lines)):
            line = fit_result.wrap.lines[i]

            text = " ".join(line.words)

            left, _, right, _ = font.getbbox(text)

            w = right + left

            centering_offset_x = (area_w - w) / 2
            x_pos = centering_offset_x
            y_pos = centering_offset_y + line.offset

            pen.text(
                (
                    x_pos,
                    y_pos,
                ),
                str(text),
                fill=(*color.text_color, 255),
                font=font,
                stroke_width=color.outline_size,
                stroke_fill=(
                    (*color.outline_color, 255) if color.outline_size > 0 else None
                ),
            )

            # text mask for compositing
            mask_pen.text(
                (
                    x_pos,
                    y_pos,
                ),
                str(text),
                fill=255,
                font=font,
                stroke_width=color.outline_size,
                stroke_fill=255,
            )

        picture[y1:y2, x1:x2] = pil_to_cv2(as_pil)
        mask[y1:y2, x1:x2] = pil_to_cv2(mask_as_pil)
        if not mask.any():
            return NotDrawn(NO_VISIBLE_LETTERS)
        return Drawn(picture, mask)

    async def draw(
        self,
        polygons: list[Polygon],
        translations: list[TranslatorResult],
        colors: list[ColorDetectionResult],
        max_font_sizes: list[float],
    ) -> list[DrawResult]:
        return await asyncio.gather(
            *[
                asyncio.to_thread(self.draw_text, *given)
                for given in zip(
                    polygons, translations, colors, max_font_sizes, strict=True
                )
            ]
        )
