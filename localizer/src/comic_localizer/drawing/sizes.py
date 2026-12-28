from dataclasses import dataclass

NO_VISIBLE_LETTERS = "has no visible letters"


@dataclass(frozen=True)
class TextSizes:
    """In pixels"""

    largest: float
    smallest: float
    line_spacing: float
    margin: float


@dataclass(frozen=True)
class SizeSettings:
    """The sizes of a text next to the largest font size it may have"""

    font_scale: float
    min_font_size_percent: float
    line_spacing_percent: float
    margin_percent: float

    def __post_init__(self) -> None:
        if not 0 < self.font_scale < float("inf"):
            raise ValueError(f"font_scale has to be more than 0, not {self.font_scale}")
        if not 0 < self.min_font_size_percent <= 100:
            raise ValueError(
                "min_font_size_percent has to be more than 0 and at most 100, "
                f"not {self.min_font_size_percent}"
            )
        for name in ("line_spacing_percent", "margin_percent"):
            value = getattr(self, name)
            if not 0 <= value < float("inf"):
                raise ValueError(f"{name} has to be at least 0, not {value}")

    def sizes_for(self, max_font_size: float) -> TextSizes:
        if not 0 < max_font_size < float("inf"):
            raise ValueError(
                f"The largest font size has to be more than 0, not {max_font_size}"
            )
        largest = max_font_size * self.font_scale
        return TextSizes(
            largest=largest,
            smallest=largest * self.min_font_size_percent / 100,
            line_spacing=largest * self.line_spacing_percent / 100,
            margin=largest * self.margin_percent / 100,
        )
