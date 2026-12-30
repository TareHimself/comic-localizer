"""Configs name fonts by file or link, and the documents show links that work."""

import re
from pathlib import Path

import httpx
import pytest
import yaml
from pages import FONT, ROOT

from comic_localizer_config import ConfigError, default_registry, read_stages

REGISTRY = default_registry()
GOOGLE_FONT = re.compile(
    r"https://raw\.githubusercontent\.com/google/fonts/[0-9a-f]{40}/ofl/[\w/-]+\.ttf"
)


@pytest.fixture
def requested(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    links: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        links.append(str(request.url))
        return httpx.Response(200, content=Path(FONT).read_bytes())

    client = httpx.Client(transport=httpx.MockTransport(answer))
    monkeypatch.setattr(httpx, "stream", client.stream)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return links


def test_links_and_files_can_be_mixed(requested: list[str]):
    fonts = f"https://a.example/a.ttf; {FONT} ;https://b.example/b%3Bc.ttf"
    REGISTRY.build({"class": "PolyglyphDrawer", "args": {"fonts": fonts}})
    assert requested == ["https://a.example/a.ttf", "https://b.example/b%3Bc.ttf"]


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("HorizontalDrawer", "font_file", "font"),
        ("PolyglyphDrawer", "font_files", "fonts"),
    ],
)
def test_the_old_names_are_refused_with_the_new_ones(name: str, old: str, new: str):
    with pytest.raises(ConfigError, match=f"no option {old}. It has: {new}, "):
        REGISTRY.build({"class": name, "args": {old: FONT}})


def test_the_ui_says_that_fonts_are_files_or_links(open_ui):
    gradio, app = open_ui()
    for name, option, label in (
        ("HorizontalDrawer", "font", "Font"),
        ("PolyglyphDrawer", "fonts", "Fonts"),
    ):
        [shown] = [o for o in REGISTRY.entry(name).options if o.name == option]
        app["_option_component"](shown, "")
        settings = gradio.Textbox.call_args.kwargs
        assert settings["label"] == label
        assert "file" in settings["info"]
        assert "link" in settings["info"]


def test_the_example_config_needs_no_font_file(requested: list[str]):
    drawer = read_stages(ROOT / "cli/example_config.yaml")["drawer"]
    REGISTRY.build(drawer)
    [link] = requested
    assert GOOGLE_FONT.fullmatch(link)
    assert "ComicRelief-Bold" in link


def test_the_documents_list_google_fonts_and_explain_links(requested: list[str]):
    fonts = (ROOT / "fonts/FONTS.md").read_text(encoding="utf-8")
    section = fonts.split("## Google fonts")[1].split("\n## ")[0]
    rows = re.findall(
        r"^\| \[(.+?)\]\((.+?)\) \| (.+?) \| (.+?) \|$", section, re.MULTILINE
    )
    assert len(rows) >= 5
    assert all(GOOGLE_FONT.fullmatch(link) for _, link, _, _ in rows)
    assert "Open Font License" in section
    assert "~/.cache/comic-localizer/fonts" in fonts

    readme = (ROOT / "localizer/README.md").read_text(encoding="utf-8")
    [example] = re.findall(r"```yaml\n(drawer:.*?)```", readme, re.DOTALL)
    [link, _] = yaml.safe_load(example)["drawer"]["args"]["fonts"].split("; ")
    REGISTRY.build({"class": "HorizontalDrawer", "args": {"font": link}})
    assert requested == [link]
