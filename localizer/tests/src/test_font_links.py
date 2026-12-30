"""The drawers take links to fonts, download them once and refuse bad ones at the start."""

import random
import socket
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
from comic_localizer.core.plugin import (
    ColorDetectionResult,
    Drawer,
    Drawn,
    TranslatorResult,
)
from comic_localizer.drawing.horizontal import HorizontalDrawer
from comic_localizer.drawing.polyglyph import PolyglyphDrawer
from fontTools.ttLib import TTFont
from PIL import ImageFont
from stand_in_hub import served

FONT = Path(__file__).parents[3] / "fonts/LXGWMarkerGothic-Regular.ttf"
DRAWERS = [
    pytest.param(lambda source: HorizontalDrawer(source), id="horizontal"),
    pytest.param(lambda source: PolyglyphDrawer([source]), id="polyglyph"),
]
BOX = np.array([[0, 0], [219, 0], [219, 129], [0, 129]], np.int32)
BLACK_TEXT = ColorDetectionResult(np.zeros(3, np.uint8), 1)

type MakeDrawer = Callable[[str], Drawer]


class FontSite:
    def __init__(self) -> None:
        self.address = ""
        self.files = {"/font.ttf": FONT.read_bytes(), "/page": b"<!doctype html>"}
        self.requests: list[str] = []

    def answer(self, path: str) -> tuple[int, dict[str, str], bytes]:
        self.requests.append(path)
        if path == "/moved.ttf":
            return 302, {"Location": "/font.ttf"}, b""
        content = self.files.get(path)
        return (404, {}, b"") if content is None else (200, {}, content)


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return tmp_path / ".cache/comic-localizer/fonts"


@pytest.fixture
def site() -> Iterator[FontSite]:
    site = FontSite()
    with served(site) as site.address:
        yield site


def saved_files(cache: Path) -> list[Path]:
    return list(cache.iterdir()) if cache.exists() else []


async def picture_of(drawer: Drawer, text: str = "Hello") -> np.ndarray:
    [drawn] = await drawer.draw([BOX], [TranslatorResult(text)], [BLACK_TEXT], [30])
    assert isinstance(drawn, Drawn)
    assert drawn.mask.any()
    return drawn.mask


async def test_polyglyph_draws_with_a_font_from_a_link(site: FontSite):
    linked = await picture_of(PolyglyphDrawer(fonts=[f"{site.address}/font.ttf"]))
    assert np.array_equal(linked, await picture_of(PolyglyphDrawer(fonts=[str(FONT)])))


async def test_horizontal_draws_with_a_font_from_a_link(site: FontSite):
    linked = await picture_of(HorizontalDrawer(font=f"{site.address}/font.ttf"))
    assert np.array_equal(linked, await picture_of(HorizontalDrawer(font=str(FONT))))


async def test_a_link_can_lead_to_another_one(site: FontSite):
    await picture_of(PolyglyphDrawer([f"{site.address}/moved.ttf"]))


async def test_a_letter_that_a_file_lacks_comes_from_a_linked_font(
    site: FontSite, tmp_path: Path
):
    main = TTFont(FONT)
    for table in main["cmap"].tables:
        table.cmap.pop(ord("b"), None)
    main.save(tmp_path / "main.ttf")

    drawer = PolyglyphDrawer([str(tmp_path / "main.ttf"), f"{site.address}/font.ttf"])

    [drawn] = drawer.draw_texts([BOX], [TranslatorResult("b")], [BLACK_TEXT], [30])
    assert drawn.mask.any()
    assert drawn.removed_letters == ()


@pytest.mark.parametrize("make", DRAWERS)
async def test_a_font_is_downloaded_once_and_then_works_offline(make: MakeDrawer):
    site = FontSite()
    with served(site) as address:
        first = await picture_of(make(f"{address}/font.ttf"))
        make(f"{address}/font.ttf")
        assert site.requests == ["/font.ttf"]

    offline = await picture_of(make(f"{address}/font.ttf"))

    assert np.array_equal(first, offline)


@pytest.mark.parametrize("make", DRAWERS)
def test_a_link_without_a_file_is_refused_with_the_reason(
    site: FontSite, cache: Path, make: MakeDrawer
):
    link = f"{site.address}/missing.ttf"
    with pytest.raises(ValueError, match=f'"{link}" .*the server answered 404'):
        make(link)
    assert saved_files(cache) == []


@pytest.mark.parametrize(
    "link", ["http://127.0.0.1:1/font.ttf", "https://", "http://[/font.ttf"]
)
def test_a_link_without_a_server_is_refused(link: str):
    with pytest.raises(ValueError, match=r"could not be downloaded: .+"):
        PolyglyphDrawer([link])


def test_every_link_that_fails_is_named_in_the_error(monkeypatch: pytest.MonkeyPatch):
    def no_internet(host: str | bytes, *_: object, **__: object) -> None:
        if isinstance(host, str):
            host.encode("idna")
        raise socket.gaierror("no internet")

    monkeypatch.setattr(socket, "getaddrinfo", no_internet)
    chance = random.Random(1)
    parts = ["a", "a" * 64, ".", "..", ":", "/", "[", "]", "@", "%", "?", "#"]
    parts += [" ", "\n", "\0", "\udc80", "é", "9" * 9, "font.ttf"]
    made_up = [
        "".join(chance.choices(parts, k=chance.randint(0, 8))) for _ in range(500)
    ]
    for link in [
        "https://raw..example.com/font.ttf",
        *map("https://".__add__, made_up),
    ]:
        with pytest.raises(ValueError, match=r"could not be downloaded: .") as error:
            HorizontalDrawer(link)
        assert f'"{link}"' in str(error.value)


def test_a_failed_download_is_tried_again_at_the_next_start(site: FontSite):
    link = f"{site.address}/late.ttf"
    with pytest.raises(ValueError, match="404"):
        PolyglyphDrawer([link])
    site.files["/late.ttf"] = FONT.read_bytes()
    PolyglyphDrawer([link])


@pytest.mark.parametrize("make", DRAWERS)
@pytest.mark.parametrize("content", [b"<!doctype html>", b"", b"\x00\x01\x00\x00 no"])
def test_a_link_to_something_else_is_refused_and_not_saved(
    site: FontSite, cache: Path, make: MakeDrawer, content: bytes
):
    site.files["/page"] = content
    with pytest.raises(ValueError, match='/page" is not a font'):
        make(f"{site.address}/page")
    assert saved_files(cache) == []


@pytest.mark.parametrize("share", [0.1, 0.5, 0.999])
@pytest.mark.parametrize(
    "header", ["Content-Length: 999999999", "Transfer-Encoding: chunked", "X-Length: ?"]
)
def test_a_download_that_stops_halfway_is_not_used(
    cache: Path, header: str, share: float
):
    font = FONT.read_bytes()
    start = font[: int(len(font) * share)]
    body = b"%x\r\n%s\r\n" % (len(start), start) if "chunked" in header else start
    with socket.create_server(("127.0.0.1", 0)) as server:

        def answer_the_start() -> None:
            connection, _ = server.accept()
            with connection:
                connection.recv(4096)
                head = f"HTTP/1.1 200 OK\r\n{header}\r\n\r\n"
                connection.sendall(head.encode() + body)

        threading.Thread(target=answer_the_start, daemon=True).start()
        with pytest.raises(ValueError, match="could not be downloaded"):
            PolyglyphDrawer([f"http://127.0.0.1:{server.getsockname()[1]}/font.ttf"])
    assert saved_files(cache) == []


async def test_a_broken_file_in_the_cache_is_downloaded_again(
    site: FontSite, cache: Path
):
    link = f"{site.address}/font.ttf"
    PolyglyphDrawer([link])
    [saved] = saved_files(cache)
    saved.write_bytes(FONT.read_bytes()[:1000])

    await picture_of(PolyglyphDrawer([link]))

    assert saved.read_bytes() == FONT.read_bytes()


def test_a_file_that_is_too_large_is_refused(site: FontSite, cache: Path):
    site.files["/large.ttf"] = FONT.read_bytes().ljust(100_000_001, b"\x00")
    with pytest.raises(ValueError, match="has more than 100 MB"):
        PolyglyphDrawer([f"{site.address}/large.ttf"])
    assert saved_files(cache) == []


@pytest.mark.parametrize(
    "source", ["{folder}/font.ttf", "font.ttf", "moved/font.ttf", "{folder}/font.woff"]
)
async def test_horizontal_takes_every_font_that_pillow_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
):
    folder = tmp_path / "fonts"
    folder.mkdir()
    (folder / "font.ttf").write_bytes(FONT.read_bytes())
    woff = TTFont(FONT)
    woff.flavor = "woff"
    woff.save(folder / "font.woff")
    for place_of_installed_fonts in ("WINDIR", "XDG_DATA_HOME"):
        monkeypatch.setenv(place_of_installed_fonts, str(tmp_path))
    source = source.format(folder=folder)
    assert ImageFont.truetype(source, 10).getname()[0] == "LXGW Marker Gothic"

    drawn = await picture_of(HorizontalDrawer(source))

    assert np.array_equal(drawn, await picture_of(HorizontalDrawer(str(FONT))))


def forbid_reading(file: Path) -> None:
    if sys.platform == "win32":
        everyone = "*S-1-1-0"
        command = ["icacls", str(file), "/deny", f"{everyone}:(R)"]
        subprocess.run(command, check=True, capture_output=True)
    else:
        file.chmod(0)


@pytest.mark.parametrize("make", DRAWERS)
@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("missing.ttf", "does not exist"),
        ("no folder/missing.ttf", "does not exist"),
        ("text.ttf", "is not a font"),
        ("folder.ttf", "could not be read: .*(denied|directory)"),
        ("secret.ttf", "could not be read: .*denied"),
    ],
)
def test_a_file_that_cannot_be_used_is_refused_with_the_true_reason(
    tmp_path: Path, make: MakeDrawer, name: str, reason: str
):
    (tmp_path / "text.ttf").write_text("not a font")
    (tmp_path / "folder.ttf").mkdir()
    (tmp_path / "secret.ttf").write_bytes(FONT.read_bytes())
    forbid_reading(tmp_path / "secret.ttf")
    with pytest.raises(ValueError, match=reason) as error:
        make(str(tmp_path / name))
    assert f'"{tmp_path / name}"' in str(error.value)


def test_polyglyph_does_not_replace_a_missing_file_with_an_installed_font(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "fonts").mkdir()
    (tmp_path / "fonts/font.ttf").write_bytes(FONT.read_bytes())
    for place_of_installed_fonts in ("WINDIR", "XDG_DATA_HOME"):
        monkeypatch.setenv(place_of_installed_fonts, str(tmp_path))
    with pytest.raises(ValueError, match="does not exist"):
        PolyglyphDrawer(["moved/font.ttf"])


def test_horizontal_refuses_a_missing_or_broken_font_at_the_start(tmp_path: Path):
    broken = tmp_path / "broken.ttf"
    broken.write_bytes(FONT.read_bytes()[:1000])
    with pytest.raises(ValueError, match=r'"missing\.ttf" does not exist'):
        HorizontalDrawer("missing.ttf")
    with pytest.raises(ValueError, match="is not a font"):
        HorizontalDrawer(str(broken))


def test_the_reason_is_told_if_a_font_cannot_be_saved(site: FontSite, cache: Path):
    cache.parent.mkdir(parents=True)
    cache.write_text("a file where the folder should be")
    with pytest.raises(ValueError, match="could not be saved in"):
        PolyglyphDrawer([f"{site.address}/font.ttf"])
