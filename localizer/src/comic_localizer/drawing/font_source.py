"""Finds the font files of the drawers, and downloads those given as a link."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from PIL import ImageFont

LINK_STARTS = ("https://", "http://")
LARGEST_DOWNLOAD_MB = 100
SECONDS_WITHOUT_DATA = 30


class FontError(ValueError):
    pass


def local_font(source: str, search_installed: bool = False) -> Path:
    """The font file of a path or link. A link is downloaded the first time only."""
    if source.lower().startswith(LINK_STARTS):
        return _downloaded(source)
    path = (search_installed and _found_by_pillow(source)) or Path(source)
    try:
        content = path.read_bytes()
    except FileNotFoundError as error:
        raise FontError(f'The font "{source}" does not exist') from error
    except (OSError, ValueError) as error:
        raise FontError(f'The font "{source}" could not be read: {error}') from error
    if not _is_font(content):
        raise FontError(f'"{source}" is not a font')
    return path


def _found_by_pillow(source: str) -> Path | None:
    """Pillow opens the path, or else an installed font with the same file name."""
    try:
        return Path(str(ImageFont.truetype(source, size=10).path))
    except (OSError, ValueError):
        return None


def _downloaded(link: str) -> Path:
    cached = _cache_folder() / sha256(link.encode(errors="surrogatepass")).hexdigest()
    if cached.is_file() and _is_font(cached.read_bytes()):
        return cached
    content = _download(link)
    if not _is_font(content):
        raise FontError(
            f'"{link}" is not a font. The link has to lead to the font file itself'
        )
    try:
        _save_whole(content, cached)
    except OSError as error:
        raise FontError(
            f'The font "{link}" could not be saved in {cached.parent}: {error}'
        ) from error
    return cached


def _cache_folder() -> Path:
    return Path.home() / ".cache/comic-localizer/fonts"


def _download(link: str) -> bytes:
    try:
        with httpx.stream(
            "GET", link, follow_redirects=True, timeout=SECONDS_WITHOUT_DATA
        ) as response:
            return _whole_content(response.raise_for_status())
    except Exception as error:
        raise FontError(
            f'The font "{link}" could not be downloaded: {_reason(error)}'
        ) from error


def _whole_content(response: httpx.Response) -> bytes:
    if not response.headers.keys() & {"content-length", "transfer-encoding"}:
        raise FontError(
            "the server does not say how long the file is, "
            "so a download that stops halfway would look complete"
        )
    content = bytearray()
    for part in response.iter_bytes():
        content += part
        if len(content) > LARGEST_DOWNLOAD_MB * 1_000_000:
            raise FontError(f"it has more than {LARGEST_DOWNLOAD_MB} MB")
    return bytes(content)


def _reason(error: Exception) -> str:
    match error:
        case httpx.HTTPStatusError():
            return f"the server answered {error.response.status_code}"
        case httpx.TimeoutException():
            return f"the server sent nothing for {SECONDS_WITHOUT_DATA} seconds"
        case _:
            return str(error) or type(error).__name__


def _is_font(content: bytes) -> bool:
    try:
        ImageFont.truetype(BytesIO(content), size=10)
    except OSError:
        return False
    return True


def _save_whole(content: bytes, path: Path) -> None:
    """Other programs see the whole file or none, also when this one is stopped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as part:
        unfinished = Path(part.name)
        try:
            part.write(content)
            part.close()
            unfinished.replace(path)
        except BaseException:
            part.close()
            unfinished.unlink(missing_ok=True)
            raise
