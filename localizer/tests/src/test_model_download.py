"""The detector gets its model from a stand-in for Hugging Face on this computer."""

import re
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import torch
import yaml
from comic_localizer.detection.exported import ExportedDetector
from comic_localizer.detection.model_file import ModelFileError
from huggingface_hub import constants
from painted_model import GREEN, RED, Paint, save_model

ROOT = Path(__file__).parents[3]
CPU = torch.device("cpu")
OURS = "TareHimself/comic-detector"


class Hub:
    """Holds a model.pt2 for each repo and version. Its commit is the version, padded."""

    def __init__(self) -> None:
        self.files: dict[tuple[str, str], bytes] = {}
        self.requests: list[str] = []
        self.refusal: int | None = None

    def answer(self, address: str) -> tuple[int, dict[str, str], bytes]:
        self.requests.append(address)
        if self.refusal:
            return self.refusal, {}, b""
        owner, name, _, version, file = address.strip("/").split("/")
        repo = f"{owner}/{name}"
        if repo not in {known for known, _ in self.files}:
            return 401, {"X-Error-Code": "RepoNotFound"}, b""
        if (repo, version) not in self.files:
            return 404, {"X-Error-Code": "RevisionNotFound"}, b""
        content = self.files[repo, version]
        if file != "model.pt2" or not content:
            return 404, {"X-Error-Code": "EntryNotFound"}, b""
        commit = version.encode().hex().ljust(40, "0")
        return 200, {"X-Repo-Commit": commit, "ETag": f'"{commit}"'}, content


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Hub]:
    hub = Hub()

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self) -> bytes:
            status, headers, content = hub.answer(self.path)
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            return content

        def do_GET(self) -> None:
            self.wfile.write(self.do_HEAD())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}"
    for name, value in {
        "ENDPOINT": address,
        "HUGGINGFACE_CO_URL_TEMPLATE": address
        + "/{repo_id}/resolve/{revision}/{filename}",
        "HF_HUB_CACHE": str(tmp_path / "cache"),
        "HF_HUB_OFFLINE": False,
    }.items():
        monkeypatch.setattr(constants, name, value)
    yield hub
    server.shutdown()
    server.server_close()


def model_with(folder: Path, bubble: str) -> bytes:
    paints = [Paint(RED, bubble), Paint(GREEN, "text")]
    return save_model(folder / f"{bubble}.pt2", paints).read_bytes()


def test_the_published_model_of_the_default_version_is_used(hub, tmp_path):
    hub.files = {
        (OURS, "v1.1"): model_with(tmp_path, "bubble"),
        (OURS, "main"): b"a newer one",
    }
    assert ExportedDetector(device=CPU).model.classes == ("bubble", "text")


def test_repo_and_revision_choose_another_model(hub, tmp_path):
    hub.files = {
        (OURS, "v2"): model_with(tmp_path, "bubble"),
        ("me/mine", "v1.1"): model_with(tmp_path, "text_bubble"),
    }
    newer = ExportedDetector(device=CPU, revision="v2")
    mine = ExportedDetector(device=CPU, repo="me/mine")
    assert newer.model.classes == ("bubble", "text")
    assert mine.model.classes == ("text", "text_bubble")


@pytest.mark.parametrize("blank", ["", " "])
def test_a_blank_revision_is_the_newest(hub, tmp_path, blank):
    hub.files = {
        (OURS, "v1.1"): model_with(tmp_path, "bubble"),
        (OURS, "main"): model_with(tmp_path, "text_bubble"),
    }
    detector = ExportedDetector(blank, CPU, revision=blank)
    assert detector.model.classes == ("text", "text_bubble")


def test_an_own_file_is_used_without_a_download(hub, tmp_path):
    model_with(tmp_path, "bubble")
    path = str(tmp_path / "bubble.pt2")
    detector = ExportedDetector(path, CPU, repo="not/there", revision="v9")
    assert detector.model.classes == ("bubble", "text")
    assert hub.requests == []


def test_a_downloaded_model_works_offline(hub, tmp_path, monkeypatch):
    hub.files = {(OURS, "v1.1"): model_with(tmp_path, "bubble")}
    ExportedDetector(device=CPU)
    hub.requests.clear()
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert ExportedDetector(device=CPU).model.classes == ("bubble", "text")
    assert hub.requests == []


@pytest.mark.parametrize(
    ("repo", "revision", "reason"),
    [
        (OURS, "v9", "version v9: the repo has no such version"),
        ("not/there", "v1.1", "version v1.1: there is no such repo"),
        (OURS, "empty", "version empty: that version has no model.pt2"),
        ("a b", "", "the newest version: Repo id must use"),
        ("", "v1.1", "version v1.1: Repo id must use"),
    ],
)
def test_a_failed_download_says_why(hub, repo, revision, reason):
    hub.files = {(OURS, "v1.1"): b"a model", (OURS, "empty"): b""}
    with pytest.raises(ModelFileError) as error:
        ExportedDetector(device=CPU, repo=repo, revision=revision)
    message = str(error.value)
    assert f'from "{repo}", {reason}' in message
    assert "set model_path" in message


def test_offline_without_the_model_says_so(hub, monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(ModelFileError) as error:
        ExportedDetector(device=CPU)
    message = str(error.value)
    assert f'"{OURS}", version v1.1: HF_HUB_OFFLINE is set' in message
    assert "set model_path" in message


def test_a_refusal_of_the_service_is_shown(hub):
    hub.refusal = 403
    with pytest.raises(ModelFileError, match=r"403.*set model_path"):
        ExportedDetector(device=CPU)


def test_a_missing_connection_is_shown(hub, monkeypatch):
    address = "http://127.0.0.1:9/{repo_id}/resolve/{revision}/{filename}"
    monkeypatch.setattr(constants, "HUGGINGFACE_CO_URL_TEMPLATE", address)
    with pytest.raises(ModelFileError) as error:
        ExportedDetector(device=CPU)
    assert "Hugging Face did not deliver it (" in str(error.value)


def test_a_downloaded_file_is_checked_like_an_own_one(hub, tmp_path):
    hub.files = {(OURS, "v1.1"): b"not a model"}
    own = tmp_path / "own.pt2"
    own.write_bytes(b"not a model")
    messages = []
    for path in ("", str(own)):
        with pytest.raises(ModelFileError) as error:
            ExportedDetector(path, CPU)
        messages.append(re.sub(r"^\S+\.pt2 ", "", str(error.value)))
    assert messages[0] == messages[1]
    assert "is not a model saved with torch.export" in messages[0]


def test_the_example_config_needs_no_path_to_a_model():
    config = yaml.safe_load((ROOT / "cli/example_config.yaml").read_text("utf-8"))
    assert config["pipeline"]["detector"]["args"] == {"device": "cuda"}


def test_documents_say_that_a_detection_model_is_included():
    readme = (ROOT / "README.md").read_text("utf-8")
    assert "No detection model" not in readme
    assert OURS in readme[readme.index("## Models Included") :]
    guide = (ROOT / "localizer/README.md").read_text("utf-8")
    [section] = re.findall(
        r"^## Detection model$(.*?)^## ", guide, re.DOTALL | re.MULTILINE
    )
    for word in ("included", OURS, "`revision`", "`repo`", "`model_path`"):
        assert word in section
