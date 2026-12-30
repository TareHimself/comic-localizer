"""A stand-in for Hugging Face that runs on this computer."""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Hub:
    """Holds the files of each repo and version. Its commit is the version, padded."""

    def __init__(self) -> None:
        self.files: dict[tuple[str, str], dict[str, bytes]] = {}
        self.requests: list[str] = []
        self.refusal: int | None = None

    def answer(self, address: str) -> tuple[int, dict[str, str], bytes]:
        self.requests.append(address)
        if self.refusal:
            return self.refusal, {}, b""
        parts = address.strip("/").split("/", 4)
        if len(parts) < 5 or parts[2] != "resolve":
            return 404, {}, b""
        owner, name, _, version, file = parts
        repo = f"{owner}/{name}"
        if repo not in {known for known, _ in self.files}:
            return 401, {"X-Error-Code": "RepoNotFound"}, b""
        if (repo, version) not in self.files:
            return 404, {"X-Error-Code": "RevisionNotFound"}, b""
        content = self.files[repo, version].get(file)
        if content is None:
            return 404, {"X-Error-Code": "EntryNotFound"}, b""
        commit = version.encode().hex().ljust(40, "0")
        etag = f'"{sha256(content).hexdigest()}"'
        return 200, {"X-Repo-Commit": commit, "ETag": etag}, content


@contextmanager
def served(hub: Hub) -> Iterator[str]:
    """The address of the hub, until the end of the with block"""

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
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
