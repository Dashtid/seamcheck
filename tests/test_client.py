import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from seamcheck.client import Client, NotLoopbackError, ServerError, check_base_url, is_loopback_host


@pytest.mark.parametrize(
    "host, expected",
    [
        ("localhost", True),
        ("LOCALHOST", True),
        ("127.0.0.1", True),
        ("127.8.9.10", True),
        ("::1", True),
        ("[::1]", True),
        ("0.0.0.0", False),  # noqa: S104 - test data, nothing binds here
        ("192.0.2.5", False),
        ("example.com", False),
        ("localhost.example.com", False),
    ],
)
def test_is_loopback_host(host, expected):
    assert is_loopback_host(host) is expected


def test_check_base_url():
    assert check_base_url("http://127.0.0.1:9931/") == "http://127.0.0.1:9931"
    assert check_base_url("http://[::1]:8080") == "http://[::1]:8080"
    with pytest.raises(NotLoopbackError, match="--allow-remote"):
        check_base_url("http://192.0.2.5:8080")
    assert check_base_url("https://gpu.example.net", allow_remote=True) == "https://gpu.example.net"
    with pytest.raises(ValueError, match="scheme"):
        check_base_url("file:///tmp/x")
    with pytest.raises(ValueError, match="no host"):
        check_base_url("http://")


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _redirect(self):
        # Somewhere off this machine (a documentation-only address).
        self.send_response(302)
        self.send_header("Location", "http://192.0.2.1/elsewhere")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path == "/moved":
            self._redirect()
            return
        self._reply(200, {"path": self.path, "auth": self.headers.get("Authorization")})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/fail":
            self._reply(400, {"error": {"message": "bad marker"}})
        elif self.path == "/moved":
            self._redirect()
        else:
            self._reply(200, {"echo": body})


@pytest.fixture
def local_server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_round_trip_ignores_proxy_settings(local_server, monkeypatch):
    # A proxy that does not exist: if the client used it, the request would fail.
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    client = Client(local_server, api_key="k")
    assert client.post("/x", {"a": 1}) == {"echo": {"a": 1}}
    assert client.get("/props") == {"path": "/props", "auth": "Bearer k"}


def test_http_error_becomes_server_error(local_server):
    client = Client(local_server)
    with pytest.raises(ServerError, match="bad marker") as info:
        client.post("/fail", {})
    assert info.value.status == 400


@pytest.mark.parametrize("method", ["get", "post"])
def test_redirects_are_refused_not_followed(local_server, method):
    # Following would carry the request, and the API key, off loopback.
    client = Client(local_server, api_key="k", timeout=60)
    call = client.get if method == "get" else lambda path: client.post(path, {"a": 1})
    with pytest.raises(ServerError) as info:
        call("/moved")
    assert info.value.status == 302
