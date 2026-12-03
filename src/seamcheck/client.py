"""A small JSON-over-HTTP client that talks to loopback servers only by default.

seamcheck sends its probes to a server its user runs. The default is the
user's own machine: a URL whose host is not a loopback address is refused
unless the caller passes allow_remote=True, a deliberate opt-in for a server
the user owns elsewhere. Proxies from the environment are ignored, so a
loopback request can never leave the machine through one.
"""

from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_LOOPBACK_NAMES = {"localhost"}


class ServerError(RuntimeError):
    """The server answered with an HTTP error status."""

    def __init__(self, status: int, path: str, body: str) -> None:
        self.status = status
        self.path = path
        self.body = body
        super().__init__(f"HTTP {status} from {path}: {_error_message(body)}")


class NotLoopbackError(ValueError):
    """The URL points somewhere other than this machine."""


def _error_message(body: str) -> str:
    try:
        data = json.loads(body)
    except ValueError:
        return body[:300]
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return str(err["message"])[:300]
        if isinstance(err, str):
            return err[:300]
    return body[:300]


def is_loopback_host(host: str) -> bool:
    """True for localhost and for any loopback IPv4 or IPv6 literal."""
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def check_base_url(base_url: str, allow_remote: bool = False) -> str:
    """Validate the scheme and host of `base_url`; return it without a trailing slash."""
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme {parts.scheme!r}; use http or https")
    if not parts.hostname:
        raise ValueError(f"no host in {base_url!r}")
    if not allow_remote and not is_loopback_host(parts.hostname):
        raise NotLoopbackError(
            f"{parts.hostname} is not a loopback address. seamcheck probes servers on "
            "this machine by default; pass --allow-remote only for a server you own."
        )
    return base_url.rstrip("/")


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Treat every redirect as an error.

    urllib follows a 30x to any host and copies the request headers, the API
    key included, so one redirect would carry a probe off loopback.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(req.full_url, code, f"redirect refused ({msg})", headers, fp)


class Client:
    """POST and GET JSON against one server."""

    def __init__(
        self,
        base_url: str,
        *,
        allow_remote: bool = False,
        timeout: float = 300.0,
        api_key: str | None = None,
    ) -> None:
        self.base_url = check_base_url(base_url, allow_remote)
        self.timeout = timeout
        self._headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        # An empty ProxyHandler overrides HTTP_PROXY and friends from the environment.
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _RefuseRedirects()
        )

    def _send(self, method: str, path: str, body: Any = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310 - scheme checked in check_base_url
            self.base_url + path, data=data, headers=self._headers, method=method
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="replace") if err.fp else str(err.reason)
            raise ServerError(err.code, path, body) from None
        return json.loads(raw) if raw else None

    def get(self, path: str) -> Any:
        return self._send("GET", path)

    def post(self, path: str, body: Any) -> Any:
        return self._send("POST", path, body)
