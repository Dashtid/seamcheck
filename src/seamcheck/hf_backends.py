"""The transformers engines as Backends: the library through the lab's helper, serve over HTTP.

LibraryBackend has the helper render each request body as a library caller does, with
apply_chat_template and tokenize=True, the sanitizer of control tokens off or on, and reports
the IDs it returns: the exact list a caller hands to generate. A body that ends with an
assistant turn is continued (hf_channels.library_args). A ValueError from the library, its
sanitizer's or continue_final_message's, is a refusal; a TypeError or a jinja2 error from the
template is a failure.

ServeBackend posts each body to `transformers serve` on loopback, started through the package's
_hf_serve.py, which appends the token IDs of every prompt that reaches the model to a capture
file. A request's IDs are the one capture line it added, whatever the HTTP status, which is
kept beside them; without one, a 4xx is a refusal (404: serve has no such endpoint) and any
other answer an error. serve's sanitizer is switched on its command line only, never by a
request (hf_channels.finish_serve).

Each backend checks the IDs it reports, named as in backend.CROSS_CHECKS:

    library, sanitizer off   apply-template: the helper's render agrees with the library's own
                             tokenization of the rendered text; one library does both, so
                             this shows a consistent render, no second view of the IDs
    library, sanitizer on    decode-text: they decode to the rendered text once the escaped
                             sanitizer markers are removed; the sanitizer moves token
                             boundaries, never the text
    serve, chat completions  replay: the helper's replay of serve's own conversion gives them
    serve, other endpoints   count: serve's usage is the length of the very IDs the capture
                             holds, so this shows the capture belongs to this request, not
                             what it holds; an answer other than HTTP 200 reports no usage,
                             and the check is recorded as skipped

A disagreement stops the run, and so does what a capture cannot account for: a prompt seamcheck
did not send, two prompts for one request, a line outside the wrapper's format, or a request
serve gave no HTTP answer to.
"""

from __future__ import annotations

import copy
import http.client
import ipaddress
import json
import urllib.parse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

from .backend import (
    APPLY_TEMPLATE,
    COUNT,
    DECODE_TEXT,
    REPLAY,
    CrossCheckError,
    Detail,
    Sent,
    strip_residue,
)
from .channels import CHAT, OAI_COMPLETIONS, RESPONSES, Body, Channel
from .client import Client, ServerError
from .helper import DEFAULT_TIMEOUT, Failed, HelperError, Rejected
from .hf_channels import finish_serve, library_args
from .probe import TRANSFORMERS, TRANSFORMERS_SERVE

# The sanitizer modes: the library runs off or on, serve with its tokenizer's own default or
# on, switched by its command line.
OFF = "off"
ON = "on"
DEFAULT = "default"
LIBRARY_MODES = (OFF, ON)
SERVE_MODES = (DEFAULT, ON)

# Where a backend's IDs come from, as its facts name it.
LIBRARY_RETURN = "library-return"
SERVE_CAPTURE = "serve-capture"

# The kind of a refusal by an endpoint serve does not have: it answers 404.
NOT_SERVED_KIND = "not-served"

# The usage field in which serve reports a prompt's length, per endpoint.
_PROMPT_LENGTH = {
    CHAT: "prompt_tokens",
    RESPONSES: "input_tokens",
    OAI_COMPLETIONS: "prompt_tokens",
}
# The endpoints whose requests go through the chat template, where serve's sanitizer acts.
_TEMPLATED = frozenset({CHAT, RESPONSES})
# A server that is gone, hangs or answers garbage: no status to record.
_TRANSPORT_ERRORS = (OSError, http.client.HTTPException, ValueError)


class ServeError(RuntimeError):
    """serve or its capture did something a run cannot read past: the run stops."""


class Helper(Protocol):
    """The lab's helper as a backend asks it: helper.HelperClient.call."""

    def call(
        self, op: str, timeout: float = ..., **args: Any
    ) -> dict[str, Any] | Rejected | Failed: ...


def _is_id(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _ids(result: Mapping[str, Any], op: str) -> list[int]:
    ids = result.get("ids")
    if not isinstance(ids, list) or not all(_is_id(i) for i in ids):
        raise HelperError(f"the helper's {op} result holds no list of token IDs")
    return list(ids)


def _text(result: Mapping[str, Any], op: str) -> str:
    text = result.get("text")
    if not isinstance(text, str):
        raise HelperError(f"the helper's {op} result holds no text")
    return text


def _detail(outcome: Rejected | Failed) -> Detail:
    return {"kind": outcome.kind, "message": outcome.message}


def _outcome_note(outcome: Rejected | Failed) -> str:
    return f"{type(outcome).__name__.lower()}: {outcome.kind}: {outcome.message}"


class _HelperBackend:
    """What both backends ask the helper: token IDs, text, sanitized forms, the model's facts."""

    def __init__(self, helper: Helper, facts: Mapping[str, Any] | None, timeout: float) -> None:
        self._helper = helper
        self._timeout = timeout
        self._facts = None if facts is None else copy.deepcopy(dict(facts))

    def _ask(self, op: str, **args: Any) -> dict[str, Any]:
        """The helper's result for a question that must be answered; anything else stops the run."""
        result = self._helper.call(op, self._timeout, **args)
        if not isinstance(result, dict):
            raise HelperError(f"the helper answered {op} {_outcome_note(result)}")
        return result

    def helper_facts(self) -> dict[str, Any]:
        """The helper's facts about the model and its tokenizer, asked once."""
        if self._facts is None:
            self._facts = self._ask("facts")
        return copy.deepcopy(self._facts)

    def tokenize(self, text: str, parse_special: bool) -> list[int]:
        return _ids(self._ask("tokenize", text=text, parse_special=parse_special), "tokenize")

    def detokenize(self, ids: list[int]) -> str:
        return _text(self._ask("detokenize", ids=list(ids)), "detokenize")

    def sanitized_form(self, text: str) -> list[int] | None:
        result = self._helper.call("sanitized_form", self._timeout, text=text)
        if isinstance(result, Rejected):
            return None  # the library refuses to sanitize the text ("Can't sanitize")
        if isinstance(result, Failed):
            raise HelperError(f"the helper answered sanitized_form {_outcome_note(result)}")
        return _ids(result, "sanitized_form")


def _library_only(endpoint: str) -> None:
    if endpoint != CHAT:
        raise ValueError(f"the library takes chat completions bodies only, not {endpoint}")


class LibraryBackend(_HelperBackend):
    """transformers' apply_chat_template, through the lab's helper, with the sanitizer off or on.

    `facts` are the helper's facts when the caller has asked for them already; else the
    backend asks once.
    """

    def __init__(
        self,
        helper: Helper,
        *,
        sanitize: bool,
        facts: Mapping[str, Any] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        if not isinstance(sanitize, bool):
            raise TypeError("sanitize must be True or False")
        super().__init__(helper, facts, timeout)
        self._sanitize = sanitize

    @property
    def name(self) -> str:
        return TRANSFORMERS

    @property
    def sanitizer_requested(self) -> bool:
        return self._sanitize

    @property
    def mode(self) -> str:
        return ON if self._sanitize else OFF

    def finish(self, endpoint: str, body: Body) -> Body:
        """A copy of a chat completions body the library takes; it shares no settings."""
        _library_only(endpoint)
        library_args(body)
        return copy.deepcopy(body)

    def observe(self, channel: Channel, body: Body) -> Sent:
        _library_only(channel.endpoint)
        result = self._helper.call(
            "render_library",
            self._timeout,
            body=body,
            sanitize=self._sanitize,
            prefill=library_args(body).prefill,
        )
        if isinstance(result, Rejected):
            return Sent(rejected=_detail(result))
        if isinstance(result, Failed):
            return Sent(failed=_detail(result))
        return Sent(ids=_ids(result, "render_library"))

    def cross_check(
        self, channel: Channel, body: Body, ids: list[int], *, sendable: Callable[[str], None]
    ) -> str:
        result = self._helper.call(
            "render_text", self._timeout, body=body, prefill=library_args(body).prefill
        )
        if not isinstance(result, dict):
            raise CrossCheckError(
                f"channel {channel.id}: the library rendered the prompt, then answered its "
                f"text {_outcome_note(result)}"
            )
        rendered = _text(result, "render_text")
        if self._sanitize:
            # Marked tokens were encoded as plain text, apart from the text around them:
            # compare the IDs' text, without the markers a template printed escaped.
            if strip_residue(self.detokenize(ids)) != strip_residue(rendered):
                raise CrossCheckError(
                    f"channel {channel.id}: the prompt's IDs do not decode to its rendered text"
                )
            return DECODE_TEXT
        sendable(rendered)
        if self.tokenize(rendered, parse_special=True) != ids:
            raise CrossCheckError(f"channel {channel.id}: the rendered text tokenizes to other IDs")
        return APPLY_TEMPLATE

    def endpoint_covered(self, endpoint: str) -> bool:
        return endpoint == CHAT

    def facts(self) -> dict[str, Any]:
        """The helper's facts, where the IDs come from and the sanitizer mode."""
        return {
            **self.helper_facts(),
            "prompt_ids_source": LIBRARY_RETURN,
            "sanitizer_mode": self.mode,
        }


class Capture:
    """The capture file _hf_serve.py appends to, read as it grows.

    Its first line must be the wrapper's hello. read() returns the prompts appended since the
    last read, in order, and keeps the model PIDs the wrapper records; it takes whole lines
    only. A line outside the wrapper's format, or a prompt out of sequence, raises ServeError.
    No message names the file: its path stays out of a record.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.hello: dict[str, Any] | None = None
        self.model_pids: list[int] = []
        self.last_seq = 0
        self._offset = 0

    @property
    def transformers(self) -> str | None:
        """The transformers version serve's process imported, from the hello."""
        return None if self.hello is None else str(self.hello["transformers"])

    def read(self) -> list[list[int]]:
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self._offset)
                data = fh.read()
        except OSError as err:
            raise ServeError(f"the capture cannot be read: {type(err).__name__}") from err
        end = data.rfind(b"\n") + 1  # a line still being written waits for the next read
        prompts: list[list[int]] = []
        for raw in data[:end].split(b"\n")[:-1]:
            ids = self._line(raw)
            if ids is not None:
                prompts.append(ids)
        self._offset += end
        return prompts

    def _line(self, raw: bytes) -> list[int] | None:
        """A prompt line's IDs; None for the hello and a model PID."""
        try:
            line = json.loads(raw.decode("ascii"))
        except ValueError:  # UnicodeDecodeError included
            raise ServeError("the capture holds a line that is not ASCII JSON") from None
        if not isinstance(line, dict):
            raise ServeError("the capture holds a line that is not a JSON object")
        if self.hello is None:
            hello = line.get("hello")
            if not (
                set(line) == {"hello"}
                and isinstance(hello, dict)
                and isinstance(hello.get("transformers"), str)
                and _is_id(hello.get("pid"))
            ):
                raise ServeError("the capture does not start with the wrapper's hello")
            self.hello = dict(hello)
            return None
        if set(line) == {"model_pid"} and _is_id(line["model_pid"]):
            self.model_pids.append(line["model_pid"])
            return None
        if set(line) == {"seq", "input_ids"}:
            seq, ids = line["seq"], line["input_ids"]
            if not _is_id(seq) or seq != self.last_seq + 1:
                raise ServeError(f"the capture holds prompt {seq!r} after prompt {self.last_seq}")
            if not isinstance(ids, list) or not all(_is_id(i) for i in ids):
                raise ServeError(f"the capture's prompt {seq} is not a list of token IDs")
            self.last_seq = seq
            return list(ids)
        if "hello" in line:
            raise ServeError("the capture holds a second hello")
        raise ServeError("the capture holds a line the wrapper does not write")


def _check_ipv4_loopback(base_url: str) -> None:
    host = urllib.parse.urlsplit(base_url).hostname or ""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if not (isinstance(address, ipaddress.IPv4Address) and address.is_loopback):
        raise ValueError(f"serve is reached on an IPv4 loopback address only, not {host!r}")


def _prompt_length(endpoint: str, answer: Any) -> int | None:
    """The prompt length a 200 answer reports in its usage; None for an answer without usage."""
    if not isinstance(answer, dict):
        raise ServeError(f"serve answered {endpoint} with something other than a JSON object")
    usage = answer.get("usage")
    if usage is None:
        return None
    name = _PROMPT_LENGTH[endpoint]
    count = usage.get(name) if isinstance(usage, dict) else None
    if not isinstance(count, int) or isinstance(count, bool):
        raise ServeError(f"serve's usage for {endpoint} has no {name}")
    return count


def _message(text: str) -> str:
    """What an error answer says: FastAPI's detail, serve's own error, or the text itself."""
    try:
        data = json.loads(text)
    except ValueError:
        return text
    if isinstance(data, dict):
        for key in ("detail", "error"):
            value = data.get(key)
            if isinstance(value, str):
                return value
            if value is not None:
                return json.dumps(value, ensure_ascii=False)
    return text


def _refusal(status: int, text: str) -> Detail:
    kind = NOT_SERVED_KIND if status == 404 else f"HTTP {status}"
    return {"kind": kind, "message": _message(text)}


class ServeBackend(_HelperBackend):
    """`transformers serve` on loopback, started through _hf_serve.py with each prompt captured.

    `client` reaches serve on an IPv4 loopback address. `capture` is the wrapper's capture
    file, which holds the wrapper's hello by the time serve listens; prompts it holds already
    are not this run's. `mode` is DEFAULT, the tokenizer's own setting, or ON, and
    `server_kwargs` the chat_template_kwargs serve was started with: sanitize_control_tokens
    true in mode on, unset in default. The helper loads the same snapshot: it tokenizes,
    detokenizes, gives sanitized forms and replays serve's conversion of a chat request.
    """

    def __init__(
        self,
        client: Client,
        helper: Helper,
        capture: str | Path,
        *,
        mode: str,
        server_kwargs: Mapping[str, Any] | None = None,
        facts: Mapping[str, Any] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        if mode not in SERVE_MODES:
            raise ValueError(f"serve runs in mode {' or '.join(SERVE_MODES)}, not {mode!r}")
        kwargs = copy.deepcopy(dict(server_kwargs or {}))
        if mode == ON and kwargs.get("sanitize_control_tokens") is not True:
            raise ValueError("mode on needs serve started with sanitize_control_tokens true")
        if mode == DEFAULT and "sanitize_control_tokens" in kwargs:
            raise ValueError("mode default leaves sanitize_control_tokens to the tokenizer")
        _check_ipv4_loopback(client.base_url)
        super().__init__(helper, facts, timeout)
        self._client = client
        self._mode = mode
        self._server_kwargs = kwargs
        self.capture = Capture(capture)
        self.capture.read()  # the hello, and whatever serve answered before this run
        if self.capture.hello is None:
            raise ServeError("the capture holds no hello: was serve started through _hf_serve.py?")

    @property
    def name(self) -> str:
        return TRANSFORMERS_SERVE

    @property
    def sanitizer_requested(self) -> bool:
        return self._mode == ON

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def server_kwargs(self) -> dict[str, Any]:
        """The chat_template_kwargs serve was started with."""
        return copy.deepcopy(self._server_kwargs)

    def finish(self, endpoint: str, body: Body) -> Body:
        return finish_serve(endpoint, body)

    def observe(self, channel: Channel, body: Body) -> Sent:
        endpoint = channel.endpoint
        request = finish_serve(endpoint, body)
        if self.capture.read():
            raise ServeError("the capture holds a prompt seamcheck did not send")
        answer: Any = None
        status, text = 200, ""
        try:
            answer = self._client.post(endpoint, request)
        except ServerError as err:
            status, text = err.status, err.body
        except _TRANSPORT_ERRORS as err:
            raise ServeError(
                f"serve gave {endpoint} no answer on channel {channel.id}: {type(err).__name__}"
            ) from err
        prompts = self.capture.read()
        if len(prompts) > 1:
            raise ServeError(f"the capture holds {len(prompts)} prompts for one {endpoint} request")
        if prompts:
            reported = _prompt_length(endpoint, answer) if status == 200 else None
            return Sent(
                ids=prompts[0], http_status=status, reported_count=reported, capture_present=True
            )
        if 400 <= status < 500:
            return Sent(http_status=status, rejected=_refusal(status, text))
        return Sent(http_status=status)

    def cross_check(
        self, channel: Channel, body: Body, ids: list[int], *, sendable: Callable[[str], None]
    ) -> str:
        if channel.endpoint != CHAT:
            return COUNT
        kwargs = self.server_kwargs
        sendable(json.dumps({"body": body, "server_kwargs": kwargs}, ensure_ascii=False))
        result = self._helper.call("replay_serve", self._timeout, body=body, server_kwargs=kwargs)
        if not isinstance(result, dict):
            raise CrossCheckError(
                f"channel {channel.id}: serve took the request, and the helper's replay of its "
                f"conversion answered {_outcome_note(result)}"
            )
        if _ids(result, "replay_serve") != ids:
            raise CrossCheckError(
                f"channel {channel.id}: the replay of serve's conversion gives other IDs than "
                "the capture"
            )
        return REPLAY

    def endpoint_covered(self, endpoint: str) -> bool:
        return endpoint in _TEMPLATED

    def facts(self) -> dict[str, Any]:
        """The helper's facts, where the IDs come from, the sanitizer mode and serve's setting
        of it, and the transformers version serve imported."""
        return {
            **self.helper_facts(),
            "prompt_ids_source": SERVE_CAPTURE,
            "sanitizer_mode": self._mode,
            "server_sanitize_control_tokens": self._server_kwargs.get("sanitize_control_tokens"),
            "server_chat_template_kwargs": self.server_kwargs,
            "serve_transformers": self.capture.transformers,
        }
