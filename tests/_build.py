"""Builders for synthetic GGUF headers, slot save files, and fake llama-server, Ollama, serve
and vLLM render servers."""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import re
import struct
import threading
from collections.abc import Collection, Iterator, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import _fake_hf_helper as fake

from seamcheck.channels import CHAT, MESSAGES, OAI_COMPLETIONS, RESPONSES
from seamcheck.client import ServerError
from seamcheck.helper import serve_wrapper_path
from seamcheck.markers import END, START
from seamcheck.vllm_channels import (
    OFF,
    RENDER_CHANNELS,
    RENDER_MODES,
    RENDER_PATHS,
    REQUEST,
    SANITIZE_KEY,
    SERVED_MODEL,
    SERVER,
    finish_render,
)
from seamcheck.vllm_convert import Template, convert, supports_developer_role

# GGUF value types used by the builders.
U32, I32, STRING, ARRAY = 4, 5, 8, 9


def _gguf_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_value(vtype: int, value: Any) -> bytes:
    if vtype == U32:
        return struct.pack("<I", value)
    if vtype == I32:
        return struct.pack("<i", value)
    if vtype == STRING:
        return _gguf_string(value)
    if vtype == ARRAY:
        etype, items = value
        out = struct.pack("<IQ", etype, len(items))
        for item in items:
            out += _gguf_value(etype, item)
        return out
    raise ValueError(vtype)


def gguf_bytes(
    kv: list[tuple[str, int, Any]], *, version: int = 3, magic: bytes = b"GGUF"
) -> bytes:
    out = magic + struct.pack("<IQQ", version, 0, len(kv))
    for key, vtype, value in kv:
        out += _gguf_string(key) + struct.pack("<I", vtype) + _gguf_value(vtype, value)
    return out


def tiny_model(
    tokens: list[str],
    types: list[int],
    template: str = "{{ x }}",
    extra: tuple[tuple[str, int, Any], ...] = (),
) -> bytes:
    return gguf_bytes(
        [
            ("general.architecture", STRING, "tiny"),
            ("tokenizer.ggml.model", STRING, "gpt2"),
            ("tokenizer.ggml.merges", ARRAY, (STRING, ["a b", "c d"])),
            ("tokenizer.ggml.tokens", ARRAY, (STRING, tokens)),
            ("tokenizer.ggml.token_type", ARRAY, (I32, types)),
            ("tokenizer.ggml.eos_token_id", U32, 1),
            ("tokenizer.chat_template", STRING, template),
            ("nested.example", ARRAY, (ARRAY, [(U32, [1, 2]), (U32, [3])])),
            *extra,
        ]
    )


def slot_bytes(
    tokens: list[int],
    *,
    packed: bool = True,
    media: tuple[int, ...] = (),
    file_version: int = 4,
    state_version: int = 1,
    magic: int = 0x67677371,
) -> bytes:
    if packed:
        words = [-1, state_version, len(tokens), *tokens, len(media), *media]
    else:
        words = list(tokens)
    head = struct.pack("<III", magic, file_version, len(words))
    return head + struct.pack(f"<{len(words)}i", *words) + b"\x00" * 32  # stand-in KV state


def reused_prefix(slot: list[int], prompt: list[int]) -> int:
    """The prompt tokens llama-server reports as cached for `prompt` on a slot holding `slot`.

    The prefix the two share, one token less when the slot holds the whole
    prompt: llama-server always evaluates at least one prompt token.
    """
    n = 0
    while n < min(len(slot), len(prompt)) and slot[n] == prompt[n]:
        n += 1
    return n - 1 if n == len(prompt) and n > 0 else n


def token_counts(path: str, n: int, cached: int) -> dict[str, Any]:
    """A response's prompt and cached token counts, under the names each API uses."""
    if path.startswith("/api/"):
        return {"done": True, "prompt_eval_count": n, "prompt_eval_cached_count": cached}
    if path in (CHAT, OAI_COMPLETIONS):
        return {"usage": {"prompt_tokens": n, "prompt_tokens_details": {"cached_tokens": cached}}}
    if path == RESPONSES:
        return {"usage": {"input_tokens": n, "input_tokens_details": {"cached_tokens": cached}}}
    if path == MESSAGES:
        return {"usage": {"input_tokens": n - cached, "cache_read_input_tokens": cached}}
    return {"tokens_evaluated": n, "timings": {"cache_n": cached}}  # /completion, /infill


def _holds_string(value: Any) -> bool:
    """True if a string sits anywhere in `value`, its keys aside."""
    if isinstance(value, str):
        return True
    if isinstance(value, dict):
        return any(_holds_string(item) for item in value.values())
    if isinstance(value, list):
        return any(_holds_string(item) for item in value)
    return False


class FakeServer:
    """Stands in for llama-server.

    Chat-like bodies are rendered to a ChatML-ish string from message contents,
    then 'tokenized' one character per token, except that the spellings in
    SPECIAL become one ID each when parse_special is on. Slot saves write the
    last request's tokens in the real file format. Each answer reports the
    prompt tokens reused from the slot as llama-server does; with
    `elsewhere_after`, requests after that many are served by a second slot
    that is never saved, so the saved slot goes stale. With `chat_input_special`
    off, as llama-server's --no-chat-input-special, a chat-like request's message
    text is tokenized with special parsing off and its template text as before,
    while /apply-template still returns the whole prompt as one string.

    With `tool_arguments`, each assistant tool call in a chat completions request
    renders its arguments too, parsed and printed as JSON after the message's
    content. The whole print, its keys included, is message text when the object
    holds a string at any depth, and template text otherwise: llama-server
    b13368's tojson marks its output only when it holds a string, and a key does
    not count.
    """

    SPECIAL = {"<|im_start|>": 1000, "<|im_end|>": 1001, "<think>": 1002}

    def __init__(
        self,
        slot_dir: Path,
        *,
        parse_special: bool = True,
        reject: str | None = None,
        strip: str | None = None,
        special: dict[str, int] | None = None,
        n_saved_offset: int = 0,
        fail_save: bool = False,
        fail_save_at: int | None = None,
        drop_after: int | None = None,
        drift_after: int | None = None,
        elsewhere_after: int | None = None,
        total_slots: int = 1,
        template: str = "{{ x }}",
        unsupported: str | None = None,
        user_defined: frozenset[str] = frozenset(),
        tool_use_template: str | None = None,
        chat_input_special: bool = True,
        tool_arguments: bool = False,
    ) -> None:
        self.slot_dir = slot_dir
        self.parse_special = parse_special
        self.chat_input_special = chat_input_special
        self.tool_arguments = tool_arguments  # chat tool calls print their arguments
        self.n_saved_offset = n_saved_offset  # a non-zero offset makes the save answer lie
        if special is not None:
            self.SPECIAL = special
        self.unsupported = unsupported  # this endpoint answers 501, as /infill for a non-FIM model
        self.user_defined = user_defined  # spellings matched even with special parsing off
        self.tool_use_template = tool_use_template  # /props chat_template_tool_use, if any
        self.reject = reject  # refuse any request containing this text
        self.strip = strip  # silently delete this text from contents
        self.fail_save = fail_save  # every slot save answers HTTP 500
        self.fail_save_at = fail_save_at  # so do the saves after endpoint request number N
        self.drop_after = drop_after  # endpoint requests after this many drop the connection
        self.drift_after = drift_after  # after this many, the template renders differently
        self.elsewhere_after = elsewhere_after  # after this many, a slot never saved serves
        self.total_slots = total_slots
        self.template = template
        self.base_url = "http://127.0.0.1:1"
        self.requests: list[tuple[str, Any]] = []
        self.last_tokens: list[int] = []
        self.other_slot: list[int] = []
        self.served = 0

    def run_prompt(self, tokens: list[int]) -> int:
        """Process a prompt in a slot; return the count of its tokens reused from that slot."""
        if self.elsewhere_after is not None and self.served > self.elsewhere_after:
            cached = reused_prefix(self.other_slot, tokens)
            self.other_slot = tokens
            return cached
        cached = reused_prefix(self.last_tokens, tokens)
        self.last_tokens = tokens
        return cached

    @staticmethod
    def _content(value: Any) -> str:
        if isinstance(value, list):
            return "".join(part.get("text", "") for part in value if isinstance(part, dict))
        return str(value or "")

    def _arguments(self, message: dict[str, Any]) -> list[tuple[str, bool]]:
        """What an assistant turn's tool calls print after its content, with `tool_arguments`."""
        if not self.tool_arguments or message.get("role") != "assistant":
            return []
        printed: list[tuple[str, bool]] = []
        for call in message.get("tool_calls") or []:
            arguments = call["function"]["arguments"]
            value = json.loads(arguments) if isinstance(arguments, str) else arguments
            printed.append((json.dumps(value, ensure_ascii=False), _holds_string(value)))
        return printed

    def render_parts(self, path: str, body: dict[str, Any]) -> list[tuple[str, bool]]:
        """The rendered prompt in order, each part with whether it is message text."""
        # Each turn's role, its content, and the parts it prints after the content.
        parts: list[tuple[str, str, list[tuple[str, bool]]]]
        if path in (CHAT, MESSAGES):
            parts = []
            if path == MESSAGES and body.get("system"):
                parts.append(("system", str(body["system"]), []))
            for m in body["messages"]:
                # Chat only. A Messages tool_use input never renders here. A Responses input
                # renders whole as message text, so a key in its arguments would come out as
                # text where llama-server gives its ID.
                after = self._arguments(m) if path == CHAT else []
                parts.append((m["role"], self._content(m.get("content")), after))
        elif path == RESPONSES:
            text = body["input"] if isinstance(body["input"], str) else json.dumps(body["input"])
            parts = [("user", text, [])]
        else:
            parts = [("raw", str(body.get("prompt") or body.get("input_prefix") or ""), [])]
        out: list[tuple[str, bool]] = []
        if self.drift_after is not None and self.served > self.drift_after:
            out.append(("drift\n", False))
        for role, text, after in parts:
            if self.strip:
                text = text.replace(self.strip, "")
            out += [(f"<|im_start|>{role}\n", False), (text, True), *after, ("<|im_end|>\n", False)]
        return [*out, ("<|im_start|>assistant\n", False)]

    def render(self, path: str, body: dict[str, Any]) -> str:
        return "".join(text for text, _ in self.render_parts(path, body))

    def tokenize(self, text: str, parse_special: bool) -> list[int]:
        out, i = [], 0
        while i < len(text):
            for spelling, tid in self.SPECIAL.items():
                matched = parse_special or spelling in self.user_defined
                if matched and text.startswith(spelling, i):
                    out.append(tid)
                    i += len(spelling)
                    break
            else:
                out.append(ord(text[i]))
                i += 1
        return out

    def detokenize(self, ids: list[int]) -> str:
        names = {v: k for k, v in self.SPECIAL.items()}
        return "".join(names.get(t, chr(t)) for t in ids)

    def get(self, path: str) -> Any:
        if path == "/props":
            props = {
                "build_info": "fake-1",
                "total_slots": self.total_slots,
                "chat_template": self.template,
                "model_path": "/srv/private/model.gguf",
                "media_marker": "<__media_fake__>",
            }
            if self.tool_use_template is not None:
                props["chat_template_tool_use"] = self.tool_use_template
            return props
        raise AssertionError(path)

    def post(self, path: str, body: Any) -> Any:
        self.requests.append((path, body))
        if path.startswith("/slots/"):
            if self.fail_save or self.served == self.fail_save_at:
                raise ServerError(500, path, json.dumps({"error": {"message": "Unable to save"}}))
            data = slot_bytes(self.last_tokens)
            (self.slot_dir / body["filename"]).write_bytes(data)
            n_saved = len(self.last_tokens) + self.n_saved_offset
            return {"id_slot": 0, "filename": body["filename"], "n_saved": n_saved}
        if path == "/tokenize":
            return {"tokens": self.tokenize(body["content"], body.get("parse_special", True))}
        if path == "/detokenize":
            return {"content": self.detokenize(body["tokens"])}
        if path == "/apply-template":
            return {"prompt": self.render(CHAT, body)}
        if path == self.unsupported:
            # Refused before any task reaches a slot, as llama-server does.
            message = "Infill is not supported by this model: prefix token is missing. "
            error = {"code": 501, "message": message, "type": "not_supported_error"}
            raise ServerError(501, path, json.dumps({"error": error}))
        self.served += 1
        if self.drop_after is not None and self.served > self.drop_after:
            raise ConnectionResetError(10054, "An existing connection was forcibly closed")
        if self.reject and self.reject in json.dumps(body):
            raise ServerError(400, path, json.dumps({"error": {"message": "refused"}}))
        if self.chat_input_special or path not in (CHAT, MESSAGES, RESPONSES):
            tokens = self.tokenize(self.render(path, body), self.parse_special)
        else:
            tokens = [
                token
                for text, message in self.render_parts(path, body)
                for token in self.tokenize(text, self.parse_special and not message)
            ]
        cached = self.run_prompt(tokens)
        return token_counts(path, len(tokens), cached)


class FakeOllama:
    """Stands in for Ollama's API in front of a FakeServer, its runner.

    A request is rendered the way FakeServer renders chat bodies and becomes
    the runner's last prompt, as Ollama hands its prompt to the runner. A body
    with _debug_render_only gets the rendered text back instead, with
    `render_extra` appended (a render that differs from what ran); with
    `debug_fails` it is refused.

    With the runner's `chat_input_special` off, as for a runner started with
    LLAMA_ARG_CHAT_INPUT_SPECIAL=0, a chat-style body (one with messages, or a
    Responses one) is tokenized part by part as FakeServer tokenizes a chat
    request: its message text with special parsing off, its template text as
    before. A prompt body stays one flat string tokenized with special parsing
    on, as Ollama renders it through /apply-template and posts it to /completion,
    and _debug_render_only still returns the whole prompt as one string.
    """

    def __init__(
        self, runner: FakeServer, *, render_extra: str = "", debug_fails: bool = False
    ) -> None:
        self.runner = runner
        self.render_extra = render_extra
        self.debug_fails = debug_fails
        self.base_url = "http://127.0.0.1:11500"
        self.requests: list[tuple[str, Any]] = []

    def _render(self, path: str, body: dict[str, Any]) -> str:
        if "messages" in body:
            return self.runner.render(MESSAGES if path == MESSAGES else CHAT, body)
        return self.runner.render(path, body)

    def _render_parts(self, path: str, body: dict[str, Any]) -> list[tuple[str, bool]]:
        """A chat-style body's render in order, each part with whether it is message text."""
        if "messages" in body:
            return self.runner.render_parts(MESSAGES if path == MESSAGES else CHAT, body)
        return self.runner.render_parts(RESPONSES, body)

    def get(self, path: str) -> Any:
        raise AssertionError(f"GET {path} belongs to the runner, not to Ollama's API")

    def post(self, path: str, body: Any) -> Any:
        self.requests.append((path, body))
        text = self._render(path, body)
        if body.get("_debug_render_only"):
            if self.debug_fails:
                raise ServerError(400, path, json.dumps({"error": "no render"}))
            return {"_debug_info": {"rendered_template": text + self.render_extra}}
        runner = self.runner
        chat_style = "messages" in body or path == RESPONSES
        if runner.chat_input_special or not chat_style:
            tokens = runner.tokenize(text, runner.parse_special)
        else:
            tokens = [
                token
                for part, message in self._render_parts(path, body)
                for token in runner.tokenize(part, runner.parse_special and not message)
            ]
        cached = runner.run_prompt(tokens)
        return token_counts(path, len(tokens), cached)


def go_quote(text: str) -> str:
    """Quote a string the way Go's strconv.Quote does for plain text."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def runner_line(cmd: str) -> str:
    """A serve-log line as Ollama writes it when it starts a runner."""
    return (
        "time=t level=INFO source=llama_server.go:494 "
        f'msg="starting llama-server" cmd={go_quote(cmd)}'
    )


# --- transformers serve -------------------------------------------------------

# The fields of each endpoint's request schema: OpenAI's params, with stream, and serve's own
# (cli/serving/chat_completion.py:64-67, response.py:79-81, completion.py:46-49). serve answers
# 422 to a body with any other field (cli/serving/utils.py:1215-1223).
_CHAT_FIELDS = frozenset(
    "messages model audio frequency_penalty function_call functions logit_bias logprobs "
    "max_completion_tokens max_tokens metadata modalities moderation n parallel_tool_calls "
    "prediction presence_penalty prompt_cache_key prompt_cache_options prompt_cache_retention "
    "reasoning_effort response_format safety_identifier seed service_tier stop store stream "
    "stream_options temperature tool_choice tools top_logprobs top_p user verbosity "
    "web_search_options".split()
)
_RESPONSES_FIELDS = frozenset(
    "access_programs background background_options context_management conversation image "
    "include input instructions max_output_tokens max_tool_calls metadata model moderation "
    "parallel_tool_calls previous_response_id prompt prompt_cache_key prompt_cache_options "
    "prompt_cache_retention reasoning safety_identifier service_tier store stream "
    "stream_options temperature text tool_choice tools top_logprobs top_p truncation "
    "user".split()
)
_COMPLETIONS_FIELDS = frozenset(
    "model prompt best_of echo frequency_penalty logit_bias logprobs max_tokens n "
    "presence_penalty seed stop stream stream_options suffix temperature top_p user".split()
)
SERVE_FIELDS = {
    CHAT: _CHAT_FIELDS | {"generation_config", "seed", "chat_template_kwargs"},
    RESPONSES: _RESPONSES_FIELDS | {"generation_config", "seed"},
    OAI_COMPLETIONS: _COMPLETIONS_FIELDS | {"generation_config", "seed"},
}
SERVE_MODEL = "fake-model"
NO_ROUTE = {"detail": "Not Found"}
INTERNAL_ERROR = "Internal Server Error"


class _UnprocessableError(Exception):
    """serve's HTTPException with status 422."""


def _response_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    reasoning = None
    for item in items:
        kind = item.get("type")
        if kind == "reasoning":
            reasoning = "".join(part["text"] for part in item.get("content") or [])
        elif "role" in item:
            message = {"role": item["role"], "content": item.get("content", "")}
            if reasoning is not None and item["role"] == "assistant":
                message["reasoning_content"] = reasoning
                reasoning = None
            messages.append(message)
        elif kind == "function_call":
            call = {
                "id": item["call_id"],
                "function": {"name": item["name"], "arguments": item["arguments"]},
            }
            if messages and messages[-1]["role"] == "assistant":
                messages[-1].setdefault("tool_calls", []).append(call)
            else:
                messages.append({"role": "assistant", "tool_calls": [call]})
        elif kind == "function_call_output":
            messages.append(
                {"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]}
            )
        else:
            raise _UnprocessableError(f"Unsupported input item type: {kind!r}")
    return messages


def responses_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    """serve's chat messages for a Responses API body (cli/serving/response.py:406-499).

    A string input is a user turn, and so is a list whose first item has no role. Otherwise
    an item with a role is a message, a reasoning item attaches only to a later message with
    role assistant, a function call joins the assistant message before it or makes one, and
    its output is a tool message. instructions replace a leading system message's content,
    or come first as one.
    """
    given = body["input"]
    if isinstance(given, str):
        messages = [{"role": "user", "content": given}]
    elif isinstance(given, list):
        if given and "role" not in given[0]:
            messages = [{"role": "user", "content": given}]
        else:
            messages = _response_items(given)
    else:
        raise _UnprocessableError("'input' must be a string or list")
    instructions = body.get("instructions")
    if instructions:
        if messages and messages[0]["role"] == "system":
            messages[0]["content"] = instructions
        else:
            messages.insert(0, {"role": "system", "content": instructions})
    return messages


@functools.cache
def _serve_wrapper() -> ModuleType:
    """The package's _hf_serve.py, loaded by path as the lab's Python runs it, for its writer."""
    spec = importlib.util.spec_from_file_location("_build_hf_serve", serve_wrapper_path())
    if spec is None or spec.loader is None:
        raise ImportError("cannot load _hf_serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _ServeHandler(BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:
        pass

    def _send(self, status: int, payload: Any) -> None:
        if isinstance(payload, str):
            data, kind = payload.encode(), "text/plain; charset=utf-8"
        else:
            data, kind = json.dumps(payload).encode(), "application/json"
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._send(*self.server.fake.get(self.path))

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        answer = self.server.fake.post(self.path, raw)
        if answer is None:
            self.close_connection = True  # the server died on the request: no answer at all
            return
        self._send(*answer)


class FakeServe:
    """Stands in for `transformers serve` started through seamcheck's capture wrapper.

    A threaded HTTP server on 127.0.0.1 with serve's three endpoints and /health. A body with
    a field outside its endpoint's schema is answered 422. Messages are converted as serve
    converts them (_fake_hf_helper.serve_messages, a Responses body through
    responses_messages first) and rendered by the fake's tokenizer and template, the server's
    chat_template_kwargs under the request's; a completions prompt is tokenized as it is. A
    ValueError is answered 400 with its message, any other exception 500. Each prompt that
    reaches the model is appended to `capture` by _hf_serve.py's own writer before the
    answer, whose usage reports the prompt's length.

    Trouble on request: after `drift_after` requests every prompt starts with a line it did
    not hold before; `usage_offset` makes the usage lie, `no_usage` leaves it out. A request
    whose body holds `no_capture_on` is not captured, one holding `double_capture_on` twice;
    one holding `fail_after_capture_on` is answered 500 once captured, one holding `drop_on`
    not at all. The `missing` endpoints answer 404. `requests` keeps each (path, body).
    """

    def __init__(
        self,
        capture: Path,
        *,
        tokenizer: fake.FakeTokenizer | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        drift_after: int | None = None,
        usage_offset: int = 0,
        no_usage: bool = False,
        no_capture_on: str | None = None,
        double_capture_on: str | None = None,
        fail_after_capture_on: str | None = None,
        drop_on: str | None = None,
        missing: frozenset[str] = frozenset(),
    ) -> None:
        if capture.exists() and capture.stat().st_size > 0:
            raise ValueError("the capture file must be new or empty")
        self.capture = capture
        self.tokenizer = tokenizer or fake.FakeTokenizer()
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.drift_after = drift_after
        self.usage_offset = usage_offset
        self.no_usage = no_usage
        self.no_capture_on = no_capture_on
        self.double_capture_on = double_capture_on
        self.fail_after_capture_on = fail_after_capture_on
        self.drop_on = drop_on
        self.missing = missing
        self.requests: list[tuple[str, Any]] = []
        self.served = 0
        self._seq = 0
        self._lock = threading.Lock()
        # As the wrapper starts: its hello, then the model's process, which serve starts at once.
        self._write({"hello": {"transformers": "0.0.0", "pid": os.getpid()}})
        self._write({"model_pid": os.getpid()})
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _ServeHandler)
        self._httpd.fake = self
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()
        self.base_url = f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> FakeServe:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _write(self, line: dict[str, Any]) -> None:
        wrapper = _serve_wrapper()
        with wrapper._LOCK:
            wrapper._append(str(self.capture), line)

    def _record(self, ids: list[int]) -> None:
        self._seq += 1
        self._write({"seq": self._seq, "input_ids": ids})

    def stray(self, ids: list[int]) -> None:
        """Capture a prompt seamcheck did not send, as another client's request would be."""
        with self._lock:
            self._record(list(ids))

    def get(self, path: str) -> tuple[int, Any]:
        if path == "/health":
            return 200, {"status": "ok"}
        return 404, NO_ROUTE

    def post(self, path: str, raw: bytes) -> tuple[int, Any] | None:
        """A request's status and answer, or None to close the connection unanswered."""
        if path not in SERVE_FIELDS or path in self.missing:
            return 404, NO_ROUTE
        try:
            body = json.loads(raw)
        except ValueError:
            return 422, {"detail": [{"type": "json_invalid", "msg": "JSON decode error"}]}
        with self._lock:
            self.requests.append((path, body))
            return self._answer(path, body)

    def _holds(self, text: str | None, sent: str) -> bool:
        return text is not None and text in sent

    def _answer(self, path: str, body: Any) -> tuple[int, Any] | None:
        if not isinstance(body, dict):
            return 422, {"detail": [{"type": "dict_type", "msg": "Input should be a dictionary"}]}
        unexpected = set(body) - SERVE_FIELDS[path]
        if unexpected:
            return 422, {"detail": f"Unexpected fields in the request: {unexpected}"}
        if path == OAI_COMPLETIONS and not isinstance(body.get("prompt", ""), str):
            return 400, {"detail": "prompt must be a string."}
        self.served += 1
        try:
            ids = self._prompt(path, body)
        except _UnprocessableError as err:
            return 422, {"detail": str(err)}
        except ValueError as err:
            return 400, {"detail": str(err)}
        except Exception:
            return 500, INTERNAL_ERROR
        sent = json.dumps(body, ensure_ascii=False)
        if not self._holds(self.no_capture_on, sent):
            self._record(ids)
            if self._holds(self.double_capture_on, sent):
                self._record(ids)
        if self._holds(self.drop_on, sent):
            return None
        if self._holds(self.fail_after_capture_on, sent):
            return 500, INTERNAL_ERROR
        return 200, self._completion(path, len(ids))

    def _prompt(self, path: str, body: dict[str, Any]) -> list[int]:
        if path == OAI_COMPLETIONS:
            ids = self.tokenizer.encode(body.get("prompt", ""))
        else:
            chat = (
                body
                if path == CHAT
                else {"messages": responses_messages(body), "tools": body.get("tools")}
            )
            ids = fake.replay_serve(self.tokenizer, chat, self.chat_template_kwargs)
        if self.drift_after is not None and self.served > self.drift_after:
            ids = self.tokenizer.encode("Today is another day.\n") + ids
        return ids

    def _completion(self, path: str, length: int) -> dict[str, Any]:
        count = length + self.usage_offset
        answer: dict[str, Any]
        if path == RESPONSES:
            text = {"type": "output_text", "text": "O"}
            answer = {
                "object": "response",
                "status": "completed",
                "model": SERVE_MODEL,
                "output": [{"type": "message", "role": "assistant", "content": [text]}],
            }
            usage = {
                "input_tokens": count,
                "output_tokens": 1,
                "total_tokens": count + 1,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            }
        else:
            if path == CHAT:
                choice = {"index": 0, "message": {"role": "assistant", "content": "O"}}
                answer = {"object": "chat.completion", "model": SERVE_MODEL}
            else:
                choice = {"index": 0, "text": "O"}
                answer = {"object": "text_completion", "model": SERVE_MODEL}
            answer["choices"] = [{**choice, "finish_reason": "length"}]
            usage = {"prompt_tokens": count, "completion_tokens": 1, "total_tokens": count + 1}
        if not self.no_usage:
            answer["usage"] = usage
        return answer


# --- vLLM's render server -----------------------------------------------------

RENDER_ROUTES = {path: endpoint for endpoint, path in RENDER_PATHS.items()}
# IDs the fake's tokenizer never makes from text: what drift appends, and the BOS.
DRIFT_ID = 1099
BOS_ID = 1100
CONTENT_FORMAT_LOG = (
    "INFO Detected the chat template content format to be '{}'. You can set "
    "`--chat-template-content-format` to override this."
)
SYSTEM_FIRST_LOG = (
    "WARNING The chat template requires system-first ordering, so inline system messages in "
    "/v1/messages requests (e.g. Claude Code's per-turn reminders) are merged into the leading "
    "system prompt. Each new one changes the prompt prefix, so the rest of the conversation "
    "misses the prefix cache. Pass a --chat-template that accepts non-leading system messages "
    "to avoid this."
)
DEVELOPER_LOG = (
    "INFO Chat template does not support the 'developer' message role. Converting developer "
    "messages to 'system' role."
)
REJECTED_LOG = "WARNING Chat template rejected the request: {}"
# uvicorn's access line in its default format, which the server writes once it answers.
ACCESS_LOG = 'INFO:     {host}:{port} - "{request}" {status} {phrase}'
_MARKER = re.compile(f"{re.escape(START)} .*? {re.escape(END)}", re.DOTALL)


def vllm_error(message: str, kind: str, status: int, param: str | None = None) -> dict[str, Any]:
    """vLLM's error body (serve/exception_handling/error_response.py:14-95)."""
    return {"error": {"message": message, "type": kind, "param": param, "code": status}}


def _strings(value: Any) -> Iterator[str]:
    """Every string in `value`, its keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


class _RenderHandler(_ServeHandler):
    # send_response calls it as each answer starts, where uvicorn logs the access line.
    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        request = f"{self.command} {self.path} {self.request_version}"
        self.server.fake.access(self.client_address, request, int(code))


class FakeRender:
    """Stands in for `vllm launch render` serving the fake's model as "seamcheck".

    A threaded HTTP server on 127.0.0.1 with the four render routes, /tokenize, GET /health
    and GET /v1/models. A render request naming a model it does not serve is answered 404, as
    vLLM answers it. Chat, Responses and Messages bodies are converted by vllm_convert, as
    REPLAY converts them, rendered by the fake's tokenizer with tokenize=False and encoded; a
    completions or /tokenize prompt is encoded as it is. Anything the conversion or the
    template raises is answered 400 with its message, as vLLM answers "Chat template rejected
    the request": in mode request or server, the sanitizer's ValueError for tokenize=False.

    Knobs: `mode` off, request or server (the server's chat_template_kwargs then hold the
    sanitizer); `content_format` and `developer_role` as the server detected them; `drift`,
    channel ids whose requests get one extra ID, and `drift_on`, a text whose requests on any
    route, /tokenize included, get one; `refuse`, channel ids answered 400; `status`, an HTTP
    status every render route answers; `served`, the model list; `add_special`, a BOS for each
    prompt encoded with special tokens; `sanitize_on_200`, a sanitizer request rendered
    sanitized and answered 200; `system_first`, the start-up warning that inline system
    messages are merged; `access_host`, the host every access line names in place of the
    client's; `forwarded_host`, the same for every access line but GET /health's, the
    launcher's own; `access_log` False, no access line, as uvicorn with its access log off. A
    request's channel is found by the marker it carries. `log` keeps the server's log lines,
    uvicorn's access line for each request answered among them, `requests` each (path, body).
    """

    def __init__(
        self,
        *,
        tokenizer: fake.FakeTokenizer | None = None,
        mode: str = OFF,
        content_format: str = "string",
        developer_role: bool | None = None,
        drift: Collection[str] = (),
        drift_on: str | None = None,
        refuse: Collection[str] = (),
        status: int | None = None,
        served: Sequence[str] = (SERVED_MODEL,),
        add_special: bool = False,
        sanitize_on_200: bool = False,
        system_first: bool = False,
        access_host: str | None = None,
        forwarded_host: str | None = None,
        access_log: bool = True,
    ) -> None:
        if mode not in RENDER_MODES:
            raise ValueError(f"unknown mode {mode!r}")
        self.tokenizer = tokenizer or fake.FakeTokenizer()
        self.mode = mode
        self.server_kwargs = {SANITIZE_KEY: True} if mode == SERVER else {}
        role = supports_developer_role(fake.TEMPLATE) if developer_role is None else developer_role
        self.template = Template(frozenset(fake.TEMPLATE_VARIABLES), role, content_format)
        self.drift = frozenset(drift)
        self.drift_on = drift_on
        self.refuse = frozenset(refuse)
        self.status = status
        self.served = list(served)
        self.add_special = add_special
        self.sanitize_on_200 = sanitize_on_200
        self.access_host = access_host
        self.forwarded_host = forwarded_host
        self.access_log = access_log
        self.log = [CONTENT_FORMAT_LOG.format(content_format)]
        if system_first:
            self.log.append(SYSTEM_FIRST_LOG)
        self.requests: list[tuple[str, Any]] = []
        self._lock = threading.Lock()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _RenderHandler)
        self._httpd.fake = self
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()
        self.base_url = f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> FakeRender:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def access(self, client: tuple[str, int], request: str, status: int) -> None:
        """Log uvicorn's access line for a request answered `status`, from `client`."""
        if not self.access_log:
            return
        host = client[0] if self.access_host is None else self.access_host
        if self.forwarded_host is not None and not request.startswith("GET /health "):
            host = self.forwarded_host
        try:
            phrase = HTTPStatus(status).phrase
        except ValueError:  # uvicorn's AccessFormatter writes a status it cannot name bare
            phrase = ""
        line = ACCESS_LOG.format(
            host=host, port=client[1], request=request, status=status, phrase=phrase
        )
        with self._lock:
            self.log.append(line)

    def get(self, path: str) -> tuple[int, Any]:
        if path == "/health":
            return 200, ""
        if path == "/v1/models":
            models = [{"id": name, "object": "model"} for name in self.served]
            return 200, {"object": "list", "data": models}
        return 404, NO_ROUTE

    def post(self, path: str, raw: bytes) -> tuple[int, Any]:
        if path not in RENDER_ROUTES and path != "/tokenize":
            return 404, NO_ROUTE
        try:
            body = json.loads(raw)
        except ValueError:
            return 400, vllm_error("the body is not JSON", "BadRequestError", 400)
        with self._lock:
            self.requests.append((path, body))
            if not isinstance(body, dict):
                return 400, vllm_error("the body is not an object", "BadRequestError", 400)
            if path == "/tokenize":
                return self._tokenize(body)
            return self._render(RENDER_ROUTES[path], body)

    def channel(self, endpoint: str, body: dict[str, Any]) -> str | None:
        """The id of the render channel that built `body`, found by its marker; None if none."""
        marker = next((m.group(0) for s in _strings(body) if (m := _MARKER.search(s))), None)
        if marker is None:
            return None
        for channel in RENDER_CHANNELS:
            if channel.endpoint == endpoint:
                built = channel.build(marker)
                if any(finish_render(endpoint, built, mode) == body for mode in (OFF, REQUEST)):
                    return channel.id
        return None

    def _drifted(self, body: dict[str, Any], ids: list[int]) -> list[int]:
        if self.drift_on is not None and self.drift_on in json.dumps(body, ensure_ascii=False):
            return [*ids, DRIFT_ID]
        return ids

    def _bos(self, add_special_tokens: bool) -> list[int]:
        return [BOS_ID] if self.add_special and add_special_tokens else []

    def _tokenize(self, body: dict[str, Any]) -> tuple[int, Any]:
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            return 400, vllm_error("prompt must be a string", "BadRequestError", 400)
        ids = self._bos(body.get("add_special_tokens", True)) + self.tokenizer.encode(prompt)
        tokens = self._drifted(body, ids)
        return 200, {"count": len(tokens), "max_model_len": 4096, "tokens": tokens}

    def _render(self, endpoint: str, body: dict[str, Any]) -> tuple[int, Any]:
        if self.status is not None:
            return self.status, vllm_error("the fake failed", "InternalServerError", self.status)
        model = body.get("model", SERVED_MODEL)
        if model not in self.served:
            aliases = ", ".join(self.served)
            message = f"The model `{model}` does not exist. Valid aliases: {aliases}."
            return 404, vllm_error(message, "NotFoundError", 404, param="model")
        channel = self.channel(endpoint, body)
        if channel in self.refuse:
            return 400, vllm_error(f"the fake refuses {channel}", "BadRequestError", 400)
        try:
            ids = self._prompt(endpoint, body)
        except Exception as err:
            self.log.append(REJECTED_LOG.format(err))
            return 400, vllm_error(str(err), "BadRequestError", 400)
        if channel in self.drift:
            ids = [*ids, DRIFT_ID]
        answer = {"model": model, "token_ids": self._drifted(body, ids)}
        return 200, [answer] if endpoint == OAI_COMPLETIONS else answer

    def _prompt(self, endpoint: str, body: dict[str, Any]) -> list[int]:
        if endpoint == OAI_COMPLETIONS:
            return self._bos(True) + self.tokenizer.encode(body["prompt"])
        roles = [m.get("role") for m in body.get("messages") or [] if isinstance(m, dict)]
        if "developer" in roles and not self.template.developer_role:
            if DEVELOPER_LOG not in self.log:
                self.log.append(DEVELOPER_LOG)
        converted = convert(endpoint, body, self.template, self.server_kwargs)
        kwargs = dict(converted.kwargs)
        apply = self.tokenizer.apply_chat_template
        if self.sanitize_on_200 and kwargs.get(SANITIZE_KEY):
            ids: list[int] = apply(converted.conversation, converted.tools, tokenize=True, **kwargs)
        else:
            text = apply(converted.conversation, converted.tools, tokenize=False, **kwargs)
            ids = self.tokenizer.encode(text)
        return self._bos(converted.add_special_tokens) + ids
