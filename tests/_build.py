"""Builders for synthetic GGUF headers, slot save files, a fake llama-server and Ollama."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from seamcheck.channels import CHAT, MESSAGES, OAI_COMPLETIONS, RESPONSES
from seamcheck.client import ServerError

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


class FakeServer:
    """Stands in for llama-server.

    Chat-like bodies are rendered to a ChatML-ish string from message contents,
    then 'tokenized' one character per token, except that the spellings in
    SPECIAL become one ID each when parse_special is on. Slot saves write the
    last request's tokens in the real file format. Each answer reports the
    prompt tokens reused from the slot as llama-server does; with
    `elsewhere_after`, requests after that many are served by a second slot
    that is never saved, so the saved slot goes stale.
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
    ) -> None:
        self.slot_dir = slot_dir
        self.parse_special = parse_special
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

    def render(self, path: str, body: dict[str, Any]) -> str:
        if path in (CHAT, MESSAGES):
            parts = []
            if path == MESSAGES and body.get("system"):
                parts.append(("system", str(body["system"])))
            parts += [(m["role"], self._content(m.get("content"))) for m in body["messages"]]
        elif path == RESPONSES:
            text = body["input"] if isinstance(body["input"], str) else json.dumps(body["input"])
            parts = [("user", text)]
        else:
            parts = [("raw", str(body.get("prompt") or body.get("input_prefix") or ""))]
        out = ""
        if self.drift_after is not None and self.served > self.drift_after:
            out = "drift\n"
        for role, text in parts:
            if self.strip:
                text = text.replace(self.strip, "")
            out += f"<|im_start|>{role}\n{text}<|im_end|>\n"
        return out + "<|im_start|>assistant\n"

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
        tokens = self.tokenize(self.render(path, body), self.parse_special)
        cached = self.run_prompt(tokens)
        return token_counts(path, len(tokens), cached)


class FakeOllama:
    """Stands in for Ollama's API in front of a FakeServer, its runner.

    A request is rendered the way FakeServer renders chat bodies and becomes
    the runner's last prompt, as Ollama hands its prompt to the runner. A body
    with _debug_render_only gets the rendered text back instead, with
    `render_extra` appended (a render that differs from what ran); with
    `debug_fails` it is refused.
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

    def get(self, path: str) -> Any:
        raise AssertionError(f"GET {path} belongs to the runner, not to Ollama's API")

    def post(self, path: str, body: Any) -> Any:
        self.requests.append((path, body))
        text = self._render(path, body)
        if body.get("_debug_render_only"):
            if self.debug_fails:
                raise ServerError(400, path, json.dumps({"error": "no render"}))
            return {"_debug_info": {"rendered_template": text + self.render_extra}}
        tokens = self.runner.tokenize(text, self.runner.parse_special)
        cached = self.runner.run_prompt(tokens)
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
