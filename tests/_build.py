"""Builders for synthetic GGUF headers, slot save files and a fake llama-server."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from seamcheck.channels import CHAT, MESSAGES, RESPONSES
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


def tiny_model(tokens: list[str], types: list[int], template: str = "{{ x }}") -> bytes:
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


class FakeServer:
    """Stands in for llama-server.

    Chat-like bodies are rendered to a ChatML-ish string from message contents,
    then 'tokenized' one character per token, except that the spellings in
    SPECIAL become one ID each when parse_special is on. Slot saves write the
    last request's tokens in the real file format.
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
        drop_after: int | None = None,
        drift_after: int | None = None,
        total_slots: int = 1,
        template: str = "{{ x }}",
    ) -> None:
        self.slot_dir = slot_dir
        self.parse_special = parse_special
        self.n_saved_offset = n_saved_offset  # a non-zero offset makes the save answer lie
        if special is not None:
            self.SPECIAL = special
        self.reject = reject  # refuse any request containing this text
        self.strip = strip  # silently delete this text from contents
        self.fail_save = fail_save  # every slot save answers HTTP 500
        self.drop_after = drop_after  # endpoint requests after this many drop the connection
        self.drift_after = drift_after  # after this many, the template renders differently
        self.total_slots = total_slots
        self.template = template
        self.base_url = "http://127.0.0.1:1"
        self.requests: list[tuple[str, Any]] = []
        self.last_tokens: list[int] = []
        self.served = 0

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
                if parse_special and text.startswith(spelling, i):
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
            return {
                "build_info": "fake-1",
                "total_slots": self.total_slots,
                "chat_template": self.template,
                "model_path": "/srv/private/model.gguf",
                "media_marker": "<__media_fake__>",
            }
        raise AssertionError(path)

    def post(self, path: str, body: Any) -> Any:
        self.requests.append((path, body))
        if path.startswith("/slots/"):
            if self.fail_save:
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
        self.served += 1
        if self.drop_after is not None and self.served > self.drop_after:
            raise ConnectionResetError(10054, "An existing connection was forcibly closed")
        if self.reject and self.reject in json.dumps(body):
            raise ServerError(400, path, json.dumps({"error": {"message": "refused"}}))
        self.last_tokens = self.tokenize(self.render(path, body), self.parse_special)
        return {"usage": {"prompt_tokens": len(self.last_tokens)}}
