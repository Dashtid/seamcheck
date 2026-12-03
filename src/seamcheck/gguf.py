"""Read the tokenizer metadata of a GGUF model file, standard library only.

seamcheck needs three things from a model file: every token's text, every
token's type (a control token and a user-defined token are what special-token
parsing matches), and the chat template. Everything else in the header is
skipped. Tensor data is never read.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types.
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32, _FLOAT32, _BOOL = range(8)
_STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = range(8, 13)

_SCALAR_FORMATS = {
    _UINT8: "<B",
    _INT8: "<b",
    _UINT16: "<H",
    _INT16: "<h",
    _UINT32: "<I",
    _INT32: "<i",
    _FLOAT32: "<f",
    _BOOL: "<?",
    _UINT64: "<Q",
    _INT64: "<q",
    _FLOAT64: "<d",
}

# llama.cpp's token types, as stored in tokenizer.ggml.token_type.
TOKEN_TYPE_NAMES = {
    0: "UNDEFINED",
    1: "NORMAL",
    2: "UNKNOWN",
    3: "CONTROL",
    4: "USER_DEFINED",
    5: "UNUSED",
    6: "BYTE",
}
CONTROL = 3
USER_DEFINED = 4

# A model header is a few megabytes; these bounds stop a damaged file from
# asking for gigabytes before the read fails on its own.
_MAX_STRING = 16 * 1024 * 1024
_MAX_ARRAY = 16 * 1024 * 1024
_MAX_KV = 1_000_000

# Keys whose array values are kept. Every other array is read past.
_KEPT_ARRAYS = {"tokenizer.ggml.tokens", "tokenizer.ggml.token_type"}

# <...> or [...] made of printable ASCII without spaces: the shape of a special
# token's spelling. Byte-level BPE stores ordinary tokens with marker letters
# for spaces and newlines, which this shape excludes.
_SPECIAL_LOOKING = re.compile(r"^(?:<[!-~]{1,62}>|\[[!-~]{1,62}\])$")


class GGUFError(ValueError):
    """The file is not a GGUF file this reader understands."""


@dataclass(frozen=True)
class SpecialToken:
    """A vocabulary entry that special-token parsing can match as one ID."""

    id: int
    text: str
    type: str


@dataclass(frozen=True)
class Vocab:
    """The tokenizer half of a GGUF header."""

    tokens: list[str]
    token_types: list[int]
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def chat_template(self) -> str | None:
        value = self.metadata.get("tokenizer.chat_template")
        return value if isinstance(value, str) else None

    def special_tokens(self) -> list[SpecialToken]:
        """Control and user-defined tokens, in ID order."""
        out = []
        for token_id, (text, ttype) in enumerate(zip(self.tokens, self.token_types, strict=True)):
            if ttype in (CONTROL, USER_DEFINED):
                out.append(SpecialToken(token_id, text, TOKEN_TYPE_NAMES[ttype]))
        return out

    def id_of(self, text: str) -> int | None:
        """The ID of the special token spelled exactly `text`, if there is one."""
        for tok in self.special_tokens():
            if tok.text == text:
                return tok.id
        return None

    def special_looking(self) -> list[tuple[int, str]]:
        """Tokens spelled like special tokens that the file does not type as special.

        An engine may still treat one as special: llama.cpp re-types some
        spellings (such as </s>) as control tokens when it loads a model. These
        are the candidates to test against the running server.
        """
        typed = {t.id for t in self.special_tokens()}
        return [
            (token_id, text)
            for token_id, text in enumerate(self.tokens)
            if token_id not in typed and _SPECIAL_LOOKING.match(text)
        ]


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise GGUFError("unexpected end of file in the GGUF header")
    return data


def _unpack(fh: BinaryIO, fmt: str) -> object:
    return struct.unpack(fmt, _read_exact(fh, struct.calcsize(fmt)))[0]


def _read_u32(fh: BinaryIO) -> int:
    value = _unpack(fh, "<I")
    assert isinstance(value, int)  # noqa: S101 - struct "<I" always yields int
    return value


def _read_u64(fh: BinaryIO) -> int:
    value = _unpack(fh, "<Q")
    assert isinstance(value, int)  # noqa: S101 - struct "<Q" always yields int
    return value


def _read_string(fh: BinaryIO) -> str:
    length = _read_u64(fh)
    if length > _MAX_STRING:
        raise GGUFError(f"string of {length} bytes in the GGUF header is implausible")
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _read_value(fh: BinaryIO, vtype: int, keep: bool) -> object:
    if vtype in _SCALAR_FORMATS:
        return _unpack(fh, _SCALAR_FORMATS[vtype])
    if vtype == _STRING:
        return _read_string(fh)
    if vtype == _ARRAY:
        etype = _read_u32(fh)
        count = _read_u64(fh)
        if count > _MAX_ARRAY:
            raise GGUFError(f"array of {count} items in the GGUF header is implausible")
        if etype in _SCALAR_FORMATS:
            fmt = _SCALAR_FORMATS[etype]
            size = struct.calcsize(fmt)
            raw = _read_exact(fh, size * count)
            if not keep:
                return None
            return list(struct.unpack("<" + fmt[1] * count, raw))
        if etype == _STRING:
            items = [_read_string(fh) for _ in range(count)]
            return items if keep else None
        if etype == _ARRAY:
            nested = [_read_value(fh, _ARRAY, keep) for _ in range(count)]
            return nested if keep else None
        raise GGUFError(f"unknown GGUF array element type {etype}")
    raise GGUFError(f"unknown GGUF value type {vtype}")


def read_vocab_from(fh: BinaryIO) -> Vocab:
    """Parse a GGUF header from an open binary file positioned at its start."""
    if _read_exact(fh, 4) != GGUF_MAGIC:
        raise GGUFError("not a GGUF file (bad magic)")
    version = _read_u32(fh)
    if version not in (2, 3):
        raise GGUFError(f"GGUF version {version} is not supported (2 and 3 are)")
    _read_u64(fh)  # tensor count, unused
    n_kv = _read_u64(fh)
    if n_kv > _MAX_KV:
        raise GGUFError(f"{n_kv} metadata entries is implausible")

    metadata: dict[str, object] = {"gguf.version": version}
    for _ in range(n_kv):
        key = _read_string(fh)
        vtype = _read_u32(fh)
        value = _read_value(fh, vtype, keep=key in _KEPT_ARRAYS or vtype != _ARRAY)
        if value is not None:
            metadata[key] = value

    tokens = metadata.pop("tokenizer.ggml.tokens", None)
    types = metadata.pop("tokenizer.ggml.token_type", None)
    if not isinstance(tokens, list) or not isinstance(types, list):
        raise GGUFError("the GGUF header has no tokenizer.ggml.tokens / token_type arrays")
    if len(tokens) != len(types):
        raise GGUFError("tokenizer.ggml.tokens and token_type differ in length")
    return Vocab(
        tokens=[str(t) for t in tokens], token_types=[int(t) for t in types], metadata=metadata
    )


def read_vocab(path: str | Path) -> Vocab:
    """Parse the tokenizer metadata of the GGUF file at `path`."""
    with open(path, "rb") as fh:
        return read_vocab_from(fh)
