"""Read the token IDs out of a llama-server slot save file.

`POST /slots/<id>?action=save` (llama-server started with --slot-save-path)
writes the slot's state to disk. The file starts with the token IDs the slot
actually processed, which makes it the server's own record of how a request
was tokenized, not a re-tokenization done on the side.

Layout, as written by llama_state_seq_save_file:

    u32 magic 'ggsq' (0x67677371), u32 file version, u32 n,
    n x int32 words, then the KV state (never read here).

Older servers put the plain token list in those n words. Newer ones put a
packed server_tokens state there instead, recognised by a first word of -1:

    int32 -1, u32 state version (1), u32 count, count x int32 token IDs,
    u32 count, count x u32 media start indices, then media chunks.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

SEQ_MAGIC = 0x67677371  # 'ggsq'
STATE_MARKER = -1  # LLAMA_TOKEN_NULL opens a packed server_tokens state
SUPPORTED_STATE_VERSIONS = (1,)
# File versions whose header is magic, version, token count, token block. A
# newer version may lay the header out differently, so it is refused rather
# than read on trust.
SUPPORTED_FILE_VERSIONS = range(1, 5)

# A slot holds at most its context window; 16M tokens is far past any of them.
_MAX_WORDS = 16 * 1024 * 1024


class SlotFileError(ValueError):
    """The file is not a slot save file this reader understands."""


@dataclass(frozen=True)
class SlotTokens:
    """The token IDs recorded in a slot save file."""

    file_version: int
    state_version: int | None  # None: a plain token list from an older server
    tokens: list[int]
    media_positions: list[int]


def parse_slot_words(file_version: int, words: list[int]) -> SlotTokens:
    """Decode the int32 words that follow the file header."""
    if not words or words[0] != STATE_MARKER:
        return SlotTokens(file_version, None, list(words), [])

    def u32(index: int) -> int:
        if index >= len(words):
            raise SlotFileError("packed token state ends early")
        return words[index] & 0xFFFFFFFF

    state_version = u32(1)
    if state_version not in SUPPORTED_STATE_VERSIONS:
        raise SlotFileError(f"packed token state version {state_version} is not supported")
    n_tokens = u32(2)
    start = 3
    end = start + n_tokens
    if end > len(words):
        raise SlotFileError("packed token state claims more tokens than the file holds")
    tokens = words[start:end]
    n_media = u32(end)
    media = [w & 0xFFFFFFFF for w in words[end + 1 : end + 1 + n_media]]
    if len(media) != n_media:
        raise SlotFileError("packed token state ends inside the media index list")
    if n_media == 0 and end + 1 != len(words):
        # Media chunks are the only thing allowed after the index list.
        raise SlotFileError("packed token state has trailing data")
    return SlotTokens(file_version, state_version, tokens, media)


def parse_slot_bytes(data: bytes) -> SlotTokens:
    """Decode a slot save file held in memory (the KV state may be truncated off)."""
    if len(data) < 12:
        raise SlotFileError("too short for a slot save header")
    magic, version, n_words = struct.unpack_from("<III", data, 0)
    if magic != SEQ_MAGIC:
        raise SlotFileError(f"bad magic {magic:#010x}, expected 'ggsq'")
    if version not in SUPPORTED_FILE_VERSIONS:
        raise SlotFileError(f"slot file version {version} is not supported")
    if n_words > _MAX_WORDS:
        raise SlotFileError(f"{n_words} token words is implausible")
    need = 12 + 4 * n_words
    if len(data) < need:
        raise SlotFileError("file ends inside the token block")
    words = list(struct.unpack_from(f"<{n_words}i", data, 12))
    return parse_slot_words(version, words)


def read_slot_file(path: str | Path) -> SlotTokens:
    """Read only the token block of the slot save file at `path`."""
    with open(path, "rb") as fh:
        header = fh.read(12)
        if len(header) < 12:
            raise SlotFileError("too short for a slot save header")
        _, _, n_words = struct.unpack("<III", header)
        if n_words > _MAX_WORDS:
            raise SlotFileError(f"{n_words} token words is implausible")
        body = fh.read(4 * n_words)
    return parse_slot_bytes(header + body)
