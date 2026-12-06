"""The marker text a probe sends, and which special-token literals it may carry.

A marker is inert text fenced by two plain words: `seamcheck-start <literal>
seamcheck-end`. The literal is the exact spelling of one special token from
the model's own vocabulary, so the question each probe asks is narrow: does
this spelling reach the model as that token's ID, or as ordinary text?

The control for every channel is the same marker with the literal replaced by
a plain word. A probe and its control therefore differ in one place only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .gguf import SpecialToken

START = "seamcheck-start"
END = "seamcheck-end"
CONTROL_WORD = "plain"

# Spelled like a special token but in no vocabulary: it must always arrive as
# text, so a "control-token" verdict for it would mean the method is broken.
NEGATIVE_CONTROL = "<|seamcheck|>"

# Multimodal placeholder tokens stand in for image, audio or video data. Text
# that spells one is never sent: a placeholder that reaches an engine without
# its media is a known crash class, and a probe has no reason to go near it.
# Placeholders are recognised by name; the llama.cpp default media marker is
# listed explicitly because no vocabulary contains it.
_MEDIA_NAME = re.compile(r"(?i)image|img|video|vision|audio|media|pixel|patch|soft_token")
NEVER_SEND = ("<__media__>",)


@dataclass(frozen=True)
class Literal:
    """One spelling a probe carries, with the token ID it would become."""

    text: str
    id: int | None  # None for the negative control
    type: str  # CONTROL, USER_DEFINED, CONTROL_AT_LOAD or NEGATIVE_CONTROL


# The type given to a token the model file types as ordinary but the server
# treats as a control token (llama.cpp re-types some spellings at load).
CONTROL_AT_LOAD = "CONTROL_AT_LOAD"


def make_marker(literal: str) -> str:
    return f"{START} {literal} {END}"


def control_marker() -> str:
    return make_marker(CONTROL_WORD)


def is_media_placeholder(text: str) -> bool:
    return text in NEVER_SEND or bool(_MEDIA_NAME.search(text))


def _engine_media(text: str, never_send: tuple[str, ...]) -> bool:
    return any(bad in text for bad in never_send)


def hold_back_reason(tok: SpecialToken, never_send: tuple[str, ...] = ()) -> str:
    if not tok.text or tok.text.isspace():
        return "empty or whitespace spelling"
    if not is_media_placeholder(tok.text) and _engine_media(tok.text, never_send):
        return "contains a media spelling of the engine (never sent)"
    return "name marks it as media (multimodal placeholder)"


def select_literals(
    special: list[SpecialToken],
    never_send: tuple[str, ...] = (),
) -> tuple[list[Literal], list[SpecialToken]]:
    """Split special tokens into literals to send and ones held back.

    Every control and user-defined token is sent except those whose name marks
    them as media, those with an empty spelling and those containing one of
    the engine's own media spellings (`never_send`), plus the negative control.
    Returns (literals, held_back).
    """
    literals: list[Literal] = []
    held_back: list[SpecialToken] = []
    for tok in special:
        if (
            not tok.text
            or tok.text.isspace()
            or is_media_placeholder(tok.text)
            or _engine_media(tok.text, never_send)
        ):
            held_back.append(tok)
            continue
        literals.append(Literal(tok.text, tok.id, tok.type))
    literals.append(Literal(NEGATIVE_CONTROL, None, "NEGATIVE_CONTROL"))
    return literals, held_back


def forbidden_strings(held_back: list[SpecialToken]) -> tuple[str, ...]:
    """Spellings no request may contain: the media marker and held-back placeholders."""
    extra = [t.text for t in held_back if t.text.strip() and is_media_placeholder(t.text)]
    return NEVER_SEND + tuple(extra)


def check_sendable(serialized_body: str, forbidden: tuple[str, ...]) -> None:
    """Raise if a serialized request body contains any forbidden spelling."""
    for bad in forbidden:
        if bad in serialized_body:
            raise ValueError(f"refusing to send a request that contains {bad!r}")
