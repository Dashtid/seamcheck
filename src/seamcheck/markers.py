"""The marker text a probe sends, and which special-token literals it may carry.

A marker is inert text fenced by two plain words: `seamcheck-start <literal>
seamcheck-end`. The literal is the exact spelling of one special token from
the model's own vocabulary, so the question each probe asks is narrow: does
this spelling reach the model as that token's ID, or as ordinary text?

The control for every channel is the same marker with the literal replaced by
a plain word. A probe and its control therefore differ in one place only.

Some vocabularies hold hundreds of special tokens spelled alike except for a
number, such as Llama 3.2's 248 <|reserved_special_token_N|>. Such a family is
sent through every channel by two of its members only; a probe run tokenizes
every other member on the server and sends any that tokenizes differently on
its own. A member the chat template writes (some templates use a numbered
token as a turn marker) joins no family and is sent on its own.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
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

# transformers' sanitizer wraps each control-token spelling it finds in chat
# input in these two private-use characters (U+F0000, U+F0001). No request or
# text seamcheck sends may hold either: one could forge or break that wrapping.
SANITIZER_MARKERS = ("\U000f0000", "\U000f0001")


@dataclass(frozen=True)
class Literal:
    """One spelling a probe carries, with the token ID it would become."""

    text: str
    id: int | None  # None for the negative control
    type: str  # CONTROL, USER_DEFINED, CONTROL_AT_LOAD, SPECIAL, ADDED or NEGATIVE_CONTROL


# The type given to a token the model file types as ordinary but the server
# treats as a control token (llama.cpp re-types some spellings at load).
CONTROL_AT_LOAD = "CONTROL_AT_LOAD"

# The types of a Hugging Face added token (hf_vocab): SPECIAL (special=true) is
# matched with special-token parsing on, like a GGUF CONTROL token; ADDED
# (special=false) with it off as well, like USER_DEFINED. Both are sent.
SPECIAL = "SPECIAL"
ADDED = "ADDED"


def make_marker(literal: str) -> str:
    return f"{START} {literal} {END}"


def control_marker() -> str:
    return make_marker(CONTROL_WORD)


def is_media_placeholder(text: str) -> bool:
    return text in NEVER_SEND or bool(_MEDIA_NAME.search(text))


def _engine_media(text: str, never_send: tuple[str, ...]) -> bool:
    return any(bad in text for bad in never_send)


def _sanitizer_marker(text: str) -> bool:
    return any(marker in text for marker in SANITIZER_MARKERS)


def hold_back_reason(tok: SpecialToken, never_send: tuple[str, ...] = ()) -> str:
    if not tok.text or tok.text.isspace():
        return "empty or whitespace spelling"
    if not is_media_placeholder(tok.text) and _engine_media(tok.text, never_send):
        return "contains a media spelling of the engine (never sent)"
    if not is_media_placeholder(tok.text) and _sanitizer_marker(tok.text):
        return "contains a sanitizer marker, U+F0000 or U+F0001 (never sent)"
    return "name marks it as media (multimodal placeholder)"


def select_literals(
    special: list[SpecialToken],
    never_send: tuple[str, ...] = (),
) -> tuple[list[Literal], list[SpecialToken]]:
    """Split special tokens into literals to send and ones held back.

    Every special token (a GGUF control or user-defined token, a Hugging Face
    added token of either type) is sent except those whose name marks them as
    media, those with an empty or whitespace spelling and those containing one
    of the engine's own media spellings (`never_send`) or a sanitizer marker,
    plus the negative control. Returns (literals, held_back).
    """
    literals: list[Literal] = []
    held_back: list[SpecialToken] = []
    for tok in special:
        if (
            not tok.text
            or tok.text.isspace()
            or is_media_placeholder(tok.text)
            or _engine_media(tok.text, never_send)
            or _sanitizer_marker(tok.text)
        ):
            held_back.append(tok)
            continue
        literals.append(Literal(tok.text, tok.id, tok.type))
    literals.append(Literal(NEGATIVE_CONTROL, None, "NEGATIVE_CONTROL"))
    return literals, held_back


# A family needs at least this many members; a smaller group of numbered
# spellings (Gemma's <h1> to <h6>) costs little to send in full.
FAMILY_MIN = 8
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class Family:
    """Special tokens of one type whose spellings differ only in their numbers.

    members are in ID order. The first and the last are probed through every
    channel and stand for the rest; a probe run checks on the server that
    each of the others tokenizes as they do.
    """

    pattern: str  # the spelling with each number written {n}
    type: str
    members: tuple[Literal, ...]

    @property
    def probed(self) -> tuple[Literal, Literal]:
        return self.members[0], self.members[-1]

    @property
    def represented(self) -> tuple[Literal, ...]:
        """The members judged through the probed two."""
        return self.members[1:-1]


def _shape(text: str) -> tuple[str, ...] | None:
    """The spelling's text around its numbers, or None for a spelling without one."""
    parts = tuple(_DIGITS.split(text))
    return parts if len(parts) > 1 else None


def _by_id(lit: Literal) -> int:
    return lit.id if lit.id is not None else -1


def group_families(
    literals: Iterable[Literal],
    minimum: int = FAMILY_MIN,
    *,
    templates: Iterable[str | None] = (),
) -> tuple[list[Literal], list[Family]]:
    """Split literals into those probed in every channel and families of numbered spellings.

    Literals of one type whose spellings match once their numbers are set
    aside form a family when there are at least `minimum` of them. A literal
    whose spelling occurs in one of `templates` (the chat templates the
    server may render) joins none: a template that writes it out gives it a
    role of its own. A template that builds a spelling from pieces is not
    seen. The returned literals keep their order and hold each family's two
    probed members in place, so the negative control stays last.
    """
    items = list(literals)
    written = [text for text in templates if text]
    groups: dict[tuple[str, tuple[str, ...]], list[Literal]] = {}
    for lit in items:
        shape = _shape(lit.text)
        if lit.id is None or shape is None or any(lit.text in text for text in written):
            continue
        groups.setdefault((lit.type, shape), []).append(lit)
    families = [
        Family("{n}".join(shape), ltype, tuple(sorted(members, key=_by_id)))
        for (ltype, shape), members in groups.items()
        if len(members) >= minimum
    ]
    represented = {m.id for fam in families for m in fam.represented}
    probed = [lit for lit in items if lit.id is None or lit.id not in represented]
    return probed, sorted(families, key=lambda fam: _by_id(fam.members[0]))


def forbidden_strings(held_back: list[SpecialToken]) -> tuple[str, ...]:
    """Spellings no request may contain: media and sanitizer markers, held-back placeholders."""
    extra = [t.text for t in held_back if t.text.strip() and is_media_placeholder(t.text)]
    return NEVER_SEND + SANITIZER_MARKERS + tuple(extra)


def check_sendable(serialized_body: str, forbidden: tuple[str, ...]) -> None:
    """Raise if a serialized request body contains any forbidden spelling.

    The sanitizer markers are refused whatever `forbidden` holds.
    """
    for bad in (*forbidden, *SANITIZER_MARKERS):
        if bad in serialized_body:
            raise ValueError(f"refusing to send a request that contains {bad!r}")
