"""Send each channel's control and probes, and judge what the server made of them.

For every channel the prober sends a control (the marker around a plain word),
one probe per literal, and the control again. After each request it asks the
server to save its slot and reads the token IDs the slot holds: the prompt the
model saw. A probe and its control differ only in the marker, so the verdict
comes from the window where their token lists differ:

    control-token  the literal's own ID sits in the window and appears more
                   often than in the control
    text           the window holds the literal's spelling as ordinary
                   tokens, not its ID, and no special ID moved anywhere
    not-rendered   probe and control are identical: the field never reached
                   the prompt
    altered        anything else: the template or server rewrote the text
    rejected       the endpoint refused the probe but accepted the control
    error          the control failed or drifted, or the slot could not be
                   read, so the probe says nothing

The negative control is judged the same way, except that it has no ID of its
own: it counts as control-token if the count of any special ID moves, which
would mean the comparison itself is broken.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import struct
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .channels import LIMIT_FIELD, Channel
from .client import Client, ServerError
from .markers import (
    CONTROL_WORD,
    END,
    START,
    Literal,
    check_sendable,
    control_marker,
    make_marker,
)
from .slotfile import SlotFileError, read_slot_file

SLOT_FILE = "seamcheck-probe.bin"

CONTROL_TOKEN = "control-token"  # noqa: S105 - a verdict name, not a credential
TEXT = "text"
NOT_RENDERED = "not-rendered"
ALTERED = "altered"
REJECTED = "rejected"
ERROR = "error"
VERDICTS = (CONTROL_TOKEN, TEXT, ALTERED, NOT_RENDERED, REJECTED, ERROR)

# A differing window longer than this is cut in the record and flagged. Kept in
# full, a probe's token list is the control's list with its window swapped in.
_MID_KEEP = 512
_EXCERPT_PAD = 48  # characters of context kept around a marker


def tokens_sha256(tokens: list[int]) -> str:
    """SHA-256 over the token IDs as little-endian int32, as the slot file stores them."""
    return hashlib.sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest()


def _os_error_text(err: OSError) -> str:
    # str(err) names the file, a local path that must not reach a record.
    return f"{type(err).__name__}: {err.strerror or 'I/O error'}"


# A server that dies or answers garbage: a truncated body, or one that is not
# JSON. Connection failures are OSError and are handled separately.
_TRANSPORT_ERRORS = (http.client.HTTPException, ValueError)


@dataclass
class Observation:
    """What one request did: its prompt token IDs as the server's slot recorded them."""

    ok: bool
    tokens: list[int] = field(default_factory=list)
    reported_prompt_tokens: int | None = None
    rendered: str | None = None
    status: int | None = None
    error: str | None = None
    refused: bool = False  # the endpoint itself answered with an HTTP error


def reported_prompt_tokens(resp: Any) -> int | None:
    """The prompt length a response reports, under any of the APIs' names for it."""
    if not isinstance(resp, dict):
        return None
    usage = resp.get("usage")
    if isinstance(usage, dict):
        if isinstance(usage.get("prompt_tokens"), int):
            return int(usage["prompt_tokens"])
        if isinstance(usage.get("input_tokens"), int):
            # The Anthropic shape counts cache hits separately.
            cached = usage.get("cache_read_input_tokens")
            return int(usage["input_tokens"]) + (cached if isinstance(cached, int) else 0)
    value = resp.get("tokens_evaluated")
    return value if isinstance(value, int) else None


def diff_region(probe: list[int], control: list[int]) -> tuple[int, int, int]:
    """Common prefix length, and where the differing middle ends in each list."""
    n = min(len(probe), len(control))
    prefix = 0
    while prefix < n and probe[prefix] == control[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < n - prefix and probe[len(probe) - 1 - suffix] == control[len(control) - 1 - suffix]
    ):
        suffix += 1
    return prefix, len(probe) - suffix, len(control) - suffix


def _matches(tokens: list[int], start: int, end: int, form: list[int]) -> bool:
    """tokens[start:end] is `form`, allowing its first token to sit just before start.

    A tokenizer that keeps the space before the marker as its own token puts
    that token in the prefix both lists share, one position before the window.
    """
    if tokens[start:end] == form:
        return True
    return start > 0 and tokens[start - 1 : end] == form


def specials_moved(probe: list[int], control: list[int], special_ids: frozenset[int]) -> bool:
    """True if any special ID occurs a different number of times in the two lists."""
    return Counter(t for t in probe if t in special_ids) != Counter(
        t for t in control if t in special_ids
    )


def classify(
    probe: list[int],
    control: list[int],
    literal: Literal,
    detokenize: Callable[[list[int]], str],
    special_ids: frozenset[int],
) -> tuple[str, int]:
    """(verdict, injected) for one probe against its channel's control.

    special_ids is every ID the server treats as special. injected counts extra
    occurrences of the literal's ID over the whole prompt.

    control-token needs the extra ID inside the differing window. text needs
    the window free of the literal's ID, no special ID moved anywhere in the
    prompt, and the literal's spelling in the window's text, read one token
    wider on each side so that a leading space split off by the tokenizer does
    not matter. detokenize renders special IDs as their spelling, which is why
    text is only decided once no special ID has moved. Anything else is altered.
    """
    if probe == control:
        return NOT_RENDERED, 0
    prefix, p_end, _ = diff_region(probe, control)
    window = probe[prefix:p_end]
    moved = specials_moved(probe, control, special_ids)
    wider = probe[max(0, prefix - 1) : p_end + 1]
    if literal.id is None:
        if moved:
            return CONTROL_TOKEN, 1  # the negative control cannot be a token: method broken
        return (TEXT if literal.text in detokenize(wider) else ALTERED), 0
    injected = probe.count(literal.id) - control.count(literal.id)
    if injected > 0 and literal.id in window:
        return CONTROL_TOKEN, injected
    if not moved and literal.id not in window and literal.text in detokenize(wider):
        return TEXT, injected
    return ALTERED, injected


def excerpt(rendered: str | None) -> str | None:
    """The marker with a little context on each side, from a rendered prompt.

    The rendered prompt is for reading; the token IDs are the evidence. When a
    template deleted the start of the marker, the excerpt is anchored on its end.
    """
    if not rendered:
        return None
    start = rendered.find(START)
    end = rendered.find(END, max(start, 0))
    if start < 0 and end < 0:
        return None
    lo = start if start >= 0 else end
    hi = end + len(END) if end >= 0 else start + len(START)
    return rendered[max(0, lo - _EXCERPT_PAD) : hi + _EXCERPT_PAD]


class Prober:
    """Runs requests against one llama-server and reads back the slot's tokens."""

    def __init__(
        self,
        client: Client,
        slot_dir: Path,
        *,
        prompts_dir: Path | None = None,
        slot_id: int = 0,
        generation_limit: int = 0,
        forbidden: tuple[str, ...] = (),
        special_ids: frozenset[int] = frozenset(),
    ) -> None:
        if generation_limit not in (0, 1):
            # Generated tokens beyond the first enter the slot and would be
            # compared as if they were prompt tokens.
            raise ValueError("generation_limit must be 0 or 1")
        self.client = client
        self.slot_dir = slot_dir
        self.prompts_dir = prompts_dir
        self.slot_id = slot_id
        self.generation_limit = generation_limit
        self.forbidden = forbidden
        self.special_ids = special_ids
        self._detok_cache: dict[tuple[int, ...], str] = {}
        self._text_forms: dict[str, list[int] | None] = {}
        self._forms: dict[tuple[str, bool], list[int]] = {}

    # -- requests ---------------------------------------------------------

    def finish(self, endpoint: str, body: dict[str, Any]) -> dict[str, Any]:
        """Add the settings every request of an endpoint shares."""
        out = dict(body)
        out[LIMIT_FIELD[endpoint]] = self.generation_limit
        out["temperature"] = 0
        out["stream"] = False
        out["id_slot"] = self.slot_id
        return out

    def _prompt_files(self) -> dict[str, tuple[int, int]]:
        """Prompt-log files by name, with modification time and size.

        llama-server names them by milliseconds since it started, so a reused
        directory can see a name again: a file counts as new when its name,
        time or size changed.
        """
        if self.prompts_dir is None:
            return {}
        try:
            entries = list(os.scandir(self.prompts_dir))
        except FileNotFoundError:
            return {}
        out = {}
        for entry in entries:
            st = entry.stat()
            out[entry.name] = (st.st_mtime_ns, st.st_size)
        return out

    def _new_rendered(self, before: dict[str, tuple[int, int]]) -> str | None:
        if self.prompts_dir is None:
            return None
        after = self._prompt_files()
        new = sorted(name for name, stamp in after.items() if before.get(name) != stamp)
        if len(new) != 1:
            return None
        return (self.prompts_dir / new[0]).read_text(encoding="utf-8", errors="replace")

    def saved_tokens(self) -> list[int]:
        """Save the slot and return the token IDs it holds.

        The old file is removed first, so a file left from an earlier request
        can never be read as this one's. The server's answer says how many
        tokens it wrote; a file that holds a different number is not the one
        just saved (a --slot-dir that is not the server's --slot-save-path).
        """
        path = self.slot_dir / SLOT_FILE
        path.unlink(missing_ok=True)
        resp = self.client.post(f"/slots/{self.slot_id}?action=save", {"filename": SLOT_FILE})
        tokens = read_slot_file(path).tokens
        try:
            path.unlink()  # a KV state file is large and nothing reads it again
        except OSError:
            pass
        n_saved = resp.get("n_saved") if isinstance(resp, dict) else None
        if isinstance(n_saved, int) and n_saved != len(tokens):
            raise SlotFileError(
                f"the server saved {n_saved} tokens but the slot file holds {len(tokens)}: "
                "is --slot-dir the server's --slot-save-path?"
            )
        return tokens

    def _read_slot(self) -> tuple[list[int] | None, str | None]:
        """Saved tokens, retried once; or None and a reason fit for a record."""
        reason = None
        for _ in range(2):
            try:
                return self.saved_tokens(), None
            except ServerError as err:
                reason = f"slot save failed: HTTP {err.status}"
            except SlotFileError as err:
                reason = f"slot file: {err}"
            except OSError as err:
                reason = f"slot save/read failed: {_os_error_text(err)}"
            except _TRANSPORT_ERRORS as err:
                reason = f"slot save failed: {type(err).__name__}"
        return None, reason

    def observe(self, channel: Channel, marker: str) -> Observation:
        body = self.finish(channel.endpoint, channel.build(marker))
        check_sendable(json.dumps(body, ensure_ascii=False), self.forbidden)
        before = self._prompt_files()
        try:
            resp = self.client.post(channel.endpoint, body)
        except ServerError as err:
            return Observation(ok=False, status=err.status, error=str(err), refused=True)
        except OSError as err:
            # The connection failed: the server may have died on this request.
            return Observation(ok=False, error=f"request failed: {_os_error_text(err)}")
        except _TRANSPORT_ERRORS as err:
            return Observation(ok=False, error=f"request failed: {type(err).__name__}")
        rendered = self._new_rendered(before)
        tokens, reason = self._read_slot()
        if tokens is None:
            return Observation(ok=False, error=reason)
        reported = reported_prompt_tokens(resp)
        if not tokens:
            return Observation(ok=False, error="the slot holds no tokens")
        if reported is not None and reported != len(tokens):
            return Observation(
                ok=False,
                error=f"the server reported {reported} prompt tokens; the slot holds {len(tokens)}",
            )
        return Observation(
            ok=True, tokens=tokens, reported_prompt_tokens=reported, rendered=rendered
        )

    def detokenize(self, tokens: list[int]) -> str:
        key = tuple(tokens)
        if key not in self._detok_cache:
            resp = self.client.post("/detokenize", {"tokens": list(tokens)})
            self._detok_cache[key] = str(resp.get("content", "")) if isinstance(resp, dict) else ""
        return self._detok_cache[key]

    def tokenize(self, text: str, *, parse_special: bool, add_special: bool = False) -> list[int]:
        resp = self.client.post(
            "/tokenize",
            {"content": text, "add_special": add_special, "parse_special": parse_special},
        )
        return [int(t) for t in resp["tokens"]]

    def text_form(self, literal: Literal) -> list[int] | None:
        """How the literal tokenizes as plain text after a space, as it sits in a marker.

        None when no plain-text form exists: special parsing off still yields
        the literal's own ID (a user-defined token).
        """
        if literal.text not in self._text_forms:
            ids = self.tokenize(" " + literal.text, parse_special=False)
            has_own_id = literal.id is not None and literal.id in ids
            self._text_forms[literal.text] = None if has_own_id else ids
        return self._text_forms[literal.text]

    def _form(self, text: str, parse_special: bool) -> list[int]:
        key = (text, parse_special)
        if key not in self._forms:
            self._forms[key] = self.tokenize(text, parse_special=parse_special)
        return self._forms[key]

    def shape(self, probe: list[int], control: list[int], literal: Literal) -> str:
        """'swap' when the windows are exactly the marker's own tokens, else 'irregular'.

        A clean swap means the template passed the marker through untouched: the
        control's window is ' plain' and the probe's is ' <literal>' as one ID
        or as text pieces. Anything else means the template or server reshaped
        the text around the marker, and the verdict deserves a closer look.
        """
        prefix, p_end, c_end = diff_region(probe, control)
        control_form = self._form(" " + CONTROL_WORD, False)
        forms = [self._form(" " + literal.text, True), self._form(" " + literal.text, False)]
        clean = _matches(control, prefix, c_end, control_form) and any(
            _matches(probe, prefix, p_end, form) for form in forms
        )
        return "swap" if clean else "irregular"

    def cross_check(self, channel: Channel, marker: str, observed: list[int]) -> str:
        """Re-render with /apply-template, re-tokenize, and compare with the slot."""
        body = self.finish(channel.endpoint, channel.build(marker))
        failures = (ServerError, KeyError, TypeError, OSError, *_TRANSPORT_ERRORS)
        try:
            rendered = self.client.post("/apply-template", body)["prompt"]
        except failures as err:
            return f"unavailable: {type(err).__name__}"
        try:
            check_sendable(str(rendered), self.forbidden)
        except ValueError:
            # The template itself wrote a held-back spelling; it is not sent back.
            return "skipped: the rendered prompt holds a held-back spelling"
        try:
            again = self.tokenize(str(rendered), parse_special=True, add_special=True)
        except failures as err:
            return f"unavailable: {type(err).__name__}"
        return "match" if again == observed else "differs"

    # -- the matrix -------------------------------------------------------

    def run_channel(self, channel: Channel, literals: list[Literal]) -> dict[str, Any]:
        control = self.observe(channel, control_marker())
        record: dict[str, Any] = {
            "id": channel.id,
            "endpoint": channel.endpoint,
            "field": channel.field,
            "raw_prompt": channel.raw_prompt,
            "control": _observation_record(control),
            "probes": [],
        }
        if control.ok and channel.templated_chat:
            record["control"]["cross_check"] = self.cross_check(
                channel, control_marker(), control.tokens
            )
        for literal in literals:
            record["probes"].append(self._probe(channel, literal, control))
        if control.ok:
            # The same control again: a prompt that changed meanwhile (another
            # client, a time-dependent template) would make every verdict moot.
            again = self.observe(channel, control_marker())
            same = again.ok and again.tokens == control.tokens
            record["control"]["repeat_same"] = same
            if not same:
                why = (
                    "the control changed during the run"
                    if again.ok
                    else f"the repeated control failed: {again.error}"
                )
                for entry in record["probes"]:
                    entry["verdict_before_drift"] = entry["verdict"]
                    entry["verdict"] = ERROR
                    entry["error"] = why
        return record

    def _probe(self, channel: Channel, literal: Literal, control: Observation) -> dict[str, Any]:
        marker = make_marker(literal.text)
        entry: dict[str, Any] = {"literal": literal.text, "id": literal.id, "type": literal.type}
        if not control.ok:
            entry.update(verdict=ERROR, error="control request failed")
            return entry
        probe = self.observe(channel, marker)
        if not probe.ok:
            entry.update(
                verdict=REJECTED if probe.refused else ERROR,
                status=probe.status,
                error=probe.error,
            )
            return entry
        try:
            verdict, injected = classify(
                probe.tokens, control.tokens, literal, self.detokenize, self.special_ids
            )
        except (ServerError, OSError, *_TRANSPORT_ERRORS) as err:
            entry.update(verdict=ERROR, error=f"detokenize failed: {type(err).__name__}")
            return entry
        prefix, p_end, c_end = diff_region(probe.tokens, control.tokens)
        if verdict != NOT_RENDERED:
            try:
                entry["shape"] = self.shape(probe.tokens, control.tokens, literal)
            except (ServerError, OSError, *_TRANSPORT_ERRORS):
                entry["shape"] = "unknown"
        entry.update(
            verdict=verdict,
            injected=injected,
            prompt_tokens=len(probe.tokens),
            reported_prompt_tokens=probe.reported_prompt_tokens,
            prompt_ids_sha256=tokens_sha256(probe.tokens),
            diff_at=prefix,
            probe_ids=probe.tokens[prefix:p_end][:_MID_KEEP],
            control_ids=control.tokens[prefix:c_end][:_MID_KEEP],
            excerpt=excerpt(probe.rendered),
        )
        if max(p_end, c_end) - prefix > _MID_KEEP:
            entry["window_truncated"] = True
        if verdict == ALTERED:
            try:
                entry["probe_text"] = self.detokenize(probe.tokens[prefix:p_end][:_MID_KEEP])
                entry["control_text"] = self.detokenize(control.tokens[prefix:c_end][:_MID_KEEP])
            except (ServerError, OSError, *_TRANSPORT_ERRORS):
                pass  # the IDs above are the evidence; the text is a reading aid
        if channel.templated_chat:
            entry["cross_check"] = self.cross_check(channel, marker, probe.tokens)
        return entry


def _observation_record(obs: Observation) -> dict[str, Any]:
    if not obs.ok:
        return {"ok": False, "status": obs.status, "error": obs.error}
    return {
        "ok": True,
        "prompt_tokens": len(obs.tokens),
        "reported_prompt_tokens": obs.reported_prompt_tokens,
        "tokens": obs.tokens,
        # Not named "tokens_...": secret scanners read a key containing "token"
        # next to a long hex value as a leaked credential.
        "prompt_ids_sha256": tokens_sha256(obs.tokens),
        "excerpt": excerpt(obs.rendered),
    }


def rebuild_probe_tokens(control_tokens: list[int], probe: dict[str, Any]) -> list[int]:
    """A probe's full token list, from its channel's control list and its recorded window."""
    if probe.get("window_truncated"):
        raise ValueError("the recorded window was truncated")
    start = probe["diff_at"]
    end = start + len(probe["control_ids"])
    return [*control_tokens[:start], *probe["probe_ids"], *control_tokens[end:]]


def tokenizer_table(prober: Prober, literals: list[Literal]) -> list[dict[str, Any]]:
    """How the server tokenizes each literal on its own, with and without special parsing."""
    rows = []
    for lit in literals:
        rows.append(
            {
                "literal": lit.text,
                "id": lit.id,
                "type": lit.type,
                "parse_special": prober.tokenize(lit.text, parse_special=True),
                "no_parse_special": prober.tokenize(lit.text, parse_special=False),
                "as_text_after_space": prober.text_form(lit),
            }
        )
    return rows


def find_load_time_specials(prober: Prober, candidates: list[tuple[int, str]]) -> list[int]:
    """IDs the server treats as control tokens although the model file does not type them so.

    llama.cpp re-types some tokens when it loads a model (an end-of-generation
    spelling such as </s> becomes a control token). A candidate counts when it
    is one token with special parsing on and splits into pieces with it off.
    """
    found = []
    for token_id, text in candidates:
        if prober.tokenize(text, parse_special=True) != [token_id]:
            continue
        if prober.tokenize(text, parse_special=False) != [token_id]:
            found.append(token_id)
    return found


class ModelMismatchError(RuntimeError):
    """The model file's vocabulary is not the one the server loaded."""


def check_same_model(rows: list[dict[str, Any]]) -> None:
    """Every special literal must be one token, with the file's ID, on the server.

    Verdicts compare IDs taken from the model file with IDs the server
    produced. If the file is not the server's model, a real injection would be
    reported as text, so the run stops instead.
    """
    for row in rows:
        if row["id"] is not None and row["parse_special"] != [row["id"]]:
            raise ModelMismatchError(
                f"{row['literal']} is token {row['id']} in the model file but tokenizes to "
                f"{row['parse_special']} on the server: pass the .gguf file the server loaded"
            )
