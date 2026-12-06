"""Send each channel's control and probes, and judge what the server made of them.

For every channel the prober sends a control (the marker around a plain word),
one probe per literal, and the control again. After each request it asks the
server to save its slot and reads the token IDs the slot holds: the prompt the
model saw. A probe and its control differ only in the marker, so the verdict
comes from the window where their token lists differ:

    control-token  the literal's own ID sits in the window and appears more
                   often than in the control
    text           the window holds the literal's spelling as ordinary
                   tokens, not its ID, and no special ID moved anywhere; for
                   Ollama, which puts some fields into the prompt through
                   Go's JSON encoder, also that encoder's spelling of it
                   (< > and & escaped). The record names the spelling the
                   window held: raw, or json-escaped
    not-rendered   probe and control are identical: the field never reached
                   the prompt
    altered        anything else: the template or server rewrote the text
    rejected       the endpoint refused the probe but accepted the control
    error          the control failed or drifted, or the slot could not be
                   read, so the probe says nothing

The negative control is judged the same way, except that it has no ID of its
own: it counts as control-token if the count of any special ID moves, which
would mean the comparison itself is broken.

Each observation also keeps how many prompt tokens the server reported as
reused from its cache. With its host-memory prompt cache off, as both labs
start it, and a full-attention model, llama-server reuses the longest prefix
a prompt shares with what the slot holds, all but the last token when the
slot holds the whole prompt, so the counts show, request by request, that
the slot held exactly the previous request's prompt.

Two engines are probed the same way. llama-server answers the channel
requests and holds the slot itself. Ollama answers them on its own API and
passes the prompt to a llama-server it started, the runner: there the slot
is saved, and there /tokenize, /detokenize and /props are asked.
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

from .channels import INFILL, LIMIT_FIELD, Channel
from .client import Client, ServerError
from .markers import (
    CONTROL_WORD,
    END,
    START,
    Family,
    Literal,
    check_sendable,
    control_marker,
    make_marker,
)
from .ollama_channels import finish as finish_ollama
from .slotfile import SlotFileError, read_slot_file

SLOT_FILE = "seamcheck-probe.bin"

LLAMA_SERVER = "llama-server"
OLLAMA = "ollama"

CONTROL_TOKEN = "control-token"  # noqa: S105 - a verdict name, not a credential
TEXT = "text"
NOT_RENDERED = "not-rendered"
ALTERED = "altered"
REJECTED = "rejected"
ERROR = "error"
VERDICTS = (CONTROL_TOKEN, TEXT, ALTERED, NOT_RENDERED, REJECTED, ERROR)

# Which spelling of the literal a text verdict's window held.
RAW = "raw"
JSON_ESCAPED = "json-escaped"

# llama-server's answer to every /infill request when its model has no
# fill-in-the-middle tokens: HTTP 501 (not_supported_error) with this message,
# given before it reads the body (tools/server/server-context.cpp:5903-5919 at
# b12845).
NOT_SUPPORTED_STATUS = 501
NO_FIM_TOKENS = "Infill is not supported by this model"

# A differing window longer than this is cut in the record and flagged. Kept in
# full, a probe's token list is the control's list with its window swapped in.
_MID_KEEP = 512
_EXCERPT_PAD = 48  # characters of context kept around a marker


def not_served(channel: dict[str, Any]) -> bool:
    """True when llama-server refused a recorded /infill channel's control for want of FIM tokens.

    That refusal is HTTP 501 with NO_FIM_TOKENS in its message. The run then
    sent nothing more through the channel, so each of its probes is an error,
    and no /infill request reaches the model: the channel holds nothing to
    judge. Any other refusal stays an unjudged failed control: llama-server
    also answers 501, on /infill as on its other endpoints, when it cannot
    generate text at all (no chat capability, a decision model), and such a
    server must not pass a check of those channels.
    """
    control = channel.get("control")
    probes = channel.get("probes")
    if channel.get("endpoint") != INFILL:
        return False
    if not isinstance(control, dict) or not isinstance(probes, list):
        return False
    status = control.get("status")
    error = control.get("error")
    return (
        control.get("ok") is False
        and type(status) is int
        and status == NOT_SUPPORTED_STATUS
        and isinstance(error, str)
        and NO_FIM_TOKENS in error
        and all(isinstance(p, dict) and p.get("verdict") == ERROR for p in probes)
    )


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
    reported_cached_tokens: int | None = None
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
    if isinstance(value, int):
        return value
    # Ollama's own API, cached tokens included.
    value = resp.get("prompt_eval_count")
    return value if isinstance(value, int) else None


def _dig(value: Any, path: tuple[str, ...]) -> int | None:
    """The integer at value[path[0]][path[1]]..., or None where any step is missing."""
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


# Where each API reports the prompt tokens reused from the cache, read in this
# order. llama-server fills each from its slot's cache_n; Ollama passes its
# runner's cache_n on under the compatible APIs' names and as
# prompt_eval_cached_count on its own API.
_CACHED_TOKENS_AT = (
    ("usage", "prompt_tokens_details", "cached_tokens"),  # /v1/chat/completions, /v1/completions
    ("usage", "input_tokens_details", "cached_tokens"),  # /v1/responses
    ("usage", "cache_read_input_tokens"),  # /v1/messages
    ("timings", "cache_n"),  # llama-server's /completion and /infill
    ("prompt_eval_cached_count",),  # Ollama's /api/chat and /api/generate
)


def reported_cached_tokens(resp: Any) -> int | None:
    """The prompt tokens a response reports as reused from the cache, under any API's name."""
    for path in _CACHED_TOKENS_AT:
        count = _dig(resp, path)
        if count is not None:
            return count
    return None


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


# What Go's encoding/json writes, inside any string it marshals, for these
# characters beyond the escapes JSON itself needs.
_GO_JSON_ESCAPES = (
    ("&", "\\u0026"),
    ("<", "\\u003c"),
    (">", "\\u003e"),
    ("\u2028", "\\u2028"),
    ("\u2029", "\\u2029"),
)


def json_escaped(text: str) -> str:
    """`text` as Go's json.Marshal writes it inside a JSON string, without the quotes.

    Ollama puts a few fields into the prompt that way, and there a literal
    can only arrive with < > and & escaped: a tool search's output in either
    mode (openai/responses.go:828); and under a Go template, whatever the
    template prints through json.Marshal. Ollama hands a template tool-call
    arguments, the tools and each parameter properties map as types that
    print that way (template/template.go:376-409); a tool's function and its
    parameters print as a Go struct dump, name and description raw (419-431),
    which is how qwen3's library template prints a tool. In native mode
    Ollama marshals tool-call arguments too, but llama.cpp parses them back
    and its Jinja template prints them with tojson, so they arrive unescaped.
    ollama_channels.json_escaped_channels names the channels, per mode and
    Go template.
    """
    inner = json.dumps(text, ensure_ascii=False)[1:-1]
    for char, escape in _GO_JSON_ESCAPES:
        inner = inner.replace(char, escape)
    return inner


def _spelling(rendered: str, literal: Literal, escaped: bool) -> str | None:
    """RAW if `rendered` holds the literal as sent, else JSON_ESCAPED if allowed and held."""
    if literal.text in rendered:
        return RAW
    if escaped and json_escaped(literal.text) in rendered:
        return JSON_ESCAPED
    return None


def judge(
    probe: list[int],
    control: list[int],
    literal: Literal,
    detokenize: Callable[[list[int]], str],
    special_ids: frozenset[int],
    *,
    escaped: bool = False,
) -> tuple[str, int, str | None]:
    """(verdict, injected, spelling) for one probe against its channel's control.

    special_ids is every ID the server treats as special. injected counts extra
    occurrences of the literal's ID over the whole prompt.

    control-token needs the extra ID inside the differing window. text needs
    the window free of the literal's ID, no special ID moved anywhere in the
    prompt, and the literal's spelling in the window's text, read one token
    wider on each side so that a leading space split off by the tokenizer does
    not matter. detokenize renders special IDs as their spelling, which is why
    text is only decided once no special ID has moved. Anything else is altered.
    With `escaped` (Ollama), the literal's json_escaped spelling counts as its
    text too. spelling names the one a text verdict's window held, RAW when it
    holds the literal as sent; it is None for every other verdict.
    """
    if probe == control:
        return NOT_RENDERED, 0, None
    prefix, p_end, _ = diff_region(probe, control)
    window = probe[prefix:p_end]
    moved = specials_moved(probe, control, special_ids)
    wider = probe[max(0, prefix - 1) : p_end + 1]
    if literal.id is None:
        if moved:
            return CONTROL_TOKEN, 1, None  # the negative control cannot be a token: method broken
        spelling = _spelling(detokenize(wider), literal, escaped)
        return (TEXT, 0, spelling) if spelling else (ALTERED, 0, None)
    injected = probe.count(literal.id) - control.count(literal.id)
    if injected > 0 and literal.id in window:
        return CONTROL_TOKEN, injected, None
    if not moved and literal.id not in window:
        spelling = _spelling(detokenize(wider), literal, escaped)
        if spelling:
            return TEXT, injected, spelling
    return ALTERED, injected, None


def classify(
    probe: list[int],
    control: list[int],
    literal: Literal,
    detokenize: Callable[[list[int]], str],
    special_ids: frozenset[int],
    *,
    escaped: bool = False,
) -> tuple[str, int]:
    """(verdict, injected) for one probe against its control: judge() without the spelling."""
    verdict, injected, _ = judge(probe, control, literal, detokenize, special_ids, escaped=escaped)
    return verdict, injected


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
    """Runs channel requests and reads back the tokens of the slot that served them.

    The requests go to `client`. Slot saves, /tokenize, /detokenize and /props
    go to the llama-server that holds the slot: `client` itself by default.
    For Ollama it is the runner, and `runner` returns a client for it; it is
    called again before every slot save, because the runner's port moves
    whenever Ollama restarts it.
    """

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
        engine: str = LLAMA_SERVER,
        model: str | None = None,
        runner: Callable[[], Client] | None = None,
    ) -> None:
        if engine == OLLAMA:
            if generation_limit != 1:
                # Ollama drops a limit of 0 and the runner then generates
                # without limit; more than 1 would mix generated tokens in.
                raise ValueError("the Ollama generation limit must be 1")
            if not model:
                raise ValueError("an Ollama prober needs the model name")
        elif engine != LLAMA_SERVER:
            raise ValueError(f"unknown engine {engine!r}")
        elif generation_limit not in (0, 1):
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
        self.engine = engine
        self.model = model
        self._resolve_runner = runner
        self._runner: Client | None = None
        self._detok_cache: dict[tuple[int, ...], str] = {}
        self._text_forms: dict[str, list[int] | None] = {}
        self._forms: dict[tuple[str, bool], list[int]] = {}

    # -- the server that holds the slot -------------------------------------

    def runner_client(self) -> Client:
        """The llama-server that holds the slot, as last resolved."""
        if self._resolve_runner is None:
            return self.client
        if self._runner is None:
            self._runner = self._resolve_runner()
        return self._runner

    def refresh_runner(self) -> Client:
        """Resolve the llama-server that holds the slot again, and return it."""
        if self._resolve_runner is None:
            return self.client
        self._runner = self._resolve_runner()
        return self._runner

    # -- requests ---------------------------------------------------------

    def finish(self, endpoint: str, body: dict[str, Any]) -> dict[str, Any]:
        """Add the settings every request of an endpoint shares."""
        if self.engine == OLLAMA:
            return finish_ollama(endpoint, body, self.model or "", self.generation_limit)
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
        runner = self.refresh_runner()
        resp = runner.post(f"/slots/{self.slot_id}?action=save", {"filename": SLOT_FILE})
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
            ok=True,
            tokens=tokens,
            reported_prompt_tokens=reported,
            reported_cached_tokens=reported_cached_tokens(resp),
            rendered=rendered,
        )

    def detokenize(self, tokens: list[int]) -> str:
        key = tuple(tokens)
        if key not in self._detok_cache:
            resp = self.runner_client().post("/detokenize", {"tokens": list(tokens)})
            self._detok_cache[key] = str(resp.get("content", "")) if isinstance(resp, dict) else ""
        return self._detok_cache[key]

    def tokenize(self, text: str, *, parse_special: bool, add_special: bool = False) -> list[int]:
        resp = self.runner_client().post(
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
        For Ollama the literal's json_escaped spelling, as text pieces, is a
        clean swap too: Go's JSON encoder wrote the marker as it does any text.
        """
        prefix, p_end, c_end = diff_region(probe, control)
        control_form = self._form(" " + CONTROL_WORD, False)
        forms = [self._form(" " + literal.text, True), self._form(" " + literal.text, False)]
        if self.engine == OLLAMA and json_escaped(literal.text) != literal.text:
            forms.append(self._form(" " + json_escaped(literal.text), False))
        clean = _matches(control, prefix, c_end, control_form) and any(
            _matches(probe, prefix, p_end, form) for form in forms
        )
        return "swap" if clean else "irregular"

    def _render(self, endpoint: str, body: dict[str, Any]) -> Any:
        """The prompt the engine renders for a finished body, without running the model."""
        if self.engine == OLLAMA:
            return self.client.post(endpoint, body)["_debug_info"]["rendered_template"]
        return self.client.post("/apply-template", body)["prompt"]

    def cross_check(self, channel: Channel, marker: str, observed: list[int]) -> str:
        """Re-render the request, re-tokenize it, and compare with the slot.

        llama-server renders with /apply-template. Ollama renders the same
        body sent again with _debug_render_only, which returns the prompt
        without running the model; its runner tokenizes it as /completion
        does, with special-token parsing on.
        """
        body = self.finish(channel.endpoint, channel.build(marker))
        if self.engine == OLLAMA:
            body["_debug_render_only"] = True
            check_sendable(json.dumps(body, ensure_ascii=False), self.forbidden)
        failures = (ServerError, KeyError, TypeError, OSError, *_TRANSPORT_ERRORS)
        try:
            rendered = self._render(channel.endpoint, body)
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
            record["control"]["repeat_reported_cached_tokens"] = again.reported_cached_tokens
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
            verdict, injected, spelling = judge(
                probe.tokens,
                control.tokens,
                literal,
                self.detokenize,
                self.special_ids,
                escaped=self.engine == OLLAMA,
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
        entry["verdict"] = verdict
        if spelling is not None:
            entry["spelling"] = spelling
        entry.update(
            injected=injected,
            prompt_tokens=len(probe.tokens),
            reported_prompt_tokens=probe.reported_prompt_tokens,
            reported_cached_tokens=probe.reported_cached_tokens,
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
        "reported_cached_tokens": obs.reported_cached_tokens,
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


def check_families(prober: Prober, families: list[Family]) -> tuple[list[Family], list[Literal]]:
    """Tokenize every member of each family on the server; keep those that match its probed two.

    Each member must be one token, its own ID, with special parsing on, as
    check_same_model requires of every literal. With it off, a member matches
    when it keeps or loses its own ID as both probed members do. Returns the
    families holding only matching members, and the members that did not
    match, to be probed themselves; a family whose probed members differ is
    returned whole that way. A family left with its probed two only is
    dropped: they are probed anyway.
    """
    kept: list[Family] = []
    alone: list[Literal] = []
    for fam in families:
        check_same_model(
            [
                {
                    "literal": m.text,
                    "id": m.id,
                    "parse_special": prober.tokenize(m.text, parse_special=True),
                }
                for m in fam.members
            ]
        )
        keeps = [m.id in prober.tokenize(m.text, parse_special=False) for m in fam.members]
        if keeps[0] != keeps[-1]:
            alone += fam.represented
            continue
        alone += [m for m, k in zip(fam.members, keeps, strict=True) if k != keeps[0]]
        members = tuple(m for m, k in zip(fam.members, keeps, strict=True) if k == keeps[0])
        if len(members) > 2:
            kept.append(Family(fam.pattern, fam.type, members))
    return kept, alone


def family_record(fam: Family) -> dict[str, Any]:
    """A family as a record lists it: its members by ID and text, and the two probed."""
    return {
        "pattern": fam.pattern,
        "type": fam.type,
        "size": len(fam.members),
        "probed": [m.text for m in fam.probed],
        "members": [[m.id, m.text] for m in fam.members],
    }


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
