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

The transformers engines and vLLM's render server have no slot. They are
probed through a backend (backend.py): the library through the lab's helper,
`transformers serve` with each prompt captured, and the render server, which
returns each request's prompt IDs and loads no weights; each is judged the
same way from the IDs it reports. A run that asks for transformers' sanitizer
of control tokens in chat input first shows it at work on each endpoint it
covers (a positive control), and labels each control-token verdict
(labels.py). There a text window that is the sanitizer's own encoding of a
marked literal has the shape swap-sanitized, and a control-token window that
holds the sanitizer's markers escaped as text the shape residue. A run that
asks for the sanitizer stops as a refusal (SanitizerRefusedError) where every
positive control that failed came back rejected, as when the render server
renders the model's Hugging Face chat template to text and refuses every chat
request that asks for the sanitizer; any other failure stops it as not
applied (SanitizerNotAppliedError).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import struct
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backend import (
    COUNT,
    CROSS_CHECKS,
    SKIPPED_NO_COUNT,
    Backend,
    CrossCheckError,
    NotSendableError,
    Sent,
    has_residue,
)
from .channels import CHANNELS, CHAT, INFILL, LIMIT_FIELD, MESSAGES, RESPONSES, Channel
from .client import Client, ServerError
from .labels import label_for
from .markers import (
    ADDED,
    CONTROL_WORD,
    END,
    SPECIAL,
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

# Engines without a slot, probed through a backend (backend.py).
TRANSFORMERS = "transformers"
TRANSFORMERS_SERVE = "transformers-serve"
VLLM_RENDER = "vllm-render"
BACKEND_ENGINES = (TRANSFORMERS, TRANSFORMERS_SERVE, VLLM_RENDER)

# The window shapes the sanitizer brings, beside swap and irregular (Prober.shape).
SWAP_SANITIZED = "swap-sanitized"
RESIDUE = "residue"

# The channel whose positive control shows the sanitizer at work on each endpoint
# it covers: a user's text that spells the model's end-of-turn control token.
LIVENESS_CHANNELS = {
    CHAT: "chat.user",
    RESPONSES: "responses.input.string",
    MESSAGES: "messages.user",
}
_CHANNELS_BY_ID = {c.id: c for c in CHANNELS}

# What a backend's cross-check records when it would have sent a held-back text.
SKIPPED_NOT_SENDABLE = (
    "skipped: a text to send back holds a held-back spelling or a sanitizer marker"
)
# What a positive control records as its control's check when the engine refused the control.
SKIPPED_REJECTED = "skipped: a rejected request leaves no prompt to check"

# A refusal's or a failure's message as a record keeps it: its first line, at most this long.
MESSAGE_LIMIT = 200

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
    # Set through a backend only: the HTTP status beside the IDs (None for the
    # library), and why the engine refused the request or its template failed.
    http_status: int | None = None
    rejected: dict[str, Any] | None = None
    failed: dict[str, Any] | None = None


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
    mode (openai/responses.go:838-847); and under a Go template, whatever the
    template prints through json.Marshal. Ollama hands a template tool-call
    arguments, the tools and each parameter properties map as types that
    print that way (template/template.go:376-409); a tool's function and its
    parameters print as a Go struct dump, name and description raw (419-431),
    which is how qwen3's library template prints a tool. In native mode
    Ollama marshals tool-call arguments too, but llama.cpp parses them back
    and its Jinja template prints them with tojson, so they arrive unescaped.
    ollama_channels.json_escaped_channels names the channels, per mode and
    Go template. Source lines are Ollama v0.40.25's.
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


class SanitizerNotAppliedError(RuntimeError):
    """The run asked for the sanitizer, and its positive control did not come back sanitized."""


class SanitizerRefusedError(SanitizerNotAppliedError):
    """The run asked for the sanitizer, and the engine refused its positive control's request.

    A server that renders chat requests with tokenize=False, as vLLM's render server does for a
    Hugging Face chat template unless --enable-prompt-embeds is set, refuses every one that asks
    for it: transformers' sanitizer needs tokenize=True.
    """


class ControlDriftError(RuntimeError):
    """A channel's control changed during a backend run, which stops the run.

    `record` is the channel's record, each probe marked error as a slot run marks it.
    """

    def __init__(self, message: str, record: dict[str, Any]) -> None:
        super().__init__(message)
        self.record = record


def _is_id(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _cut(text: str) -> str:
    """A message's first line, at most MESSAGE_LIMIT characters."""
    lines = text.splitlines()
    return lines[0][:MESSAGE_LIMIT] if lines else ""


def _from_sent(sent: Sent) -> Observation:
    """An observation from what a backend reported for a request, by backend.py's rules.

    A prompt length the engine reported that is not the count of the IDs it
    recorded stops the run.
    """
    status = sent.http_status
    if sent.ids is not None:
        if not sent.ids:
            error = "the engine recorded an empty prompt"
            return Observation(ok=False, status=status, error=error, http_status=status)
        if sent.reported_count is not None and sent.reported_count != len(sent.ids):
            raise CrossCheckError(
                f"the engine reported {sent.reported_count} prompt tokens; its record of the "
                f"prompt holds {len(sent.ids)}"
            )
        return Observation(
            ok=True,
            tokens=list(sent.ids),
            reported_prompt_tokens=sent.reported_count,
            http_status=status,
        )
    if sent.rejected is not None or (status is not None and 400 <= status < 500):
        kind = None if sent.rejected is None else _cut(sent.rejected["kind"])
        message = None if sent.rejected is None else _cut(sent.rejected["message"])
        return Observation(
            ok=False,
            status=status,
            error=f"HTTP {status}" if kind is None else f"{kind}: {message}",
            refused=True,
            http_status=status,
            rejected={"status": status, "kind": kind, "message": message},
        )
    if sent.failed is not None:
        kind, message = _cut(sent.failed["kind"]), _cut(sent.failed["message"])
        return Observation(
            ok=False,
            status=status,
            error=f"{kind}: {message}",
            http_status=status,
            failed={"kind": kind, "message": message},
        )
    where = "the engine" if status is None else f"HTTP {status}, and the engine"
    return Observation(
        ok=False, status=status, error=f"{where} recorded no prompt", http_status=status
    )


def _end_of_turn(facts: dict[str, Any]) -> Literal | None:
    """The model's end-of-turn token as a literal, from a backend's facts; None if unnamed."""
    text = facts.get("eos_token")
    tokens = facts.get("added_tokens")
    if not isinstance(text, str) or not text or not isinstance(tokens, list):
        return None
    for token in tokens:
        if isinstance(token, dict) and token.get("content") == text and _is_id(token.get("id")):
            return Literal(text, token["id"], SPECIAL if token.get("special") is True else ADDED)
    return None


class Prober:
    """Runs channel requests and reads back the tokens of the slot that served them.

    The requests go to `client`. Slot saves, /tokenize, /detokenize and /props
    go to the llama-server that holds the slot: `client` itself by default.
    For Ollama it is the runner, and `runner` returns a client for it; it is
    called again before every slot save, because the runner's port moves
    whenever Ollama restarts it.

    The engines without a slot (BACKEND_ENGINES: the transformers engines and
    vLLM's render server) have their requests, tokenizing and detokenizing go
    to `backend` (backend.py), and such a prober has neither a client nor a
    slot folder.

    `render_check` off skips cross_check for a llama-server that tokenizes the
    text it marks as input apart from its template's text
    (--no-chat-input-special), and for Ollama when its runner is one:
    /apply-template, and Ollama's _debug_render_only, give the prompt as one
    flat string, so tokenizing it again would differ by construction wherever
    the server kept a special spelling as text, and wherever tokens would merge
    across the edge of the marked text.
    """

    def __init__(
        self,
        client: Client | None = None,
        slot_dir: Path | None = None,
        *,
        prompts_dir: Path | None = None,
        slot_id: int = 0,
        generation_limit: int = 0,
        forbidden: tuple[str, ...] = (),
        special_ids: frozenset[int] = frozenset(),
        engine: str = LLAMA_SERVER,
        model: str | None = None,
        runner: Callable[[], Client] | None = None,
        backend: Backend | None = None,
        render_check: bool = True,
    ) -> None:
        if not render_check and engine not in (LLAMA_SERVER, OLLAMA):
            raise ValueError("only a llama-server or Ollama prober can skip the render check")
        if engine in BACKEND_ENGINES:
            if backend is None:
                raise ValueError(f"a {engine} prober needs a backend")
            if backend.name != engine:
                raise ValueError(f"the backend is for {backend.name!r}, not {engine!r}")
        elif engine == OLLAMA:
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
        if backend is not None and engine not in BACKEND_ENGINES:
            raise ValueError(f"a {engine} prober reads a slot and takes no backend")
        if backend is None and (client is None or slot_dir is None):
            raise ValueError(f"a {engine} prober needs a client and a slot folder")
        self._client = client
        self._slot_dir = slot_dir
        self.prompts_dir = prompts_dir
        self.slot_id = slot_id
        self.generation_limit = generation_limit
        self.forbidden = forbidden
        self.special_ids = special_ids
        self.engine = engine
        self.model = model
        self.render_check = render_check
        self._resolve_runner = runner
        self._runner: Client | None = None
        self._detok_cache: dict[tuple[int, ...], str] = {}
        self._text_forms: dict[str, list[int] | None] = {}
        self._forms: dict[tuple[str, bool], list[int]] = {}
        self.backend = backend
        self._facts: dict[str, Any] | None = None
        self._sanitized: dict[str, list[int] | None] = {}
        # Per endpoint: the sanitizer's positive control, and the cross-checks run.
        self.liveness: dict[str, dict[str, Any]] = {}
        self.cross_checks: dict[str, list[str]] = {}

    @property
    def client(self) -> Client:
        """Where the requests go; a prober with a backend has no client."""
        if self._client is None:
            raise RuntimeError(f"a {self.engine} prober sends its requests through its backend")
        return self._client

    @client.setter
    def client(self, value: Client) -> None:
        self._client = value

    @property
    def slot_dir(self) -> Path:
        """Where the server saves its slot; a prober with a backend has no slot."""
        if self._slot_dir is None:
            raise RuntimeError(f"a {self.engine} prober has no slot to read")
        return self._slot_dir

    @slot_dir.setter
    def slot_dir(self, value: Path) -> None:
        self._slot_dir = value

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
        if self.backend is not None:
            return self.backend.finish(endpoint, body)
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
        if self.backend is not None:
            return self._observe_backend(channel, marker)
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
        if self.backend is not None and key not in self._detok_cache:
            self._detok_cache[key] = self.backend.detokenize(list(tokens))
        if key not in self._detok_cache:
            resp = self.runner_client().post("/detokenize", {"tokens": list(tokens)})
            self._detok_cache[key] = str(resp.get("content", "")) if isinstance(resp, dict) else ""
        return self._detok_cache[key]

    def tokenize(self, text: str, *, parse_special: bool, add_special: bool = False) -> list[int]:
        if self.backend is not None:
            if add_special:
                raise ValueError("a backend encodes as chat templates do, adding no special tokens")
            self._sendable(text)
            return list(self.backend.tokenize(text, parse_special))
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

    def shape(
        self,
        probe: list[int],
        control: list[int],
        literal: Literal,
        *,
        verdict: str | None = None,
        sanitized: bool = False,
    ) -> str:
        """'swap' when the windows are exactly the marker's own tokens, else 'irregular'.

        A clean swap means the template passed the marker through untouched: the
        control's window is ' plain' and the probe's is ' <literal>' as one ID
        or as text pieces. Anything else means the template or server reshaped
        the text around the marker, and the verdict deserves a closer look.
        For Ollama the literal's json_escaped spelling, as text pieces, is a
        clean swap too: Go's JSON encoder wrote the marker as it does any text.

        With `sanitized`, the sanitizer in effect for the request, two shapes
        come first for the `verdict` given. A control-token window that holds a
        sanitizer marker escaped as text is 'residue': a template printed the
        marked value through repr() or ASCII-only JSON, which left the token
        between the markers a token. A text window of a literal in the control
        set that is the sanitizer's own encoding of the marker is
        'swap-sanitized': the sanitizer encodes a marked token apart from the
        text around it, so unlike plain text it does not merge with the space
        before it. Any other literal the sanitizer leaves as it is.
        """
        if sanitized and verdict == CONTROL_TOKEN and self._residue(probe, control):
            return RESIDUE
        if (
            sanitized
            and verdict == TEXT
            and self._in_control_set(literal)
            and self._swap_sanitized(probe, control, literal)
        ):
            return SWAP_SANITIZED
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

    def cross_check(
        self,
        channel: Channel,
        marker: str,
        observed: list[int],
        *,
        reported: int | None = None,
        status: int | None = None,
    ) -> str:
        """Re-render the request, re-tokenize it, and compare with the slot.

        llama-server renders with /apply-template. Ollama renders the same
        body sent again with _debug_render_only, which returns the prompt
        without running the model; its runner tokenizes it as /completion
        does, with special-token parsing on.

        A prober with a backend has the backend check the IDs instead
        (_backend_cross_check); `reported` is the prompt length the engine
        reported for them, which a count check needs, and `status` the HTTP
        status of the answer that reported it (None for the library).
        """
        if self.backend is not None:
            return self._backend_cross_check(channel, marker, observed, reported, status)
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
        if self.backend is not None:
            return self._run_channel_backend(channel, literals)
        control = self.observe(channel, control_marker())
        record: dict[str, Any] = {
            "id": channel.id,
            "endpoint": channel.endpoint,
            "field": channel.field,
            "raw_prompt": channel.raw_prompt,
            "control": _observation_record(control),
            "probes": [],
        }
        if control.ok and channel.templated_chat and self.render_check:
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
        if self.backend is not None:
            return self._probe_backend(channel, literal, control)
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
        if channel.templated_chat and self.render_check:
            entry["cross_check"] = self.cross_check(channel, marker, probe.tokens)
        return entry

    # -- engines probed through a backend -----------------------------------

    def _need_backend(self) -> Backend:
        if self.backend is None:
            raise RuntimeError(f"a {self.engine} prober has no backend")
        return self.backend

    def _sendable(self, text: str) -> None:
        """Raise NotSendableError if `text` holds a held-back spelling or a sanitizer marker."""
        try:
            check_sendable(text, self.forbidden)
        except ValueError as err:
            raise NotSendableError(str(err)) from err

    def _backend_facts(self) -> dict[str, Any]:
        """The backend's facts, asked once."""
        if self._facts is None:
            self._facts = dict(self._need_backend().facts())
        return self._facts

    def _control_set(self) -> frozenset[int] | None:
        """The engine's control set, from its backend's facts; None where it reports none."""
        value = self._backend_facts().get("control_set")
        if value is None:
            return None
        if not isinstance(value, list) or not all(_is_id(i) for i in value):
            raise ValueError("the backend's control_set is not a list of token IDs")
        return frozenset(value)

    def sanitized_form(self, text: str) -> list[int] | None:
        """`text` as the engine's sanitizer encodes chat input that holds it.

        None where the engine refuses to sanitize the text. Like every text sent
        through a backend, it is checked first and never sent if it holds a
        held-back spelling or a sanitizer marker.
        """
        if text not in self._sanitized:
            self._sendable(text)
            form = self._need_backend().sanitized_form(text)
            self._sanitized[text] = None if form is None else list(form)
        return self._sanitized[text]

    def _observe_backend(self, channel: Channel, marker: str) -> Observation:
        backend = self._need_backend()
        body = backend.finish(channel.endpoint, channel.build(marker))
        self._sendable(json.dumps(body, ensure_ascii=False))
        return _from_sent(backend.observe(channel, body))

    def _backend_cross_check(
        self,
        channel: Channel,
        marker: str,
        observed: list[int],
        reported: int | None,
        status: int | None,
    ) -> str:
        """The name of the backend's check of one observation's IDs.

        A disagreement stops the run: the backend raises. A check that would
        send the engine a held-back spelling or a sanitizer marker is skipped
        instead, as llama-server's cross-check is. A count check needs a
        reported prompt length, which the observation compared with its IDs:
        an HTTP answer other than 200 reports none, and its count check is
        skipped; any other answer without one stops the run.
        """
        backend = self._need_backend()
        body = backend.finish(channel.endpoint, channel.build(marker))
        self._sendable(json.dumps(body, ensure_ascii=False))
        try:
            name = backend.cross_check(channel, body, list(observed), sendable=self._sendable)
        except NotSendableError:
            return SKIPPED_NOT_SENDABLE
        if name not in CROSS_CHECKS:
            raise ValueError(f"the backend names an unknown cross-check {name!r}")
        if name == COUNT and reported is None:
            if status is not None and status != 200:
                return SKIPPED_NO_COUNT
            raise CrossCheckError(f"{channel.endpoint} reported no prompt length to compare")
        names = self.cross_checks.setdefault(channel.endpoint, [])
        if name not in names:
            names.append(name)
        return name

    def _residue(self, probe: list[int], control: list[int]) -> bool:
        """Whether the probe's window, not the control's, holds an escaped sanitizer marker."""
        prefix, p_end, c_end = diff_region(probe, control)
        ahead = max(0, prefix - 1)
        probe_text = self.detokenize(probe[ahead : p_end + 1])
        return has_residue(probe_text) and not has_residue(
            self.detokenize(control[ahead : c_end + 1])
        )

    def _swap_sanitized(self, probe: list[int], control: list[int], literal: Literal) -> bool:
        """Whether the two windows are those of the sanitizer's encodings of the two markers."""
        marked = self.sanitized_form(make_marker(literal.text))
        plain = self.sanitized_form(control_marker())
        if marked is None or plain is None:
            return False
        prefix, p_end, c_end = diff_region(probe, control)
        start, marked_end, plain_end = diff_region(marked, plain)
        return (
            probe[prefix:p_end] == marked[start:marked_end]
            and control[prefix:c_end] == plain[start:plain_end]
        )

    def check_liveness(self, endpoints: Iterable[str]) -> None:
        """Show the sanitizer at work on each endpoint before any verdict there relies on it.

        Only where the run asks for the sanitizer, on the `endpoints` it covers,
        and once per endpoint. The positive control is the endpoint's user text
        (LIVENESS_CHANNELS) spelling the model's end-of-turn token, a member of
        the engine's control set: it must come back as text, in the sanitizer's
        own encoding (swap-sanitized). Every endpoint's positive control runs
        and is recorded before any of them stops the run: with
        SanitizerRefusedError where the engine refused every one that failed,
        else with SanitizerNotAppliedError.
        """
        backend = self.backend
        if backend is None or not backend.sanitizer_requested:
            return
        covered = [e for e in dict.fromkeys(endpoints) if backend.endpoint_covered(e)]
        for endpoint in covered:
            if endpoint not in self.liveness:
                self.liveness[endpoint] = self._positive_control(endpoint)
        failed = {e: self.liveness[e] for e in covered if not self.liveness[e]["passed"]}
        if not failed:
            return
        reasons = "; ".join(f"on {e}: {result['reason']}" for e, result in failed.items())
        refused = all(result["verdict"] == REJECTED for result in failed.values())
        error = SanitizerRefusedError if refused else SanitizerNotAppliedError
        raise error(f"sanitizer not applied {reasons}")

    def _positive_control(self, endpoint: str) -> dict[str, Any]:
        """The positive control's result on `endpoint`; passed says the sanitizer applied.

        cross_check names the check of its control and of its probe, as far as each got,
        as a channel's entries name theirs: the engine's list counts these checks too. A
        control the engine refused, which leaves no IDs, is rejected and names its check
        skipped (SKIPPED_REJECTED); one that failed otherwise is an error.
        """
        channel_id = LIVENESS_CHANNELS.get(endpoint)
        literal = _end_of_turn(self._backend_facts())
        control_set = self._control_set()
        checks: dict[str, str] = {}
        result: dict[str, Any] = {
            "channel": channel_id,
            "literal": None if literal is None else literal.text,
            "id": None if literal is None else literal.id,
            "verdict": None,
            "shape": None,
            "passed": False,
            "cross_check": checks,
        }
        if channel_id is None:
            return {**result, "reason": "seamcheck has no positive control for this endpoint"}
        if control_set is None:
            return {**result, "reason": "the engine reports no control set"}
        if literal is None or literal.id not in control_set:
            reason = "the engine names no end-of-turn token in its control set"
            return {**result, "reason": reason}
        channel = _CHANNELS_BY_ID[channel_id]
        marker = make_marker(literal.text)
        control = self.observe(channel, control_marker())
        if not control.ok and control.refused:
            checks["control"] = SKIPPED_REJECTED
            reason = f"its control was refused: {control.error}"
            return {**result, "verdict": REJECTED, "reason": reason}
        if not control.ok:
            return {**result, "verdict": ERROR, "reason": f"its control failed: {control.error}"}
        checks["control"] = self.cross_check(
            channel,
            control_marker(),
            control.tokens,
            reported=control.reported_prompt_tokens,
            status=control.http_status,
        )
        probe = self.observe(channel, marker)
        if not probe.ok:
            verdict = REJECTED if probe.refused else ERROR
            return {
                **result,
                "verdict": verdict,
                "reason": f"it came back {verdict}: {probe.error}",
            }
        checks["probe"] = self.cross_check(
            channel,
            marker,
            probe.tokens,
            reported=probe.reported_prompt_tokens,
            status=probe.http_status,
        )
        verdict, _, _ = judge(
            probe.tokens, control.tokens, literal, self.detokenize, self.special_ids
        )
        shape = None
        if verdict != NOT_RENDERED:
            shape = self.shape(
                probe.tokens, control.tokens, literal, verdict=verdict, sanitized=True
            )
        passed = verdict == TEXT and shape == SWAP_SANITIZED
        result.update(verdict=verdict, shape=shape, passed=passed)
        if not passed:
            result["reason"] = f"{literal.text} came back {verdict}, shape {shape}"
        return result

    def _sanitizer_effective(self, endpoint: str) -> bool:
        """Asked for, covering the endpoint, and shown at work there by its positive control."""
        backend = self.backend
        if backend is None or not backend.sanitizer_requested:
            return False
        if not backend.endpoint_covered(endpoint):
            return False
        result = self.liveness.get(endpoint)
        return result is not None and result.get("passed") is True

    def _in_control_set(self, literal: Literal) -> bool | None:
        """Whether the literal is in the engine's control set; None where that is unknown."""
        if literal.id is None:
            return False  # the negative control is in no vocabulary
        control_set = self._control_set()
        return None if control_set is None else literal.id in control_set

    def _label(self, entry: dict[str, Any], channel: Channel, literal: Literal) -> None:
        """Add an observation's label (labels.py) and the evidence it rests on.

        The negative control is never labelled: a control-token verdict there
        means the method is broken, which no label explains.
        """
        sanitized = self._sanitizer_effective(channel.endpoint)
        in_control_set = self._in_control_set(literal)
        entry["label"] = (
            None
            if literal.id is None
            else label_for(
                entry["verdict"],
                sanitizer_effective=sanitized,
                raw_prompt=channel.raw_prompt,
                placement=channel.placement,
                in_control_set=in_control_set,
            )
        )
        entry["evidence"] = {
            "placement": channel.placement,
            "in_control_set": in_control_set,
            "sanitizer_effective": sanitized,
        }

    def _run_channel_backend(self, channel: Channel, literals: list[Literal]) -> dict[str, Any]:
        """run_channel through the backend: every observation is cross-checked and labelled.

        Unlike a slot run, a control that drifts stops the run (ControlDriftError):
        the engine renders the same body the same way, unless its template reads
        the clock.
        """
        self.check_liveness([channel.endpoint])
        control = self.observe(channel, control_marker())
        record: dict[str, Any] = {
            "id": channel.id,
            "endpoint": channel.endpoint,
            "field": channel.field,
            "raw_prompt": channel.raw_prompt,
            "control": _observation_record(control),
            "probes": [],
        }
        if control.ok:
            record["control"]["cross_check"] = self.cross_check(
                channel,
                control_marker(),
                control.tokens,
                reported=control.reported_prompt_tokens,
                status=control.http_status,
            )
        for literal in literals:
            record["probes"].append(self._probe(channel, literal, control))
        if control.ok:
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
                    # An error verdict takes no label. The label it had stays beside
                    # the verdict it had, and its evidence still embargoes a leak.
                    entry["verdict_before_drift"] = entry["verdict"]
                    entry["label_before_drift"] = entry["label"]
                    entry["verdict"] = ERROR
                    entry["error"] = why
                    entry["label"] = None
                raise ControlDriftError(f"channel {channel.id}: {why}", record)
        return record

    def _probe_backend(
        self, channel: Channel, literal: Literal, control: Observation
    ) -> dict[str, Any]:
        marker = make_marker(literal.text)
        entry: dict[str, Any] = {"literal": literal.text, "id": literal.id, "type": literal.type}
        if not control.ok:
            entry.update(verdict=ERROR, error="control request failed")
        else:
            probe = self.observe(channel, marker)
            if probe.ok:
                self._judge_backend(entry, channel, literal, probe, control)
            else:
                entry.update(
                    verdict=REJECTED if probe.refused else ERROR,
                    status=probe.status,
                    error=probe.error,
                    **_backend_detail(probe),
                )
        self._label(entry, channel, literal)
        return entry

    def _judge_backend(
        self,
        entry: dict[str, Any],
        channel: Channel,
        literal: Literal,
        probe: Observation,
        control: Observation,
    ) -> None:
        """_probe's verdict and record fields for a probe a backend observed."""
        verdict, injected, spelling = judge(
            probe.tokens, control.tokens, literal, self.detokenize, self.special_ids
        )
        prefix, p_end, c_end = diff_region(probe.tokens, control.tokens)
        if verdict != NOT_RENDERED:
            entry["shape"] = self.shape(
                probe.tokens,
                control.tokens,
                literal,
                verdict=verdict,
                sanitized=self._sanitizer_effective(channel.endpoint),
            )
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
            **_backend_detail(probe),
        )
        if max(p_end, c_end) - prefix > _MID_KEEP:
            entry["window_truncated"] = True
        if verdict == ALTERED or entry.get("shape") == RESIDUE:
            # Reading aids: for residue, the escaped markers around the token.
            entry["probe_text"] = self.detokenize(probe.tokens[prefix:p_end][:_MID_KEEP])
            entry["control_text"] = self.detokenize(control.tokens[prefix:c_end][:_MID_KEEP])
        entry["cross_check"] = self.cross_check(
            channel,
            make_marker(literal.text),
            probe.tokens,
            reported=probe.reported_prompt_tokens,
            status=probe.http_status,
        )

    def facts(self) -> dict[str, Any]:
        """What a backend run measured of its engine, for the record's engine block.

        sanitizer: whether the run asked for it, and per endpoint its positive
        control's result (liveness). cross_check: per endpoint, the names of the
        cross-checks its observations went through, the positive control's included.
        """
        requested = self.backend is not None and self.backend.sanitizer_requested
        return {
            "sanitizer": {
                "requested": requested,
                "liveness": {
                    endpoint: {**r, "cross_check": dict(r["cross_check"])}
                    for endpoint, r in self.liveness.items()
                },
            },
            "cross_check": {endpoint: list(n) for endpoint, n in self.cross_checks.items()},
        }


def _backend_detail(obs: Observation) -> dict[str, Any]:
    """What an observation made through a backend adds to its record: the HTTP status, and
    why the engine refused the request or its template failed. Nothing for a slot's."""
    out: dict[str, Any] = {}
    if obs.http_status is not None:
        out["http_status"] = obs.http_status
    if obs.rejected is not None:
        out["rejected"] = dict(obs.rejected)
    if obs.failed is not None:
        out["failed"] = dict(obs.failed)
    return out


def _observation_record(obs: Observation) -> dict[str, Any]:
    if not obs.ok:
        return {"ok": False, "status": obs.status, "error": obs.error, **_backend_detail(obs)}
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
        **_backend_detail(obs),
    }


def rebuild_probe_tokens(control_tokens: list[int], probe: dict[str, Any]) -> list[int]:
    """A probe's full token list, from its channel's control list and its recorded window."""
    if probe.get("window_truncated"):
        raise ValueError("the recorded window was truncated")
    start = probe["diff_at"]
    end = start + len(probe["control_ids"])
    return [*control_tokens[:start], *probe["probe_ids"], *control_tokens[end:]]


def tokenizer_table(prober: Prober, literals: list[Literal]) -> list[dict[str, Any]]:
    """How the server tokenizes each literal on its own, with and without special parsing.

    The rows come from /tokenize on the llama-server that holds the slot or,
    on a backend run, from the lab helper's tokenizer, which loads the same
    snapshot as the engine.

    A run that asks a backend's engine for its sanitizer also keeps how the
    sanitizer encodes the literal after a space, as it sits in a marker
    (sanitized_after_space; None where the engine refuses to sanitize it).
    """
    sanitized = prober.backend is not None and prober.backend.sanitizer_requested
    rows = []
    for lit in literals:
        row: dict[str, Any] = {
            "literal": lit.text,
            "id": lit.id,
            "type": lit.type,
            "parse_special": prober.tokenize(lit.text, parse_special=True),
            "no_parse_special": prober.tokenize(lit.text, parse_special=False),
            "as_text_after_space": prober.text_form(lit),
        }
        if sanitized:
            row["sanitized_after_space"] = prober.sanitized_form(" " + lit.text)
        rows.append(row)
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


def check_same_model(
    rows: list[dict[str, Any]], *, hint: str = "pass the .gguf file the server loaded"
) -> None:
    """Every special literal must be one token, with the file's ID, on the server.

    Verdicts compare IDs taken from the model file with IDs the server
    produced. If the file is not the server's model, a real injection would be
    reported as text, so the run stops instead. `hint` ends the error's message:
    what the user should pass instead.
    """
    for row in rows:
        if row["id"] is not None and row["parse_special"] != [row["id"]]:
            raise ModelMismatchError(
                f"{row['literal']} is token {row['id']} in the model file but tokenizes to "
                f"{row['parse_special']} on the server: {hint}"
            )
