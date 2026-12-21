"""How a prober reaches an engine that has no slot to read: the Backend protocol.

llama-server and Ollama are probed through a slot, by probe.Prober's own code. The
transformers engines and vLLM's render server are probed through a Backend instead: the
library through the lab's helper, `transformers serve` over loopback HTTP with each prompt
captured, and the render server over loopback HTTP, which returns each request's prompt IDs
and loads no weights. The prober does the rest the same way for every engine. It builds each
request body, refuses to send one that holds a held-back spelling or a sanitizer marker
(markers.check_sendable), hands it to the backend, and judges the token IDs the backend
reports as it judges a slot's.

A backend answers each request with a Sent, which the prober reads in this order:

    ids present          the verdict comes from them, whatever the HTTP status, which the
                         record keeps beside it; a reported prompt length other than their
                         count stops the run
    rejected, or a 4xx   rejected: the engine refused the request; the library raised a
                         ValueError (the sanitizer's, or continue_final_message's), serve or
                         the render server answered a 4xx
    failed               error: the template failed on the request, with a TypeError or a
                         jinja2 error; never with a 4xx
    anything else        error: a 5xx, or an answer with no prompt recorded

A run that asks for the sanitizer stops as a refusal, probe.SanitizerRefusedError, where every
positive control that failed (probe.Prober.check_liveness) came back rejected: where the render
server renders the model's Hugging Face chat template to text, it refuses every chat request that
asks for the sanitizer.

Every text a backend sends its engine on its own, beyond the bodies and texts the prober hands
it (a rendered prompt it tokenizes again, a decoded prompt, a replayed request), goes through
the `sendable` hook the prober passes to cross_check first. The hook raises NotSendableError,
which the backend lets through; the prober then records the cross-check as skipped.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypedDict

from .channels import Body, Channel
from .markers import SANITIZER_MARKERS

# The cross-checks a backend can run on the IDs it reports, by the names cross_check returns.
# apply-template: the helper's render agrees with the library's own tokenization of the
# rendered text; one library does both, so it is no second view of the IDs.
APPLY_TEMPLATE = "apply-template"
DECODE_TEXT = "decode-text"  # the IDs decode to the rendered text, once residue is removed
REPLAY = "replay"  # the engine's own conversion, replayed by the helper, gives the same IDs
ROUND_TRIP = "round-trip"  # the decoded IDs, tokenized again by the engine, give the same IDs
# count: the prompt length the engine reported is the IDs' count. serve counts the very IDs
# the capture holds, so it shows the capture belongs to this request, not what it holds.
COUNT = "count"
CROSS_CHECKS = (APPLY_TEMPLATE, DECODE_TEXT, REPLAY, ROUND_TRIP, COUNT)
# What a count check records for an answer other than HTTP 200, which reports no prompt
# length: the captured IDs are judged all the same.
SKIPPED_NO_COUNT = "skipped: an answer other than HTTP 200 reports no prompt length"

# The sanitizer's markers as a template prints them when it writes a marked value through
# repr() or ASCII-only JSON: as text, which leaves the token between them a token. Python's
# spellings (backslash, U000f0000 and U000f0001), then JSON's surrogate pairs (backslash,
# udb80, backslash, udc00 and udc01).
ESCAPED_MARKERS = tuple(repr(m)[1:-1] for m in SANITIZER_MARKERS) + tuple(
    json.dumps(m)[1:-1] for m in SANITIZER_MARKERS
)


def has_residue(text: str) -> bool:
    """Whether `text` holds a sanitizer marker escaped as text."""
    return any(escaped in text for escaped in ESCAPED_MARKERS)


def strip_residue(text: str) -> str:
    """`text` without the escaped sanitizer markers, for a comparison of decoded text."""
    for escaped in ESCAPED_MARKERS:
        text = text.replace(escaped, "")
    return text


class NotSendableError(ValueError):
    """A text holds a held-back spelling or a sanitizer marker, so it is not sent."""


class CrossCheckError(RuntimeError):
    """The engine's record of a prompt disagrees with another view of it: the run stops."""


class Detail(TypedDict):
    """Why the engine refused a request, or how its template failed on it."""

    kind: str  # the exception's class, or the HTTP error's kind
    message: str  # its first line


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_detail(name: str, detail: object) -> None:
    if not (
        isinstance(detail, dict)
        and isinstance(detail.get("kind"), str)
        and isinstance(detail.get("message"), str)
    ):
        raise ValueError(f"{name} needs a kind and a message")


@dataclass(frozen=True)
class Sent:
    """What a backend reports for one request."""

    ids: list[int] | None = None  # the engine's record of the prompt, if it holds one
    http_status: int | None = None  # None for the library, which answers no HTTP
    rejected: Detail | None = None  # the engine refused the request
    failed: Detail | None = None  # the template failed on the request
    reported_count: int | None = None  # the prompt length the engine reported, if any
    capture_present: bool = False  # a capture held this request's prompt (serve)

    def __post_init__(self) -> None:
        if self.ids is not None and not (
            isinstance(self.ids, list) and all(_is_int(i) for i in self.ids)
        ):
            raise ValueError("ids must be a list of token IDs")
        for name in ("http_status", "reported_count"):
            value = getattr(self, name)
            if value is not None and not _is_int(value):
                raise ValueError(f"{name} must be an integer")
        if self.rejected is not None:
            _check_detail("rejected", self.rejected)
        if self.failed is not None:
            _check_detail("failed", self.failed)
        if self.rejected is not None and self.failed is not None:
            raise ValueError("a request is rejected or failed, not both")
        if self.ids is not None and (self.rejected is not None or self.failed is not None):
            raise ValueError("a request whose prompt was recorded was neither rejected nor failed")
        if self.capture_present and self.ids is None:
            raise ValueError("a capture holds the prompt's IDs")
        if self.http_status is not None:
            refusal = 400 <= self.http_status < 500
            if self.rejected is not None and not refusal:
                raise ValueError("only a 4xx answer is a refusal")
            if self.failed is not None and refusal:
                raise ValueError("a 4xx answer is a refusal: report it as rejected")


class Backend(Protocol):
    """An engine the prober reaches through a backend instead of a slot."""

    @property
    def name(self) -> str:
        """The engine, as the prober is created with it: one of probe.BACKEND_ENGINES."""
        ...

    @property
    def sanitizer_requested(self) -> bool:
        """Whether the run asks the engine to sanitize control tokens in chat input."""
        ...

    def finish(self, endpoint: str, body: Body) -> Body:
        """A copy of `body` with the settings every request of the endpoint shares."""
        ...

    def observe(self, channel: Channel, body: Body) -> Sent:
        """Send a finished body through the channel's endpoint; what the engine recorded."""
        ...

    def tokenize(self, text: str, parse_special: bool) -> list[int]:
        """`text` encoded as the chat template's text is, adding no special tokens.

        With parse_special every added token the text spells is matched as its ID; without
        it, none is.
        """
        ...

    def detokenize(self, ids: list[int]) -> str:
        """The text of `ids`, each special token spelled out."""
        ...

    def sanitized_form(self, text: str) -> list[int] | None:
        """`text` as the engine's sanitizer encodes chat input that holds it.

        Each control token it spells is marked and encoded as plain text, apart from the text
        around it; the rest is encoded as usual. None where the engine refuses to sanitize
        the text, as its "Can't sanitize" ValueError does.
        """
        ...

    def cross_check(
        self, channel: Channel, body: Body, ids: list[int], *, sendable: Callable[[str], None]
    ) -> str:
        """Check the IDs observe() reported for `body` by other means; the check's name.

        The name is one of CROSS_CHECKS. Raise, CrossCheckError for one, to stop the run when
        they disagree. Pass every text the check would send the engine to `sendable` first
        and let its NotSendableError through. COUNT asks the prober to compare the reported
        prompt length with the IDs, which it does for every observation that reports one. An
        HTTP answer other than 200 reports none, and the prober records SKIPPED_NO_COUNT; a
        200 without one stops the run.
        """
        ...

    def endpoint_covered(self, endpoint: str) -> bool:
        """Whether the engine's sanitizer can act on requests to `endpoint` at all.

        A chat API's can be; a raw prompt API's never are.
        """
        ...

    def facts(self) -> dict[str, Any]:
        """Facts about the engine and its model, for the record.

        The prober reads three, as the helper's facts op names them: control_set, the sorted
        IDs of the engine's control set or None when it reports none; eos_token, the model's
        end-of-turn spelling; and added_tokens, [{id, content, special, ...}].
        """
        ...
