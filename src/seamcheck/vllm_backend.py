"""vLLM's render server as a Backend: each request's prompt IDs, rendered with no weights loaded.

RenderBackend posts each body to `vllm launch render` on loopback, at its API's render route
(vllm_channels.RENDER_PATHS), and reports the token_ids the server answers: the prompt vLLM's
API server would hand its engine (scale_out/render/serving.py:118-227, 246-403); a completions
request answers a list of one (268-339). A 4xx is a refusal, its kind and message vLLM's error
type and message; any other answer without IDs is an error; a request the server gave no HTTP
answer to stops the run. Source lines are vLLM 0.35.0's.

Every endpoint's IDs are checked by REPLAY: vllm_convert ports vLLM's conversion of the request,
the lab's helper renders the result with apply_chat_template, unsanitized, and the IDs must be
the server's; a completions prompt is tokenized as it is. A disagreement stops the run. On
Messages and Responses the triage aid then has the server render the port's chat body on the
chat route, and the message says which of the three agree: the endpoint and that render
agreeing point at the port's shared tail or the helper, that render and the helper agreeing at
the endpoint's own conversion. Where the run asks for the sanitizer, the message starts
"possibly applied": REPLAY renders unsanitized, so a server that sanitized and answered 200
shows there first.

The sanitizer is asked for by each chat-shaped body's chat_template_kwargs in mode request, by
the server's --default-chat-template-kwargs in mode server. vLLM renders with tokenize=False,
which transformers' sanitizer refuses, so both modes expect every chat-shaped request refused
(renderers/hf.py:939-954; online_renderer.py:874-883).

start_checks runs before any channel: the server serves the one model "seamcheck" and refuses
another name, its tokenizer adds no special tokens, and it tokenizes the run's markers as the
helper does.
"""

from __future__ import annotations

import copy
import http.client
import ipaddress
import json
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from .backend import REPLAY, CrossCheckError, Detail, NotSendableError, Sent
from .channels import ASK, CHAT, MESSAGES, OAI_COMPLETIONS, RESPONSES, Body, Channel
from .client import Client, ServerError
from .helper import DEFAULT_TIMEOUT, HelperError
from .hf_backends import Helper, _HelperBackend, _ids, _outcome_note
from .markers import NEGATIVE_CONTROL, check_sendable, control_marker, make_marker
from .probe import VLLM_RENDER
from .vllm_channels import (
    CHAT_SHAPED,
    RENDER_MODES,
    RENDER_PATHS,
    REQUEST,
    SANITIZE_KEY,
    SERVED_MODEL,
    SERVER,
    finish_render,
)
from .vllm_convert import (
    CONTENT_FORMATS,
    Template,
    chat_request,
    completion_prompt,
    convert,
    helper_args,
)

# Where the backend's IDs come from, as its facts name it (gate.FROM_RENDER).
RENDER_IDS = "render-token-ids"
# How a disagreement starts where the run asks for the sanitizer: REPLAY renders unsanitized.
POSSIBLY_APPLIED = "possibly applied: the replay check ran unsanitized; triage"
# A model the server does not serve, which it must refuse with 404.
OTHER_MODEL = "not-seamcheck"
# A server that is gone, hangs or answers garbage: no status to record.
_TRANSPORT_ERRORS = (OSError, http.client.HTTPException, ValueError)


class RenderError(RuntimeError):
    """The render server gave a request no answer: the run stops."""


class StartCheckError(RuntimeError):
    """The render server failed a start check: the run does not start."""


def _is_id(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_loopback(base_url: str) -> None:
    host = urllib.parse.urlsplit(base_url).hostname or ""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if not (isinstance(address, ipaddress.IPv4Address) and address.is_loopback):
        raise ValueError(
            f"the render server is reached on an IPv4 loopback address only, not {host!r}"
        )


def token_ids(endpoint: str, answer: Any) -> list[int] | None:
    """The prompt IDs in a render route's 200 answer; None where it holds none. A completions
    answer is a list, which must hold exactly one request (render/serving.py:268-339)."""
    if endpoint == OAI_COMPLETIONS:
        if not isinstance(answer, list) or len(answer) != 1:
            return None
        answer = answer[0]
    ids = answer.get("token_ids") if isinstance(answer, dict) else None
    if not isinstance(ids, list) or not all(_is_id(i) for i in ids):
        return None
    return list(ids)


def refusal(status: int, text: str) -> Detail:
    """A 4xx answer as a refusal: vLLM's error type and message (serve/exception_handling/
    error_response.py:14-95), else FastAPI's detail, else the text itself."""
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    kind, message = f"HTTP {status}", text
    if isinstance(data, dict):
        error, detail = data.get("error"), data.get("detail")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            message = error["message"]
            if isinstance(error.get("type"), str) and error["type"]:
                kind = error["type"]
        elif isinstance(detail, str):
            message = detail
        elif detail is not None:
            message = json.dumps(detail, ensure_ascii=False)
    return {"kind": kind, "message": message}


def agreement(endpoint: list[int], chat: list[int], helper: list[int]) -> str:
    """Which of three views of a prompt agree, where the endpoint's and the helper's differ."""
    if chat == endpoint:
        return "the endpoint and the chat render of the port's chat body agree; the helper differs"
    if chat == helper:
        return "the chat render of the port's chat body and the helper agree; the endpoint differs"
    return "the endpoint, the chat render of the port's chat body and the helper all differ"


class RenderBackend(_HelperBackend):
    """`vllm launch render` on loopback, serving the model "seamcheck", with REPLAY.

    `client` reaches the server on an IPv4 loopback address. `mode` is off, request or server
    (vllm_channels.RENDER_MODES); in mode server the server was started with
    sanitize_control_tokens true in its --default-chat-template-kwargs. `content_format` is the
    format the server detected and logged, `developer_role` whether its template spells the
    role (vllm_convert.supports_developer_role), and `merge_inline_system` whether it logged
    that it merges inline system messages; `server_facts` are the facts its launcher reported.
    The helper loads the same snapshot: it tokenizes, detokenizes, gives sanitized forms and
    renders REPLAY's conversion.
    """

    def __init__(
        self,
        client: Client,
        helper: Helper,
        *,
        mode: str,
        content_format: str,
        developer_role: bool,
        merge_inline_system: bool,
        server_facts: Mapping[str, Any] | None = None,
        facts: Mapping[str, Any] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        if mode not in RENDER_MODES:
            modes = f"{', '.join(RENDER_MODES[:-1])} or {RENDER_MODES[-1]}"
            raise ValueError(f"the render server runs in mode {modes}, not {mode!r}")
        if content_format not in CONTENT_FORMATS:
            raise ValueError(f"unknown content format {content_format!r}")
        _check_loopback(client.base_url)
        super().__init__(helper, facts, timeout)
        self._client = client
        self._mode = mode
        self._content_format = content_format
        self._developer_role = bool(developer_role)
        self._merge_inline_system = bool(merge_inline_system)
        self._server_facts = copy.deepcopy(dict(server_facts or {}))
        self._server_kwargs: Body = {SANITIZE_KEY: True} if mode == SERVER else {}
        self._template: Template | None = None
        self._start_checks: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return VLLM_RENDER

    @property
    def sanitizer_requested(self) -> bool:
        return self._mode in (REQUEST, SERVER)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def server_kwargs(self) -> Body:
        """The chat_template_kwargs the server was started with."""
        return copy.deepcopy(self._server_kwargs)

    def finish(self, endpoint: str, body: Body) -> Body:
        return finish_render(endpoint, body, self._mode)

    def observe(self, channel: Channel, body: Body) -> Sent:
        endpoint = channel.endpoint
        try:
            answer = self._client.post(RENDER_PATHS[endpoint], body)
        except ServerError as err:
            if 400 <= err.status < 500:
                return Sent(http_status=err.status, rejected=refusal(err.status, err.body))
            return Sent(http_status=err.status)
        except _TRANSPORT_ERRORS as err:
            raise RenderError(
                f"the render server gave {endpoint} no answer on channel {channel.id}: "
                f"{type(err).__name__}"
            ) from err
        ids = token_ids(endpoint, answer)
        if ids is None:
            return Sent(http_status=200)
        return Sent(ids=ids, http_status=200, capture_present=True)

    def template(self) -> Template:
        """The server's template as REPLAY needs it, with the variables the helper reports."""
        if self._template is None:
            variables = self.helper_facts().get("template_variables")
            if not isinstance(variables, list) or not all(isinstance(v, str) for v in variables):
                raise HelperError("the helper's facts hold no list of template variables")
            self._template = Template(
                frozenset(variables), self._developer_role, self._content_format
            )
        return self._template

    def cross_check(
        self, channel: Channel, body: Body, ids: list[int], *, sendable: Callable[[str], None]
    ) -> str:
        endpoint = channel.endpoint
        if endpoint == OAI_COMPLETIONS:
            prompt = completion_prompt(body)
            sendable(prompt)
            replayed = self.tokenize(prompt, parse_special=True)
        else:
            converted = convert(endpoint, body, self.template(), self._server_kwargs)
            helper_body, prefill = helper_args(converted)
            sendable(json.dumps(helper_body, ensure_ascii=False))
            result = self._helper.call(
                "render_library", self._timeout, body=helper_body, sanitize=False, prefill=prefill
            )
            if not isinstance(result, dict):
                raise CrossCheckError(
                    f"channel {channel.id}: the render server rendered the prompt, and the "
                    f"helper's replay of vLLM's conversion answered {_outcome_note(result)}"
                )
            replayed = _ids(result, "render_library")
        if replayed == ids:
            return REPLAY
        message = (
            f"channel {channel.id}: the replay of vLLM's conversion gives other IDs than the "
            "render server"
        )
        if endpoint in (MESSAGES, RESPONSES):
            message += "; " + self._triage(channel, body, ids, replayed, sendable)
        if self.sanitizer_requested and self.endpoint_covered(endpoint):
            message = f"{POSSIBLY_APPLIED}: {message}"
        raise CrossCheckError(message)

    def _triage(
        self,
        channel: Channel,
        body: Body,
        observed: list[int],
        replayed: list[int],
        sendable: Callable[[str], None],
    ) -> str:
        """The triage aid: the server's render of the port's chat body, set beside the other two
        views. A body that may not be sent, or a render that fails, is said instead."""
        chat = chat_request(channel.endpoint, body)
        try:
            sendable(json.dumps(chat, ensure_ascii=False))
        except NotSendableError as err:
            return f"the port's chat body was not sent: {err}"
        try:
            answer = self._client.post(RENDER_PATHS[CHAT], chat)
        except ServerError as err:
            return f"the chat render of the port's chat body answered HTTP {err.status}"
        except _TRANSPORT_ERRORS as err:
            return f"the chat render of the port's chat body gave no answer: {type(err).__name__}"
        rendered = token_ids(CHAT, answer)
        if rendered is None:
            return "the chat render of the port's chat body holds no prompt"
        return agreement(observed, rendered, replayed)

    def endpoint_covered(self, endpoint: str) -> bool:
        return endpoint in CHAT_SHAPED

    def _answer(self, path: str, body: Body | None, forbidden: tuple[str, ...]) -> tuple[int, Any]:
        """A start check's request: its HTTP status and answer. A body check_sendable refuses,
        or no answer at all, stops the run."""
        if body is not None:
            try:
                check_sendable(json.dumps(body, ensure_ascii=False), forbidden)
            except ValueError as err:
                raise StartCheckError(f"start check on {path}: {err}") from None
        try:
            answer = self._client.get(path) if body is None else self._client.post(path, body)
        except ServerError as err:
            return err.status, err.body
        except _TRANSPORT_ERRORS as err:
            raise StartCheckError(
                f"the render server gave {path} no answer: {type(err).__name__}"
            ) from err
        return 200, answer

    def _server_tokens(self, text: str, add_special: bool, forbidden: tuple[str, ...]) -> list[int]:
        """The server's /tokenize of `text` (serve/tokenize/protocol.py:30-53, 225-229)."""
        body = {"model": SERVED_MODEL, "prompt": text, "add_special_tokens": add_special}
        status, answer = self._answer("/tokenize", body, forbidden)
        tokens = answer.get("tokens") if status == 200 and isinstance(answer, dict) else None
        if not isinstance(tokens, list) or not all(_is_id(t) for t in tokens):
            raise StartCheckError(f"/tokenize answered HTTP {status} with no list of token IDs")
        return list(tokens)

    def start_checks(
        self, literals: Iterable[str], *, forbidden: tuple[str, ...]
    ) -> dict[str, Any]:
        """The checks a run makes before liveness and the channels; their results, which
        facts() keeps.

        The server lists the one model "seamcheck" (GET /v1/models) and answers 404 to a chat
        render for another (render/serving.py:139). Its tokenizer adds no special tokens to
        the control's marker, so the helper's encoding, which adds none, gives the IDs vLLM
        encodes with add_special_tokens true for Responses and completions. And it tokenizes
        the marker of every literal, the negative control's and the control's as the helper
        does with special-token parsing. Every body passes markers.check_sendable(`forbidden`)
        first: a marker it refuses is skipped and named, any other body it refuses stops the
        run. Raises StartCheckError for any failure.
        """
        status, answer = self._answer("/v1/models", None, forbidden)
        data = answer.get("data") if status == 200 and isinstance(answer, dict) else None
        if not isinstance(data, list):
            raise StartCheckError(f"/v1/models answered HTTP {status} with no model list")
        served = [model.get("id") if isinstance(model, dict) else None for model in data]
        if served != [SERVED_MODEL]:
            raise StartCheckError(f"the render server serves {served}, not {[SERVED_MODEL]}")
        other = {"model": OTHER_MODEL, "messages": [{"role": "user", "content": ASK}]}
        status, _ = self._answer(RENDER_PATHS[CHAT], other, forbidden)
        if status != 404:
            raise StartCheckError(
                f"a chat render for the model {OTHER_MODEL!r} answered HTTP {status}, not 404"
            )
        plain = control_marker()
        if self._server_tokens(plain, True, forbidden) != self._server_tokens(
            plain, False, forbidden
        ):
            raise StartCheckError("the render server's tokenizer adds special tokens")
        texts = dict.fromkeys(
            [*(make_marker(text) for text in literals), make_marker(NEGATIVE_CONTROL), plain]
        )
        skipped: list[str] = []
        for text in texts:
            try:
                check_sendable(text, forbidden)
            except ValueError:
                skipped.append(text)
                continue
            server = self._server_tokens(text, False, forbidden)
            helper = self.tokenize(text, parse_special=True)
            if server != helper:
                raise StartCheckError(
                    f"the render server tokenizes {text!r} as {server}, the helper as {helper}"
                )
        self._start_checks = {
            "served_models": served,
            "other_model_status": 404,
            "special_tokens_added": False,
            "tokenizer_agrees": len(texts) - len(skipped),
            "tokenizer_skipped": skipped,
        }
        return copy.deepcopy(self._start_checks)

    def facts(self) -> dict[str, Any]:
        """The helper's facts, where the IDs come from, the sanitizer mode and the server's
        setting of it, what REPLAY knows of the template, the launcher's facts about the server
        and the start checks' results (None before they ran)."""
        return {
            **self.helper_facts(),
            "prompt_ids_source": RENDER_IDS,
            "sanitizer_mode": self._mode,
            "server_chat_template_kwargs": self.server_kwargs,
            "content_format": self._content_format,
            "developer_role": self._developer_role,
            "merge_inline_system": self._merge_inline_system,
            "server_facts": copy.deepcopy(self._server_facts),
            "start_checks": copy.deepcopy(self._start_checks),
        }
