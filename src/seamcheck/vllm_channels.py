"""vLLM's render server: the request fields that can carry text, and what every request shares.

`vllm launch render` serves four render routes, one per API (scale_out/render/api_router.py:30-31,
53-54, 74-75, 94-95). Each takes a request of its API, converts and renders it as vLLM's API
server would, and answers with the prompt's token IDs; it loads no weights. A record keeps each
request under its API's own path (channels.CHAT and the rest), and RENDER_PATHS names the route
it is posted to. Source lines are vLLM 0.35.0's.

RENDER_CHANNELS reuses the channels of the other tables by id, the same objects with the same
bodies: serve's 22 chat and 10 Responses channels, the library's two template-variable channels,
nine of the v0.1 Messages channels and the completions prompt. Its prefill channel continues the
final assistant turn, as vLLM does when a request asks (_PREFILL_RENDER). Left out:

    messages.document              vLLM's Anthropic content block has no document type, so the
                                   request fails validation with 400 (anthropic/protocol.py:65-78)
    chat.assistant.reasoning.field reasoning_content is renamed to reasoning before parsing
                                   (chat_completion/protocol.py:606-631): it would repeat
                                   chat.assistant.reasoning
    the library-only channels      a JSON body carries tool-call arguments as a string, never as
                                   the object only a library call can pass
    the .key.number channels       llama-server's key channels with a number value:
                                   transformers' sanitizer leaves every key alone, whatever its
                                   value, so they would repeat the key channels, as in serve's
                                   table

A template-variable channel is kept where the template reads its variable, by library_channels'
rule: vLLM takes chat_template_kwargs over HTTP (chat_completion/protocol.py:406-412) and passes
the template's variables on (renderers/hf.py:846-857).
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Iterable, Iterator
from typing import Any

from .channels import CHANNELS, CHAT, KWARG, MESSAGES, OAI_COMPLETIONS, RESPONSES, Body, Channel
from .hf_channels import LIBRARY_CHANNELS, SERVE_CHANNELS
from .markers import control_marker

# The render route of each API's requests.
RENDER_PATHS = {
    CHAT: "/v1/chat/completions/render",
    RESPONSES: "/v1/responses/render",
    MESSAGES: "/v1/messages/render",
    OAI_COMPLETIONS: "/v1/completions/render",
}
# The name the server is started with (--served-model-name); every request names it.
SERVED_MODEL = "seamcheck"

# The sanitizer modes: off; on, asked for by each chat-shaped request's chat_template_kwargs;
# or on, set by the server's --default-chat-template-kwargs.
OFF = "off"
REQUEST = "request"
SERVER = "server"
RENDER_MODES = (OFF, REQUEST, SERVER)

SANITIZE_KEY = "sanitize_control_tokens"
# The APIs whose requests go through the chat template, where the sanitizer could act.
CHAT_SHAPED = frozenset({CHAT, RESPONSES, MESSAGES})

# Fields no request sets: no KV transfer, no earlier response (render/serving.py:348-356
# answers one 400), no template of its own and no stream.
_REFUSED_FIELDS = ("kv_transfer_params", "previous_response_id", "chat_template", "stream")
# chat_template_kwargs the server owns and refuses (renderers/base.py:83-89, 124-134), and a
# template of the request's own, which vLLM refuses there too (online_renderer.py:779-786).
_REFUSED_KWARGS = frozenset(
    {
        "chat_template",
        "max_length",
        "padding",
        "return_dict",
        "return_tensors",
        "tokenize",
        "tokenizer_kwargs",
    }
)


# --- the table ---------------------------------------------------------------

_V01 = {c.id: c for c in CHANNELS}
_SERVE = {c.id: c for c in SERVE_CHANNELS}
_LIBRARY = {c.id: c for c in LIBRARY_CHANNELS}

# The v0.1 prefill body, continued: vLLM renders a final assistant turn as it is and continues
# it when the request asks (chat_completion/protocol.py:367-376); asking for both flags is
# refused (1093-1096).
_PREFILL_RENDER = dataclasses.replace(
    _V01["chat.assistant.prefill"],
    field="messages[1].content (final assistant turn, continued: continue_final_message)",
    build=lambda m: {
        **_V01["chat.assistant.prefill"].build(m),
        "continue_final_message": True,
        "add_generation_prompt": False,
    },
)

RENDER_CHANNELS: tuple[Channel, ...] = (
    *(
        _PREFILL_RENDER if c.id == "chat.assistant.prefill" else c
        for c in SERVE_CHANNELS
        if c.endpoint == CHAT
    ),
    _LIBRARY["kwargs.xml_tools.description"],
    _LIBRARY["kwargs.python_tools.description"],
    *(c for c in SERVE_CHANNELS if c.endpoint == RESPONSES),
    _V01["messages.system"],
    _V01["messages.system.blocks"],
    _V01["messages.user"],
    _V01["messages.user.blocks"],
    _V01["messages.tool_use.input"],
    _V01["messages.tool_use.name"],
    _V01["messages.thinking"],
    _V01["messages.tool_result"],
    _V01["messages.tool_result.blocks"],
    _SERVE["v1.completions.prompt"],
)
RENDER_CHANNEL_IDS = tuple(c.id for c in RENDER_CHANNELS)


def _variables(channel: Channel) -> frozenset[str]:
    """The template variables a channel's body sets: its chat_template_kwargs but documents."""
    kwargs = channel.build(control_marker()).get("chat_template_kwargs") or {}
    return frozenset(kwargs) - {"documents"}


def render_channels(
    template_variables: Iterable[str], marks_kwargs: bool
) -> tuple[tuple[Channel, ...], tuple[str, ...]]:
    """The render table for one template, and the ids of the channels left out.

    library_channels' rule: a template-variable channel is left out unless the library marks
    template variables for its sanitizer (`marks_kwargs`) and the template reads every
    variable its body sets; every other channel stays, in table order.
    """
    variables = frozenset(template_variables)
    kept: list[Channel] = []
    skipped: list[str] = []
    for channel in RENDER_CHANNELS:
        if channel.placement == KWARG and not (marks_kwargs and _variables(channel) <= variables):
            skipped.append(channel.id)
        else:
            kept.append(channel)
    return tuple(kept), tuple(skipped)


# --- what every request shares -------------------------------------------------


def _keys(value: Any) -> Iterator[str]:
    """Every key of every object in `value`, at any depth."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def finish_render(endpoint: str, body: Body, mode: str = OFF) -> Body:
    """A copy of `body` with what every render request of its API shares.

    Every request names the served model. A chat request with tools sets tool_choice "none",
    which keeps the tools in the template: "auto" needs a tool parser the server has none of
    (online_renderer.py:287-308), and only --exclude-tools-when-tool-choice-none, off by
    default, would drop them (cli_args.py:127; online_renderer.py:310-315). A Messages request
    sets max_tokens 1, its least (anthropic/protocol.py:274, 372-382), and with tools
    tool_choice {"type": "none"}, which becomes "none" (anthropic/serving.py:811-837); without
    one it would become "auto" (912-913). A Responses request is sent as it is: its render path
    makes no tool_choice check (online_renderer.py:355-430). A completions request is the
    prompt alone, tokenized with vLLM's add_special_tokens default, True
    (completion/protocol.py:122-127, 312).

    In mode REQUEST each chat-shaped request asks for the sanitizer in its chat_template_kwargs
    and for nothing else: tokenize is the server's (renderers/base.py:83-89). Mode SERVER sends
    the bodies of mode OFF. Raises ValueError for an API the server has no route for, another
    model, a field no request sets, a key the server owns in chat_template_kwargs, or a body that
    sets sanitize_control_tokens itself.
    """
    if endpoint not in RENDER_PATHS:
        raise ValueError(f"the render server has no {endpoint}")
    if mode not in RENDER_MODES:
        modes = f"{', '.join(RENDER_MODES[:-1])} or {RENDER_MODES[-1]}"
        raise ValueError(f"the render server runs in mode {modes}, not {mode!r}")
    if body.get("model", SERVED_MODEL) != SERVED_MODEL:
        raise ValueError(f"a render request names the model {SERVED_MODEL!r}")
    refused = sorted(set(body) & set(_REFUSED_FIELDS))
    if refused:
        raise ValueError(f"a render request may not set {', '.join(refused)}")
    if SANITIZE_KEY in _keys(body):
        raise ValueError(f"a render request may not set {SANITIZE_KEY} itself")
    if endpoint == OAI_COMPLETIONS and set(body) - {"model", "prompt"}:
        raise ValueError("a completions render request is its prompt alone")
    kwargs = body.get("chat_template_kwargs")
    if kwargs is not None:
        if not isinstance(kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        owned = sorted(set(kwargs) & _REFUSED_KWARGS)
        if owned:
            raise ValueError(f"chat_template_kwargs may not set {', '.join(owned)}")
    out: Body = {"model": SERVED_MODEL, **copy.deepcopy(body)}
    if endpoint == CHAT and out.get("tools"):
        out["tool_choice"] = "none"
    if endpoint == MESSAGES:
        out["max_tokens"] = 1
        if out.get("tools"):
            out["tool_choice"] = {"type": "none"}
    if mode == REQUEST and endpoint in CHAT_SHAPED:
        own = out.get("chat_template_kwargs") or {}
        out["chat_template_kwargs"] = {**own, SANITIZE_KEY: True}
    return out
