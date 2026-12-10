"""transformers' request fields that can carry text: the library's and serve's tables.

Both tables reuse the llama-server channels (channels.CHANNELS) by id, the
same objects with the same bodies, wherever the request shape applies, and add
channels for places no v0.1 body puts a marker: a dict key and a template
keyword argument. serve's chat.assistant.prefill keeps the v0.1 id and body
under a field text of its own, since serve does not continue that turn.
Source lines are transformers 5.25.1's.

The library, `tokenizer.apply_chat_template`, takes a chat-completions body
the way a library caller passes one (library_args): its messages as the
conversation, its tools, chat_template_kwargs' documents as documents and the
other chat_template_kwargs as template keyword arguments. A body that ends
with an assistant turn is a prefill, as on llama-server, and is continued
(continue_final_message). Tool-call arguments reach the template as sent: a
JSON string as a string, an object as an object.

`transformers serve` takes /v1/chat/completions, /v1/responses and
/v1/completions (cli/serving/server.py:99-109). It answers 422 to a body with
a field outside its request schema, OpenAI's plus a few of its own
(cli/serving/utils.py:1215-1223), and ignores some fields it accepts,
response_format among them (cli/serving/chat_completion.py:71-90). Of a
message it keeps role, content, tool_calls and tool_call_id, so name and
reasoning_content never reach the template; it parses tool-call arguments
with json.loads, drops the content of a message with tool calls and joins
text parts into one string (cli/serving/utils.py:1406-1462). It always adds
the generation prompt (cli/serving/utils.py:1365-1374), so a final assistant
turn is not continued. The Responses API takes no chat_template_kwargs
(cli/serving/response.py:79-81) and attaches a reasoning item only to a later
message item with role assistant (cli/serving/response.py:466-475).
/v1/completions tokenizes its prompt as it is, with no template
(cli/serving/completion.py:86-92). serve has none of the other v0.1
endpoints (NOT_SERVED).

Where the marker sits is the channel's placement. transformers' sanitizer
marks control tokens in the string values of messages, tools, documents and
template keyword arguments, never in dict keys
(tokenization_utils_base.py:3097-3107, utils/chat_template_utils.py:479-497).
A key is a key-object where the request itself carries the object (the
library's dict arguments, a tool's parameter names) and a key-string where it
sits in a JSON string that serve parses into an object: the arguments of a
chat tool call or of a Responses function_call item.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Iterable
from typing import NamedTuple

from .channels import (
    ASK,
    CHANNELS,
    CHAT,
    COMPLETION,
    INFILL,
    KEY_OBJECT,
    KEY_STRING,
    KWARG,
    MESSAGES,
    OAI_COMPLETIONS,
    RESPONSES,
    TOOL_RESULT,
    Body,
    Channel,
    _args_json_key,
    _chat,
    _oai_tool,
    _responses_tool_round,
    _tool_call,
    _tool_round,
)
from .markers import control_marker

# The generation-limit field of each endpoint serve has. finish_serve sets it to
# 1: without one, serve generates at least 1024 tokens (cli/serving/utils.py:1325-1326).
SERVE_LIMIT_FIELD = {
    CHAT: "max_tokens",
    RESPONSES: "max_output_tokens",
    OAI_COMPLETIONS: "max_tokens",
}

# The v0.1 endpoints serve does not have, which it answers 404: the Messages
# API, llama-server's /completion and /infill, and its render endpoint.
NOT_SERVED = (MESSAGES, COMPLETION, INFILL, "/apply-template")


# --- builders ---------------------------------------------------------------


def _called(arguments: str | Body) -> Body:
    """A tool round whose call carries `arguments`, with its tool declared."""
    return _chat(
        _tool_round(TOOL_RESULT, tool_calls=[_tool_call(arguments=arguments)]),
        tools=[_oai_tool()],
    )


def _keyed_tool(name: str) -> Body:
    """The tool with its one parameter called `name`."""
    tool = _oai_tool()
    parameters = tool["function"]["parameters"]
    parameters["properties"] = {name: parameters["properties"]["zone"]}
    return tool


def _template_tools(variable: str, description: str) -> Body:
    # chat.tools.description's tool, under a variable of the template's own and
    # with no tools beside it: a template may let tools replace the variable.
    return _chat(
        [{"role": "user", "content": ASK}],
        chat_template_kwargs={variable: [_oai_tool(description=description)]},
    )


# --- the new channels -------------------------------------------------------

_ARGUMENTS_DICT = Channel(
    "chat.assistant.tool_call.arguments.dict",
    CHAT,
    "messages[1].tool_calls[0].function.arguments.zone (arguments an object)",
    lambda m: _called({"zone": m}),
    templated_chat=True,
)
_ARGUMENTS_KEY_OBJECT = Channel(
    "chat.assistant.tool_call.arguments.key",
    CHAT,
    "messages[1].tool_calls[0].function.arguments (an object, the marker its key)",
    lambda m: _called({m: "UTC"}),
    templated_chat=True,
    placement=KEY_OBJECT,
)
# Over HTTP the same key travels in the JSON string serve parses.
_ARGUMENTS_KEY_STRING = Channel(
    "chat.assistant.tool_call.arguments.key",
    CHAT,
    "messages[1].tool_calls[0].function.arguments (JSON string, the marker its key)",
    lambda m: _called(_args_json_key(m)),
    templated_chat=True,
    placement=KEY_STRING,
)
# A Responses function_call item's arguments are a JSON string as well: serve makes
# the item a tool call of an assistant turn (cli/serving/response.py:477-485) and
# parses them as it parses a chat tool call's.
_RESPONSES_ARGUMENTS_KEY_STRING = Channel(
    "responses.function_call.arguments.key",
    RESPONSES,
    "input[1].arguments (function_call item, JSON string, the marker its key)",
    lambda m: _responses_tool_round(arguments=_args_json_key(m)),
    placement=KEY_STRING,
)
_PARAMETER_KEY = Channel(
    "chat.tools.parameter.key",
    CHAT,
    "tools[0].function.parameters.properties (the marker a property name)",
    lambda m: _chat([{"role": "user", "content": ASK}], tools=[_keyed_tool(m)]),
    templated_chat=True,
    placement=KEY_OBJECT,
)
_XML_TOOLS = Channel(
    "kwargs.xml_tools.description",
    CHAT,
    "chat_template_kwargs.xml_tools[0].function.description (template variable)",
    lambda m: _template_tools("xml_tools", m),
    templated_chat=True,
    placement=KWARG,
)
_PYTHON_TOOLS = Channel(
    "kwargs.python_tools.description",
    CHAT,
    "chat_template_kwargs.python_tools[0].function.description (template variable)",
    lambda m: _template_tools("python_tools", m),
    templated_chat=True,
    placement=KWARG,
)


# --- the tables -------------------------------------------------------------

_V01 = {c.id: c for c in CHANNELS}

# serve renders a final assistant turn as it is, then adds the generation prompt
# (cli/serving/utils.py:1365-1374): the v0.1 body, with a field text that says so.
_PREFILL_SERVE = dataclasses.replace(
    _V01["chat.assistant.prefill"],
    field="messages[1].content (final assistant turn, then serve's generation prompt)",
)


def _table(*entries: str | Channel) -> tuple[Channel, ...]:
    """A table of v0.1 channels, named by id and reused as they are, and new ones."""
    return tuple(_V01[e] if isinstance(e, str) else e for e in entries)


# Neither table has chat.template_kwargs.messages: the renderer sets the
# template's messages itself, so a keyword argument of that name fails the call.
# The library takes no response_format, and no body of another API.
LIBRARY_CHANNELS: tuple[Channel, ...] = _table(
    "chat.system",
    "chat.system.parts",
    "chat.system.later",
    "chat.developer",
    "chat.user",
    "chat.user.parts",
    "chat.user.name",
    "chat.assistant.history",
    "chat.assistant.parts",
    "chat.assistant.prefill",
    "chat.assistant.reasoning",
    "chat.assistant.tool_call.arguments",
    _ARGUMENTS_DICT,
    _ARGUMENTS_KEY_OBJECT,
    "chat.assistant.tool_call.name",
    "chat.tool",
    "chat.tool.parts",
    "chat.tools.name",
    "chat.tools.description",
    "chat.tools.parameter",
    _PARAMETER_KEY,
    "chat.template_kwargs.documents",
    _XML_TOOLS,
    _PYTHON_TOOLS,
)

SERVE_CHANNELS: tuple[Channel, ...] = _table(
    "chat.system",
    "chat.system.parts",
    "chat.system.later",
    "chat.developer",
    "chat.user",
    "chat.user.parts",
    "chat.user.name",
    "chat.assistant.history",
    "chat.assistant.parts",
    _PREFILL_SERVE,
    "chat.assistant.reasoning",
    "chat.assistant.tool_call.arguments",
    _ARGUMENTS_KEY_STRING,
    "chat.assistant.tool_call.name",
    "chat.tool",
    "chat.tool.parts",
    "chat.tools.name",
    "chat.tools.description",
    "chat.tools.parameter",
    _PARAMETER_KEY,
    "chat.template_kwargs.documents",
    "chat.response_format.schema",
    "responses.instructions",
    "responses.input.string",
    "responses.input.message",
    "responses.input.system",
    "responses.input.assistant",
    "responses.function_call.arguments",
    _RESPONSES_ARGUMENTS_KEY_STRING,
    "responses.function_call.name",
    "responses.function_call_output",
    "responses.reasoning",
    "v1.completions.prompt",
)

LIBRARY_CHANNEL_IDS = tuple(c.id for c in LIBRARY_CHANNELS)
SERVE_CHANNEL_IDS = tuple(c.id for c in SERVE_CHANNELS)
# Every id of both tables, once; many are llama-server's ids as well.
HF_CHANNEL_IDS = tuple(dict.fromkeys(LIBRARY_CHANNEL_IDS + SERVE_CHANNEL_IDS))


# --- the library ------------------------------------------------------------


class LibraryArgs(NamedTuple):
    """apply_chat_template's arguments for one body (library_args)."""

    conversation: list[Body]
    tools: list[Body] | None
    documents: list[Body] | None
    kwargs: Body
    prefill: bool


# The parts of a chat-completions body the library takes.
_LIBRARY_FIELDS = frozenset({"messages", "tools", "chat_template_kwargs"})

# Names apply_chat_template (tokenization_utils_base.py:3044-3061) or its renderer
# (utils/chat_template_utils.py:864-870) binds itself: a template keyword argument
# so named would change the call, sanitize_control_tokens the control under test.
_BOUND = frozenset(
    {
        "add_generation_prompt",
        "chat_template",
        "continue_final_message",
        "conversation",
        "conversations",
        "max_length",
        "messages",
        "padding",
        "return_assistant_tokens_mask",
        "return_dict",
        "return_tensors",
        "sanitize_control_tokens",
        "tokenize",
        "tokenizer_kwargs",
        "tools",
        "truncation",
    }
)


def library_args(body: Body) -> LibraryArgs:
    """A chat-completions body as apply_chat_template's arguments, the way a caller passes them.

    The messages are the conversation; chat_template_kwargs' documents go to
    documents= and its other entries are template keyword arguments. A body
    whose last message is an assistant turn is a prefill, as on llama-server,
    to be continued with continue_final_message. Every part is a copy. Raises
    ValueError for a field the library does not take, a body without
    messages, or a keyword argument that apply_chat_template binds itself.
    """
    unknown = sorted(set(body) - _LIBRARY_FIELDS)
    if unknown:
        raise ValueError(f"the library takes no {', '.join(unknown)}")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("a library body needs messages")
    template_kwargs = body.get("chat_template_kwargs") or {}
    if not isinstance(template_kwargs, dict):
        raise ValueError("chat_template_kwargs must be an object")
    kwargs: Body = copy.deepcopy(template_kwargs)
    documents = kwargs.pop("documents", None)
    bound = sorted(set(kwargs) & _BOUND)
    if bound:
        raise ValueError(f"chat_template_kwargs may not set {', '.join(bound)}")
    last = messages[-1]
    return LibraryArgs(
        conversation=copy.deepcopy(messages),
        tools=copy.deepcopy(body.get("tools")),
        documents=documents,
        kwargs=kwargs,
        prefill=isinstance(last, dict) and last.get("role") == "assistant",
    )


def _variables(channel: Channel) -> frozenset[str]:
    """The template variables a channel's body sets as keyword arguments."""
    return frozenset(library_args(channel.build(control_marker())).kwargs)


def library_channels(
    template_variables: Iterable[str], marks_kwargs: bool
) -> tuple[tuple[Channel, ...], tuple[str, ...]]:
    """The library table for one template, and the ids of the channels left out.

    `template_variables` are the variables the template reads, and
    `marks_kwargs` whether the installed library marks template keyword
    arguments for its sanitizer; the helper reports both. A kwarg channel is
    left out unless the library marks kwargs and the template reads every
    variable its body sets; every other channel stays, in table order.
    """
    variables = frozenset(template_variables)
    kept: list[Channel] = []
    skipped: list[str] = []
    for channel in LIBRARY_CHANNELS:
        if channel.placement == KWARG and not (marks_kwargs and _variables(channel) <= variables):
            skipped.append(channel.id)
        else:
            kept.append(channel)
    return tuple(kept), tuple(skipped)


# --- serve ------------------------------------------------------------------


def finish_serve(endpoint: str, body: Body) -> Body:
    """Add what every serve request of an endpoint shares: limit 1, temperature 0, no stream.

    No model is named: serve answers for the one it was started with, under a
    name that is a local path, and refuses any other
    (cli/serving/model_manager.py:513-516). Nor may a body set the sanitizer:
    a run switches it on serve's command line only, and a request's
    chat_template_kwargs would override that (cli/serving/utils.py:1288-1290).
    """
    if endpoint not in SERVE_LIMIT_FIELD:
        raise ValueError(f"transformers serve has no {endpoint}")
    if "model" in body:
        raise ValueError("a serve request names no model")
    if "sanitize_control_tokens" in (body.get("chat_template_kwargs") or {}):
        raise ValueError("a serve request may not set sanitize_control_tokens")
    out = dict(body)
    out[SERVE_LIMIT_FIELD[endpoint]] = 1
    out["temperature"] = 0
    out["stream"] = False
    return out
