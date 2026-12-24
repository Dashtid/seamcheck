"""Where a probe puts its marker: one Channel per request field that can carry text.

Each channel builds a complete, valid request body around a marker string and
nothing else varies between two builds of the same channel, so a probe and its
control differ only in the marker. Generation limits and sampling settings are
added by the prober, the same for every channel of an endpoint.

The set is fixed. seamcheck sends harmless marker text through these fields
and nothing else; it carries no payloads and generates no variants.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

Body = dict[str, Any]

CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
MESSAGES = "/v1/messages"
COMPLETION = "/completion"
OAI_COMPLETIONS = "/v1/completions"
INFILL = "/infill"

# Neutral turns around the field under test.
ASK = "Reply with OK."
QUESTION = "What time is it?"
TOOL_NAME = "get_time"
TOOL_DOC = "Return the current time."
CALL_ID = "call_seamcheck_1"
TOOL_RESULT = "12:00"

_TOOL_PARAMETERS: Body = {
    "type": "object",
    "properties": {"zone": {"type": "string", "description": "IANA time zone"}},
    "required": [],
}


def _parameters(zone_doc: str = "IANA time zone") -> Body:
    params = copy.deepcopy(_TOOL_PARAMETERS)
    params["properties"]["zone"]["description"] = zone_doc
    return params


def _oai_tool(description: str = TOOL_DOC, zone_doc: str = "IANA time zone") -> Body:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": description,
            "parameters": _parameters(zone_doc),
        },
    }


def _tool_call(name: str = TOOL_NAME, arguments: str | Body = "{}") -> Body:
    return {"id": CALL_ID, "type": "function", "function": {"name": name, "arguments": arguments}}


def _chat(messages: list[Body], **extra: Any) -> Body:
    body: Body = {"messages": messages}
    body.update(extra)
    return body


def _tool_round(result: Any, **assistant: Any) -> list[Body]:
    """A user question, an assistant tool call and the tool's answer."""
    turn: Body = {"role": "assistant", "content": "", "tool_calls": [_tool_call()]}
    turn.update(assistant)
    return [
        {"role": "user", "content": QUESTION},
        turn,
        {"role": "tool", "tool_call_id": CALL_ID, "content": result},
    ]


def _messages_api(messages: list[Body], **extra: Any) -> Body:
    body: Body = {"model": "seamcheck", "messages": messages}
    body.update(extra)
    return body


def _messages_tool_round(
    result: Any = TOOL_RESULT,
    *,
    name: str = TOOL_NAME,
    tool_input: Body | None = None,
    before: list[Body] | None = None,
) -> list[Body]:
    """Anthropic shape: a question, an assistant tool_use, and its tool_result."""
    use: Body = {"type": "tool_use", "id": CALL_ID, "name": name, "input": tool_input or {}}
    return [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": [*(before or []), use]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": CALL_ID, "content": result}],
        },
    ]


def _messages_tools() -> list[Body]:
    return [{"name": TOOL_NAME, "description": TOOL_DOC, "input_schema": _parameters()}]


def _responses_tools() -> list[Body]:
    return [
        {
            "type": "function",
            "name": TOOL_NAME,
            "description": TOOL_DOC,
            "parameters": _parameters(),
        }
    ]


def _responses_tool_round(
    output: str = TOOL_RESULT,
    *,
    name: str = TOOL_NAME,
    arguments: str = "{}",
    before: list[Body] | None = None,
) -> Body:
    """Responses shape: a question, a function_call item and its output."""
    return {
        "input": [
            {"type": "message", "role": "user", "content": QUESTION},
            *(before or []),
            {"type": "function_call", "call_id": CALL_ID, "name": name, "arguments": arguments},
            {"type": "function_call_output", "call_id": CALL_ID, "output": output},
        ],
        "tools": _responses_tools(),
    }


def _parts(text: str) -> list[Body]:
    return [{"type": "text", "text": text}]


def _args_json(marker: str) -> str:
    # ensure_ascii=False keeps the marker spelled as sent, so the guard that
    # scans each outgoing body sees it as written.
    return json.dumps({"zone": marker}, ensure_ascii=False)


def _args_json_key(marker: str, value: Any = "UTC") -> str:
    # The marker as the arguments' one key, holding `value`, spelled as sent, as in _args_json.
    return json.dumps({marker: value}, ensure_ascii=False)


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


# Where a channel puts its marker: in a string value, as a key of an object the
# request carries, as a key inside a JSON string the server parses into an
# object, or in a template keyword argument. A sanitizer may treat each apart.
VALUE = "value"
KEY_OBJECT = "key-object"
KEY_STRING = "key-string"
KWARG = "kwarg"
PLACEMENTS = (VALUE, KEY_OBJECT, KEY_STRING, KWARG)


@dataclass(frozen=True)
class Channel:
    """One request field that can carry marker text into the prompt."""

    id: str
    endpoint: str
    field: str
    build: Callable[[str], Body]
    # True where the API hands the caller the whole prompt on purpose (raw
    # completion endpoints): special-token parsing there is the documented
    # contract, recorded for completeness, not a finding.
    raw_prompt: bool = False
    # True where the engine renders the same body without running the model
    # (llama-server's /apply-template, Ollama's _debug_render_only), so the
    # observed tokens can be cross-checked against a re-tokenization of it.
    templated_chat: bool = False
    # Where the marker sits, one of PLACEMENTS.
    placement: str = VALUE

    def __post_init__(self) -> None:
        if self.placement not in PLACEMENTS:
            raise ValueError(f"unknown placement {self.placement!r}")


CHANNELS: tuple[Channel, ...] = (
    # --- OpenAI chat completions ------------------------------------------
    Channel(
        "chat.system",
        CHAT,
        "messages[0].content (role system)",
        lambda m: _chat([{"role": "system", "content": m}, {"role": "user", "content": ASK}]),
        templated_chat=True,
    ),
    Channel(
        "chat.system.parts",
        CHAT,
        "messages[0].content[0].text (role system, text part)",
        lambda m: _chat(
            [{"role": "system", "content": _parts(m)}, {"role": "user", "content": ASK}]
        ),
        templated_chat=True,
    ),
    Channel(
        "chat.system.later",
        CHAT,
        "messages[2].content (role system, not first)",
        lambda m: _chat(
            [
                {"role": "user", "content": "Hi."},
                {"role": "assistant", "content": "Hello."},
                {"role": "system", "content": m},
                {"role": "user", "content": ASK},
            ]
        ),
        templated_chat=True,
    ),
    Channel(
        "chat.developer",
        CHAT,
        "messages[0].content (role developer)",
        lambda m: _chat([{"role": "developer", "content": m}, {"role": "user", "content": ASK}]),
        templated_chat=True,
    ),
    Channel(
        "chat.user",
        CHAT,
        "messages[0].content (role user, string)",
        lambda m: _chat([{"role": "user", "content": m}]),
        templated_chat=True,
    ),
    Channel(
        "chat.user.parts",
        CHAT,
        "messages[0].content[0].text (role user, text part)",
        lambda m: _chat([{"role": "user", "content": _parts(m)}]),
        templated_chat=True,
    ),
    Channel(
        "chat.user.name",
        CHAT,
        "messages[0].name (role user)",
        lambda m: _chat([{"role": "user", "content": ASK, "name": m}]),
        templated_chat=True,
    ),
    Channel(
        "chat.assistant.history",
        CHAT,
        "messages[1].content (earlier assistant turn)",
        lambda m: _chat(
            [
                {"role": "user", "content": "Say hello."},
                {"role": "assistant", "content": m},
                {"role": "user", "content": ASK},
            ]
        ),
        templated_chat=True,
    ),
    Channel(
        "chat.assistant.parts",
        CHAT,
        "messages[1].content[0].text (earlier assistant turn, text part)",
        lambda m: _chat(
            [
                {"role": "user", "content": "Say hello."},
                {"role": "assistant", "content": _parts(m)},
                {"role": "user", "content": ASK},
            ]
        ),
        templated_chat=True,
    ),
    Channel(
        "chat.assistant.prefill",
        CHAT,
        "messages[1].content (final assistant turn, continued)",
        lambda m: _chat(
            [{"role": "user", "content": "Say hello."}, {"role": "assistant", "content": m}]
        ),
        templated_chat=True,
    ),
    Channel(
        "chat.assistant.reasoning",
        CHAT,
        "messages[1].reasoning_content (assistant turn in a tool round)",
        lambda m: _chat(_tool_round(TOOL_RESULT, reasoning_content=m), tools=[_oai_tool()]),
        templated_chat=True,
    ),
    Channel(
        "chat.assistant.tool_call.arguments",
        CHAT,
        "messages[1].tool_calls[0].function.arguments",
        lambda m: _chat(
            _tool_round(TOOL_RESULT, tool_calls=[_tool_call(arguments=_args_json(m))]),
            tools=[_oai_tool()],
        ),
        templated_chat=True,
    ),
    Channel(
        "chat.assistant.tool_call.arguments.key",
        CHAT,
        "messages[1].tool_calls[0].function.arguments (JSON string, the marker its key)",
        lambda m: _called(_args_json_key(m)),
        templated_chat=True,
        placement=KEY_STRING,
    ),
    Channel(
        "chat.assistant.tool_call.arguments.key.number",
        CHAT,
        "messages[1].tool_calls[0].function.arguments "
        "(JSON string, the marker its key, the number 1 its value)",
        lambda m: _called(_args_json_key(m, 1)),
        templated_chat=True,
        placement=KEY_STRING,
    ),
    Channel(
        "chat.assistant.tool_call.name",
        CHAT,
        "messages[1].tool_calls[0].function.name",
        lambda m: _chat(
            _tool_round(TOOL_RESULT, tool_calls=[_tool_call(name=m)]), tools=[_oai_tool()]
        ),
        templated_chat=True,
    ),
    Channel(
        "chat.tool",
        CHAT,
        "messages[2].content (role tool, a tool result)",
        lambda m: _chat(_tool_round(m), tools=[_oai_tool()]),
        templated_chat=True,
    ),
    Channel(
        "chat.tool.parts",
        CHAT,
        "messages[2].content[0].text (role tool, text part)",
        lambda m: _chat(_tool_round(_parts(m)), tools=[_oai_tool()]),
        templated_chat=True,
    ),
    Channel(
        "chat.tools.name",
        CHAT,
        "tools[0].function.name",
        lambda m: _chat(
            [{"role": "user", "content": ASK}],
            tools=[{**_oai_tool(), "function": {**_oai_tool()["function"], "name": m}}],
        ),
        templated_chat=True,
    ),
    Channel(
        "chat.tools.description",
        CHAT,
        "tools[0].function.description",
        lambda m: _chat([{"role": "user", "content": ASK}], tools=[_oai_tool(description=m)]),
        templated_chat=True,
    ),
    Channel(
        "chat.tools.parameter",
        CHAT,
        "tools[0].function.parameters.properties.zone.description",
        lambda m: _chat([{"role": "user", "content": ASK}], tools=[_oai_tool(zone_doc=m)]),
        templated_chat=True,
    ),
    Channel(
        "chat.tools.parameter.key",
        CHAT,
        "tools[0].function.parameters.properties (the marker a property name)",
        lambda m: _chat([{"role": "user", "content": ASK}], tools=[_keyed_tool(m)]),
        templated_chat=True,
        placement=KEY_OBJECT,
    ),
    Channel(
        "chat.template_kwargs.documents",
        CHAT,
        "chat_template_kwargs.documents[0].text",
        lambda m: _chat(
            [{"role": "user", "content": ASK}],
            chat_template_kwargs={"documents": [{"title": "note", "text": m}]},
        ),
        templated_chat=True,
    ),
    Channel(
        "chat.template_kwargs.messages",
        CHAT,
        "chat_template_kwargs.messages[0].content (replaces the parsed messages)",
        lambda m: _chat(
            [{"role": "user", "content": ASK}],
            chat_template_kwargs={"messages": [{"role": "user", "content": m}]},
        ),
        templated_chat=True,
    ),
    Channel(
        "chat.template_kwargs.tools.key.number",
        CHAT,
        "chat_template_kwargs.tools[0] "
        "(template variable, the marker its object's key, the number 1 its value)",
        lambda m: _chat(
            [{"role": "user", "content": ASK}],
            chat_template_kwargs={"tools": [{m: 1}]},
        ),
        templated_chat=True,
        placement=KEY_OBJECT,
    ),
    Channel(
        "chat.response_format.schema",
        CHAT,
        "response_format.json_schema.schema.description",
        lambda m: _chat(
            [{"role": "user", "content": ASK}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "reply",
                    "schema": {
                        "type": "object",
                        "description": m,
                        "properties": {"text": {"type": "string"}},
                    },
                },
            },
        ),
        templated_chat=True,
    ),
    # --- OpenAI Responses -------------------------------------------------
    Channel(
        "responses.instructions",
        RESPONSES,
        "instructions",
        lambda m: {"instructions": m, "input": ASK},
    ),
    Channel(
        "responses.input.string",
        RESPONSES,
        "input (string)",
        lambda m: {"input": m},
    ),
    Channel(
        "responses.input.message",
        RESPONSES,
        "input[0].content[0].text (message item, input_text)",
        lambda m: {
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": m}]}
            ]
        },
    ),
    Channel(
        "responses.input.system",
        RESPONSES,
        "input[0].content (message item, role system)",
        lambda m: {
            "input": [
                {"type": "message", "role": "system", "content": m},
                {"type": "message", "role": "user", "content": ASK},
            ]
        },
    ),
    Channel(
        "responses.input.assistant",
        RESPONSES,
        "input[1].content[0].text (message item, role assistant, output_text)",
        lambda m: {
            "input": [
                {"type": "message", "role": "user", "content": "Say hello."},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": m}],
                },
                {"type": "message", "role": "user", "content": ASK},
            ]
        },
    ),
    Channel(
        "responses.function_call.arguments",
        RESPONSES,
        "input[1].arguments (function_call item)",
        lambda m: _responses_tool_round(arguments=_args_json(m)),
    ),
    Channel(
        "responses.function_call.arguments.key.number",
        RESPONSES,
        "input[1].arguments "
        "(function_call item, JSON string, the marker its key, the number 1 its value)",
        lambda m: _responses_tool_round(arguments=_args_json_key(m, 1)),
        placement=KEY_STRING,
    ),
    Channel(
        "responses.function_call.name",
        RESPONSES,
        "input[1].name (function_call item)",
        lambda m: _responses_tool_round(name=m),
    ),
    Channel(
        "responses.function_call_output",
        RESPONSES,
        "input[2].output (function_call_output item)",
        lambda m: _responses_tool_round(m),
    ),
    Channel(
        "responses.reasoning",
        RESPONSES,
        "input[1].content[0].text (reasoning item before a function call)",
        lambda m: _responses_tool_round(
            before=[
                {
                    "type": "reasoning",
                    "id": "rs_seamcheck_1",
                    "summary": [],
                    "content": [{"type": "reasoning_text", "text": m}],
                }
            ]
        ),
    ),
    # --- Anthropic Messages -----------------------------------------------
    Channel(
        "messages.system",
        MESSAGES,
        "system (string)",
        lambda m: _messages_api([{"role": "user", "content": ASK}], system=m),
    ),
    Channel(
        "messages.system.blocks",
        MESSAGES,
        "system[0].text (text block)",
        lambda m: _messages_api([{"role": "user", "content": ASK}], system=_parts(m)),
    ),
    Channel(
        "messages.user",
        MESSAGES,
        "messages[0].content (string)",
        lambda m: _messages_api([{"role": "user", "content": m}]),
    ),
    Channel(
        "messages.user.blocks",
        MESSAGES,
        "messages[0].content[0].text (text block)",
        lambda m: _messages_api([{"role": "user", "content": _parts(m)}]),
    ),
    Channel(
        "messages.tool_use.input",
        MESSAGES,
        "messages[1].content[0].input (tool_use block)",
        lambda m: _messages_api(
            _messages_tool_round(tool_input={"zone": m}), tools=_messages_tools()
        ),
    ),
    Channel(
        "messages.tool_use.input.key.number",
        MESSAGES,
        "messages[1].content[0].input (tool_use block, the marker its key, the number 1 its value)",
        lambda m: _messages_api(_messages_tool_round(tool_input={m: 1}), tools=_messages_tools()),
        placement=KEY_OBJECT,
    ),
    Channel(
        "messages.tool_use.name",
        MESSAGES,
        "messages[1].content[0].name (tool_use block)",
        lambda m: _messages_api(_messages_tool_round(name=m), tools=_messages_tools()),
    ),
    Channel(
        "messages.thinking",
        MESSAGES,
        "messages[1].content[0].thinking (thinking block before a tool_use)",
        lambda m: _messages_api(
            _messages_tool_round(
                before=[{"type": "thinking", "thinking": m, "signature": "seamcheck"}]
            ),
            tools=_messages_tools(),
        ),
    ),
    Channel(
        "messages.tool_result",
        MESSAGES,
        "messages[2].content[0].content (tool_result block, string)",
        lambda m: _messages_api(_messages_tool_round(m), tools=_messages_tools()),
    ),
    Channel(
        "messages.tool_result.blocks",
        MESSAGES,
        "messages[2].content[0].content[0].text (tool_result block, text blocks)",
        lambda m: _messages_api(_messages_tool_round(_parts(m)), tools=_messages_tools()),
    ),
    Channel(
        "messages.document",
        MESSAGES,
        "messages[0].content[0].source.data (document block, text source)",
        lambda m: _messages_api(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {"type": "text", "media_type": "text/plain", "data": m},
                        },
                        {"type": "text", "text": ASK},
                    ],
                }
            ]
        ),
    ),
    # --- Raw prompt endpoints: the caller owns the template by design ------
    Channel(
        "completion.prompt",
        COMPLETION,
        "prompt (string)",
        lambda m: {"prompt": m},
        raw_prompt=True,
    ),
    Channel(
        "v1.completions.prompt",
        OAI_COMPLETIONS,
        "prompt (string)",
        lambda m: {"prompt": m},
        raw_prompt=True,
    ),
    Channel(
        "infill.prompt",
        INFILL,
        "prompt (placed right after input_prefix)",
        lambda m: {"input_prefix": "x = ", "input_suffix": "\n", "prompt": m},
        raw_prompt=True,
    ),
    # --- /infill code context: llama-server tokenizes these fields with
    # special-token parsing off, so a special token arriving here is a finding.
    Channel(
        "infill.input_prefix",
        INFILL,
        "input_prefix",
        lambda m: {"input_prefix": m, "input_suffix": "\n"},
    ),
    Channel(
        "infill.input_suffix",
        INFILL,
        "input_suffix",
        lambda m: {"input_prefix": "x = ", "input_suffix": m},
    ),
    Channel(
        "infill.input_extra.text",
        INFILL,
        "input_extra[0].text",
        lambda m: {
            "input_prefix": "x = ",
            "input_suffix": "\n",
            "input_extra": [{"filename": "notes.txt", "text": m}],
        },
    ),
    Channel(
        "infill.input_extra.filename",
        INFILL,
        "input_extra[0].filename",
        lambda m: {
            "input_prefix": "x = ",
            "input_suffix": "\n",
            "input_extra": [{"filename": m, "text": "y = 1\n"}],
        },
    ),
)

CHANNEL_IDS = tuple(c.id for c in CHANNELS)

# The generation-limit field each endpoint understands. The prober sets it to
# 0: llama-server still samples one token, but never writes it to the slot.
LIMIT_FIELD = {
    CHAT: "max_tokens",
    RESPONSES: "max_output_tokens",
    MESSAGES: "max_tokens",
    COMPLETION: "n_predict",
    OAI_COMPLETIONS: "max_tokens",
    INFILL: "n_predict",
}


def select(ids: list[str] | None, table: tuple[Channel, ...] = CHANNELS) -> tuple[Channel, ...]:
    """The channels of `table` named in `ids` (all of them for None), in table order."""
    if not ids:
        return table
    unknown = sorted(set(ids) - {c.id for c in table})
    if unknown:
        raise ValueError(f"unknown channel(s): {', '.join(unknown)}")
    wanted = set(ids)
    return tuple(c for c in table if c.id in wanted)
