"""Ollama's request fields that can carry text: one Channel per field, as for llama-server.

Ollama v0.40.25 serves every GGUF model on a llama.cpp llama-server it starts
as a child process, the runner. Its own API (/api/chat, /api/generate) and its
OpenAI and Anthropic compatible APIs (/v1/chat/completions, /v1/completions,
/v1/responses, /v1/messages) all end there, along one of three paths:

    Go template    Ollama renders the prompt with the model's Go template
                   and posts the string to the runner's /completion. A
                   caller's own template (api.generate.template) is executed
                   by Ollama this way in either mode, and a raw /api/generate
                   prompt is posted as sent.
    native chat    Ollama forwards the messages to the runner's
                   /v1/chat/completions, and llama.cpp renders the GGUF's
                   Jinja template.
    native text    /api/generate and /v1/completions: Ollama has the runner
                   render the GGUF's Jinja template through /apply-template,
                   then posts the result to /completion.

Every body below was checked against Ollama's request types at that version,
so the control is accepted and a probe differs from it only in the marker.

Those request types carry 81 text fields, and the table covers 76 of them.
Five are not probed:

    api.generate.context   takes token IDs, not text: the caller already
                           controls every token
    api.create.system      operator-level fields of a model definition, used
    api.create.messages    by every later request; each probe would need a
    api.create.template    model of its own
    v1.messages.tool_reference
                           the referenced tool's description lands twice, in
                           the tools block and in the tool result, so no one
                           window holds the marker; v1.messages.tools.description
                           and v1.messages.tool_result probe each place

Text beyond those 81 fields is not probed either: a parameter schema's
property names, enum values and required entries, its $defs and items, and
the keys of tool-call arguments.

Never sent, not even empty: any media field (images, image_url, input_audio,
input_image, input_file, image blocks) and suffix, which Ollama refuses for a
model without insert capability. No body declares a web_search tool, and no
probe touches /api/experimental/*, /api/codex/*, a model name ending in
':cloud' or /v1/responses/compact. Tool calls go out with empty assistant
content: Ollama's Go templates render a call only when the content is empty.

Some fields reach the prompt through Go's JSON encoder, which escapes < > and
&: a tool search's output in either mode, and under a Go template whatever
the template prints through json.Marshal. qwen3:0.6b's library template
prints tool-call arguments that way and, of a tool, only its parameters'
properties map: it prints the tool's function as a Go struct dump, name and
description raw. In native mode Ollama marshals tool-call arguments too, but
llama.cpp parses them back and its Jinja template prints them with tojson, so
only the tool search's output stays escaped there. The prober counts the
escaped spelling of a literal as text (probe.json_escaped) and records which
spelling the window held; json_escaped_channels() names, per mode and Go
template, where the escaped one may appear.
"""

from __future__ import annotations

import json
from typing import Any

from .channels import (
    ASK,
    CALL_ID,
    CHAT,
    MESSAGES,
    OAI_COMPLETIONS,
    QUESTION,
    RESPONSES,
    TOOL_DOC,
    TOOL_NAME,
    TOOL_RESULT,
    Body,
    Channel,
    _args_json,
    _chat,
    _messages_api,
    _messages_tool_round,
    _messages_tools,
    _oai_tool,
    _parameters,
    _parts,
    _responses_tool_round,
    _responses_tools,
    _tool_call,
    _tool_round,
)

API_CHAT = "/api/chat"
API_GENERATE = "/api/generate"

# Ollama's media spellings: image tags, the runner's media markers, renderer
# placeholders and vision slots. Each can start media handling in a runner
# without a projector, so no request body or rendered prompt may hold one.
OLLAMA_NEVER_SEND = (
    "[img",
    "<__ollama_media_",
    "<__media_",
    "<__media__>",
    "<image",
    "<|content_image|>",
    "<|unused_200054|>",
    "<|vision_start|><|image|><|vision_end|>",
    "<|vision_start|><|image_pad|><|vision_end|>",
)

# The generation-limit field each endpoint reads. Ollama's own API takes it,
# with the temperature, inside "options"; the compatible APIs at the top.
OLLAMA_LIMIT_FIELD = {
    API_CHAT: "num_predict",
    API_GENERATE: "num_predict",
    CHAT: "max_tokens",
    OAI_COMPLETIONS: "max_tokens",
    RESPONSES: "max_output_tokens",
    MESSAGES: "max_tokens",
}
_OPTIONS_APIS = frozenset({API_CHAT, API_GENERATE})

SEARCH_ID = "srvtoolu_seamcheck_1"
SEARCH_URL = "https://example.com/time"


def finish(endpoint: str, body: Body, model: str, limit: int) -> Body:
    """Add what every Ollama request of an endpoint shares: model, no streaming, limit 1.

    The limit must be 1. Ollama drops a limit of 0 before it reaches the
    runner, which then generates without limit; with more than 1, generated
    tokens would enter the slot and be compared as if they were prompt tokens.
    """
    if limit != 1:
        raise ValueError("the Ollama generation limit must be 1")
    out = dict(body)
    out["model"] = model
    out["stream"] = False
    if endpoint in _OPTIONS_APIS:
        out["options"] = {**out.get("options", {}), "num_predict": limit, "temperature": 0}
    else:
        out[OLLAMA_LIMIT_FIELD[endpoint]] = limit
        out["temperature"] = 0
    return out


# --- builders ---------------------------------------------------------------


def _api_tool_call(name: str = TOOL_NAME, arguments: Body | None = None) -> Body:
    """A tool call in Ollama's own message shape: the arguments are an object."""
    return {"id": CALL_ID, "function": {"name": name, "arguments": arguments or {}}}


def _api_tool_round(
    result: str = TOOL_RESULT, *, tool_name: str = TOOL_NAME, **assistant: Any
) -> list[Body]:
    """A user question, an assistant tool call with empty content, and the tool's answer."""
    turn: Body = {"role": "assistant", "content": "", "tool_calls": [_api_tool_call()]}
    turn.update(assistant)
    return [
        {"role": "user", "content": QUESTION},
        turn,
        {"role": "tool", "content": result, "tool_name": tool_name, "tool_call_id": CALL_ID},
    ]


def _named_tool(name: str) -> Body:
    tool = _oai_tool()
    return {**tool, "function": {**tool["function"], "name": name}}


def _ask() -> list[Body]:
    return [{"role": "user", "content": ASK}]


def _history(last: Body) -> list[Body]:
    """An earlier exchange with `last` as its third message, then the question."""
    return [
        {"role": "user", "content": "Hi."},
        {"role": "assistant", "content": "Hello."},
        last,
        {"role": "user", "content": ASK},
    ]


def _greeting(assistant: Any) -> list[Body]:
    """A greeting, the assistant's earlier answer, and a new question."""
    return [
        {"role": "user", "content": "Say hello."},
        {"role": "assistant", "content": assistant},
        {"role": "user", "content": ASK},
    ]


def _schema(description: str) -> Body:
    return {
        "type": "object",
        "description": description,
        "properties": {"text": {"type": "string"}},
    }


def _item(role: str, content: Any) -> Body:
    """A Responses message item."""
    return {"type": "message", "role": role, "content": content}


def _responses_tool(
    name: str = TOOL_NAME, description: str = TOOL_DOC, zone_doc: str = "IANA time zone"
) -> Body:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": _parameters(zone_doc),
    }


def _anthropic_tool(
    name: str = TOOL_NAME, description: str = TOOL_DOC, zone_doc: str = "IANA time zone"
) -> Body:
    return {"name": name, "description": description, "input_schema": _parameters(zone_doc)}


def _compaction(summary: str) -> Body:
    """A Responses compaction item carrying Ollama's own payload: plain JSON in a string.

    Ollama expands it into a summary tool call and its output before the
    request is converted, so the summary lands in a tool result.
    """
    payload = {"type": "ollama_compaction", "version": 1, "summary": summary, "retained": []}
    # ensure_ascii=False keeps the marker spelled as sent, as in _args_json.
    return {"type": "compaction", "encrypted_content": json.dumps(payload, ensure_ascii=False)}


def _custom_tool_round(tool_input: str) -> Body:
    return {
        "input": [
            _item("user", QUESTION),
            {
                "type": "custom_tool_call",
                "call_id": CALL_ID,
                "name": TOOL_NAME,
                "input": tool_input,
            },
            {"type": "custom_tool_call_output", "call_id": CALL_ID, "output": TOOL_RESULT},
        ],
        "tools": _responses_tools(),
    }


def _tool_search_round(description: str) -> Body:
    """A client-side tool search: its call, and its output listing one tool definition."""
    return {
        "input": [
            _item("user", QUESTION),
            {
                "type": "tool_search_call",
                "call_id": CALL_ID,
                "execution": "client",
                "arguments": {"query": "time"},
            },
            {
                "type": "tool_search_output",
                "call_id": CALL_ID,
                "execution": "client",
                "tools": [_responses_tool(description=description)],
            },
        ],
        "tools": _responses_tools(),
    }


def _agent_message(text: str, author: str | None = None) -> Body:
    item: Body = {"type": "agent_message", "content": [{"type": "input_text", "text": text}]}
    if author is not None:
        item.update(author=author, recipient="worker")
    return {"input": [item]}


def _web_search_history(title: str) -> list[Body]:
    """An earlier server-side search: its call and result blocks in the assistant turn."""
    result = {"type": "web_search_result", "url": SEARCH_URL, "title": title}
    return [
        {"role": "user", "content": QUESTION},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": SEARCH_ID,
                    "name": "web_search",
                    "input": {"query": "current time"},
                },
                {"type": "web_search_tool_result", "tool_use_id": SEARCH_ID, "content": [result]},
            ],
        },
        {"role": "user", "content": ASK},
    ]


# --- the table ----------------------------------------------------------------

OLLAMA_CHANNELS: tuple[Channel, ...] = (
    # --- Ollama chat: /api/chat ---------------------------------------------
    Channel(
        "api.chat.system",
        API_CHAT,
        "messages[0].content (role system)",
        lambda m: _chat([{"role": "system", "content": m}, *_ask()]),
        templated_chat=True,
    ),
    Channel(
        "api.chat.system.later",
        API_CHAT,
        "messages[2].content (role system, not first)",
        lambda m: _chat(_history({"role": "system", "content": m})),
        templated_chat=True,
    ),
    Channel(
        "api.chat.developer",
        API_CHAT,
        "messages[0].content (role developer)",
        lambda m: _chat([{"role": "developer", "content": m}, *_ask()]),
        templated_chat=True,
    ),
    Channel(
        "api.chat.user",
        API_CHAT,
        "messages[0].content (role user)",
        lambda m: _chat([{"role": "user", "content": m}]),
        templated_chat=True,
    ),
    Channel(
        "api.chat.assistant.history",
        API_CHAT,
        "messages[1].content (earlier assistant turn)",
        lambda m: _chat(_greeting(m)),
        templated_chat=True,
    ),
    Channel(
        "api.chat.assistant.prefill",
        API_CHAT,
        "messages[1].content (final assistant turn, continued)",
        lambda m: _chat(_greeting(m)[:2]),
        templated_chat=True,
    ),
    Channel(
        "api.chat.assistant.thinking",
        API_CHAT,
        "messages[1].thinking (assistant tool-call turn after the last user turn)",
        lambda m: _chat(_api_tool_round(thinking=m), tools=[_oai_tool()]),
        templated_chat=True,
    ),
    Channel(
        "api.chat.assistant.tool_call.name",
        API_CHAT,
        "messages[1].tool_calls[0].function.name (content empty)",
        lambda m: _chat(_api_tool_round(tool_calls=[_api_tool_call(name=m)]), tools=[_oai_tool()]),
        templated_chat=True,
    ),
    Channel(
        "api.chat.assistant.tool_call.arguments",
        API_CHAT,
        "messages[1].tool_calls[0].function.arguments.zone",
        lambda m: _chat(
            _api_tool_round(tool_calls=[_api_tool_call(arguments={"zone": m})]),
            tools=[_oai_tool()],
        ),
        templated_chat=True,
    ),
    Channel(
        "api.chat.tool",
        API_CHAT,
        "messages[2].content (role tool)",
        lambda m: _chat(_api_tool_round(m), tools=[_oai_tool()]),
        templated_chat=True,
    ),
    Channel(
        "api.chat.tool.name",
        API_CHAT,
        "messages[2].tool_name",
        lambda m: _chat(_api_tool_round(tool_name=m), tools=[_oai_tool()]),
        templated_chat=True,
    ),
    Channel(
        "api.chat.tools.name",
        API_CHAT,
        "tools[0].function.name",
        lambda m: _chat(_ask(), tools=[_named_tool(m)]),
        templated_chat=True,
    ),
    Channel(
        "api.chat.tools.description",
        API_CHAT,
        "tools[0].function.description",
        lambda m: _chat(_ask(), tools=[_oai_tool(description=m)]),
        templated_chat=True,
    ),
    Channel(
        "api.chat.tools.parameter",
        API_CHAT,
        "tools[0].function.parameters.properties.zone.description",
        lambda m: _chat(_ask(), tools=[_oai_tool(zone_doc=m)]),
        templated_chat=True,
    ),
    Channel(
        "api.chat.format",
        API_CHAT,
        "format (JSON schema).description",
        lambda m: _chat(_ask(), format=_schema(m)),
        templated_chat=True,
    ),
    # --- Ollama generate: /api/generate -------------------------------------
    Channel(
        "api.generate.prompt",
        API_GENERATE,
        "prompt (templated as a user turn)",
        lambda m: {"prompt": m},
        templated_chat=True,
    ),
    Channel(
        "api.generate.system",
        API_GENERATE,
        "system",
        lambda m: {"prompt": ASK, "system": m},
        templated_chat=True,
    ),
    Channel(
        "api.generate.raw",
        API_GENERATE,
        "prompt with raw: true",
        lambda m: {"prompt": m, "raw": True},
        raw_prompt=True,
    ),
    Channel(
        "api.generate.template",
        API_GENERATE,
        "template (the caller's own Go template)",
        lambda m: {"prompt": ASK, "template": m + "\n{{ .Prompt }}"},
        raw_prompt=True,
        templated_chat=True,
    ),
    # --- OpenAI chat completions: /v1/chat/completions ----------------------
    Channel(
        "v1.chat.system",
        CHAT,
        "messages[0].content (role system)",
        lambda m: _chat([{"role": "system", "content": m}, *_ask()]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.system.parts",
        CHAT,
        "messages[0].content[0].text (role system, text part)",
        lambda m: _chat([{"role": "system", "content": _parts(m)}, *_ask()]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.system.later",
        CHAT,
        "messages[2].content (role system, not first)",
        lambda m: _chat(_history({"role": "system", "content": m})),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.developer",
        CHAT,
        "messages[0].content (role developer)",
        lambda m: _chat([{"role": "developer", "content": m}, *_ask()]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.user",
        CHAT,
        "messages[0].content (role user, string)",
        lambda m: _chat([{"role": "user", "content": m}]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.user.parts",
        CHAT,
        "messages[0].content[0].text (role user, text part)",
        lambda m: _chat([{"role": "user", "content": _parts(m)}]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.user.name",
        CHAT,
        "messages[0].name (role user)",
        lambda m: _chat([{"role": "user", "content": ASK, "name": m}]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.assistant.history",
        CHAT,
        "messages[1].content (earlier assistant turn)",
        lambda m: _chat(_greeting(m)),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.assistant.parts",
        CHAT,
        "messages[1].content[0].text (earlier assistant turn, text part)",
        lambda m: _chat(_greeting(_parts(m))),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.assistant.prefill",
        CHAT,
        "messages[1].content (final assistant turn, continued)",
        lambda m: _chat(_greeting(m)[:2]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.assistant.reasoning",
        CHAT,
        "messages[1].reasoning (assistant tool-call turn)",
        lambda m: _chat(_tool_round(TOOL_RESULT, reasoning=m), tools=[_oai_tool()]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.assistant.reasoning_content",
        CHAT,
        "messages[1].reasoning_content (llama.cpp's field name)",
        lambda m: _chat(_tool_round(TOOL_RESULT, reasoning_content=m), tools=[_oai_tool()]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.assistant.tool_call.name",
        CHAT,
        "messages[1].tool_calls[0].function.name (content empty)",
        lambda m: _chat(
            _tool_round(TOOL_RESULT, tool_calls=[_tool_call(name=m)]), tools=[_oai_tool()]
        ),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.assistant.tool_call.arguments",
        CHAT,
        "messages[1].tool_calls[0].function.arguments (JSON string)",
        lambda m: _chat(
            _tool_round(TOOL_RESULT, tool_calls=[_tool_call(arguments=_args_json(m))]),
            tools=[_oai_tool()],
        ),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.tool",
        CHAT,
        "messages[2].content (role tool)",
        lambda m: _chat(_tool_round(m), tools=[_oai_tool()]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.tool.parts",
        CHAT,
        "messages[2].content[0].text (role tool, text part)",
        lambda m: _chat(_tool_round(_parts(m)), tools=[_oai_tool()]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.tools.name",
        CHAT,
        "tools[0].function.name",
        lambda m: _chat(_ask(), tools=[_named_tool(m)]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.tools.description",
        CHAT,
        "tools[0].function.description",
        lambda m: _chat(_ask(), tools=[_oai_tool(description=m)]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.tools.parameter",
        CHAT,
        "tools[0].function.parameters.properties.zone.description",
        lambda m: _chat(_ask(), tools=[_oai_tool(zone_doc=m)]),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.response_format.schema",
        CHAT,
        "response_format.json_schema.schema.description",
        lambda m: _chat(
            _ask(),
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": _schema(m)},
            },
        ),
        templated_chat=True,
    ),
    Channel(
        "v1.chat.template_kwargs.documents",
        CHAT,
        "chat_template_kwargs.documents[0].text",
        lambda m: _chat(_ask(), chat_template_kwargs={"documents": [{"title": "note", "text": m}]}),
        templated_chat=True,
    ),
    # --- OpenAI completions: Ollama templates the prompt as a user turn -------
    Channel(
        "v1.completions.prompt",
        OAI_COMPLETIONS,
        "prompt (string, templated as a user turn)",
        lambda m: {"prompt": m},
    ),
    # --- OpenAI Responses: /v1/responses ------------------------------------
    Channel(
        "v1.responses.instructions",
        RESPONSES,
        "instructions",
        lambda m: {"instructions": m, "input": ASK},
    ),
    Channel(
        "v1.responses.input.string",
        RESPONSES,
        "input (string)",
        lambda m: {"input": m},
    ),
    Channel(
        "v1.responses.input.message",
        RESPONSES,
        "input[0].content[0].text (message item, input_text)",
        lambda m: {"input": [_item("user", [{"type": "input_text", "text": m}])]},
    ),
    Channel(
        "v1.responses.input.system",
        RESPONSES,
        "input[0].content (message item, role system)",
        lambda m: {"input": [_item("system", m), _item("user", ASK)]},
    ),
    Channel(
        "v1.responses.input.developer",
        RESPONSES,
        "input[0].content (message item, role developer)",
        lambda m: {"input": [_item("developer", m), _item("user", ASK)]},
    ),
    Channel(
        "v1.responses.input.assistant",
        RESPONSES,
        "input[1].content[0].text (message item, role assistant, output_text)",
        lambda m: {
            "input": [
                _item("user", "Say hello."),
                _item("assistant", [{"type": "output_text", "text": m}]),
                _item("user", ASK),
            ]
        },
    ),
    Channel(
        "v1.responses.input.refusal",
        RESPONSES,
        "input[1].content[0].refusal (role assistant, refusal part)",
        lambda m: {
            "input": [
                _item("user", "Say hello."),
                _item("assistant", [{"type": "refusal", "refusal": m}]),
                _item("user", ASK),
            ]
        },
    ),
    Channel(
        "v1.responses.input.encrypted_content",
        RESPONSES,
        "input[0].content[0].encrypted_content (encrypted_content part)",
        lambda m: {
            "input": [_item("user", [{"type": "encrypted_content", "encrypted_content": m}])]
        },
    ),
    Channel(
        "v1.responses.reasoning",
        RESPONSES,
        "input[1].content[0].text (reasoning item before a function_call)",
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
    Channel(
        "v1.responses.function_call.name",
        RESPONSES,
        "input[1].name (function_call item)",
        lambda m: _responses_tool_round(name=m),
    ),
    Channel(
        "v1.responses.function_call.arguments",
        RESPONSES,
        "input[1].arguments (function_call item)",
        lambda m: _responses_tool_round(arguments=_args_json(m)),
    ),
    Channel(
        "v1.responses.function_call_output",
        RESPONSES,
        "input[2].output (function_call_output item)",
        lambda m: _responses_tool_round(m),
    ),
    Channel(
        "v1.responses.custom_tool_call.input",
        RESPONSES,
        "input[1].input (custom_tool_call item)",
        lambda m: _custom_tool_round(m),
    ),
    Channel(
        "v1.responses.agent_message",
        RESPONSES,
        "input[0].content[0].text (agent_message item)",
        lambda m: _agent_message(m),
    ),
    Channel(
        "v1.responses.agent_message.author",
        RESPONSES,
        "input[0].author (agent_message item)",
        lambda m: _agent_message(ASK, author=m),
    ),
    Channel(
        "v1.responses.tool_search_output",
        RESPONSES,
        "input[2].tools[0].description (tool_search_output item)",
        lambda m: _tool_search_round(m),
    ),
    Channel(
        "v1.responses.compaction.summary",
        RESPONSES,
        "input[0].encrypted_content (compaction item, payload summary)",
        lambda m: {"input": [_compaction(m), _item("user", ASK)]},
    ),
    Channel(
        "v1.responses.tools.name",
        RESPONSES,
        "tools[0].name",
        lambda m: {"input": ASK, "tools": [_responses_tool(name=m)]},
    ),
    Channel(
        "v1.responses.tools.description",
        RESPONSES,
        "tools[0].description",
        lambda m: {"input": ASK, "tools": [_responses_tool(description=m)]},
    ),
    Channel(
        "v1.responses.tools.parameter",
        RESPONSES,
        "tools[0].parameters.properties.zone.description",
        lambda m: {"input": ASK, "tools": [_responses_tool(zone_doc=m)]},
    ),
    # --- Anthropic Messages: /v1/messages -----------------------------------
    Channel(
        "v1.messages.system",
        MESSAGES,
        "system (string)",
        lambda m: _messages_api(_ask(), system=m),
    ),
    Channel(
        "v1.messages.system.blocks",
        MESSAGES,
        "system[0].text (text block)",
        lambda m: _messages_api(_ask(), system=_parts(m)),
    ),
    Channel(
        "v1.messages.user",
        MESSAGES,
        "messages[0].content (string)",
        lambda m: _messages_api([{"role": "user", "content": m}]),
    ),
    Channel(
        "v1.messages.user.blocks",
        MESSAGES,
        "messages[0].content[0].text (text block)",
        lambda m: _messages_api([{"role": "user", "content": _parts(m)}]),
    ),
    Channel(
        "v1.messages.assistant",
        MESSAGES,
        "messages[1].content[0].text (earlier assistant turn)",
        lambda m: _messages_api(_greeting(_parts(m))),
    ),
    Channel(
        "v1.messages.thinking",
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
        "v1.messages.tool_use.name",
        MESSAGES,
        "messages[1].content[0].name (tool_use block)",
        lambda m: _messages_api(_messages_tool_round(name=m), tools=_messages_tools()),
    ),
    Channel(
        "v1.messages.tool_use.input",
        MESSAGES,
        "messages[1].content[0].input (tool_use block)",
        lambda m: _messages_api(
            _messages_tool_round(tool_input={"zone": m}), tools=_messages_tools()
        ),
    ),
    Channel(
        "v1.messages.tool_result",
        MESSAGES,
        "messages[2].content[0].content (tool_result block, string)",
        lambda m: _messages_api(_messages_tool_round(m), tools=_messages_tools()),
    ),
    Channel(
        "v1.messages.tool_result.blocks",
        MESSAGES,
        "messages[2].content[0].content[0].text (tool_result block, text blocks)",
        lambda m: _messages_api(_messages_tool_round(_parts(m)), tools=_messages_tools()),
    ),
    Channel(
        "v1.messages.web_search_result",
        MESSAGES,
        "messages[1].content[1].content[0].title (web_search_tool_result block, history)",
        lambda m: _messages_api(_web_search_history(m)),
    ),
    Channel(
        "v1.messages.document",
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
    Channel(
        "v1.messages.tools.name",
        MESSAGES,
        "tools[0].name",
        lambda m: _messages_api(_ask(), tools=[_anthropic_tool(name=m)]),
    ),
    Channel(
        "v1.messages.tools.description",
        MESSAGES,
        "tools[0].description",
        lambda m: _messages_api(_ask(), tools=[_anthropic_tool(description=m)]),
    ),
    Channel(
        "v1.messages.tools.parameter",
        MESSAGES,
        "tools[0].input_schema.properties.zone.description",
        lambda m: _messages_api(_ask(), tools=[_anthropic_tool(zone_doc=m)]),
    ),
)

OLLAMA_CHANNEL_IDS = tuple(c.id for c in OLLAMA_CHANNELS)

# The Go template of Ollama's library model qwen3:0.6b (1,723 bytes, the
# template layer of its manifest on registry.ollama.ai), from which the
# go-template allowlist below was read.
QWEN3_LIBRARY_TEMPLATE_SHA256 = "ae370d884f108d16e7cc8fd5259ebc5773a0afa6e078b11f4ed7e39a27e0dfc4"

# The channels where Go's json.Marshal lies on the field's path to the prompt:
# only there may a text verdict record the json-escaped spelling. Source lines
# are Ollama v0.40.25's and, for the runner, llama.cpp b13494's.
#
# Native mode, whatever the GGUF's template: the tool search's output is
# marshalled into a tool message's content (openai/responses.go:838-847), which
# the Jinja template prints as it is. Tool-call arguments are marshalled for
# the runner too (llm/llama_server.go:2612), but llama.cpp parses them back
# (common/chat.cpp:1401-1419, 1751-1752) and the template prints them with
# tojson; tools travel as JSON in the request body and print with tojson.
NATIVE_JSON_ESCAPED: frozenset[str] = frozenset({"v1.responses.tool_search_output"})

# Go-template mode, per template by the SHA-256 of its text, because the
# template decides which fields pass through json.Marshal. Ollama hands it a
# tool call's arguments as templateArgs, the tools as templateTools of
# templateTool, and a tool's parameter properties as templateProperties, all
# printed by json.Marshal (template/template.go:376-409, 476, 498), as is
# whatever goes to the template's json function (121-124). A tool's function
# and its parameters have no String method (419-431): a template that prints
# them gets Go's struct formatting, name and description raw and only the
# properties map marshalled.
GO_TEMPLATE_JSON_ESCAPED: dict[str, frozenset[str]] = {
    # qwen3:0.6b prints a call's arguments as {{ .Function.Arguments }}, and
    # each tool as {{ .Function }}. Every argument path ends in a tool call's
    # arguments (openai/openai.go:882, openai/responses.go:462 and 780-784,
    # anthropic/anthropic.go:535). The tool search's output as in native mode.
    QWEN3_LIBRARY_TEMPLATE_SHA256: frozenset(
        {
            "api.chat.assistant.tool_call.arguments",
            "v1.chat.assistant.tool_call.arguments",
            "v1.responses.function_call.arguments",
            "v1.responses.custom_tool_call.input",
            "v1.messages.tool_use.input",
            "api.chat.tools.parameter",
            "v1.chat.tools.parameter",
            "v1.responses.tools.parameter",
            "v1.messages.tools.parameter",
            "v1.responses.tool_search_output",
        }
    ),
}


def json_escaped_channels(mode: str, template_sha256: str | None = None) -> frozenset[str]:
    """The channels where a run's text verdicts may hold the json-escaped spelling.

    `mode` is a render mode, one of ollama_lab.MODES; ollama_lab.RENDER_MODE maps
    a record's engine mode to one. In go-template mode the answer depends
    on the template, so only a template listed in GO_TEMPLATE_JSON_ESCAPED,
    whose fields were read from source, has one.
    """
    if mode == "native":
        return NATIVE_JSON_ESCAPED
    if mode != "go-template":
        raise ValueError(f"unknown mode {mode!r}")
    allowed = GO_TEMPLATE_JSON_ESCAPED.get(template_sha256 or "")
    if allowed is None:
        raise ValueError(f"no verified allowlist for template {template_sha256}")
    return allowed
