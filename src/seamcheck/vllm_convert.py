"""REPLAY: vLLM's conversion of a render request into apply_chat_template's arguments.

vLLM's render server converts each chat-shaped request as its API server would, hands the
result to transformers' apply_chat_template with tokenize=False and encodes the text
(renderers/hf.py:894-956, 1231-1346). This module ports that conversion as pure functions, for
the request shapes the render table sends in every mode, so that the lab's helper can render the
same conversation, tools and template variables with the same tokenizer: a second view of the
IDs the server returned. Source lines are vLLM 0.35.0's.

    P1      chat and Messages: reasoning_content is renamed reasoning before parsing
            (entrypoints/openai/chat_completion/protocol.py:606-631)
    P2-P7   each message is parsed (renderers/chat_utils/chat_message.py:610-708): no content
            is [], a string one text part; in the string content format text parts are joined
            with "\\n", empty ones dropped, in the openai format they stay parts; an assistant
            keeps its tool calls, and its reasoning under both names; a tool turn keeps
            tool_call_id and has its parts joined; name is kept; a developer turn carries tools
    P8      tool-call arguments: a JSON string is parsed, and invalid JSON, a non-object or an
            empty value becomes {}; an empty tool_calls list is dropped (711-783)
    P9      where a developer turn meets a template that never spells "developer", developer
            becomes system and every system turn merges at the front (renderers/hf.py:625-682,
            916-924)
    P10     the template kwargs: the request's chat_template_kwargs under its own flags, the
            server's under both, None and "auto" dropped (chat_completion/protocol.py:673-713;
            renderers/params.py:41-53, 123-161; renderers/online_renderer.py:874-897)
    P11     tools as vLLM validates and dumps them (chat_completion/protocol.py:233-250;
            entrypoints/generate/base/protocol.py:314-329; online_renderer.py:310-315)
    P12     only apply_chat_template's parameters and the template's variables pass
            (renderers/hf.py:829-857)
    P13     response_format and tool_choice are no template input
    P14     the rendered text is encoded with add_special_tokens False for chat and Messages,
            True for Responses (chat_completion/protocol.py:377-386, 728; responses/protocol.py:
            798-805; renderers/params.py:206)
    M1-M7   a Messages request becomes a chat request (entrypoints/anthropic/serving.py:446-914)
    Q1-Q7   a Responses request becomes chat messages, tools and kwargs
            (entrypoints/openai/responses/utils.py:423-694, 726-752; responses/protocol.py:754-829)

A body outside the ported shapes raises ValueError, so a shape the port does not know is never
replayed. A completions prompt has no template: REPLAY tokenizes it as it is.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from .channels import CHAT, MESSAGES, RESPONSES, Body
from .vllm_channels import SANITIZE_KEY

# The content formats vLLM detects in a chat template and logs at start-up
# (renderers/hf.py:746-766): text parts joined into a string, or kept as OpenAI parts.
STRING = "string"
OPENAI = "openai"
CONTENT_FORMATS = (STRING, OPENAI)

# apply_chat_template's parameters (transformers 5.25.1, tokenization_utils_base.py:3044-3061),
# which vLLM's filter passes whatever the template reads (renderers/hf.py:808-826, 846-857).
APPLY_PARAMS = frozenset(
    {
        "add_generation_prompt",
        "chat_template",
        "continue_final_message",
        "conversation",
        "documents",
        "max_length",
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
# What chat_template_kwargs may hold besides template variables: documents, and the sanitizer
# switched on. The renderer sets the template's messages itself.
_NOT_VARIABLES = (APPLY_PARAMS - {"documents", SANITIZE_KEY}) | {"conversations", "messages"}

# Claude Code's attribution header, which vLLM cuts from system text (renderers/chat_utils/
# chat_message.py:575-607; entrypoints/anthropic/serving.py:492-496). The port refuses it.
_BILLING_HEADER = "x-anthropic-billing-header"

_KIND_NAMES: dict[type, str] = {
    str: "a string",
    int: "an integer",
    bool: "true or false",
    dict: "an object",
    list: "a list",
    type(None): "null",
}
_CHAT_MESSAGE_KEYS = {
    "system": ("role", "content", "name"),
    "developer": ("role", "content", "name"),
    "user": ("role", "content", "name"),
    "assistant": ("role", "content", "name", "tool_calls", "reasoning", "reasoning_content"),
    "tool": ("role", "content", "tool_call_id"),
}
_CHAT_FIELDS = (
    "model",
    "messages",
    "tools",
    "tool_choice",
    "chat_template_kwargs",
    "response_format",
    "max_tokens",
    "add_generation_prompt",
    "continue_final_message",
    "add_special_tokens",
    "documents",
)


# --- the shapes the port takes -------------------------------------------------------


def _object(value: Any, where: str, allowed: Iterable[str], required: Iterable[str] = ()) -> Body:
    """`value`, an object with no key outside `allowed` and every key in `required`."""
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    outside = sorted(set(value) - set(allowed))
    if outside:
        raise ValueError(f"{where} holds {', '.join(outside)}, a shape the port does not replay")
    missing = sorted(set(required) - set(value))
    if missing:
        raise ValueError(f"{where} lacks {', '.join(missing)}")
    return value


def _list(value: Any, where: str) -> list[Any]:
    """`value`, a list with at least one item."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{where} must be a list with items")
    return value


def _is(value: Any, kind: type | tuple[type, ...], where: str) -> None:
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if not isinstance(value, kinds) or (isinstance(value, bool) and bool not in kinds):
        raise ValueError(f"{where} must be {' or '.join(_KIND_NAMES[k] for k in kinds)}")


def _text_parts(parts: Any, where: str, kind: str) -> None:
    for index, part in enumerate(_list(parts, where)):
        at = f"{where}[{index}]"
        _object(part, at, ("type", "text"), ("type", "text"))
        if part["type"] != kind:
            raise ValueError(f"{at} is a {part['type']!r} part where the port takes {kind!r}")
        _is(part["text"], str, f"{at}.text")


def _check_kwargs(kwargs: Any, where: str) -> None:
    """chat_template_kwargs: template variables, documents, and the sanitizer switched on."""
    _object(kwargs, where, set(kwargs) - _NOT_VARIABLES if isinstance(kwargs, dict) else ())
    # merge_kwargs drops a null or "auto" value on one merge and keeps it on another
    # (renderers/params.py:41-53, 129-134), so where it ends up depends on the path.
    unset = sorted(key for key, value in kwargs.items() if value is None or value == "auto")
    if unset:
        raise ValueError(f'{where} sets {", ".join(unset)} to null or "auto"')
    if SANITIZE_KEY in kwargs and kwargs[SANITIZE_KEY] is not True:
        raise ValueError(f"{where}.{SANITIZE_KEY} is sent true or not at all")
    if "documents" in kwargs:
        for index, document in enumerate(_list(kwargs["documents"], f"{where}.documents")):
            _is(document, dict, f"{where}.documents[{index}]")


def _check_function(function: Any, where: str) -> None:
    """A tool's function: the fields vLLM's FunctionDefinition knows have their types."""
    _object(function, where, set(function) if isinstance(function, dict) else (), ("name",))
    _is(function["name"], str, f"{where}.name")
    for name, kind in (
        ("description", str),
        ("parameters", dict),
        ("strict", bool),
        ("defer_loading", bool),
    ):
        if name in function:
            _is(function[name], (kind, type(None)), f"{where}.{name}")


def _check_tool_calls(calls: Any, where: str) -> None:
    _is(calls, list, where)
    for index, call in enumerate(calls):
        at = f"{where}[{index}]"
        _object(call, at, ("id", "type", "function"), ("id", "type", "function"))
        _is(call["id"], str, f"{at}.id")
        if call["type"] != "function":
            raise ValueError(f"{at}.type is not function")
        function = _object(call["function"], f"{at}.function", ("name", "arguments"))
        _is(function.get("name"), str, f"{at}.function.name")
        # The request's schema takes the arguments as a JSON string only.
        _is(function.get("arguments"), str, f"{at}.function.arguments")


def _check_chat_message(message: Any, where: str) -> None:
    role = message.get("role") if isinstance(message, dict) else None
    if role not in _CHAT_MESSAGE_KEYS:
        raise ValueError(f"{where}.role must be one of {', '.join(_CHAT_MESSAGE_KEYS)}")
    _object(message, where, _CHAT_MESSAGE_KEYS[role], ("role",))
    if role != "assistant" and "content" not in message:
        raise ValueError(f"{where} lacks content")
    if role == "tool" and "tool_call_id" not in message:
        raise ValueError(f"{where} lacks tool_call_id")
    if "content" in message and not isinstance(message["content"], str):
        _text_parts(message["content"], f"{where}.content", "text")
    for name in ("name", "tool_call_id", "reasoning", "reasoning_content"):
        if name in message:
            _is(message[name], str, f"{where}.{name}")
    if "tool_calls" in message:
        _check_tool_calls(message["tool_calls"], f"{where}.tool_calls")


def _check_chat(body: Any) -> None:
    """A chat completions body inside the port's shapes."""
    _object(body, "the chat body", _CHAT_FIELDS, ("messages",))
    for index, message in enumerate(_list(body["messages"], "messages")):
        _check_chat_message(message, f"messages[{index}]")
    if "tools" in body:
        for index, tool in enumerate(_list(body["tools"], "tools")):
            at = f"tools[{index}]"
            _object(tool, at, set(tool) if isinstance(tool, dict) else (), ("function",))
            if tool.get("type", "function") != "function":
                raise ValueError(f"{at}.type is not function")
            if "defer_loading" in tool:
                _is(tool["defer_loading"], (bool, type(None)), f"{at}.defer_loading")
            _check_function(tool["function"], f"{at}.function")
        # Otherwise tool_choice would become "auto" (protocol.py:1023-1027), which the
        # render server refuses without a tool parser (online_renderer.py:287-298).
        if body.get("tool_choice") != "none":
            raise ValueError('tools go with tool_choice "none"')
    elif body.get("tool_choice", "none") != "none":
        raise ValueError('tool_choice is sent "none" or not at all')
    if "chat_template_kwargs" in body:
        _check_kwargs(body["chat_template_kwargs"], "chat_template_kwargs")
    for name in ("add_generation_prompt", "continue_final_message", "add_special_tokens"):
        if name in body:
            _is(body[name], bool, name)
    if body.get("add_generation_prompt") and body.get("continue_final_message"):
        # vLLM refuses the pair (protocol.py:1088-1098).
        raise ValueError("a request continues the final turn or adds the generation prompt")
    if "response_format" in body:
        _is(body["response_format"], dict, "response_format")
    if "max_tokens" in body:
        _is(body["max_tokens"], int, "max_tokens")
    if body.get("documents") is not None:
        # The body's own documents map strings to strings (protocol.py:387-396).
        for index, document in enumerate(_list(body["documents"], "documents")):
            _is(document, dict, f"documents[{index}]")
            for key, value in document.items():
                _is(value, str, f"documents[{index}].{key}")


def _check_billing_header(texts: Iterable[str], where: str) -> None:
    if any(text.startswith(_BILLING_HEADER) for text in texts):
        raise ValueError(f"{where} starts with {_BILLING_HEADER}, which vLLM cuts")


def _check_messages_block(block: Any, role: str, where: str) -> None:
    kind = block.get("type") if isinstance(block, dict) else None
    if kind == "text":
        _object(block, where, ("type", "text"), ("type", "text"))
        _is(block["text"], str, f"{where}.text")
    elif kind == "thinking" and role == "assistant":
        _object(block, where, ("type", "thinking", "signature"), ("type", "thinking"))
        _is(block["thinking"], str, f"{where}.thinking")
    elif kind == "tool_use" and role == "assistant":
        keys = ("type", "id", "name", "input")
        _object(block, where, keys, keys)
        _is(block["name"], str, f"{where}.name")
        _is(block["input"], dict, f"{where}.input")
        # A tool_use without an id gets one made from the clock (serving.py:635).
        if not isinstance(block["id"], str) or not block["id"]:
            raise ValueError(f"{where}.id must be a string with characters")
    elif kind == "tool_result" and role == "user":
        _object(block, where, ("type", "tool_use_id", "content"), ("type", "tool_use_id"))
        _is(block["tool_use_id"], str, f"{where}.tool_use_id")
        if not isinstance(block.get("content", ""), str):
            _text_parts(block["content"], f"{where}.content", "text")
    else:
        raise ValueError(f"{where} is a {kind!r} block, which the port refuses from the {role}")


def _check_messages(body: Any) -> None:
    """A Messages body inside the port's shapes."""
    fields = ("model", "messages", "system", "max_tokens", "tools", "tool_choice")
    _object(body, "the Messages body", (*fields, "chat_template_kwargs"), ("model", "messages"))
    _is(body.get("max_tokens"), int, "max_tokens")
    if body["max_tokens"] < 1:
        raise ValueError("max_tokens must be at least 1")
    system = body.get("system")
    if isinstance(system, str):
        _check_billing_header([system], "system")
    elif system is not None:
        _text_parts(system, "system", "text")
        _check_billing_header((block["text"] for block in system), "system")
    for index, message in enumerate(_list(body["messages"], "messages")):
        at = f"messages[{index}]"
        _object(message, at, ("role", "content"), ("role", "content"))
        role = message["role"]
        # vLLM can merge an inline system turn into the leading one (serving.py:499-511,
        # 544-550); no seamcheck body has one, so the port refuses it.
        if role not in ("user", "assistant"):
            raise ValueError(f"{at}.role is {role!r}, not user or assistant")
        if not isinstance(message["content"], str):
            for number, block in enumerate(_list(message["content"], f"{at}.content")):
                _check_messages_block(block, role, f"{at}.content[{number}]")
    if "tools" in body:
        for index, tool in enumerate(_list(body["tools"], "tools")):
            at = f"tools[{index}]"
            keys = ("name", "description", "input_schema", "type", "strict", "defer_loading")
            _object(tool, at, keys, ("name", "input_schema"))
            _is(tool["name"], str, f"{at}.name")
            _is(tool["input_schema"], dict, f"{at}.input_schema")
            if tool.get("type") not in ("custom", None):
                raise ValueError(f"{at}.type is not custom")
            for name, kind in (("description", str), ("strict", bool), ("defer_loading", bool)):
                if name in tool:
                    _is(tool[name], (kind, type(None)), f"{at}.{name}")
        # Without one, tool_choice would become "auto" (serving.py:912-913).
        if body.get("tool_choice") != {"type": "none"}:
            raise ValueError('tools go with tool_choice {"type": "none"}')
    elif body.get("tool_choice", {"type": "none"}) != {"type": "none"}:
        raise ValueError('tool_choice is sent {"type": "none"} or not at all')
    if "chat_template_kwargs" in body:
        _check_kwargs(body["chat_template_kwargs"], "chat_template_kwargs")


def _check_response_item(item: Any, where: str) -> None:
    kind = item.get("type") if isinstance(item, dict) else None
    if kind == "message":
        _object(item, where, ("type", "role", "content"), ("type", "role", "content"))
        role = item["role"]
        if role not in ("user", "system", "assistant"):
            raise ValueError(f"{where}.role must be user, system or assistant")
        if not isinstance(item["content"], str):
            part = "output_text" if role == "assistant" else "input_text"
            _text_parts(item["content"], f"{where}.content", part)
    elif kind in ("function_call", "function_call_output"):
        keys = (
            ("type", "call_id", "name", "arguments")
            if kind == "function_call"
            else ("type", "call_id", "output")
        )
        _object(item, where, keys, keys)
        for name in keys[1:]:
            _is(item[name], str, f"{where}.{name}")
    elif kind == "reasoning":
        # No encrypted_content, which vLLM refuses (utils.py:570-574), and no status, which
        # can ask for the final turn to be continued (utils.py:376-420).
        keys = ("type", "id", "summary", "content")
        _object(item, where, keys, keys)
        _is(item["id"], str, f"{where}.id")
        _is(item["summary"], list, f"{where}.summary")
        for index, part in enumerate(_list(item["content"], f"{where}.content")):
            at = f"{where}.content[{index}]"
            _object(part, at, ("type", "text"), ("type", "text"))
            if part["type"] != "reasoning_text":
                raise ValueError(f"{at} is not a reasoning_text part")
            _is(part["text"], str, f"{at}.text")
    else:
        raise ValueError(f"{where} is an item of type {kind!r}, which the port refuses")


def _check_responses(body: Any) -> None:
    """A Responses body inside the port's shapes."""
    fields = ("model", "input", "instructions", "tools", "chat_template_kwargs")
    _object(body, "the Responses body", fields, ("input",))
    if "instructions" in body:
        _is(body["instructions"], str, "instructions")
    if not isinstance(body["input"], str):
        for index, item in enumerate(_list(body["input"], "input")):
            _check_response_item(item, f"input[{index}]")
    if "tools" in body:
        for index, tool in enumerate(_list(body["tools"], "tools")):
            at = f"tools[{index}]"
            keys = ("type", "name", "description", "parameters", "strict")
            _object(tool, at, keys, ("type", "name"))
            if tool["type"] != "function":
                raise ValueError(f"{at} is not a function tool")
            _check_function({k: v for k, v in tool.items() if k != "type"}, at)
    if "chat_template_kwargs" in body:
        _check_kwargs(body["chat_template_kwargs"], "chat_template_kwargs")


# --- the conversion -------------------------------------------------------------------


@dataclass(frozen=True)
class Template:
    """What the port needs to know of the server's chat template."""

    variables: frozenset[str]  # the variables it reads, as jinja2 finds them undeclared
    developer_role: bool  # whether it spells the role "developer" (supports_developer_role)
    content_format: str = STRING  # the content format the server detected and logged

    def __post_init__(self) -> None:
        object.__setattr__(self, "variables", frozenset(self.variables))
        if self.content_format not in CONTENT_FORMATS:
            raise ValueError(f"unknown content format {self.content_format!r}")


class Converted(NamedTuple):
    """apply_chat_template's arguments for one request, as vLLM passes them with tokenize=False."""

    conversation: list[Body]
    tools: list[Body] | None
    kwargs: Body  # every other argument, after vLLM's filter (P12)
    add_special_tokens: bool  # whether the rendered text is encoded with special tokens (P14)


class _Request(NamedTuple):
    """A chat-shaped request as vLLM holds it before rendering."""

    messages: list[Body]
    tools: list[Body] | None  # dumped (P11)
    template_kwargs: Body  # the request's chat_template_kwargs under its flags (P10)
    add_special_tokens: bool


def supports_developer_role(chat_template: str) -> bool:
    """Whether vLLM hands `chat_template` developer turns as they are (renderers/hf.py:625-627)."""
    return '"developer"' in chat_template or "'developer'" in chat_template


def _merge(defaults: Mapping[str, Any], overrides: Mapping[str, Any]) -> Body:
    """merge_kwargs (renderers/params.py:41-53): the overrides win, but not with None or "auto"."""
    kept = {k: v for k, v in overrides.items() if v is not None and v != "auto"}
    return {**defaults, **kept}


def _chat_tool(tool: Body) -> Body:
    """P11: a chat tool as vLLM dumps it: fields in model order, unknown keys dropped,
    description and parameters kept when None, strict and defer_loading dropped then; the
    tool's defer_loading is copied into a function without one."""
    function = tool["function"]
    outer = tool.get("defer_loading")
    inner = function.get("defer_loading")
    if inner is None:
        inner = outer
    dumped: Body = {
        "name": function["name"],
        "description": function.get("description"),
        "parameters": function.get("parameters"),
    }
    if function.get("strict") is not None:
        dumped["strict"] = function["strict"]
    if inner is not None:
        dumped["defer_loading"] = inner
    out: Body = {"type": "function", "function": dumped}
    if outer is not None:
        out["defer_loading"] = outer
    return out


def _chat_request(body: Body) -> _Request:
    """A chat body as vLLM's ChatCompletionRequest holds it: P1, the dumped tools and P10's
    flags (protocol.py:673-713)."""
    messages: list[Body] = body["messages"]
    for message in messages:
        reasoning_content = message.pop("reasoning_content", None)
        if reasoning_content is not None and message.get("reasoning") is None:
            message["reasoning"] = reasoning_content
    flags = {
        "add_generation_prompt": body.get("add_generation_prompt", True),
        "continue_final_message": body.get("continue_final_message", False),
        "documents": body.get("documents"),
        "reasoning_effort": None,
    }
    tools = body.get("tools")
    return _Request(
        messages,
        None if tools is None else [_chat_tool(tool) for tool in tools],
        _merge(body.get("chat_template_kwargs") or {}, flags),
        body.get("add_special_tokens", False),
    )


def _messages_tool(tool: Body) -> Body:
    """M6: an Anthropic tool as a chat tool (serving.py:884-914); an input_schema without a
    type gets "type": "object" last (anthropic/protocol.py:159-166)."""
    schema = tool["input_schema"]
    if "type" not in schema:
        schema["type"] = "object"
    function = {
        "name": tool["name"],
        "description": tool.get("description"),
        "parameters": schema,
        "strict": tool.get("strict"),
        "defer_loading": tool.get("defer_loading"),
    }
    return _chat_tool({"type": "function", "function": function})


def _tool_result(block: Body) -> Body:
    """M5: a user's tool_result as a tool turn, its text items joined with "\\n"
    (serving.py:661-706)."""
    content = block.get("content")
    if isinstance(content, list):
        content = "\n".join(item["text"] for item in content)
    return {"role": "tool", "tool_call_id": block["tool_use_id"], "content": content or ""}


def _messages_turn(message: Body, messages: list[Body]) -> Body:
    """M2-M5: one Messages turn as a chat turn; a tool result goes to `messages` at once
    (serving.py:552-642)."""
    turn: Body = {"role": message["role"]}
    if isinstance(message["content"], str):
        turn["content"] = message["content"]
        return turn
    parts: list[Body] = []
    calls: list[Body] = []
    reasoning: list[str] = []
    for block in message["content"]:
        kind = block["type"]
        if kind == "text" and block["text"]:
            parts.append({"type": "text", "text": block["text"]})
        elif kind == "thinking":
            reasoning.append(block["thinking"])
        elif kind == "tool_use":
            arguments = json.dumps(block["input"])  # json.dumps' defaults, as vLLM's
            function = {"name": block["name"], "arguments": arguments}
            calls.append({"id": block["id"], "type": "function", "function": function})
        elif kind == "tool_result":
            messages.append(_tool_result(block))
    if reasoning:
        turn["reasoning"] = "".join(reasoning)
    if calls:
        turn["tool_calls"] = calls
    if parts:
        turn["content"] = parts[0]["text"] if len(parts) == 1 else parts
    return turn


def _messages_chat(body: Body) -> Body:
    """M1-M7: the chat completions body vLLM makes of a Messages body (serving.py:446-473,
    476-511, 530-560, 720-749, 810-914)."""
    messages: list[Body] = []
    system = body.get("system") or []
    texts = [system] if isinstance(system, str) else [b["text"] for b in system if b["text"]]
    if texts:
        messages.append({"role": "system", "content": "".join(texts)})
    for message in body["messages"]:
        turn = _messages_turn(message, messages)
        if turn["role"] == "assistant" or "content" in turn:
            messages.append(turn)
    chat: Body = {"model": body["model"], "messages": messages, "max_tokens": body["max_tokens"]}
    if "tools" in body:
        chat["tools"] = [_messages_tool(tool) for tool in body["tools"]]
        chat["tool_choice"] = "none"
    if body.get("chat_template_kwargs") is not None:
        chat["chat_template_kwargs"] = body["chat_template_kwargs"]
    return chat


def _response_item(item: Body, previous: Body | None) -> Body | None:
    """Q3-Q4: one Responses input item as a chat turn, or None where it joined `previous`, an
    assistant turn (utils.py:493-694)."""
    assistant = previous if previous is not None and previous["role"] == "assistant" else None
    kind = item["type"]
    if kind == "function_call":
        function = {"name": item["name"], "arguments": item["arguments"]}
        call = {"id": item["call_id"], "function": function, "type": "function"}
        if assistant is None:
            return {"role": "assistant", "tool_calls": [call]}
        assistant.setdefault("tool_calls", []).append(call)
        return None
    if kind == "reasoning":
        text = item["content"][0]["text"]
        if assistant is None or assistant.get("reasoning") is not None:
            return {"role": "assistant", "reasoning": text}
        assistant["reasoning"] = text
        return None
    if kind == "function_call_output":
        return {"role": "tool", "content": item["output"], "tool_call_id": item["call_id"]}
    if item["role"] != "assistant":
        return item  # a user or system message item goes on as it is (utils.py:688-689)
    content = item["content"]
    text = content if isinstance(content, str) else content[0]["text"]
    if assistant is None or assistant.get("content") is not None:
        return {"role": "assistant", "content": text}
    assistant["content"] = text
    return None


def _responses_messages(body: Body) -> list[Body]:
    """Q1-Q4: a Responses body's chat messages (utils.py:423-490). An item joins only the
    last converted item, never the instructions."""
    messages: list[Body] = []
    if body.get("instructions"):
        messages.append({"role": "system", "content": body["instructions"]})
    if isinstance(body["input"], str):
        return [*messages, {"role": "user", "content": body["input"]}]
    converted: list[Body] = []
    for item in body["input"]:
        turn = _response_item(item, converted[-1] if converted else None)
        if turn is not None:
            converted.append(turn)
    return [*messages, *converted]


def _responses_tool(tool: Body) -> Body:
    """Q6: a flat function tool without its type, validated as a chat tool's function
    (utils.py:726-752; vllm/tool_parsers/utils.py:314-321)."""
    function = {k: v for k, v in tool.items() if k != "type"}
    return _chat_tool({"type": "function", "function": function})


def _responses_request(body: Body) -> _Request:
    """Q1-Q6: a Responses body as vLLM renders it (protocol.py:754-805; online_renderer.py:
    390-429). No seamcheck input continues a final turn (utils.py:376-420)."""
    flags = {
        "add_generation_prompt": True,
        "continue_final_message": False,
        "reasoning_effort": None,
    }
    tools = body.get("tools")
    return _Request(
        _responses_messages(body),
        None if tools is None else [_responses_tool(tool) for tool in tools],
        _merge(body.get("chat_template_kwargs") or {}, flags),
        True,
    )


def _parse_message(message: Body, content_format: str) -> Body:
    """P2-P7: one message as vLLM's parser gives it (chat_message.py:381-421, 610-708). An
    empty text part is dropped from a joined string but stays a part (403-404)."""
    role = message["role"]
    content = message.get("content")
    if content is None:
        texts: list[str] = []
    elif isinstance(content, str):
        texts = [content]
    else:
        texts = [part["text"] for part in content]
    if role == "system":
        _check_billing_header(texts, "system text")
    parsed: Body = {"role": role}
    if content_format == OPENAI:
        parsed["content"] = [{"type": "text", "text": text} for text in texts]
    else:
        parsed["content"] = "\n".join(text for text in texts if text)
    if role == "assistant":
        if message.get("tool_calls") is not None:
            parsed["tool_calls"] = list(message["tool_calls"])
        if message.get("reasoning") is not None:
            parsed["reasoning"] = message["reasoning"]
            parsed["reasoning_content"] = message["reasoning"]
    elif role == "tool":
        if "tool_call_id" in message:
            parsed["tool_call_id"] = message["tool_call_id"]
        if isinstance(parsed["content"], list):
            parsed["content"] = "\n".join(part["text"] for part in parsed["content"])
    if isinstance(message.get("name"), str):
        parsed["name"] = message["name"]
    if role == "developer":
        parsed["tools"] = message.get("tools")
    return parsed


def _parse_arguments(function: Body) -> None:
    """P8 for one tool call: its arguments as the object a template expects, set in place."""
    parsed = function.get("arguments")
    if isinstance(parsed, str) and parsed:
        try:
            parsed = json.loads(parsed)
        except json.JSONDecodeError:
            parsed = None
    function["arguments"] = parsed if isinstance(parsed, dict) else {}


def _developer_as_system(conversation: list[Body]) -> list[Body]:
    """P9: developer turns become system turns without their tools (renderers/hf.py:630-642)."""
    out: list[Body] = []
    for message in conversation:
        if message["role"] == "developer":
            message = {**message, "role": "system"}
            message.pop("tools", None)
        out.append(message)
    return out


def _system_first(conversation: list[Body]) -> list[Body]:
    """P9: the system turns merged at the front, joined by a blank line, where one is not
    first (renderers/hf.py:645-682)."""
    contents: list[str] = []
    others: list[Body] = []
    needed = False
    for index, message in enumerate(conversation):
        if message["role"] != "system":
            others.append(message)
            continue
        needed = needed or index > 0
        content = message.get("content", "")
        if isinstance(content, list):
            content = "\n".join(part["text"] for part in content)
        if content:
            contents.append(content)
    if not needed:
        return conversation
    return [{"role": "system", "content": "\n\n".join(contents)}, *others]


def _render_inputs(request: _Request, template: Template, server_kwargs: Body) -> Converted:
    """P2-P13, the tail every chat-shaped API shares: the parsed conversation and the filtered
    kwargs (online_renderer.py:874-897; renderers/hf.py:1245-1293, 894-946)."""
    conversation = [_parse_message(m, template.content_format) for m in request.messages]
    for message in conversation:  # P8 (chat_message.py:711-783)
        if message["role"] == "assistant" and "tool_calls" in message:
            if not message["tool_calls"]:
                del message["tool_calls"]
            for call in message.get("tool_calls", []):
                _parse_arguments(call["function"])
    if not template.developer_role and any(m["role"] == "developer" for m in conversation):
        conversation = _system_first(_developer_as_system(conversation))
    # Responses merges its kwargs under the server's twice over (online_renderer.py:237-248,
    # 419-429): without the null and "auto" values the port refuses, to the same result.
    defaults = _merge(server_kwargs, {"tools": request.tools, "tokenize": False})
    merged = _merge(_merge(defaults, request.template_kwargs), {"return_dict": False})
    tools = merged.pop("tools", None)
    del merged["tokenize"]  # vLLM renders text, then encodes it (P14)
    accepted = APPLY_PARAMS | template.variables
    kwargs = {k: v for k, v in merged.items() if k in accepted}
    return Converted(conversation, tools, kwargs, request.add_special_tokens)


def convert(
    endpoint: str,
    body: Body,
    template: Template,
    server_kwargs: Mapping[str, Any] | None = None,
) -> Converted:
    """apply_chat_template's arguments for a render request to `endpoint`, as vLLM builds them.

    `body` is the request as sent (vllm_channels.finish_render) and `server_kwargs` the
    server's --default-chat-template-kwargs. Every part is a copy. Raises ValueError for an
    endpoint without a template and for a body or server kwargs outside the ported shapes.
    """
    if endpoint not in (CHAT, MESSAGES, RESPONSES):
        raise ValueError(f"{endpoint} has no chat template to replay")
    server = copy.deepcopy(dict(server_kwargs or {}))
    if server:
        _check_kwargs(server, "the server's chat_template_kwargs")
    body = copy.deepcopy(body)
    if endpoint == RESPONSES:
        _check_responses(body)
        request = _responses_request(body)
    else:
        if endpoint == MESSAGES:
            _check_messages(body)
            body = _messages_chat(body)
        _check_chat(body)
        request = _chat_request(body)
    return _render_inputs(request, template, server)


def _chat_turn(message: Body) -> Body:
    """A Responses message item as a chat message: no item type, text parts for its parts."""
    turn = {k: v for k, v in message.items() if k != "type"}
    if isinstance(turn.get("content"), list):
        turn["content"] = [{"type": "text", "text": part["text"]} for part in turn["content"]]
    return turn


def chat_request(endpoint: str, body: Body) -> Body:
    """The chat completions body the port makes of a Messages or Responses body, for the triage
    aid to send the chat render route. Raises ValueError for another endpoint and for a body
    outside the ported shapes."""
    body = copy.deepcopy(body)
    if endpoint == MESSAGES:
        _check_messages(body)
        return _messages_chat(body)
    if endpoint != RESPONSES:
        raise ValueError(f"the port makes no chat body of a {endpoint} body")
    _check_responses(body)
    chat: Body = {"model": body["model"]} if "model" in body else {}
    chat["messages"] = [_chat_turn(m) for m in _responses_messages(body)]
    if "tools" in body:
        chat["tools"] = [_responses_tool(tool) for tool in body["tools"]]
        chat["tool_choice"] = "none"
    if body.get("chat_template_kwargs") is not None:
        chat["chat_template_kwargs"] = body["chat_template_kwargs"]
    chat["add_special_tokens"] = True  # as Responses encodes (P14)
    return chat


def helper_args(converted: Converted) -> tuple[Body, bool]:
    """The helper's render_library body and prefill flag for a converted request.

    The body holds the conversation, the tools, and in chat_template_kwargs the template
    variables and the documents: render_library refuses kwargs that name apply_chat_template's
    own parameters. prefill is continue_final_message, the generation prompt its opposite. The
    sanitizer and return_dict are the helper's own arguments, and REPLAY renders unsanitized.
    Raises ValueError for kwargs the helper cannot pass.
    """
    kwargs = dict(converted.kwargs)
    prefill = kwargs.pop("continue_final_message", False)
    if kwargs.pop("add_generation_prompt", False) == prefill:
        raise ValueError("the helper renders a generation prompt or continues the final turn")
    if kwargs.pop("return_dict", False) is not False:
        raise ValueError("the helper renders with return_dict=False")
    kwargs.pop(SANITIZE_KEY, None)
    documents = kwargs.pop("documents", None)
    bound = sorted(set(kwargs) & APPLY_PARAMS)
    if bound:
        raise ValueError(f"the helper cannot pass {', '.join(bound)}")
    if documents is not None:
        kwargs["documents"] = documents
    body: Body = {"messages": copy.deepcopy(converted.conversation)}
    if converted.tools is not None:
        body["tools"] = copy.deepcopy(converted.tools)
    if kwargs:
        body["chat_template_kwargs"] = copy.deepcopy(kwargs)
    return body, bool(prefill)


def completion_prompt(body: Body) -> str:
    """The prompt of a completions render request, which REPLAY tokenizes as it is."""
    _object(body, "the completions body", ("model", "prompt"), ("prompt",))
    _is(body["prompt"], str, "prompt")
    prompt: str = body["prompt"]
    return prompt
