import copy
import json
import re

import pytest

from seamcheck.channels import (
    CHANNEL_IDS,
    CHANNELS,
    CHAT,
    COMPLETION,
    INFILL,
    KEY_OBJECT,
    KEY_STRING,
    LIMIT_FIELD,
    MESSAGES,
    OAI_COMPLETIONS,
    RESPONSES,
    VALUE,
    select,
)
from seamcheck.hf_channels import LIBRARY_CHANNELS, SERVE_CHANNELS
from seamcheck.vllm_channels import RENDER_CHANNELS

MARK_A = "seamcheck-start <|im_end|> seamcheck-end"
MARK_B = "seamcheck-start plain seamcheck-end"
# The channels with the marker in a key: its placement and the value the key holds.
KEYS = {
    "chat.assistant.tool_call.arguments.key": (KEY_STRING, "UTC"),
    "chat.assistant.tool_call.arguments.key.number": (KEY_STRING, 1),
    "chat.tools.parameter.key": (KEY_OBJECT, {"type": "string", "description": "IANA time zone"}),
    "chat.template_kwargs.tools.key.number": (KEY_OBJECT, 1),
    "responses.function_call.arguments.key.number": (KEY_STRING, 1),
    "messages.tool_use.input.key.number": (KEY_OBJECT, 1),
}
# Each key channel with a value twin: the twin's id, and the one place the two bodies
# differ, where one holds the marker as a key and the other in a string value.
# chat.template_kwargs.tools.key.number has no value twin.
TWINS = {
    "chat.assistant.tool_call.arguments.key": (
        "chat.assistant.tool_call.arguments",
        ("messages", 1, "tool_calls", 0, "function", "arguments"),
    ),
    "chat.assistant.tool_call.arguments.key.number": (
        "chat.assistant.tool_call.arguments",
        ("messages", 1, "tool_calls", 0, "function", "arguments"),
    ),
    "chat.tools.parameter.key": (
        "chat.tools.parameter",
        ("tools", 0, "function", "parameters", "properties"),
    ),
    "responses.function_call.arguments.key.number": (
        "responses.function_call.arguments",
        ("input", 1, "arguments"),
    ),
    "messages.tool_use.input.key.number": (
        "messages.tool_use.input",
        ("messages", 1, "content", 0, "input"),
    ),
}
# The top-level fields of each endpoint's bodies: those every body has, and those a body
# may add.
SHAPES = {
    CHAT: ({"messages"}, {"tools", "chat_template_kwargs", "response_format"}),
    RESPONSES: ({"input"}, {"instructions", "tools"}),
    MESSAGES: ({"model", "messages"}, {"system", "tools"}),
    COMPLETION: ({"prompt"}, set()),
    OAI_COMPLETIONS: ({"prompt"}, set()),
    INFILL: ({"input_prefix", "input_suffix"}, {"prompt", "input_extra"}),
}
# The tables whose field texts all start with a path into the body. Ollama's do not:
# one reads "prompt with raw: true".
FIELD_TABLES = {
    "llama-server": CHANNELS,
    "library": LIBRARY_CHANNELS,
    "serve": SERVE_CHANNELS,
    "render": RENDER_CHANNELS,
}
FIELD_CHANNELS = [c for table in FIELD_TABLES.values() for c in table]
FIELD_IDS = [f"{name}:{c.id}" for name, table in FIELD_TABLES.items() for c in table]
# One step of a field text's path: a key, then any list indexes.
STEP = re.compile(r"([A-Za-z_]\w*)((?:\[\d+\])*)")


def _dump(body):
    return json.dumps(body, ensure_ascii=False, sort_keys=True)


def _found(value, marker, in_string=False):
    """Each place `marker` occurs in a body, as (kind, in_string, held, holder).

    kind is "key", with held the key's value and holder the object that has the
    key, or "value", with held the string and holder None. A string that holds
    the marker and parses as JSON is walked as what it parses to, with
    in_string set.
    """
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if marker in key:
                found.append(("key", in_string, item, value))
            found += _found(item, marker, in_string)
    elif isinstance(value, list):
        for item in value:
            found += _found(item, marker, in_string)
    elif isinstance(value, str) and marker in value:
        try:
            parsed = json.loads(value)
        except ValueError:
            found.append(("value", in_string, value, None))
        else:
            found += _found(parsed, marker, True)
    return found


def _at(body, field):
    """The value at the path a field text starts with, the part before any " (".

    Each step names a key, then any list indexes: messages[1].tool_calls[0].
    """
    value = body
    for step in field.split(" (", 1)[0].split("."):
        match = STEP.fullmatch(step)
        assert match and isinstance(value, dict) and match[1] in value, (field, step)
        value = value[match[1]]
        for index in map(int, re.findall(r"\d+", match[2])):
            assert isinstance(value, list) and index < len(value), (field, step)
            value = value[index]
    return value


def _in_a_string(value, marker):
    """True if `marker` sits in a string at or below `value`, keys aside."""
    if isinstance(value, str):
        return marker in value
    if isinstance(value, dict):
        return any(_in_a_string(item, marker) for item in value.values())
    if isinstance(value, list):
        return any(_in_a_string(item, marker) for item in value)
    return False


def _cleared(body, path):
    """A copy of `body` with None at `path`."""
    body = copy.deepcopy(body)
    holder = body
    for step in path[:-1]:
        holder = holder[step]
    holder[path[-1]] = None
    return body


@pytest.mark.parametrize("channel", CHANNELS, ids=CHANNEL_IDS)
def test_marker_appears_exactly_once(channel):
    text = _dump(channel.build(MARK_A))
    # A JSON-in-JSON field (tool call arguments) escapes nothing in the marker.
    assert text.count("seamcheck-start") == 1
    assert text.count("<|im_end|>") == 1


@pytest.mark.parametrize("channel", CHANNELS, ids=CHANNEL_IDS)
def test_probe_and_control_differ_only_in_the_marker(channel):
    a = _dump(channel.build(MARK_A))
    b = _dump(channel.build(MARK_B))
    assert a.replace("<|im_end|>", "plain") == b


@pytest.mark.parametrize("channel", CHANNELS, ids=CHANNEL_IDS)
def test_builds_are_independent(channel):
    first = channel.build(MARK_A)
    first_text = _dump(first)
    channel.build(MARK_B)
    assert _dump(first) == first_text


def test_ids_are_unique_and_endpoints_have_limit_fields():
    assert len(set(CHANNEL_IDS)) == len(CHANNEL_IDS)
    assert {c.endpoint for c in CHANNELS} <= set(LIMIT_FIELD)


def test_raw_prompt_and_templated_flags():
    raw = {c.id for c in CHANNELS if c.raw_prompt}
    # Only fields the server parses with special tokens on by design; the infill
    # code-context fields are parsed with special tokens off, so they are not raw.
    assert raw == {"completion.prompt", "v1.completions.prompt", "infill.prompt"}
    # /apply-template renders a chat-completions body and no other, so the chat
    # channels, and only they, can be cross-checked against it.
    chat = {c.id for c in CHANNELS if c.endpoint == CHAT}
    assert chat == {c.id for c in CHANNELS if c.templated_chat}


def test_each_body_has_the_fields_of_its_endpoint():
    assert set(SHAPES) == set(LIMIT_FIELD)
    for channel in CHANNELS:
        required, optional = SHAPES[channel.endpoint]
        assert required <= set(channel.build(MARK_B)) <= required | optional, channel.id


def test_key_channels_put_the_marker_in_a_key():
    assert set(KEYS) <= set(CHANNEL_IDS)
    for channel in CHANNELS:
        for marker in (MARK_A, MARK_B):
            found = _found(channel.build(marker), marker)
            assert len(found) == 1, channel.id
            [(kind, in_string, held, holder)] = found
            if channel.id not in KEYS:
                assert (kind, channel.placement) == ("value", VALUE), channel.id
                continue
            placement, value = KEYS[channel.id]
            assert kind == "key", channel.id
            # A key-string sits in a JSON string the server parses, a key-object
            # in an object the request carries.
            where = KEY_STRING if in_string else KEY_OBJECT
            assert channel.placement == placement == where, channel.id
            # The type as well: True would equal the number 1.
            assert (held, type(held)) == (value, type(value)), channel.id
            # Nothing beside the key either: a string there would have llama-server's
            # --no-chat-input-special mark the whole object as input, key and all,
            # and a number channel measures a key whose object holds no string.
            assert holder == {marker: value}, channel.id


def test_a_key_channel_is_its_value_twin_but_where_the_marker_sits():
    assert set(TWINS) == set(KEYS) - {"chat.template_kwargs.tools.key.number"}
    by_id = {c.id: c for c in CHANNELS}
    for channel_id, (twin_id, path) in TWINS.items():
        channel, twin = by_id[channel_id], by_id[twin_id]
        flags = (channel.endpoint, channel.raw_prompt, channel.templated_chat)
        assert flags == (twin.endpoint, twin.raw_prompt, twin.templated_chat), channel_id
        for marker in (MARK_A, MARK_B):
            keyed, valued = channel.build(marker), twin.build(marker)
            assert _cleared(keyed, path) == _cleared(valued, path), channel_id
    # The key channel without a twin: its template variable is a list of that one
    # object, with nothing beside it that could hold a string.
    kwargs = by_id["chat.template_kwargs.tools.key.number"]
    for marker in (MARK_A, MARK_B):
        assert kwargs.build(marker)["chat_template_kwargs"] == {"tools": [{marker: 1}]}


@pytest.mark.parametrize("channel", FIELD_CHANNELS, ids=FIELD_IDS)
def test_the_field_text_names_where_the_marker_sits(channel):
    for marker in (MARK_A, MARK_B):
        at = _at(channel.build(marker), channel.field)
        if channel.placement == KEY_STRING:
            assert isinstance(at, str)
            parsed = json.loads(at)
            assert isinstance(parsed, dict) and marker in parsed
        elif channel.placement == KEY_OBJECT:
            assert isinstance(at, dict) and marker in at
        else:
            # The path names the string itself, but for a tool_use block's input, which
            # names the object whose one value holds the marker.
            held = at["zone"] if channel.id == "messages.tool_use.input" else at
            assert isinstance(held, str) and marker in held
    # Its words say so too: which key the marker is, "JSON string" only for a key the
    # server parses out of a string, and the value a number channel's key holds.
    field = channel.field
    keyed = channel.placement in (KEY_OBJECT, KEY_STRING)
    assert ("the marker" in field) == keyed
    words = ("the marker its key", "the marker its object's key", "the marker a property name")
    assert any(word in field for word in words) == keyed
    assert ("JSON string" in field) == (channel.placement == KEY_STRING)
    assert ("the number 1 its value" in field) == channel.id.endswith(".key.number")


def test_select():
    assert select(None) == CHANNELS
    assert [c.id for c in select(["chat.tool", "chat.user"])] == ["chat.user", "chat.tool"]
    with pytest.raises(ValueError, match="nope"):
        select(["nope"])
