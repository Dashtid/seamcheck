import dataclasses
import json
from collections import Counter

import pytest

from seamcheck.channels import (
    ASK,
    CHANNEL_IDS,
    CHANNELS,
    CHAT,
    COMPLETION,
    INFILL,
    KEY_OBJECT,
    KEY_STRING,
    KWARG,
    MESSAGES,
    OAI_COMPLETIONS,
    PLACEMENTS,
    RESPONSES,
    VALUE,
    Channel,
    _args_json_key,
    select,
)
from seamcheck.gate import _CHANNEL_ID
from seamcheck.gguf import SpecialToken
from seamcheck.hf_channels import (
    HF_CHANNEL_IDS,
    LIBRARY_CHANNEL_IDS,
    LIBRARY_CHANNELS,
    NOT_SERVED,
    SERVE_CHANNEL_IDS,
    SERVE_CHANNELS,
    SERVE_LIMIT_FIELD,
    LibraryArgs,
    finish_serve,
    library_args,
    library_channels,
)
from seamcheck.markers import check_sendable, forbidden_strings

MARK_A = "seamcheck-start <|im_end|> seamcheck-end"
MARK_B = "seamcheck-start plain seamcheck-end"
# transformers' sanitizer markers, U+F0000 and U+F0001: no body may hold one.
SANITIZER_MARKERS = ("\U000f0000", "\U000f0001")
NEW_IDS = {
    "chat.assistant.tool_call.arguments.dict",
    "kwargs.xml_tools.description",
    "kwargs.python_tools.description",
    "responses.function_call.arguments.key",
}
KWARG_IDS = ("kwargs.xml_tools.description", "kwargs.python_tools.description")
# The top-level fields transformers serve 5.25.1 takes on each endpoint, as far as
# these bodies use them: its OpenAI param types and its own. Any other gets a 422.
SERVE_FIELDS = {
    CHAT: {
        "messages",
        "tools",
        "chat_template_kwargs",
        "response_format",
        "max_tokens",
        "temperature",
        "stream",
    },
    RESPONSES: {"input", "instructions", "tools", "max_output_tokens", "temperature", "stream"},
    OAI_COMPLETIONS: {"prompt", "max_tokens", "temperature", "stream"},
}
TEMPLATE_VARIABLES = {"messages", "tools", "add_generation_prompt", "xml_tools", "python_tools"}

BOTH = [("library", c) for c in LIBRARY_CHANNELS] + [("serve", c) for c in SERVE_CHANNELS]
BOTH_IDS = [f"{table}:{c.id}" for table, c in BOTH]


def _dump(body):
    return json.dumps(body, ensure_ascii=False, sort_keys=True)


def _by_id(table, channel_id):
    return select([channel_id], table)[0]


def _sent(table, channel, marker):
    """What leaves seamcheck for a channel: serve's finished body, or the library's arguments."""
    body = channel.build(marker)
    if table == "serve":
        return finish_serve(channel.endpoint, body)
    return library_args(body)._asdict()


def _occurrences(value, marker, path=()):
    """Each place `marker` occurs in a body, as (kind, path, text) with kind key or value."""
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if marker in key:
                found.append(("key", (*path, key), key))
            found += _occurrences(item, marker, (*path, key))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            found += _occurrences(item, marker, (*path, i))
    elif isinstance(value, str) and marker in value:
        found.append(("value", path, value))
    return found


def _placement(body, marker):
    """Where the marker sits, read from the body alone."""
    [(kind, path, text)] = _occurrences(body, marker)
    if kind == "key":
        return KEY_OBJECT
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict) and marker in parsed:
        return KEY_STRING
    if path[0] == "chat_template_kwargs" and path[1] != "documents":
        return KWARG
    return VALUE


def _keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


@pytest.mark.parametrize("table, channel", BOTH, ids=BOTH_IDS)
def test_marker_once_and_nothing_forbidden(table, channel):
    held_back = [SpecialToken(7, "<|image_pad|>", "SPECIAL")]  # a media placeholder
    forbidden = forbidden_strings(held_back) + SANITIZER_MARKERS
    for body in (channel.build(MARK_A), _sent(table, channel, MARK_A)):
        text = _dump(body)
        assert text.count("seamcheck-start") == 1
        assert text.count("<|im_end|>") == 1
        check_sendable(text, forbidden)


@pytest.mark.parametrize("table, channel", BOTH, ids=BOTH_IDS)
def test_only_the_marker_can_spell_a_token(table, channel):
    # The control's request holds no angle bracket, so no held-back spelling,
    # nor any other token spelling, travels outside the marker.
    assert "<" not in _dump(_sent(table, channel, MARK_B))


@pytest.mark.parametrize("table, channel", BOTH, ids=BOTH_IDS)
def test_probe_and_control_differ_only_in_the_marker(table, channel):
    a = _dump(_sent(table, channel, MARK_A))
    b = _dump(_sent(table, channel, MARK_B))
    assert a.replace("<|im_end|>", "plain") == b


@pytest.mark.parametrize("table, channel", BOTH, ids=BOTH_IDS)
def test_builds_are_independent(table, channel):
    first = channel.build(MARK_A)
    first_text = _dump(first)
    channel.build(MARK_B)
    _sent(table, channel, MARK_A)
    if table == "serve":
        finish_serve(channel.endpoint, first)
    else:
        library_args(first)
    assert _dump(first) == first_text


@pytest.mark.parametrize("table, channel", BOTH, ids=BOTH_IDS)
def test_the_placement_is_where_the_marker_sits(table, channel):
    assert _placement(channel.build(MARK_A), MARK_A) == channel.placement


@pytest.mark.parametrize("table, channel", BOTH, ids=BOTH_IDS)
def test_no_request_sets_the_sanitizer(table, channel):
    # A request that switched the control under test on or off is out of bounds.
    assert "sanitize_control_tokens" not in set(_keys(_sent(table, channel, MARK_B)))


def test_reused_ids_are_the_llama_server_channels():
    for table in (LIBRARY_CHANNELS, SERVE_CHANNELS):
        for channel in table:
            if channel.id not in CHANNEL_IDS:
                continue
            v01 = select([channel.id])[0]
            if table is LIBRARY_CHANNELS and channel.id == "chat.assistant.tool_call.arguments.key":
                # The same key, its arguments an object where llama-server sends a JSON string.
                assert (channel.placement, v01.placement) == (KEY_OBJECT, KEY_STRING)
                for marker in (MARK_A, MARK_B):
                    body = v01.build(marker)
                    call = body["messages"][1]["tool_calls"][0]["function"]
                    call["arguments"] = json.loads(call["arguments"])
                    assert body == channel.build(marker)
                continue
            if table is SERVE_CHANNELS and channel.id == "chat.assistant.prefill":
                # The same channel but for its field text: serve does not continue the turn.
                assert dataclasses.replace(channel, field=v01.field) == v01
            else:
                assert channel is v01
            for marker in (MARK_A, MARK_B):
                assert channel.build(marker) == v01.build(marker)
    assert set(HF_CHANNEL_IDS) - set(CHANNEL_IDS) == NEW_IDS


def test_serve_says_it_adds_the_generation_prompt_after_a_final_assistant_turn():
    served = _by_id(SERVE_CHANNELS, "chat.assistant.prefill")
    library = _by_id(LIBRARY_CHANNELS, "chat.assistant.prefill")
    # The library continues the turn, as llama-server does; serve renders it and adds
    # the generation prompt, so its field text names that and not a continuation.
    assert library is select(["chat.assistant.prefill"])[0]
    assert library.field == "messages[1].content (final assistant turn, continued)"
    assert served.field == (
        "messages[1].content (final assistant turn, then serve's generation prompt)"
    )
    assert (served.id, served.build, served.placement) == (
        library.id,
        library.build,
        library.placement,
    )


def test_ids():
    tables = ((LIBRARY_CHANNELS, LIBRARY_CHANNEL_IDS), (SERVE_CHANNELS, SERVE_CHANNEL_IDS))
    for table, ids in tables:
        assert ids == tuple(c.id for c in table)
        assert len(set(ids)) == len(ids)
    assert HF_CHANNEL_IDS == tuple(dict.fromkeys(LIBRARY_CHANNEL_IDS + SERVE_CHANNEL_IDS))
    assert all(_CHANNEL_ID.fullmatch(i) for i in HF_CHANNEL_IDS)
    # One id, two channels: the same key sent as an object, and inside a JSON string.
    lib = _by_id(LIBRARY_CHANNELS, "chat.assistant.tool_call.arguments.key")
    srv = _by_id(SERVE_CHANNELS, "chat.assistant.tool_call.arguments.key")
    assert lib is not srv
    assert (lib.placement, srv.placement) == (KEY_OBJECT, KEY_STRING)


def test_the_tables():
    assert len(LIBRARY_CHANNELS) == 24
    assert {c.endpoint for c in LIBRARY_CHANNELS} == {CHAT}
    assert Counter(c.endpoint for c in SERVE_CHANNELS) == {
        CHAT: 22,
        RESPONSES: 10,
        OAI_COMPLETIONS: 1,
    }
    assert {c.endpoint for c in SERVE_CHANNELS} == set(SERVE_LIMIT_FIELD)
    assert not [c.id for c in LIBRARY_CHANNELS if c.raw_prompt]
    assert [c.id for c in SERVE_CHANNELS if c.raw_prompt] == ["v1.completions.prompt"]
    # Only the library takes dict arguments and template variables; only serve
    # the other two APIs and response_format.
    assert set(LIBRARY_CHANNEL_IDS) - set(SERVE_CHANNEL_IDS) == {
        "chat.assistant.tool_call.arguments.dict",
        *KWARG_IDS,
    }
    other_apis = {c.id for c in SERVE_CHANNELS if c.endpoint != CHAT}
    assert set(SERVE_CHANNEL_IDS) - set(LIBRARY_CHANNEL_IDS) == other_apis | {
        "chat.response_format.schema"
    }


def test_every_llama_server_channel_is_served_or_not_or_left_out():
    left_out = {
        "chat.template_kwargs.messages",
        "chat.assistant.tool_call.arguments.key.number",
        "chat.template_kwargs.tools.key.number",
        "responses.function_call.arguments.key.number",
    }
    for channel in CHANNELS:
        served = channel.id in SERVE_CHANNEL_IDS
        unserved = channel.endpoint in NOT_SERVED
        assert [served, unserved, channel.id in left_out].count(True) == 1, channel.id
    assert set(NOT_SERVED) == {MESSAGES, COMPLETION, INFILL, "/apply-template"}
    assert not {c.endpoint for c in SERVE_CHANNELS} & set(NOT_SERVED)


def test_the_library_takes_its_table_and_refuses_every_other_body():
    for channel in LIBRARY_CHANNELS:
        assert isinstance(library_args(channel.build(MARK_B)), LibraryArgs)
    # Bodies the library takes but its table leaves out: arguments sent as a JSON
    # string reach its template as a string, where the marker is no key.
    taken = {
        "chat.assistant.tool_call.arguments.key",
        "chat.assistant.tool_call.arguments.key.number",
    }
    for channel in CHANNELS:
        if any(channel is c for c in LIBRARY_CHANNELS):
            continue
        if channel.id in taken:
            assert isinstance(library_args(channel.build(MARK_B)), LibraryArgs)
        else:
            with pytest.raises(ValueError):
                library_args(channel.build(MARK_B))


def test_placements():
    assert {c.id: c.placement for c in CHANNELS if c.placement != VALUE} == {
        "chat.assistant.tool_call.arguments.key": KEY_STRING,
        "chat.assistant.tool_call.arguments.key.number": KEY_STRING,
        "chat.tools.parameter.key": KEY_OBJECT,
        "chat.template_kwargs.tools.key.number": KEY_OBJECT,
        "responses.function_call.arguments.key.number": KEY_STRING,
        "messages.tool_use.input.key.number": KEY_OBJECT,
    }
    assert {c.id: c.placement for c in LIBRARY_CHANNELS if c.placement != VALUE} == {
        "chat.assistant.tool_call.arguments.key": KEY_OBJECT,
        "chat.tools.parameter.key": KEY_OBJECT,
        "kwargs.xml_tools.description": KWARG,
        "kwargs.python_tools.description": KWARG,
    }
    assert {c.id: c.placement for c in SERVE_CHANNELS if c.placement != VALUE} == {
        "chat.assistant.tool_call.arguments.key": KEY_STRING,
        "chat.tools.parameter.key": KEY_OBJECT,
        "responses.function_call.arguments.key": KEY_STRING,
    }


def test_a_channel_refuses_an_unknown_placement():
    assert PLACEMENTS == (VALUE, KEY_OBJECT, KEY_STRING, KWARG)
    with pytest.raises(ValueError, match="unknown placement 'key'"):
        Channel("chat.x", CHAT, "messages[0].content", lambda m: {}, placement="key")


def test_args_json_key_spells_the_marker_as_sent():
    marker = f"seamcheck-start {chr(0xE9)} seamcheck-end"  # a non-ASCII marker
    assert marker in _args_json_key(marker)
    assert json.loads(_args_json_key(marker)) == {marker: "UTC"}


def _arguments(table, channel_id):
    body = _by_id(table, channel_id).build(MARK_B)
    return body["messages"][1]["tool_calls"][0]["function"]["arguments"]


def test_the_new_bodies():
    # Arguments as an object, the marker its value or its key; over HTTP a JSON string.
    assert _arguments(LIBRARY_CHANNELS, "chat.assistant.tool_call.arguments.dict") == {
        "zone": MARK_B
    }
    assert _arguments(LIBRARY_CHANNELS, "chat.assistant.tool_call.arguments.key") == {MARK_B: "UTC"}
    sent = _arguments(SERVE_CHANNELS, "chat.assistant.tool_call.arguments.key")
    assert sent == _args_json_key(MARK_B)
    assert json.loads(sent) == {MARK_B: "UTC"}
    # The same string as a Responses function_call item's arguments, in the v0.1 body.
    keyed = _by_id(SERVE_CHANNELS, "responses.function_call.arguments.key").build(MARK_B)
    v01 = _by_id(SERVE_CHANNELS, "responses.function_call.arguments").build(MARK_B)
    assert keyed["input"][1]["type"] == "function_call"
    assert keyed["input"][1]["arguments"] == sent
    v01["input"][1]["arguments"] = sent
    assert keyed == v01
    # A tool whose one parameter the marker names, required by nothing.
    tool = _by_id(SERVE_CHANNELS, "chat.tools.parameter.key").build(MARK_B)["tools"][0]
    assert tool["function"]["parameters"] == {
        "type": "object",
        "properties": {MARK_B: {"type": "string", "description": "IANA time zone"}},
        "required": [],
    }
    # chat.tools.description's tool under a template variable, with no tools beside it.
    tools = _by_id(LIBRARY_CHANNELS, "chat.tools.description").build(MARK_B)["tools"]
    for channel_id, variable in zip(KWARG_IDS, ("xml_tools", "python_tools"), strict=True):
        assert _by_id(LIBRARY_CHANNELS, channel_id).build(MARK_B) == {
            "messages": [{"role": "user", "content": ASK}],
            "chat_template_kwargs": {variable: tools},
        }


@pytest.mark.parametrize(
    "endpoint, field",
    [(CHAT, "max_tokens"), (RESPONSES, "max_output_tokens"), (OAI_COMPLETIONS, "max_tokens")],
)
def test_finish_serve_sets_the_limit_where_each_endpoint_reads_it(endpoint, field):
    body = {"keep": 1}
    # No model, no slot, no llama-server field: the limit, greedy, and no stream.
    assert finish_serve(endpoint, body) == {"keep": 1, field: 1, "temperature": 0, "stream": False}
    assert body == {"keep": 1}


@pytest.mark.parametrize("endpoint", [*NOT_SERVED, "/api/chat"])
def test_finish_serve_refuses_an_endpoint_serve_lacks(endpoint):
    with pytest.raises(ValueError, match="transformers serve has no"):
        finish_serve(endpoint, {"prompt": MARK_B})


def test_finish_serve_refuses_a_model_and_a_sanitizer_setting():
    with pytest.raises(ValueError, match="names no model"):
        finish_serve(CHAT, {"model": "seamcheck", "messages": []})
    for value in (True, False):
        body = {"messages": [], "chat_template_kwargs": {"sanitize_control_tokens": value}}
        with pytest.raises(ValueError, match="may not set sanitize_control_tokens"):
            finish_serve(CHAT, body)


@pytest.mark.parametrize("channel", SERVE_CHANNELS, ids=SERVE_CHANNEL_IDS)
def test_serve_bodies_use_only_fields_serve_takes(channel):
    body = finish_serve(channel.endpoint, channel.build(MARK_B))
    assert set(body) <= SERVE_FIELDS[channel.endpoint]


def test_library_args_split_a_body():
    prefill = library_args(_by_id(LIBRARY_CHANNELS, "chat.assistant.prefill").build(MARK_B))
    assert prefill == LibraryArgs(
        conversation=[
            {"role": "user", "content": "Say hello."},
            {"role": "assistant", "content": MARK_B},
        ],
        tools=None,
        documents=None,
        kwargs={},
        prefill=True,
    )
    conversation, tools, documents, kwargs, is_prefill = library_args(
        _by_id(LIBRARY_CHANNELS, "chat.template_kwargs.documents").build(MARK_B)
    )
    assert conversation == [{"role": "user", "content": ASK}]
    assert documents == [{"title": "note", "text": MARK_B}]
    assert (tools, kwargs, is_prefill) == (None, {}, False)
    xml = library_args(_by_id(LIBRARY_CHANNELS, "kwargs.xml_tools.description").build(MARK_B))
    assert list(xml.kwargs) == ["xml_tools"]
    assert (xml.tools, xml.documents) == (None, None)
    described = _by_id(LIBRARY_CHANNELS, "chat.tools.description").build(MARK_B)
    assert library_args(described).tools == described["tools"]
    # Arguments reach the library as sent: an object, or the v0.1 JSON string.
    for channel_id in (
        "chat.assistant.tool_call.arguments.key",
        "chat.assistant.tool_call.arguments",
    ):
        call = library_args(_by_id(LIBRARY_CHANNELS, channel_id).build(MARK_B)).conversation[1]
        assert call["tool_calls"][0]["function"]["arguments"] == _arguments(
            LIBRARY_CHANNELS, channel_id
        )


def test_only_a_final_assistant_turn_is_a_prefill():
    prefills = {c.id for c in LIBRARY_CHANNELS if library_args(c.build(MARK_B)).prefill}
    assert prefills == {"chat.assistant.prefill"}


@pytest.mark.parametrize(
    "channel_id",
    ["kwargs.xml_tools.description", "chat.template_kwargs.documents", "chat.tools.description"],
)
def test_library_args_are_copies(channel_id):
    body = _by_id(LIBRARY_CHANNELS, channel_id).build(MARK_B)
    text = _dump(body)
    args = library_args(body)
    args.conversation[0]["content"] = "changed"
    for part in (args.tools, args.documents, *args.kwargs.values()):
        if part:
            part.clear()
    assert _dump(body) == text


ONE_TURN = [{"role": "user", "content": ASK}]


@pytest.mark.parametrize(
    "body, match",
    [
        ({"messages": ONE_TURN, "model": "seamcheck"}, "the library takes no model"),
        ({"messages": ONE_TURN, "response_format": {}}, "the library takes no response_format"),
        ({"messages": []}, "needs messages"),
        ({"tools": []}, "needs messages"),
        ({"messages": ASK}, "needs messages"),
        (
            {"messages": ONE_TURN, "chat_template_kwargs": {"sanitize_control_tokens": False}},
            "may not set sanitize_control_tokens",
        ),
        ({"messages": ONE_TURN, "chat_template_kwargs": {"messages": []}}, "may not set messages"),
        (
            {"messages": ONE_TURN, "chat_template_kwargs": {"tokenize": 0, "tools": []}},
            "may not set tokenize, tools",
        ),
        ({"messages": ONE_TURN, "chat_template_kwargs": ["xml_tools"]}, "must be an object"),
    ],
)
def test_library_args_refuse(body, match):
    with pytest.raises(ValueError, match=match):
        library_args(body)


def test_library_channels_keep_what_a_marking_library_and_the_template_allow():
    assert library_channels(TEMPLATE_VARIABLES, True) == (LIBRARY_CHANNELS, ())


def test_library_channels_leave_out_a_variable_the_template_does_not_read():
    kept, skipped = library_channels(iter(["messages", "xml_tools"]), True)
    assert skipped == ("kwargs.python_tools.description",)
    assert kept == tuple(c for c in LIBRARY_CHANNELS if c.id not in skipped)


@pytest.mark.parametrize(
    "variables, marks_kwargs",
    [(TEMPLATE_VARIABLES, False), ({"messages", "tools"}, True), (set(), False)],
)
def test_library_channels_leave_out_every_kwarg_channel(variables, marks_kwargs):
    kept, skipped = library_channels(variables, marks_kwargs)
    assert skipped == KWARG_IDS
    assert kept == tuple(c for c in LIBRARY_CHANNELS if c.placement != KWARG)


def test_select_from_the_hf_tables():
    ids = ["kwargs.xml_tools.description", "chat.user"]
    assert [c.id for c in select(ids, LIBRARY_CHANNELS)] == ["chat.user", *ids[:1]]
    with pytest.raises(ValueError, match="unknown channel"):
        select(["kwargs.xml_tools.description"], SERVE_CHANNELS)
    with pytest.raises(ValueError, match="unknown channel"):
        select(["responses.input.string"], LIBRARY_CHANNELS)
