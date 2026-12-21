"""vllm_convert, step by step: what vLLM 0.35.0 hands apply_chat_template for a render request,
against hand-written expectations. Each test cites the lines it ports, at vllm@v0.35.0."""

from __future__ import annotations

import copy
import json

import pytest

from seamcheck.channels import CHAT, MESSAGES, OAI_COMPLETIONS, RESPONSES
from seamcheck.markers import control_marker
from seamcheck.vllm_channels import (
    CHAT_SHAPED,
    RENDER_CHANNELS,
    RENDER_MODES,
    SERVER,
    finish_render,
)
from seamcheck.vllm_convert import (
    APPLY_PARAMS,
    CONTENT_FORMATS,
    OPENAI,
    STRING,
    Template,
    _merge,
    chat_request,
    completion_prompt,
    convert,
    helper_args,
    supports_developer_role,
)

VARIABLES = frozenset({"add_generation_prompt", "documents", "messages", "tools", "xml_tools"})
TEMPLATE = Template(VARIABLES, developer_role=False)
OPENAI_TEMPLATE = Template(VARIABLES, developer_role=False, content_format=OPENAI)
DEVELOPER_TEMPLATE = Template(VARIABLES, developer_role=True)
SANITIZE = {"sanitize_control_tokens": True}
# What every request renders with unless it says otherwise: the generation prompt (P10).
FLAGS = {"add_generation_prompt": True, "continue_final_message": False, "return_dict": False}
CALL = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
TOOL = {
    "type": "function",
    "function": {"name": "f", "description": "d", "parameters": {"type": "object"}},
}
DOCS = [{"title": "t", "text": "x"}]
REASONING = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [],
    "content": [{"type": "reasoning_text", "text": "r"}],
}
FUNCTION_CALL = {"type": "function_call", "call_id": "c1", "name": "f", "arguments": '{"a": 1}'}
TOOL_USE = {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}


def _parts(*texts, kind="text"):
    return [{"type": kind, "text": text} for text in texts]


def _user(content):
    return {"role": "user", "content": content}


def _chat(*messages, **fields):
    return {"model": "seamcheck", "messages": list(messages), **fields}


def _messages(*messages, **fields):
    return {"model": "seamcheck", "max_tokens": 1, "messages": list(messages), **fields}


def _responses(given, **fields):
    return {"model": "seamcheck", "input": given, **fields}


def _item(role, content):
    return {"type": "message", "role": role, "content": content}


def _conversation(endpoint, body, template=TEMPLATE):
    return convert(endpoint, body, template).conversation


# --- chat, and the tail every chat-shaped API shares ------------------------------------


def test_p1_reasoning_content_is_renamed_reasoning_and_reasoning_wins():
    # vllm@v0.35.0 vllm/entrypoints/openai/chat_completion/protocol.py:606-631
    old = {"role": "assistant", "content": "a", "reasoning_content": "r"}
    both = {"role": "assistant", "content": "a", "reasoning": "kept", "reasoning_content": "lost"}
    assert _conversation(CHAT, _chat(_user("q"), old))[1] == {
        "role": "assistant",
        "content": "a",
        "reasoning": "r",
        "reasoning_content": "r",
    }
    assert _conversation(CHAT, _chat(_user("q"), both))[1]["reasoning_content"] == "kept"


def test_p2_p4_text_parts_are_joined_with_newlines_in_the_string_format_only():
    # vllm@v0.35.0 vllm/renderers/chat_utils/chat_message.py:643-656 (None is no part, a string
    # one), 381-421 (a falsy part is dropped at 403-404, the texts joined at 419)
    body = _chat(_user(_parts("a", "", "b")), {"role": "assistant", "tool_calls": [CALL]})
    string = _conversation(CHAT, body)
    assert string[0] == {"role": "user", "content": "a\nb"}
    assert string[1]["content"] == ""
    openai = _conversation(CHAT, body, OPENAI_TEMPLATE)
    assert openai[0] == {"role": "user", "content": _parts("a", "", "b")}
    assert openai[1]["content"] == []


def test_p3_system_text_that_vllm_would_cut_is_refused():
    # vllm@v0.35.0 vllm/renderers/chat_utils/chat_message.py:575-607, 647-648
    header = "x-anthropic-billing-header: cch=1;\nrest"
    for content in (header, _parts("ok", header)):
        body = _chat({"role": "system", "content": content}, _user("q"))
        with pytest.raises(ValueError, match="x-anthropic-billing-header"):
            convert(CHAT, body, TEMPLATE)
    # Only system text is cut: a user's goes on as it is.
    assert _conversation(CHAT, _chat(_user(header)))[0]["content"] == header


def test_p4_q7_input_text_parts_of_a_responses_turn_are_text_parts():
    # vllm@v0.35.0 vllm/renderers/chat_utils/chat_message.py:443-484; Responses turns are
    # parsed as chat turns are (vllm/renderers/online_renderer.py:408-429)
    body = _responses([_item("user", _parts("a", "b", kind="input_text"))])
    assert _conversation(RESPONSES, body) == [{"role": "user", "content": "a\nb"}]
    assert _conversation(RESPONSES, body, OPENAI_TEMPLATE) == [_user(_parts("a", "b"))]


def test_p5_an_assistant_keeps_its_tool_calls_and_its_reasoning_under_both_names():
    # vllm@v0.35.0 vllm/renderers/chat_utils/chat_message.py:658-672
    turn = {"role": "assistant", "content": "a", "reasoning": "r", "tool_calls": [CALL]}
    parsed = _conversation(CHAT, _chat(_user("q"), turn, _user("go")))[1]
    call = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": {"a": 1}}}
    assert parsed == {
        "role": "assistant",
        "content": "a",
        "tool_calls": [call],
        "reasoning": "r",
        "reasoning_content": "r",
    }
    assert list(parsed) == ["role", "content", "tool_calls", "reasoning", "reasoning_content"]


def test_p6_a_tool_turn_keeps_its_call_id_and_joins_its_parts():
    # vllm@v0.35.0 vllm/renderers/chat_utils/chat_message.py:673-698
    tool = {"role": "tool", "tool_call_id": "call_1", "content": _parts("a", "")}
    body = _chat(_user("q"), {"role": "assistant", "tool_calls": [CALL]}, tool)
    assert _conversation(CHAT, body)[2] == {
        "role": "tool",
        "content": "a",
        "tool_call_id": "call_1",
    }
    # In the openai format the parts stay parts until the tool turn joins them, empty ones too.
    joined = _conversation(CHAT, body, OPENAI_TEMPLATE)[2]
    assert joined == {"role": "tool", "content": "a\n", "tool_call_id": "call_1"}


def test_p7_a_name_is_kept_and_a_developer_turn_carries_tools():
    # vllm@v0.35.0 vllm/renderers/chat_utils/chat_message.py:700-707
    body = _chat({"role": "developer", "content": "d"}, {**_user("q"), "name": "n"})
    assert _conversation(CHAT, body, DEVELOPER_TEMPLATE) == [
        {"role": "developer", "content": "d", "tools": None},
        {"role": "user", "content": "q", "name": "n"},
    ]


@pytest.mark.parametrize(
    "arguments, parsed",
    [
        ('{"b": 2, "a": 1}', {"b": 2, "a": 1}),
        ("{not json", {}),
        ("[1, 2]", {}),
        ("42", {}),
        ("null", {}),
        ("", {}),
    ],
    ids=["object", "invalid", "list", "number", "null", "empty"],
)
def test_p8_tool_call_arguments_become_an_object(arguments, parsed):
    # vllm@v0.35.0 vllm/renderers/chat_utils/chat_message.py:711-783
    call = {**CALL, "function": {"name": "f", "arguments": arguments}}
    body = _chat(_user("q"), {"role": "assistant", "tool_calls": [call]})
    function = _conversation(CHAT, body)[1]["tool_calls"][0]["function"]
    assert function == {"name": "f", "arguments": parsed}
    assert list(function["arguments"]) == list(parsed)


def test_p8_an_empty_tool_calls_list_is_dropped():
    # vllm@v0.35.0 vllm/renderers/chat_utils/chat_message.py:723-726
    body = _chat(_user("q"), {"role": "assistant", "content": "a", "tool_calls": []})
    assert _conversation(CHAT, body)[1] == {"role": "assistant", "content": "a"}


def test_p9_developer_turns_become_system_turns_merged_at_the_front():
    # vllm@v0.35.0 vllm/renderers/hf.py:630-682, 916-924
    body = _chat(
        {"role": "system", "content": "s"},
        _user("q"),
        {"role": "system", "content": ""},
        {"role": "developer", "content": "d", "name": "n"},
    )
    assert _conversation(CHAT, body) == [
        {"role": "system", "content": "s\n\nd"},
        {"role": "user", "content": "q"},
    ]


def test_p9_without_a_developer_turn_or_with_a_template_that_spells_it_nothing_moves():
    # vllm@v0.35.0 vllm/renderers/hf.py:916-918
    later = _chat(_user("q"), {"role": "system", "content": "later"})
    assert _conversation(CHAT, later) == [_user("q"), {"role": "system", "content": "later"}]
    developer = _chat(_user("q"), {"role": "developer", "content": "d"})
    assert _conversation(CHAT, developer, DEVELOPER_TEMPLATE) == [
        _user("q"),
        {"role": "developer", "content": "d", "tools": None},
    ]


@pytest.mark.parametrize(
    "template, spelled",
    [
        ('{%- if message.role == "developer" %}', True),
        ("{%- if message.role == 'developer' %}", True),
        ("{#- developer turns -#}{{ message.role }}", False),
    ],
    ids=["double-quotes", "single-quotes", "bare"],
)
def test_p9_a_template_spells_the_developer_role_only_in_quotes(template, spelled):
    # vllm@v0.35.0 vllm/renderers/hf.py:625-627
    assert supports_developer_role(template) is spelled


def test_p10_the_request_kwargs_go_under_its_flags_and_the_servers_under_both():
    # vllm@v0.35.0 vllm/entrypoints/openai/chat_completion/protocol.py:673-713;
    # vllm/renderers/params.py:123-161; vllm/renderers/online_renderer.py:874-897
    tools = [{"name": "x", "description": "d"}]
    server = {**SANITIZE, "xml_tools": [{"name": "server"}]}
    body = _chat(_user("q"), chat_template_kwargs={"xml_tools": tools})
    assert convert(CHAT, body, TEMPLATE).kwargs == {**FLAGS, "xml_tools": tools}
    assert convert(CHAT, body, TEMPLATE, server).kwargs == {**FLAGS, **SANITIZE, "xml_tools": tools}
    assert convert(CHAT, _chat(_user("q")), TEMPLATE, server).kwargs == {**FLAGS, **server}


def test_p10_the_bodys_documents_win_over_those_in_chat_template_kwargs():
    # vllm@v0.35.0 vllm/entrypoints/openai/chat_completion/protocol.py:683-704
    top = [{"title": "t", "text": "top"}]
    body = _chat(_user("q"), documents=top, chat_template_kwargs={"documents": DOCS})
    assert convert(CHAT, body, TEMPLATE).kwargs["documents"] == top
    inner = _chat(_user("q"), chat_template_kwargs={"documents": DOCS})
    assert convert(CHAT, inner, TEMPLATE).kwargs == {**FLAGS, "documents": DOCS}


def test_p10_merge_kwargs_keeps_a_default_over_a_null_or_auto_override():
    # vllm@v0.35.0 vllm/renderers/params.py:41-53
    assert _merge({"a": 1, "b": 2}, {"a": None, "b": "auto", "c": 3}) == {"a": 1, "b": 2, "c": 3}


@pytest.mark.parametrize("value", [None, "auto"])
def test_p10_a_null_or_auto_template_kwarg_is_refused(value):
    # vllm@v0.35.0 vllm/renderers/params.py:129-134: kept where the server sets no kwargs
    body = _chat(_user("q"), chat_template_kwargs={"xml_tools": value})
    with pytest.raises(ValueError, match='xml_tools to null or "auto"'):
        convert(CHAT, body, TEMPLATE)


@pytest.mark.parametrize(
    "sent, dumped",
    [
        (TOOL, TOOL),
        (
            {"function": {"parameters": {}, "description": "d", "name": "f"}, "type": "function"},
            {"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}},
        ),
        (
            {"type": "function", "function": {"name": "f"}},
            {
                "type": "function",
                "function": {"name": "f", "description": None, "parameters": None},
            },
        ),
        (
            {
                "type": "function",
                "function": {"name": "f", "strict": None, "defer_loading": None},
                "defer_loading": None,
            },
            {
                "type": "function",
                "function": {"name": "f", "description": None, "parameters": None},
            },
        ),
        (
            {"type": "function", "function": {"name": "f", "strict": True, "x": 1}, "x": 2},
            {
                "type": "function",
                "function": {"name": "f", "description": None, "parameters": None, "strict": True},
            },
        ),
        (
            {"type": "function", "function": {"name": "f"}, "defer_loading": True},
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "description": None,
                    "parameters": None,
                    "defer_loading": True,
                },
                "defer_loading": True,
            },
        ),
        (
            {"function": {"name": "f", "defer_loading": False}, "defer_loading": True},
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "description": None,
                    "parameters": None,
                    "defer_loading": False,
                },
                "defer_loading": True,
            },
        ),
    ],
    ids=[
        "as-sent",
        "field-order",
        "none-kept",
        "none-dropped",
        "unknown-dropped",
        "defer-copied",
        "defer-own",
    ],
)
def test_p11_tools_reach_the_template_as_vllm_dumps_them(sent, dumped):
    # vllm@v0.35.0 vllm/entrypoints/openai/chat_completion/protocol.py:233-250;
    # vllm/entrypoints/generate/base/protocol.py:314-329; vllm/renderers/online_renderer.py:310-315
    tools = convert(CHAT, _chat(_user("q"), tools=[sent], tool_choice="none"), TEMPLATE).tools
    assert json.dumps(tools) == json.dumps([dumped])


def test_p11_seamcheck_tools_reach_the_template_as_sent():
    for channel in RENDER_CHANNELS:
        body = finish_render(channel.endpoint, channel.build(control_marker()))
        if channel.endpoint == CHAT and "tools" in body:
            tools = convert(CHAT, body, TEMPLATE).tools
            assert json.dumps(tools) == json.dumps(body["tools"]), channel.id


def test_p12_only_apply_chat_template_parameters_and_the_templates_variables_pass():
    # vllm@v0.35.0 vllm/renderers/hf.py:829-857
    kwargs = {"xml_tools": [], "enable_thinking": False, "documents": DOCS}
    body = _chat(_user("q"), chat_template_kwargs=kwargs)
    assert convert(CHAT, body, TEMPLATE).kwargs == {**FLAGS, "xml_tools": [], "documents": DOCS}
    thinking = Template(VARIABLES | {"enable_thinking"}, developer_role=False)
    assert convert(CHAT, body, thinking).kwargs["enable_thinking"] is False
    assert {"documents", "sanitize_control_tokens", "tools"} <= APPLY_PARAMS


def test_p13_response_format_tool_choice_and_max_tokens_are_no_template_input():
    # vllm@v0.35.0 vllm/entrypoints/openai/chat_completion/protocol.py:698-713
    body = _chat(
        _user("q"),
        response_format={"type": "json_object"},
        max_tokens=1,
        tools=[TOOL],
        tool_choice="none",
    )
    converted = convert(CHAT, body, TEMPLATE)
    assert converted.kwargs == FLAGS
    assert converted.tools == [TOOL]


def test_p14_chat_and_messages_encode_without_special_tokens_and_responses_with():
    # vllm@v0.35.0 vllm/entrypoints/openai/chat_completion/protocol.py:377-386, 715-733;
    # vllm/entrypoints/openai/responses/protocol.py:798-805; vllm/renderers/params.py:206
    assert convert(CHAT, _chat(_user("q")), TEMPLATE).add_special_tokens is False
    special = _chat(_user("q"), add_special_tokens=True)
    assert convert(CHAT, special, TEMPLATE).add_special_tokens is True
    assert convert(MESSAGES, _messages(_user("q")), TEMPLATE).add_special_tokens is False
    assert convert(RESPONSES, _responses("q"), TEMPLATE).add_special_tokens is True


# --- Messages ---------------------------------------------------------------------------


def test_m1_the_top_level_system_comes_first_its_blocks_joined_without_a_separator():
    # vllm@v0.35.0 vllm/entrypoints/anthropic/serving.py:476-511
    blocks = _messages(_user("q"), system=_parts("a", "", "b"))
    assert _conversation(MESSAGES, blocks) == [{"role": "system", "content": "ab"}, _user("q")]
    text = _messages(_user("q"), system="s")
    assert _conversation(MESSAGES, text)[0] == {"role": "system", "content": "s"}
    assert _conversation(MESSAGES, _messages(_user("q"), system="")) == [_user("q")]


def test_m1_an_inline_system_turn_and_the_billing_header_are_refused():
    # vllm@v0.35.0 vllm/entrypoints/anthropic/serving.py:492-496, 499-511, 544-550
    inline = _messages({"role": "system", "content": "s"}, _user("q"))
    with pytest.raises(ValueError, match="'system', not user or assistant"):
        convert(MESSAGES, inline, TEMPLATE)
    for system in ("x-anthropic-billing-header: a", _parts("x-anthropic-billing-header: a")):
        with pytest.raises(ValueError, match="x-anthropic-billing-header"):
            convert(MESSAGES, _messages(_user("q"), system=system), TEMPLATE)


def test_m2_text_blocks_become_a_string_when_one_and_parts_when_more():
    # vllm@v0.35.0 vllm/entrypoints/anthropic/serving.py:552-596, 608-610
    one = _messages(_user(_parts("", "a")))
    two = _messages(_user(_parts("a", "b")))
    assert chat_request(MESSAGES, one)["messages"] == [_user("a")]
    assert chat_request(MESSAGES, two)["messages"] == [_user(_parts("a", "b"))]
    assert _conversation(MESSAGES, two) == [_user("a\nb")]


def test_m3_thinking_blocks_are_joined_into_reasoning():
    # vllm@v0.35.0 vllm/entrypoints/anthropic/serving.py:584-585, 614-615; then P5
    thinking = [{"type": "thinking", "thinking": t, "signature": "s"} for t in ("a", "b")]
    turn = {"role": "assistant", "content": [*thinking, {"type": "text", "text": "t"}]}
    body = _messages(_user("q"), turn, _user("go"))
    assert chat_request(MESSAGES, body)["messages"][1] == {
        "role": "assistant",
        "reasoning": "ab",
        "content": "t",
    }
    assert _conversation(MESSAGES, body)[1] == {
        "role": "assistant",
        "content": "t",
        "reasoning": "ab",
        "reasoning_content": "ab",
    }


def test_m4_a_tool_use_becomes_a_tool_call_its_input_dumped_then_parsed():
    # vllm@v0.35.0 vllm/entrypoints/anthropic/serving.py:631-642; then P8
    use = {**TOOL_USE, "input": {"b": "\N{LATIN SMALL LETTER U WITH DIAERESIS}", "a": 1}}
    body = _messages(_user("q"), {"role": "assistant", "content": [use]}, _user("go"))
    assert chat_request(MESSAGES, body)["messages"][1] == {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "toolu_1",
                "type": "function",
                "function": {"name": "f", "arguments": '{"b": "\\u00fc", "a": 1}'},
            }
        ],
    }
    turn = _conversation(MESSAGES, body)[1]
    assert turn["content"] == ""
    assert turn["tool_calls"][0]["function"]["arguments"] == use["input"]


def test_m5_a_user_tool_result_becomes_a_tool_turn_and_the_empty_user_turn_is_dropped():
    # vllm@v0.35.0 vllm/entrypoints/anthropic/serving.py:552-560, 644-706
    results = [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "r"},
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": _parts("a", "", "b")},
        {"type": "tool_result", "tool_use_id": "toolu_1"},
    ]
    called = {"role": "assistant", "content": [TOOL_USE]}
    body = _messages(_user("q"), called, _user(results), _user("go"))
    assert chat_request(MESSAGES, body)["messages"][2:] == [
        {"role": "tool", "tool_call_id": "toolu_1", "content": "r"},
        {"role": "tool", "tool_call_id": "toolu_1", "content": "a\n\nb"},
        {"role": "tool", "tool_call_id": "toolu_1", "content": ""},
        _user("go"),
    ]
    # A tool result goes out at once, ahead of the text of the turn that holds it.
    mixed = _messages(_user("q"), called, _user([results[0], {"type": "text", "text": "and"}]))
    assert chat_request(MESSAGES, mixed)["messages"][2:] == [
        {"role": "tool", "tool_call_id": "toolu_1", "content": "r"},
        _user("and"),
    ]


def test_m6_tools_come_from_input_schema_which_gets_an_object_type_last():
    # vllm@v0.35.0 vllm/entrypoints/anthropic/protocol.py:133-166;
    # vllm/entrypoints/anthropic/serving.py:884-914; then P11
    tools = [
        {"name": "f", "input_schema": {"properties": {}}},
        {"name": "g", "description": "d", "input_schema": {"type": "object"}, "strict": True},
    ]
    body = _messages(_user("q"), tools=tools, tool_choice={"type": "none"})
    dumped = [
        {
            "type": "function",
            "function": {
                "name": "f",
                "description": None,
                "parameters": {"properties": {}, "type": "object"},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "g",
                "description": "d",
                "parameters": {"type": "object"},
                "strict": True,
            },
        },
    ]
    assert json.dumps(convert(MESSAGES, body, TEMPLATE).tools) == json.dumps(dumped)


def test_m7_tool_choice_none_maps_to_none_and_max_tokens_and_kwargs_pass_through():
    # vllm@v0.35.0 vllm/entrypoints/anthropic/serving.py:720-749, 810-837, 912-913
    tools = [{"name": "f", "input_schema": {"type": "object"}}]
    kwargs = {"xml_tools": []}
    body = _messages(
        _user("q"), tools=tools, tool_choice={"type": "none"}, chat_template_kwargs=kwargs
    )
    chat = chat_request(MESSAGES, body)
    assert (chat["tool_choice"], chat["max_tokens"], chat["chat_template_kwargs"]) == (
        "none",
        1,
        kwargs,
    )
    assert convert(MESSAGES, body, TEMPLATE).kwargs == {**FLAGS, "xml_tools": []}
    del body["tool_choice"]
    with pytest.raises(ValueError, match="tools go with tool_choice"):
        convert(MESSAGES, body, TEMPLATE)


# --- Responses --------------------------------------------------------------------------


def test_q1_q2_instructions_come_first_and_a_string_input_is_a_user_turn():
    # vllm@v0.35.0 vllm/entrypoints/openai/responses/utils.py:423-468
    instructed = _responses("q", instructions="i")
    assert _conversation(RESPONSES, instructed) == [{"role": "system", "content": "i"}, _user("q")]
    assert _conversation(RESPONSES, _responses("q", instructions="")) == [_user("q")]


def test_q3_message_items_go_on_and_an_assistants_gives_its_first_part():
    # vllm@v0.35.0 vllm/entrypoints/openai/responses/utils.py:595-608, 665-689
    said = _item("assistant", _parts("a", "b", kind="output_text"))
    body = _responses([_item("system", "s"), _item("user", "q"), said, _item("user", "go")])
    assert _conversation(RESPONSES, body) == [
        {"role": "system", "content": "s"},
        _user("q"),
        {"role": "assistant", "content": "a"},
        _user("go"),
    ]


def test_q4_a_reasoning_item_and_the_calls_after_it_make_one_assistant_turn():
    # vllm@v0.35.0 vllm/entrypoints/openai/responses/utils.py:493-621
    second = {**FUNCTION_CALL, "call_id": "c2"}
    output = {"type": "function_call_output", "call_id": "c1", "output": "o"}
    body = _responses([_item("user", "q"), REASONING, FUNCTION_CALL, second, output])
    calls = [
        {"id": c, "function": {"name": "f", "arguments": '{"a": 1}'}, "type": "function"}
        for c in ("c1", "c2")
    ]
    assert chat_request(RESPONSES, body)["messages"][1:] == [
        {"role": "assistant", "reasoning": "r", "tool_calls": calls},
        {"role": "tool", "content": "o", "tool_call_id": "c1"},
    ]
    turn = _conversation(RESPONSES, body)[1]
    assert turn["tool_calls"][1]["function"]["arguments"] == {"a": 1}
    assert (turn["reasoning"], turn["reasoning_content"], turn["content"]) == ("r", "r", "")


def test_q4_an_item_joins_only_an_assistant_turn_with_room_for_it():
    # vllm@v0.35.0 vllm/entrypoints/openai/responses/utils.py:542-608
    said = _item("assistant", _parts("a", kind="output_text"))
    body = _responses([_item("user", "q"), FUNCTION_CALL, REASONING, REASONING, said])
    call = {"id": "c1", "function": {"name": "f", "arguments": '{"a": 1}'}, "type": "function"}
    assert chat_request(RESPONSES, body)["messages"][1:] == [
        {"role": "assistant", "tool_calls": [call], "reasoning": "r"},
        {"role": "assistant", "reasoning": "r", "content": "a"},
    ]


def test_q5_responses_render_with_the_generation_prompt_and_the_request_kwargs():
    # vllm@v0.35.0 vllm/entrypoints/openai/responses/protocol.py:754-796;
    # vllm/renderers/online_renderer.py:237-248, 419-429
    body = _responses("q", chat_template_kwargs={"xml_tools": []})
    assert convert(RESPONSES, body, TEMPLATE).kwargs == {**FLAGS, "xml_tools": []}
    sanitized = convert(RESPONSES, body, TEMPLATE, SANITIZE).kwargs
    assert sanitized == {**FLAGS, **SANITIZE, "xml_tools": []}


def test_q6_a_flat_function_tool_becomes_a_chat_tool():
    # vllm@v0.35.0 vllm/entrypoints/openai/responses/utils.py:726-752;
    # vllm/tool_parsers/utils.py:314-321
    flat = {"type": "function", "name": "f", "description": "d", "parameters": {}, "strict": None}
    tools = convert(RESPONSES, _responses("q", tools=[flat]), TEMPLATE).tools
    assert tools == [
        {"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}
    ]


# --- completions --------------------------------------------------------------------------


def test_a_completions_prompt_is_replayed_as_it_is():
    # vllm@v0.35.0 vllm/entrypoints/scale_out/render/serving.py:268-339
    assert completion_prompt({"model": "seamcheck", "prompt": "p"}) == "p"
    for body in ({"prompt": ["p"]}, {"prompt": "p", "max_tokens": 1}, {"model": "seamcheck"}):
        with pytest.raises(ValueError):
            completion_prompt(body)
    with pytest.raises(ValueError, match="no chat template"):
        convert(OAI_COMPLETIONS, {"prompt": "p"}, TEMPLATE)


# --- the shapes the port takes ------------------------------------------------------------


@pytest.mark.parametrize("mode", RENDER_MODES)
def test_every_render_body_is_inside_the_ported_shapes(mode):
    server = SANITIZE if mode == SERVER else {}
    for channel in RENDER_CHANNELS:
        body = finish_render(channel.endpoint, channel.build(control_marker()), mode)
        if channel.endpoint not in CHAT_SHAPED:
            assert completion_prompt(body) == control_marker()
            continue
        helper_body, prefill = helper_args(convert(channel.endpoint, body, TEMPLATE, server))
        # The helper takes documents apart from the variables (_hf_helper.library_args).
        variables = set(helper_body.get("chat_template_kwargs", {})) - {"documents"}
        assert variables <= VARIABLES - APPLY_PARAMS, channel.id
        assert prefill is (channel.id == "chat.assistant.prefill")


def test_the_ports_chat_body_converts_as_the_endpoints_own_body_does():
    for channel in RENDER_CHANNELS:
        if channel.endpoint in (MESSAGES, RESPONSES):
            body = finish_render(channel.endpoint, channel.build(control_marker()))
            chat = chat_request(channel.endpoint, body)
            assert convert(CHAT, chat, TEMPLATE) == convert(channel.endpoint, body, TEMPLATE)


@pytest.mark.parametrize(
    "endpoint, body, match",
    [
        (CHAT, _chat(), "messages must be a list with items"),
        (CHAT, _chat(_user("q"), temperature=0), "holds temperature"),
        (CHAT, _chat({"role": "function", "content": "x"}), "role must be one of"),
        (CHAT, _chat({**_user("q"), "refusal": "no"}), "holds refusal"),
        (CHAT, _chat(_user([{"type": "image_url", "image_url": {}}])), "holds image_url"),
        (CHAT, _chat(_user("q"), tools=[TOOL]), "tools go with tool_choice"),
        (CHAT, _chat(_user("q"), tool_choice="auto"), "tool_choice is sent"),
        (
            CHAT,
            _chat(_user("q"), add_generation_prompt=True, continue_final_message=True),
            "continues the final turn or adds the generation prompt",
        ),
        (CHAT, _chat(_user("q"), chat_template_kwargs={"tokenize": False}), "holds tokenize"),
        (
            CHAT,
            _chat(_user("q"), chat_template_kwargs={"sanitize_control_tokens": False}),
            "true or not at all",
        ),
        (
            CHAT,
            _chat(_user("q"), {"role": "assistant", "tool_calls": [{**CALL, "type": "x"}]}),
            "type is not function",
        ),
        (
            CHAT,
            _chat(
                _user("q"),
                {"role": "assistant", "tool_calls": [{**CALL, "function": {"name": "f"}}]},
            ),
            "arguments must be a string",
        ),
        (CHAT, _chat(_user("q"), documents=[{"title": 1}]), r"documents\[0\].title must be"),
        (MESSAGES, _messages(_user([{"type": "document"}])), "'document' block"),
        (MESSAGES, _messages(_user([{"type": "image", "source": {}}])), "'image' block"),
        (
            MESSAGES,
            _messages(
                _user("q"),
                {"role": "assistant", "content": [{"type": "tool_result", "tool_use_id": "t"}]},
            ),
            "refuses from the assistant",
        ),
        (
            MESSAGES,
            _messages(_user("q"), {"role": "assistant", "content": [{**TOOL_USE, "id": ""}]}),
            "id must be a string with characters",
        ),
        (MESSAGES, _messages(_user("q"), max_tokens=0), "at least 1"),
        (MESSAGES, {"model": "seamcheck", "messages": [_user("q")]}, "max_tokens must be"),
        (MESSAGES, _messages(_user("q"), stream=True), "holds stream"),
        (
            MESSAGES,
            _messages(
                _user("q"), tools=[{"type": "bash_20250124", "name": "b", "input_schema": {}}]
            ),
            "type is not custom",
        ),
        (RESPONSES, _responses([{**REASONING, "encrypted_content": "e"}]), "encrypted_content"),
        (RESPONSES, _responses([{**REASONING, "status": "incomplete"}]), "holds status"),
        (RESPONSES, _responses([{"type": "item_reference", "id": "i"}]), "'item_reference'"),
        (RESPONSES, _responses([_item("developer", "d")]), "role must be user"),
        (
            RESPONSES,
            _responses([_item("user", [{"type": "input_image", "image_url": "u"}])]),
            "holds image_url",
        ),
        (RESPONSES, _responses("q", tools=[{"type": "web_search", "name": "w"}]), "function tool"),
        (RESPONSES, _responses("q", previous_response_id="r"), "holds previous_response_id"),
        (RESPONSES, _responses("q", tool_choice="auto"), "holds tool_choice"),
    ],
)
def test_a_body_outside_the_ported_shapes_is_refused(endpoint, body, match):
    with pytest.raises(ValueError, match=match):
        convert(endpoint, body, TEMPLATE)


@pytest.mark.parametrize(
    "server, match",
    [({"tokenize": False}, "holds tokenize"), ({**SANITIZE, "x": None}, "x to null")],
)
def test_server_kwargs_outside_the_ported_shapes_are_refused(server, match):
    with pytest.raises(ValueError, match=match):
        convert(CHAT, _chat(_user("q")), TEMPLATE, server)


def test_convert_leaves_the_body_alone():
    turn = {"role": "assistant", "reasoning_content": "r", "tool_calls": [CALL]}
    body = _chat(_user("q"), turn, _user("go"), tools=[TOOL], tool_choice="none")
    kept = copy.deepcopy(body)
    converted = convert(CHAT, body, TEMPLATE)
    converted.tools[0]["function"]["name"] = "changed"
    assert body == kept


def test_chat_request_takes_messages_and_responses_bodies_only():
    with pytest.raises(ValueError, match="makes no chat body"):
        chat_request(CHAT, _chat(_user("q")))
    assert chat_request(RESPONSES, _responses("q", tools=[{"type": "function", "name": "f"}])) == {
        "model": "seamcheck",
        "messages": [_user("q")],
        "tools": [
            {"type": "function", "function": {"name": "f", "description": None, "parameters": None}}
        ],
        "tool_choice": "none",
        "add_special_tokens": True,
    }


# --- the helper's arguments ---------------------------------------------------------------


def test_the_helper_gets_the_conversation_the_tools_and_the_variables_and_continues_a_prefill():
    # vllm@v0.35.0 vllm/entrypoints/openai/chat_completion/protocol.py:683-688
    body = _chat(
        _user("q"),
        {"role": "assistant", "content": "Sure"},
        add_generation_prompt=False,
        continue_final_message=True,
        tools=[TOOL],
        tool_choice="none",
        chat_template_kwargs={"xml_tools": [], "documents": DOCS, **SANITIZE},
    )
    converted = convert(CHAT, body, TEMPLATE)
    assert converted.kwargs == {
        "add_generation_prompt": False,
        "continue_final_message": True,
        "return_dict": False,
        "xml_tools": [],
        "documents": DOCS,
        **SANITIZE,
    }
    helper_body, prefill = helper_args(converted)
    assert prefill is True
    assert helper_body == {
        "messages": converted.conversation,
        "tools": [TOOL],
        "chat_template_kwargs": {"xml_tools": [], "documents": DOCS},
    }
    assert helper_args(convert(CHAT, _chat(_user("q")), TEMPLATE)) == (
        {"messages": [_user("q")]},
        False,
    )


def test_the_helper_takes_only_what_render_library_can_pass():
    neither = convert(CHAT, _chat(_user("q"), add_generation_prompt=False), TEMPLATE)
    with pytest.raises(ValueError, match="generation prompt or continues the final turn"):
        helper_args(neither)
    plain = convert(CHAT, _chat(_user("q")), TEMPLATE)
    with pytest.raises(ValueError, match="return_dict=False"):
        helper_args(plain._replace(kwargs={**plain.kwargs, "return_dict": True}))
    with pytest.raises(ValueError, match="cannot pass padding"):
        helper_args(plain._replace(kwargs={**plain.kwargs, "padding": True}))


def test_a_template_holds_its_variables_as_a_frozenset_and_a_known_content_format():
    assert Template(["a"], developer_role=False).variables == frozenset({"a"})
    assert CONTENT_FORMATS == (STRING, OPENAI) == ("string", "openai")
    with pytest.raises(ValueError, match="unknown content format"):
        Template(frozenset(), developer_role=False, content_format="auto")
