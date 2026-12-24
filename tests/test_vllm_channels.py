"""vLLM's render table and finish_render: which channels, which routes, what each request shares."""

from __future__ import annotations

import copy

import pytest

from seamcheck.channels import (
    CHANNELS,
    CHAT,
    COMPLETION,
    INFILL,
    KWARG,
    MESSAGES,
    OAI_COMPLETIONS,
    RESPONSES,
)
from seamcheck.hf_channels import LIBRARY_CHANNELS, SERVE_CHANNELS
from seamcheck.markers import control_marker
from seamcheck.vllm_channels import (
    CHAT_SHAPED,
    OFF,
    RENDER_CHANNEL_IDS,
    RENDER_CHANNELS,
    RENDER_MODES,
    RENDER_PATHS,
    REQUEST,
    SERVED_MODEL,
    SERVER,
    finish_render,
    render_channels,
)

V01 = {c.id: c for c in CHANNELS}
SERVE = {c.id: c for c in SERVE_CHANNELS}
LIBRARY = {c.id: c for c in LIBRARY_CHANNELS}
RENDER = {c.id: c for c in RENDER_CHANNELS}
KWARG_IDS = ("kwargs.xml_tools.description", "kwargs.python_tools.description")
# A template that reads neither variable, and one that reads both.
PLAIN_TEMPLATE = ("add_generation_prompt", "enable_thinking", "messages", "tools")
TOOLS_TEMPLATE = (*PLAIN_TEMPLATE, "python_tools", "xml_tools")
SANITIZE = {"sanitize_control_tokens": True}


def _finished(channel_id, mode=OFF):
    channel = RENDER[channel_id]
    return finish_render(channel.endpoint, channel.build(control_marker()), mode)


def _keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


# --- the table -------------------------------------------------------------------


def test_the_table_holds_44_channels_by_api():
    by_endpoint = {}
    for channel in RENDER_CHANNELS:
        by_endpoint[channel.endpoint] = by_endpoint.get(channel.endpoint, 0) + 1
    assert by_endpoint == {CHAT: 24, RESPONSES: 10, MESSAGES: 9, OAI_COMPLETIONS: 1}
    assert len(RENDER_CHANNEL_IDS) == len(set(RENDER_CHANNEL_IDS)) == 44


@pytest.mark.parametrize(
    "variables, marks_kwargs, count",
    [(PLAIN_TEMPLATE, True, 42), (TOOLS_TEMPLATE, True, 44), (TOOLS_TEMPLATE, False, 42)],
    ids=["neither-variable", "both-variables", "kwargs-unmarked"],
)
def test_a_template_variable_channel_is_kept_only_where_the_template_reads_it(
    variables, marks_kwargs, count
):
    kept, skipped = render_channels(variables, marks_kwargs)
    assert len(kept) == count
    assert skipped == (() if count == 44 else KWARG_IDS)
    assert [c.id for c in kept] == [i for i in RENDER_CHANNEL_IDS if i not in skipped]


def test_each_template_variable_channel_needs_its_own_variable():
    _, skipped = render_channels((*PLAIN_TEMPLATE, "xml_tools"), True)
    assert skipped == ("kwargs.python_tools.description",)


def test_the_table_reuses_the_other_tables_channels():
    chat = [c for c in SERVE_CHANNELS if c.endpoint == CHAT]
    assert [c.id for c in RENDER_CHANNELS[:22]] == [c.id for c in chat]
    for channel in RENDER_CHANNELS:
        if channel.id == "chat.assistant.prefill":
            continue
        source = SERVE.get(channel.id) or LIBRARY.get(channel.id) or V01[channel.id]
        assert channel is source, channel.id
    # Over HTTP the arguments' key travels in a JSON string, as for serve.
    assert (
        RENDER["chat.assistant.tool_call.arguments.key"]
        is SERVE["chat.assistant.tool_call.arguments.key"]
    )
    assert [RENDER[i].placement for i in KWARG_IDS] == [KWARG, KWARG]


def test_the_table_leaves_out_what_vllm_refuses_repeats_or_never_receives():
    left_out = (
        "messages.document",
        "chat.assistant.reasoning.field",
        "chat.assistant.tool_call.arguments.dict",
        "chat.template_kwargs.messages",
        "completion.prompt",
        "infill.prompt",
        "chat.assistant.tool_call.arguments.key.number",
        "chat.template_kwargs.tools.key.number",
        "responses.function_call.arguments.key.number",
        "messages.tool_use.input.key.number",
    )
    for channel_id in left_out:
        assert channel_id not in RENDER_CHANNEL_IDS


# --- routes and model ----------------------------------------------------------------


def test_each_api_has_its_render_route_and_every_request_names_the_served_model():
    assert RENDER_PATHS == {
        CHAT: "/v1/chat/completions/render",
        RESPONSES: "/v1/responses/render",
        MESSAGES: "/v1/messages/render",
        OAI_COMPLETIONS: "/v1/completions/render",
    }
    assert SERVED_MODEL == "seamcheck"
    for channel in RENDER_CHANNELS:
        finished = _finished(channel.id)
        assert next(iter(finished)) == "model" and finished["model"] == SERVED_MODEL
    for endpoint in (COMPLETION, INFILL, "/apply-template"):
        with pytest.raises(ValueError, match="has no"):
            finish_render(endpoint, {"prompt": "x"})
    with pytest.raises(ValueError, match="names the model 'seamcheck'"):
        finish_render(MESSAGES, {**V01["messages.user"].build("x"), "model": "other"})


def test_a_completions_request_is_its_prompt_alone():
    assert _finished("v1.completions.prompt") == {"model": SERVED_MODEL, "prompt": control_marker()}
    with pytest.raises(ValueError, match="prompt alone"):
        finish_render(OAI_COMPLETIONS, {"prompt": "x", "max_tokens": 1})


# --- tool_choice, max_tokens and prefill ------------------------------------------------


def test_chat_with_tools_chooses_none_and_without_tools_chooses_nothing():
    assert _finished("chat.tools.description")["tool_choice"] == "none"
    assert _finished("chat.assistant.tool_call.arguments")["tool_choice"] == "none"
    assert "tool_choice" not in _finished("chat.user")


def test_messages_ask_for_one_token_and_choose_no_tool():
    with_tools = _finished("messages.tool_use.name")
    assert (with_tools["max_tokens"], with_tools["tool_choice"]) == (1, {"type": "none"})
    without = _finished("messages.user")
    assert without["max_tokens"] == 1 and "tool_choice" not in without


def test_a_responses_request_goes_as_it_is_built():
    for channel in RENDER_CHANNELS:
        if channel.endpoint == RESPONSES:
            body = channel.build(control_marker())
            assert _finished(channel.id) == {"model": SERVED_MODEL, **body}


def test_the_prefill_continues_the_final_assistant_turn():
    body = _finished("chat.assistant.prefill")
    assert body["continue_final_message"] is True and body["add_generation_prompt"] is False
    v01 = V01["chat.assistant.prefill"].build(control_marker())
    assert body["messages"] == v01["messages"]
    prefill = RENDER["chat.assistant.prefill"]
    assert prefill.field != V01["chat.assistant.prefill"].field
    assert (prefill.endpoint, prefill.templated_chat) == (CHAT, True)


# --- modes -------------------------------------------------------------------------


def test_request_mode_asks_for_the_sanitizer_on_chat_shaped_requests_only():
    assert RENDER_MODES == (OFF, REQUEST, SERVER)
    for channel in RENDER_CHANNELS:
        off = _finished(channel.id)
        request = _finished(channel.id, REQUEST)
        assert "tokenize" not in set(_keys(request))
        if channel.endpoint in CHAT_SHAPED:
            own = off.get("chat_template_kwargs") or {}
            assert request == {**off, "chat_template_kwargs": {**own, **SANITIZE}}
        else:
            assert request == off
        # Server mode switches the sanitizer on the server's command line, not in the body.
        assert _finished(channel.id, SERVER) == off
    documents = _finished("chat.template_kwargs.documents", REQUEST)["chat_template_kwargs"]
    assert set(documents) == {"documents", "sanitize_control_tokens"}
    with pytest.raises(ValueError, match="not 'on'"):
        finish_render(CHAT, {"messages": []}, "on")


def test_finish_render_leaves_the_body_it_is_given_alone():
    body = RENDER["chat.template_kwargs.documents"].build("x")
    kept = copy.deepcopy(body)
    finished = finish_render(CHAT, body, REQUEST)
    assert body == kept
    finished["chat_template_kwargs"]["documents"].append({})
    assert body == kept


# --- refused before sending -----------------------------------------------------------


@pytest.mark.parametrize(
    "field", ["kv_transfer_params", "previous_response_id", "chat_template", "stream"]
)
@pytest.mark.parametrize("endpoint", [CHAT, RESPONSES, MESSAGES])
def test_a_field_no_request_sets_is_refused(endpoint, field):
    with pytest.raises(ValueError, match=f"may not set {field}"):
        finish_render(endpoint, {"messages": [], field: None})


@pytest.mark.parametrize(
    "key",
    [
        "tokenize",
        "padding",
        "max_length",
        "tokenizer_kwargs",
        "return_dict",
        "return_tensors",
        "chat_template",
    ],
)
def test_a_key_the_server_owns_is_refused_in_chat_template_kwargs(key):
    body = {"messages": [], "chat_template_kwargs": {key: False}}
    with pytest.raises(ValueError, match=f"chat_template_kwargs may not set {key}"):
        finish_render(CHAT, body)


def test_chat_template_kwargs_must_be_an_object():
    with pytest.raises(ValueError, match="must be an object"):
        finish_render(CHAT, {"messages": [], "chat_template_kwargs": []})


@pytest.mark.parametrize(
    "body",
    [
        {"messages": [], "sanitize_control_tokens": True},
        {"messages": [], "chat_template_kwargs": {"sanitize_control_tokens": False}},
        {"messages": [{"role": "user", "content": "x", "sanitize_control_tokens": True}]},
    ],
    ids=["top-level", "kwargs", "nested"],
)
@pytest.mark.parametrize("mode", RENDER_MODES)
def test_a_body_never_sets_the_sanitizer_itself(body, mode):
    with pytest.raises(ValueError, match="may not set sanitize_control_tokens itself"):
        finish_render(CHAT, body, mode)
