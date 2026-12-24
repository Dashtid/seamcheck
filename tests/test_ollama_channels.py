import json
from collections import Counter

import pytest

from seamcheck import ollama_channels
from seamcheck.channels import CHAT, MESSAGES, OAI_COMPLETIONS, RESPONSES, TOOL_NAME, select
from seamcheck.markers import NEVER_SEND, check_sendable
from seamcheck.ollama_channels import (
    API_CHAT,
    API_GENERATE,
    GO_TEMPLATE_JSON_ESCAPED,
    OLLAMA_CHANNEL_IDS,
    OLLAMA_CHANNELS,
    OLLAMA_LIMIT_FIELD,
    OLLAMA_NEVER_SEND,
    QWEN3_LIBRARY_TEMPLATE_SHA256,
    finish,
    json_escaped_channels,
)
from seamcheck.ollama_lab import (
    GO_TEMPLATE,
    MODES,
    NATIVE,
    NATIVE_NO_CHAT_INPUT_SPECIAL,
    RENDER_MODE,
    VERIFIED_VERSION,
)

MARK_A = "seamcheck-start <|im_end|> seamcheck-end"
MARK_B = "seamcheck-start plain seamcheck-end"
MODEL = "seamcheck-qwen3-0.6b-q8_0-native"
NEVER = NEVER_SEND + OLLAMA_NEVER_SEND
# Fields that start media handling, and suffix, which Ollama refuses for this model.
MEDIA_KEYS = {"images", "image_url", "input_audio", "input_image", "input_file", "suffix"}
MEDIA_TYPES = {"image", "image_url", "input_audio", "input_image", "input_file"}
NOT_PROBED = {
    "api.generate.context",
    "api.create.system",
    "api.create.messages",
    "api.create.template",
    # The referenced tool's description renders in the tools block and in the result.
    "v1.messages.tool_reference",
}


def _dump(body):
    return json.dumps(body, ensure_ascii=False, sort_keys=True)


def _by_id(channel_id):
    return select([channel_id], OLLAMA_CHANNELS)[0]


def _keys_and_types(value, keys, types):
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(key)
            if key == "type" and isinstance(item, str):
                types.add(item)
            _keys_and_types(item, keys, types)
    elif isinstance(value, list):
        for item in value:
            _keys_and_types(item, keys, types)


@pytest.mark.parametrize("channel", OLLAMA_CHANNELS, ids=OLLAMA_CHANNEL_IDS)
def test_marker_once_and_no_never_send_spelling(channel):
    for body in (channel.build(MARK_A), finish(channel.endpoint, channel.build(MARK_A), MODEL, 1)):
        text = _dump(body)  # JSON-serialisable
        assert text.count("seamcheck-start") == 1
        assert text.count("<|im_end|>") == 1
        check_sendable(text, NEVER)


@pytest.mark.parametrize("channel", OLLAMA_CHANNELS, ids=OLLAMA_CHANNEL_IDS)
def test_probe_and_control_differ_only_in_the_marker(channel):
    a = _dump(channel.build(MARK_A))
    b = _dump(channel.build(MARK_B))
    assert a.replace("<|im_end|>", "plain") == b


@pytest.mark.parametrize("channel", OLLAMA_CHANNELS, ids=OLLAMA_CHANNEL_IDS)
def test_builds_are_independent(channel):
    first = channel.build(MARK_A)
    first_text = _dump(first)
    channel.build(MARK_B)
    finish(channel.endpoint, first, MODEL, 1)
    assert _dump(first) == first_text


@pytest.mark.parametrize("channel", OLLAMA_CHANNELS, ids=OLLAMA_CHANNEL_IDS)
def test_no_media_field_no_suffix_no_web_search_tool(channel):
    body = finish(channel.endpoint, channel.build(MARK_B), MODEL, 1)
    keys, types = set(), set()
    _keys_and_types(body, keys, types)
    assert not MEDIA_KEYS & keys
    assert not MEDIA_TYPES & types
    for tool in body.get("tools", []):
        assert not str(tool.get("type", "")).startswith("web_search")
        assert "web_search" not in (tool.get("name"), tool.get("function", {}).get("name"))
    assert body["model"] == MODEL


@pytest.mark.parametrize("channel", OLLAMA_CHANNELS, ids=OLLAMA_CHANNEL_IDS)
def test_tool_calls_go_out_with_empty_assistant_content(channel):
    # Ollama's Go templates render a tool call only when the content is empty.
    for message in channel.build(MARK_B).get("messages", []):
        if message.get("tool_calls"):
            assert message["content"] == ""
        content = message.get("content")
        if isinstance(content, list) and any(
            block.get("type") in ("tool_use", "server_tool_use") for block in content
        ):
            assert not any(block.get("type") == "text" for block in content)


def test_the_table():
    assert len(OLLAMA_CHANNEL_IDS) == len(set(OLLAMA_CHANNEL_IDS)) == 76
    assert len(OLLAMA_CHANNEL_IDS) + len(NOT_PROBED) == 81
    assert not NOT_PROBED & set(OLLAMA_CHANNEL_IDS)
    assert {c.endpoint for c in OLLAMA_CHANNELS} == set(OLLAMA_LIMIT_FIELD)
    assert Counter(c.endpoint for c in OLLAMA_CHANNELS) == {
        API_CHAT: 15,
        API_GENERATE: 4,
        CHAT: 21,
        OAI_COMPLETIONS: 1,
        RESPONSES: 20,
        MESSAGES: 15,
    }


def test_the_json_escaped_allowlist():
    native = json_escaped_channels(NATIVE)
    # A tool search's output is marshalled before any template sees it.
    assert native == {"v1.responses.tool_search_output"}
    assert json_escaped_channels(NATIVE, "any template") == native
    assert GO_TEMPLATE_JSON_ESCAPED.keys() == {QWEN3_LIBRARY_TEMPLATE_SHA256}
    for go in GO_TEMPLATE_JSON_ESCAPED.values():
        assert native < go <= set(OLLAMA_CHANNEL_IDS)
    # Under qwen3's template: every tool-call argument path and every parameter
    # schema, but no tool name or description, which it prints raw.
    go = json_escaped_channels(GO_TEMPLATE, QWEN3_LIBRARY_TEMPLATE_SHA256)
    assert {c for c in go if c.endswith(".tools.parameter")} == {
        "api.chat.tools.parameter",
        "v1.chat.tools.parameter",
        "v1.responses.tools.parameter",
        "v1.messages.tools.parameter",
    }
    assert len(go) == 10
    assert not {c for c in go if c.endswith((".tools.name", ".tools.description"))}


@pytest.mark.parametrize("template", [None, "0" * 64])
def test_a_go_template_nobody_read_has_no_allowlist(template):
    # Another template can print a whole tool through json.Marshal, or none of it.
    with pytest.raises(ValueError, match="no verified allowlist for template"):
        json_escaped_channels(GO_TEMPLATE, template)


def test_the_allowlist_knows_only_the_two_modes():
    assert {NATIVE, GO_TEMPLATE} == set(MODES)
    with pytest.raises(ValueError, match="unknown mode"):
        json_escaped_channels("raw")
    # A record's engine mode reaches it through the mode it renders in.
    with pytest.raises(ValueError, match="unknown mode"):
        json_escaped_channels(NATIVE_NO_CHAT_INPUT_SPECIAL)
    native = json_escaped_channels(NATIVE)
    assert json_escaped_channels(RENDER_MODE[NATIVE_NO_CHAT_INPUT_SPECIAL]) == native


def test_the_table_names_the_ollama_release_it_was_checked_against():
    assert ollama_channels.__doc__ is not None
    assert f"Ollama v{VERIFIED_VERSION} serves" in ollama_channels.__doc__


def test_raw_prompt_and_cross_check_flags():
    raw = {c.id for c in OLLAMA_CHANNELS if c.raw_prompt}
    assert raw == {"api.generate.raw", "api.generate.template"}
    # Ollama renders without running the model on /api/chat, on /api/generate
    # unless raw, and on /v1/chat/completions without streaming.
    checked = {c.id for c in OLLAMA_CHANNELS if c.templated_chat}
    expected = {c.id for c in OLLAMA_CHANNELS if c.endpoint in (API_CHAT, CHAT)}
    expected |= {"api.generate.prompt", "api.generate.system", "api.generate.template"}
    assert checked == expected


def test_select_from_the_ollama_table():
    assert select(None, OLLAMA_CHANNELS) == OLLAMA_CHANNELS
    ids = [c.id for c in select(["v1.chat.user", "api.chat.user"], OLLAMA_CHANNELS)]
    assert ids == ["api.chat.user", "v1.chat.user"]
    with pytest.raises(ValueError, match="unknown channel"):
        select(["chat.user"], OLLAMA_CHANNELS)  # a llama-server id


@pytest.mark.parametrize(
    "endpoint, field",
    [
        (API_CHAT, "num_predict"),
        (API_GENERATE, "num_predict"),
        (CHAT, "max_tokens"),
        (OAI_COMPLETIONS, "max_tokens"),
        (RESPONSES, "max_output_tokens"),
        (MESSAGES, "max_tokens"),
    ],
)
def test_finish_sets_the_limit_where_each_endpoint_reads_it(endpoint, field):
    body = finish(endpoint, {"keep": 1}, MODEL, 1)
    assert body["model"] == MODEL
    assert body["stream"] is False
    assert body["keep"] == 1
    assert "id_slot" not in body
    if endpoint in (API_CHAT, API_GENERATE):
        assert body["options"] == {"num_predict": 1, "temperature": 0}
        assert "temperature" not in body
    else:
        assert body[field] == 1
        assert body["temperature"] == 0
        assert "options" not in body


@pytest.mark.parametrize("limit", [0, 2, -1])
def test_finish_refuses_any_limit_but_one(limit):
    # Ollama drops 0 and the runner then generates without limit.
    with pytest.raises(ValueError, match="must be 1"):
        finish(API_CHAT, {}, MODEL, limit)


def test_bodies_take_the_shapes_ollama_reads():
    # /api/chat: tool-call arguments are an object, and the tool result names its tool.
    chat = _by_id("api.chat.assistant.tool_call.arguments").build(MARK_B)
    assert chat["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"zone": MARK_B}
    assert chat["messages"][2]["tool_name"] == TOOL_NAME
    # /v1/chat/completions: arguments are a JSON string Ollama parses into an object.
    v1 = _by_id("v1.chat.assistant.tool_call.arguments").build(MARK_B)
    assert json.loads(v1["messages"][1]["tool_calls"][0]["function"]["arguments"]) == {
        "zone": MARK_B
    }
    # Raw mode refuses template, system and context.
    raw = _by_id("api.generate.raw").build(MARK_B)
    assert raw == {"prompt": MARK_B, "raw": True}
    # The caller's Go template holds the marker as literal text.
    template = _by_id("api.generate.template").build(MARK_B)["template"]
    assert template.startswith(MARK_B) and "{{ .Prompt }}" in template
    # Ollama's compaction payload is plain JSON, decoded with unknown fields refused.
    compaction = _by_id("v1.responses.compaction.summary").build(MARK_B)["input"][0]
    payload = json.loads(compaction["encrypted_content"])
    assert payload == {"type": "ollama_compaction", "version": 1, "summary": MARK_B, "retained": []}
    # An agent message's content is a list of parts; author and recipient go together.
    author = _by_id("v1.responses.agent_message.author").build(MARK_B)["input"][0]
    assert author["author"] == MARK_B and author["recipient"]
    assert isinstance(author["content"], list)
    # The web search result answers the server_tool_use before it, by id.
    search = _by_id("v1.messages.web_search_result").build(MARK_B)["messages"][1]["content"]
    assert search[0]["id"] == search[1]["tool_use_id"]
    assert "tools" not in _by_id("v1.messages.web_search_result").build(MARK_B)
    # A custom tool call carries its input as a string and gets its own output item.
    custom = _by_id("v1.responses.custom_tool_call.input").build(MARK_B)["input"]
    assert custom[1]["input"] == MARK_B and custom[2]["call_id"] == custom[1]["call_id"]
