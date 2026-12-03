import json

import pytest

from seamcheck.channels import CHANNEL_IDS, CHANNELS, LIMIT_FIELD, select

MARK_A = "seamcheck-start <|im_end|> seamcheck-end"
MARK_B = "seamcheck-start plain seamcheck-end"


def _dump(body):
    return json.dumps(body, ensure_ascii=False, sort_keys=True)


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
    assert all(c.endpoint == "/v1/chat/completions" for c in CHANNELS if c.templated_chat)


def test_select():
    assert select(None) == CHANNELS
    assert [c.id for c in select(["chat.tool", "chat.user"])] == ["chat.user", "chat.tool"]
    with pytest.raises(ValueError, match="nope"):
        select(["nope"])
