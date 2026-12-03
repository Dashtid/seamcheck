import pytest

from seamcheck.gguf import SpecialToken
from seamcheck.markers import (
    CONTROL_WORD,
    END,
    NEGATIVE_CONTROL,
    START,
    check_sendable,
    control_marker,
    forbidden_strings,
    hold_back_reason,
    is_media_placeholder,
    make_marker,
    select_literals,
)

SPECIAL = [
    SpecialToken(10, "<|im_end|>", "CONTROL"),
    SpecialToken(11, "<|image_pad|>", "CONTROL"),
    SpecialToken(12, "<think>", "USER_DEFINED"),
    SpecialToken(13, "<|vision_start|>", "CONTROL"),
    SpecialToken(14, "<start_of_image>", "CONTROL"),
    SpecialToken(15, "", "CONTROL"),
    SpecialToken(16, "<|AUDIO|>", "CONTROL"),
]


def test_marker_shape():
    assert make_marker("<x>") == f"{START} <x> {END}"
    assert control_marker() == make_marker(CONTROL_WORD)


def test_select_literals_holds_back_media_and_empty_tokens():
    literals, held = select_literals(SPECIAL)
    assert [x.text for x in literals] == ["<|im_end|>", "<think>", NEGATIVE_CONTROL]
    assert literals[-1].id is None
    assert {t.id for t in held} == {11, 13, 14, 15, 16}


@pytest.mark.parametrize(
    "text, expected",
    [
        ("<|image_pad|>", True),
        ("<|video_pad|>", True),
        ("<|vision_end|>", True),
        ("<__media__>", True),
        ("<image_soft_token>", True),
        ("<|im_end|>", False),
        ("<tool_call>", False),
        ("<|fim_prefix|>", False),
    ],
)
def test_media_placeholder_names(text, expected):
    assert is_media_placeholder(text) is expected


def test_hold_back_reasons():
    _, held = select_literals(SPECIAL)
    reasons = {t.id: hold_back_reason(t) for t in held}
    assert reasons[11].startswith("name marks it as media")
    assert reasons[15] == "empty or whitespace spelling"


def test_forbidden_strings_and_check():
    _, held = select_literals(SPECIAL)
    forbidden = forbidden_strings(held)
    assert "<__media__>" in forbidden
    assert "<|image_pad|>" in forbidden
    assert "" not in forbidden  # an empty spelling would match every body
    check_sendable('{"content": "seamcheck-start <|im_end|> seamcheck-end"}', forbidden)
    with pytest.raises(ValueError, match="image_pad"):
        check_sendable('{"content": "x <|image_pad|> y"}', forbidden)
