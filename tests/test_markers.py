import json

import pytest

from seamcheck.gguf import SpecialToken
from seamcheck.markers import ADDED as HF_ADDED
from seamcheck.markers import (
    CONTROL_WORD,
    END,
    FAMILY_MIN,
    NEGATIVE_CONTROL,
    NEVER_SEND,
    SANITIZER_MARKERS,
    START,
    Literal,
    check_sendable,
    control_marker,
    forbidden_strings,
    group_families,
    hold_back_reason,
    is_media_placeholder,
    make_marker,
    select_literals,
)
from seamcheck.markers import SPECIAL as HF_SPECIAL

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


NEGATIVE = Literal(NEGATIVE_CONTROL, None, "NEGATIVE_CONTROL")


def _numbered(count, spelling="<|reserved_special_token_{}|>", first_id=100, ltype="CONTROL"):
    return [Literal(spelling.format(n), first_id + n, ltype) for n in range(count)]


def test_a_large_family_goes_through_its_first_and_last_member():
    named = Literal("<|eot_id|>", 9, "CONTROL")
    reserved = _numbered(FAMILY_MIN + 2)
    probed, families = group_families([named, *reserved, NEGATIVE])
    assert probed == [named, reserved[0], reserved[-1], NEGATIVE]
    [family] = families
    assert family.pattern == "<|reserved_special_token_{n}|>"
    assert family.type == "CONTROL"
    assert family.members == tuple(reserved)
    assert family.probed == (reserved[0], reserved[-1])
    assert family.represented == tuple(reserved[1:-1])


def test_a_familys_ends_are_its_lowest_and_highest_ids():
    ids = [300, 7, 250, 8, 9, 10, 11, 12, 13]
    members = [Literal(f"<unused{n}>", token_id, "CONTROL") for n, token_id in enumerate(ids)]
    probed, [family] = group_families(members)
    assert [m.id for m in family.members] == [7, 8, 9, 10, 11, 12, 13, 250, 300]
    assert probed == [members[0], members[1]]  # list order kept: id 300, then id 7


def test_numbers_of_any_length_make_one_family():
    # Llama 3.2 numbers its reserved tokens 0 to 247: one, two and three digits.
    members = _numbered(12)
    probed, [family] = group_families(members)
    assert family.pattern == "<|reserved_special_token_{n}|>"
    assert family.members == tuple(members)
    assert probed == [members[0], members[-1]]


def test_a_member_the_chat_template_writes_joins_no_family():
    # Some templates use a numbered token as a turn marker.
    members = _numbered(FAMILY_MIN + 2)
    template = "{{ '<|reserved_special_token_4|>' + message.content }}"
    probed, [family] = group_families(members, templates=(None, template))
    assert members[4] in probed
    assert members[4] not in family.members
    assert len(family.members) == FAMILY_MIN + 1
    # Left below the threshold, the rest are sent whole.
    probed, families = group_families(members[:FAMILY_MIN], templates=(template,))
    assert families == []
    assert probed == members[:FAMILY_MIN]


def test_small_groups_and_spellings_without_numbers_are_sent_whole():
    seven = _numbered(FAMILY_MIN - 1)
    plain = [Literal(f"<tag{'x' * n}>", 500 + n, "CONTROL") for n in range(FAMILY_MIN)]
    probed, families = group_families([*seven, *plain, NEGATIVE])
    assert families == []
    assert probed == [*seven, *plain, NEGATIVE]


def test_a_family_never_mixes_types_or_shapes():
    control = _numbered(FAMILY_MIN, "<x{}>", 100)
    user = _numbered(FAMILY_MIN, "<x{}>", 200, "USER_DEFINED")
    before = _numbered(FAMILY_MIN, "<{}x>", 300)
    grid = [
        Literal(f"<|row_{r}_col_{c}|>", 400 + 10 * r + c, "CONTROL")
        for r in range(3)
        for c in range(3)
    ]
    _, families = group_families([*control, *user, *before, *grid])
    shapes = [(f.pattern, f.type, len(f.members)) for f in families]
    assert shapes == [
        ("<x{n}>", "CONTROL", FAMILY_MIN),
        ("<x{n}>", "USER_DEFINED", FAMILY_MIN),
        ("<{n}x>", "CONTROL", FAMILY_MIN),
        ("<|row_{n}_col_{n}|>", "CONTROL", 9),
    ]


def test_the_negative_control_never_joins_a_family():
    lookalikes = [Literal(f"<|seamcheck{n}|>", 600 + n, "CONTROL") for n in range(FAMILY_MIN)]
    probed, [family] = group_families([*lookalikes, NEGATIVE])
    assert NEGATIVE not in family.members
    assert probed[-1] == NEGATIVE


def test_forbidden_strings_and_check():
    _, held = select_literals(SPECIAL)
    forbidden = forbidden_strings(held)
    assert "<__media__>" in forbidden
    assert "<|image_pad|>" in forbidden
    assert "" not in forbidden  # an empty spelling would match every body
    check_sendable('{"content": "seamcheck-start <|im_end|> seamcheck-end"}', forbidden)
    with pytest.raises(ValueError, match="image_pad"):
        check_sendable('{"content": "x <|image_pad|> y"}', forbidden)


def test_whitespace_spellings_are_held_back_and_never_forbidden():
    tokens = [
        SpecialToken(20, "\n", HF_ADDED),
        SpecialToken(21, "  ", HF_SPECIAL),
        SpecialToken(22, "\t\n", "USER_DEFINED"),
        SpecialToken(23, "<|turn|>", HF_SPECIAL),
    ]
    literals, held = select_literals(tokens)
    assert [x.text for x in literals] == ["<|turn|>", NEGATIVE_CONTROL]
    assert [hold_back_reason(t) for t in held] == ["empty or whitespace spelling"] * 3
    # A whitespace spelling would match nearly every body.
    assert forbidden_strings(held) == NEVER_SEND + SANITIZER_MARKERS


def test_hugging_face_types_are_sent_like_gguf_ones():
    tokens = [SpecialToken(30, "<|turn|>", HF_SPECIAL), SpecialToken(31, "<step>", HF_ADDED)]
    literals, held = select_literals(tokens)
    assert literals == [
        Literal("<|turn|>", 30, HF_SPECIAL),
        Literal("<step>", 31, HF_ADDED),
        NEGATIVE,
    ]
    assert held == []


def test_a_family_never_mixes_hugging_face_types():
    special = _numbered(FAMILY_MIN, "<|lane_{}|>", 100, HF_SPECIAL)
    added = _numbered(FAMILY_MIN, "<|lane_{}|>", 200, HF_ADDED)
    _, families = group_families([*special, *added])
    assert [(f.pattern, f.type, len(f.members)) for f in families] == [
        ("<|lane_{n}|>", HF_SPECIAL, FAMILY_MIN),
        ("<|lane_{n}|>", HF_ADDED, FAMILY_MIN),
    ]


def test_the_sanitizer_markers_are_never_sent():
    forbidden = forbidden_strings([])
    for marker in ("\U000f0000", "\U000f0001"):
        assert marker in forbidden
        body = json.dumps({"content": make_marker(marker)}, ensure_ascii=False)
        with pytest.raises(ValueError, match="refusing to send"):
            check_sendable(body, forbidden)
        # Whatever the caller passes as forbidden.
        with pytest.raises(ValueError, match="refusing to send"):
            check_sendable(f"rendered {marker} text", ())


def test_a_spelling_holding_a_sanitizer_marker_is_held_back():
    tokens = [
        SpecialToken(40, "<|a\U000f0000|>", HF_SPECIAL),
        SpecialToken(41, "<|image\U000f0001|>", HF_SPECIAL),
        SpecialToken(42, "<|b\U000f0001|>", "USER_DEFINED"),
    ]
    literals, held = select_literals(tokens, never_send=("<|b",))
    assert literals == [NEGATIVE]
    # v0.1's reasons come first for a spelling that has one.
    assert [hold_back_reason(t, ("<|b",)) for t in held] == [
        "contains a sanitizer marker, U+F0000 or U+F0001 (never sent)",
        "name marks it as media (multimodal placeholder)",
        "contains a media spelling of the engine (never sent)",
    ]
