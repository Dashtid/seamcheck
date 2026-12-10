"""A label explains a control-token verdict only where the sanitizer was in effect."""

import re

import pytest

from seamcheck.labels import (
    DICT_KEY,
    DOCUMENTED,
    KEY_OBJECT,
    KEY_STRING,
    KWARG,
    LABELS,
    LEAK,
    OUTSIDE_CONTROL_SET,
    PLACEMENTS,
    VALUE,
    implied_label,
    label_for,
)
from seamcheck.markers import NEGATIVE_CONTROL
from seamcheck.probe import CONTROL_TOKEN, ERROR, TEXT, VERDICTS

OTHER_VERDICTS = [v for v in VERDICTS if v != CONTROL_TOKEN]
NOT_A_KEY_OBJECT = [VALUE, KEY_STRING, KWARG]
SOURCE = "https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/"
URL = re.compile(re.escape(SOURCE) + r"([a-z_/]+\.py)#L([0-9]+)-L([0-9]+)")


def label(
    verdict=CONTROL_TOKEN,
    *,
    sanitizer_effective=True,
    raw_prompt=False,
    placement=VALUE,
    in_control_set=True,
):
    return label_for(
        verdict,
        sanitizer_effective=sanitizer_effective,
        raw_prompt=raw_prompt,
        placement=placement,
        in_control_set=in_control_set,
    )


def test_the_labels_and_placements():
    assert LABELS == ("leak", "limit:dict-key", "limit:outside-control-set")
    assert PLACEMENTS == ("value", "key-object", "key-string", "kwarg")


@pytest.mark.parametrize("placement", NOT_A_KEY_OBJECT)
def test_a_literal_in_the_control_set_that_arrives_as_its_token_is_a_leak(placement):
    assert label(placement=placement, in_control_set=True) == LEAK


@pytest.mark.parametrize("placement", NOT_A_KEY_OBJECT)
def test_a_literal_outside_the_control_set_is_a_documented_limit(placement):
    assert label(placement=placement, in_control_set=False) == OUTSIDE_CONTROL_SET


@pytest.mark.parametrize("in_control_set", [True, False])
def test_a_dict_key_the_request_carries_wins_over_the_control_set(in_control_set):
    assert label(placement=KEY_OBJECT, in_control_set=in_control_set) == DICT_KEY


def test_a_key_inside_a_json_string_the_server_parses_is_a_leak():
    # The request carried a string there; the server made the dict.
    assert label(placement=KEY_STRING, in_control_set=True) == LEAK


@pytest.mark.parametrize("verdict", OTHER_VERDICTS)
@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("in_control_set", [True, False])
@pytest.mark.parametrize("raw_prompt", [False, True])
def test_no_other_verdict_is_labelled(verdict, placement, in_control_set, raw_prompt):
    assert (
        label(verdict, raw_prompt=raw_prompt, placement=placement, in_control_set=in_control_set)
        is None
    )


@pytest.mark.parametrize("verdict", VERDICTS)
@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("in_control_set", [True, False, None])
@pytest.mark.parametrize("raw_prompt", [False, True])
def test_nothing_is_labelled_without_the_sanitizer(verdict, placement, in_control_set, raw_prompt):
    assert (
        label(
            verdict,
            sanitizer_effective=False,
            raw_prompt=raw_prompt,
            placement=placement,
            in_control_set=in_control_set,
        )
        is None
    )


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("in_control_set", [True, False])
def test_a_raw_prompt_channel_is_never_labelled(placement, in_control_set):
    assert label(raw_prompt=True, placement=placement, in_control_set=in_control_set) is None


@pytest.mark.parametrize("verdict", VERDICTS)
@pytest.mark.parametrize("raw_prompt", [False, True])
def test_an_unknown_control_set_with_the_sanitizer_on_is_a_programming_error(verdict, raw_prompt):
    with pytest.raises(ValueError, match="in_control_set"):
        label(verdict, raw_prompt=raw_prompt, in_control_set=None)


@pytest.mark.parametrize("sanitizer_effective", [True, False])
@pytest.mark.parametrize("placement", ["key", "", "VALUE"])
def test_an_unknown_placement_is_a_programming_error(sanitizer_effective, placement):
    with pytest.raises(ValueError, match="placement"):
        label(sanitizer_effective=sanitizer_effective, placement=placement)


@pytest.mark.parametrize("verdict", ["control_token", "leak", ""])
def test_an_unknown_verdict_is_a_programming_error(verdict):
    with pytest.raises(ValueError, match="verdict"):
        label(verdict)


def test_every_label_comes_from_labels():
    seen = {
        label(verdict, placement=placement, in_control_set=in_set)
        for verdict in VERDICTS
        for placement in PLACEMENTS
        for in_set in (True, False)
    }
    assert seen == {None, *LABELS}


def recorded(verdict=CONTROL_TOKEN, placement=VALUE, in_control_set=True, effective=True):
    """An observation as a backend run records it, with the evidence its label rests on."""
    return {
        "literal": "<a>",
        "id": 7,
        "type": "SPECIAL",
        "verdict": verdict,
        "evidence": {
            "placement": placement,
            "in_control_set": in_control_set,
            "sanitizer_effective": effective,
        },
    }


@pytest.mark.parametrize("verdict", VERDICTS)
@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("in_control_set", [True, False])
@pytest.mark.parametrize("effective", [True, False])
@pytest.mark.parametrize("raw_prompt", [False, True])
def test_the_implied_label_is_label_for_over_the_recorded_evidence(
    verdict, placement, in_control_set, effective, raw_prompt
):
    observation = recorded(verdict, placement, in_control_set, effective)
    assert implied_label(observation, raw_prompt) == label(
        verdict,
        sanitizer_effective=effective,
        raw_prompt=raw_prompt,
        placement=placement,
        in_control_set=in_control_set,
    )


def test_the_implied_label_reads_the_verdict_before_a_drift():
    drifted = {**recorded(), "verdict": ERROR, "verdict_before_drift": CONTROL_TOKEN}
    assert implied_label(drifted, False) == LEAK
    # An error, or a verdict that was text before the drift, gives none.
    assert implied_label({**recorded(), "verdict": ERROR}, False) is None
    assert implied_label({**drifted, "verdict_before_drift": TEXT}, False) is None


def test_no_evidence_and_the_negative_control_imply_no_label():
    observation = recorded()
    del observation["evidence"]
    # A run that labels nothing records no evidence; raw_prompt is then not read.
    assert implied_label(observation, None) is None
    negative = {**recorded(), "literal": NEGATIVE_CONTROL, "id": None, "type": "NEGATIVE_CONTROL"}
    assert implied_label(negative, False) is None
    # Unknown control-set membership is allowed while the sanitizer is not in effect.
    assert implied_label(recorded(in_control_set=None, effective=False), False) is None


@pytest.mark.parametrize(
    "observation, raw_prompt",
    [
        ({**recorded(), "evidence": None}, False),
        ({**recorded(), "evidence": [VALUE, True, True]}, False),
        (recorded(placement="key"), False),
        (recorded(placement=None), False),
        (recorded(in_control_set=None), False),
        (recorded(in_control_set=1), False),
        (recorded(effective=1), False),
        (recorded(effective=None), False),
        (recorded(verdict="leaked"), False),
        ({k: v for k, v in recorded().items() if k != "verdict"}, False),
        ({**recorded(), "verdict_before_drift": None}, False),
        (recorded(), None),
        (recorded(), 0),
    ],
    ids=[
        "evidence-null",
        "evidence-a-list",
        "unknown-placement",
        "no-placement",
        "control-set-unknown-under-the-sanitizer",
        "control-set-a-number",
        "effective-a-number",
        "effective-null",
        "unknown-verdict",
        "no-verdict",
        "verdict-before-drift-null",
        "raw-prompt-null",
        "raw-prompt-a-number",
    ],
)
def test_evidence_seamcheck_does_not_write_has_no_implied_label(observation, raw_prompt):
    with pytest.raises(ValueError):
        implied_label(observation, raw_prompt)


def test_each_limit_and_only_a_limit_cites_the_library_source():
    assert set(DOCUMENTED) == {DICT_KEY, OUTSIDE_CONTROL_SET}
    assert LEAK not in DOCUMENTED
    for urls in DOCUMENTED.values():
        assert urls
        for url in urls:
            match = URL.fullmatch(url)
            assert match, url
            assert int(match[2]) <= int(match[3])


def test_the_cited_lines_at_the_tag():
    # Read in the v5.25.1 source: apply_chat_template's sanitize_control_tokens
    # docs ("Dict keys aren't sanitized either."; which tokens are control
    # tokens) and _get_control_tokens.
    base = f"{SOURCE}tokenization_utils_base.py"
    assert DOCUMENTED == {
        DICT_KEY: (f"{base}#L3107-L3107",),
        OUTSIDE_CONTROL_SET: (f"{base}#L3102-L3105", f"{base}#L3267-L3282"),
    }
