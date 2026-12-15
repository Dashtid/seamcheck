"""Disclosure: the embargo, steps that only move forward, the work-tree guard, the commit check."""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from seamcheck.disclosure import (
    EMBARGOED,
    NONE,
    PUBLIC,
    REPORTED,
    STATES,
    DisclosureError,
    guard_write,
    initial,
    inside_git_worktree,
    mark_public,
    mark_reported,
    publish_refusal,
    publishable,
)
from seamcheck.labels import (
    DICT_KEY,
    KEY_OBJECT,
    LABELS,
    LEAK,
    OUTSIDE_CONTROL_SET,
    PLACEMENTS,
    VALUE,
    label_for,
)
from seamcheck.markers import NEGATIVE_CONTROL
from seamcheck.probe import CONTROL_TOKEN, ERROR, TEXT, VERDICTS

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_embargo.py"
ISSUE = "https://github.com/example/project/issues/1"
ADVISORY = "https://github.com/example/project/security/advisories/GHSA-0000-0000-0000"
DATE = "2026-01-15"

# Evidence that gives each label (labels.label_for) on a control-token verdict,
# and evidence that gives none: the sanitizer was not in effect.
EVIDENCE = {
    LEAK: {"placement": VALUE, "in_control_set": True, "sanitizer_effective": True},
    DICT_KEY: {"placement": KEY_OBJECT, "in_control_set": True, "sanitizer_effective": True},
    OUTSIDE_CONTROL_SET: {"placement": VALUE, "in_control_set": False, "sanitizer_effective": True},
    None: {"placement": VALUE, "in_control_set": True, "sanitizer_effective": False},
}


def observation(literal_id, label=None, verdict=CONTROL_TOKEN, evidence=None):
    """An observation as a backend run writes it: with evidence that gives `label`,
    unless `evidence` is given."""
    entry = {"literal": f"<|t{literal_id}|>", "id": literal_id, "type": "SPECIAL"}
    entry["verdict"] = verdict
    if label is not None:
        entry["label"] = label
    chosen = EVIDENCE.get(label, EVIDENCE[None]) if evidence is None else evidence
    entry["evidence"] = dict(chosen) if isinstance(chosen, dict) else chosen
    return entry


def without(entry, key):
    return {k: v for k, v in entry.items() if k != key}


def drifted(entry):
    """An observation as its channel's drifted control leaves it: an error beside what it was."""
    return {
        **entry,
        "verdict_before_drift": entry["verdict"],
        "label_before_drift": entry.get("label"),
        "verdict": ERROR,
        "error": "the control changed during the run",
        "label": None,
    }


def negative_control(label=None):
    """The negative control, its evidence as for any other spelling; it is never labelled."""
    entry = {"literal": NEGATIVE_CONTROL, "id": None, "type": "NEGATIVE_CONTROL"}
    entry.update(verdict=CONTROL_TOKEN, label=label, evidence=dict(EVIDENCE[LEAK]))
    return entry


def channel(channel_id, *observations, raw_prompt=False):
    return {
        "id": channel_id,
        "raw_prompt": raw_prompt,
        "control": {"ok": True},
        "probes": list(observations),
    }


def every_evidence(channel_id, raw_prompt=False, drift=False):
    """A channel with an observation for each verdict and evidence label_for takes,
    labelled as label_for labels it."""
    observations = []
    for verdict in VERDICTS:
        for placement in PLACEMENTS:
            for in_control_set in (True, False, None):
                for effective in (True, False):
                    if effective and in_control_set is None:
                        continue  # label_for refuses it
                    evidence = {
                        "placement": placement,
                        "in_control_set": in_control_set,
                        "sanitizer_effective": effective,
                    }
                    tag = label_for(
                        verdict,
                        sanitizer_effective=effective,
                        raw_prompt=raw_prompt,
                        placement=placement,
                        in_control_set=in_control_set,
                    )
                    entry = observation(len(observations), tag, verdict, evidence)
                    observations.append(drifted(entry) if drift else entry)
    return channel(channel_id, *observations, raw_prompt=raw_prompt)


def block(state, leaks=(), reported=None, references=()):
    return {
        "state": state,
        "leaks": list(leaks),
        "reported": reported,
        "references": list(references),
    }


def record(channels, disclosure=None):
    made = {"tool": {"name": "seamcheck"}, "schema": 2, "channels": channels}
    made["disclosure"] = initial(channels) if disclosure is None else disclosure
    return made


def v01_record():
    return {"tool": {"name": "seamcheck"}, "schema": 1, "channels": [channel("chat.user")]}


def v01_record_with(*observations):
    return {**v01_record(), "channels": [channel("chat.user", *observations)]}


LEAKY = [
    channel("chat.user", observation(10, LEAK), observation(11, OUTSIDE_CONTROL_SET)),
    channel("chat.tools.parameter.key", observation(10, DICT_KEY)),
]
LEAKS = [{"channel": "chat.user", "literal_id": 10}]
CLEAN = [channel("chat.user", observation(10, verdict=TEXT), observation(11, OUTSIDE_CONTROL_SET))]
# A leak, and a limit, whose channel's control drifted after them.
DRIFTED = [channel("chat.user", drifted(observation(10, LEAK)), drifted(observation(11, DICT_KEY)))]
EVERY = [
    every_evidence("every.value"),
    every_evidence("every.raw", raw_prompt=True),
    every_evidence("every.drifted", drift=True),
]


def test_the_states():
    assert STATES == ("none", "embargoed", "reported", "public")


# -- the first state ------------------------------------------------------


def test_a_record_without_a_leak_is_not_embargoed():
    assert initial(CLEAN) == {"state": NONE, "leaks": [], "reported": None, "references": []}
    limits = [channel("c", observation(1, DICT_KEY), observation(2, OUTSIDE_CONTROL_SET))]
    assert initial(limits)["state"] == NONE
    assert initial([])["state"] == NONE


def test_any_leak_embargoes_the_record_and_is_listed():
    channels = [
        channel("a", observation(1), observation(2, LEAK)),
        channel("b", observation(3, DICT_KEY)),
        channel("c", observation(2, LEAK), observation(4, LEAK)),
    ]
    assert initial(channels) == {
        "state": EMBARGOED,
        "leaks": [
            {"channel": "a", "literal_id": 2},
            {"channel": "c", "literal_id": 2},
            {"channel": "c", "literal_id": 4},
        ],
        "reported": None,
        "references": [],
    }


def test_a_leak_whose_control_drifted_embargoes_the_record_and_is_listed():
    channels = [*DRIFTED, channel("b", observation(3, LEAK))]
    assert initial(channels) == {
        "state": EMBARGOED,
        "leaks": [
            {"channel": "chat.user", "literal_id": 10},
            {"channel": "b", "literal_id": 3},
        ],
        "reported": None,
        "references": [],
    }
    assert initial(DRIFTED)["state"] == EMBARGOED


def test_the_embargo_follows_the_evidence_not_the_label_field():
    # Evidence that gives leak embargoes the record without its label; a leak
    # label its evidence does not give embargoes nothing. Neither is publishable.
    unlabelled = [channel("c", observation(1, evidence=EVIDENCE[LEAK]))]
    assert initial(unlabelled)["leaks"] == [{"channel": "c", "literal_id": 1}]
    mislabelled = [channel("c", observation(1, LEAK, evidence=EVIDENCE[None]))]
    assert initial(mislabelled)["state"] == NONE
    for channels in (unlabelled, mislabelled):
        assert publish_refusal(record(channels)) == (
            "an observation's label is not the one its evidence gives"
        )
    # Without evidence, as a slot run writes observations, nothing is a leak.
    assert initial([channel("c", without(observation(1), "evidence"))])["state"] == NONE
    assert initial([channel("c", negative_control())])["state"] == NONE


@pytest.mark.parametrize(
    "channels",
    [
        [observation(1, LEAK)],  # an observation without its channel around it
        ["chat.user"],
        [{"id": "c", "probes": ["x"]}],
        [{"id": 1, "probes": []}],
    ],
)
def test_initial_reads_channel_entries_only(channels):
    with pytest.raises(ValueError):
        initial(channels)


def test_initial_refuses_a_label_seamcheck_does_not_write():
    with pytest.raises(ValueError, match="unknown label"):
        initial([channel("c", observation(1, "limit:request-override"))])
    drift = {**drifted(observation(1)), "label_before_drift": "limit:request-override"}
    with pytest.raises(ValueError, match="unknown label"):
        initial([channel("c", drift)])


@pytest.mark.parametrize(
    "channels",
    [
        [channel("c", observation(1, evidence="value"))],
        [channel("c", observation(1, evidence={**EVIDENCE[LEAK], "placement": "key"}))],
        [channel("c", observation(1, evidence={**EVIDENCE[LEAK], "in_control_set": None}))],
        [channel("c", observation(1, evidence={**EVIDENCE[LEAK], "sanitizer_effective": 1}))],
        [channel("c", observation(1, verdict="leaked"))],
        [without(channel("c", observation(1)), "raw_prompt")],
    ],
    ids=[
        "not-an-object",
        "unknown-placement",
        "control-set-unknown",
        "effective-not-true-or-false",
        "unknown-verdict",
        "no-raw-prompt",
    ],
)
def test_initial_refuses_evidence_seamcheck_does_not_write(channels):
    with pytest.raises(ValueError, match="^channel c: "):
        initial(channels)


# -- moving on by hand ----------------------------------------------------


def test_reported_moves_an_embargoed_record_and_leaves_the_original():
    held = record(LEAKY)
    before = json.dumps(held)
    moved = mark_reported(held, DATE)
    assert moved["disclosure"] == {
        "state": REPORTED,
        "leaks": held["disclosure"]["leaks"],
        "reported": DATE,
        "references": [],
    }
    assert list(moved) == list(held)
    assert {k: v for k, v in moved.items() if k != "disclosure"} == {
        k: v for k, v in held.items() if k != "disclosure"
    }
    assert json.dumps(held) == before


@pytest.mark.parametrize(
    "date",
    [
        "2026-1-15",
        "2026-02-30",
        "15-01-2026",
        "20260115",
        "2026-W03-4",
        "2026-01-15T00:00",
        " 2026-01-15",
        "".join(chr(0xFF10 + int(d)) for d in "2026") + "-01-15",  # fullwidth digits
        "",
        None,
        20260115,
    ],
)
def test_reported_needs_a_real_yyyy_mm_dd_date(date):
    with pytest.raises(DisclosureError, match="YYYY-MM-DD"):
        mark_reported(record(LEAKY), date)


@pytest.mark.parametrize("state", [NONE, REPORTED, PUBLIC])
def test_only_an_embargoed_record_becomes_reported(state):
    held = record(LEAKY, block(state, reported=DATE, references=[ISSUE]))
    with pytest.raises(DisclosureError, match="only from embargoed;"):
        mark_reported(held, DATE)


@pytest.mark.parametrize("start", [EMBARGOED, REPORTED])
def test_public_moves_a_held_record_and_keeps_its_report_date(start):
    held = record(LEAKY) if start == EMBARGOED else mark_reported(record(LEAKY), DATE)
    moved = mark_public(held, [ISSUE, ADVISORY, ISSUE])
    assert moved["disclosure"] == {
        "state": PUBLIC,
        "leaks": held["disclosure"]["leaks"],
        "reported": DATE if start == REPORTED else None,
        "references": [ISSUE, ADVISORY],
    }
    assert held["disclosure"]["state"] == start


@pytest.mark.parametrize(
    "urls",
    [
        [],
        ["http://example.com/1"],
        [ISSUE, "http://example.com/1"],
        ["ftp://example.com/1"],
        ["HTTPS://example.com/1"],
        ["https://"],
        ["https:///1"],
        ["https://[::1"],
        ["https://example.com/a b"],
        ["https://example.com/1\n"],
        ["https://ex" + chr(0xE4) + "mple.com/1"],  # not ASCII
        [""],
    ],
)
def test_public_needs_https_references_only_at_least_one(urls):
    with pytest.raises(DisclosureError):
        mark_public(record(LEAKY), urls)


def test_public_takes_a_list_of_urls_not_one():
    with pytest.raises(TypeError):
        mark_public(record(LEAKY), ISSUE)


@pytest.mark.parametrize("state", [NONE, PUBLIC])
def test_only_a_held_record_becomes_public(state):
    with pytest.raises(DisclosureError, match="only from embargoed or reported;"):
        mark_public(record(LEAKY, block(state, references=[ISSUE])), [ADVISORY])


@pytest.mark.parametrize(
    "unknown",
    [
        v01_record(),
        record(LEAKY, block("cleared")),
        record(LEAKY, {"leaks": []}),
        record(LEAKY, "embargoed"),
    ],
)
def test_a_record_in_no_known_state_moves_nowhere(unknown):
    with pytest.raises(DisclosureError, match="no known state"):
        mark_reported(unknown, DATE)
    with pytest.raises(DisclosureError, match="no known state"):
        mark_public(unknown, [ISSUE])


@pytest.mark.parametrize("state", STATES)
def test_no_step_moves_back_or_clears_a_state(state):
    order = {NONE: 0, EMBARGOED: 1, REPORTED: 2, PUBLIC: 3}
    start = record(LEAKY, block(state, references=[ISSUE]))
    for step in (lambda r: mark_reported(r, DATE), lambda r: mark_public(r, [ADVISORY])):
        try:
            moved = step(start)
        except DisclosureError:
            continue
        assert order[moved["disclosure"]["state"]] > order[state]


# -- the work-tree guard --------------------------------------------------


def make_repo(tmp_path, entry="folder"):
    repo = tmp_path / "repo"
    repo.mkdir()
    if entry == "folder":
        (repo / ".git").mkdir()
    else:  # a linked work tree or a submodule has a .git file
        (repo / ".git").write_text("gitdir: ../elsewhere\n", encoding="utf-8")
    return repo


def needs_no_work_tree_above(tmp_path):
    # Checked on its own terms, so a machine whose temporary folder sits in a
    # work tree skips these tests instead of failing them.
    if any((folder / ".git").exists() for folder in (tmp_path, *tmp_path.parents)):
        pytest.skip("the temporary folder sits inside a git work tree")


@pytest.mark.parametrize("entry", ["folder", "file"])
def test_a_path_below_a_git_entry_is_inside_a_work_tree(tmp_path, entry):
    repo = make_repo(tmp_path, entry)
    assert inside_git_worktree(repo / "x.json")
    assert inside_git_worktree(repo / "results" / "x.json")
    assert inside_git_worktree(str(repo / "not" / "made" / "yet" / "x.json"))


def test_a_relative_path_counts_from_the_current_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(make_repo(tmp_path))
    assert inside_git_worktree("results/x.json")
    assert inside_git_worktree("x.json")


def test_a_path_with_no_git_entry_above_it_is_outside(tmp_path):
    needs_no_work_tree_above(tmp_path)
    make_repo(tmp_path)
    (tmp_path / "lab" / "runs" / "below" / ".git").mkdir(parents=True)
    assert not inside_git_worktree(tmp_path / "lab" / "runs" / "x.json")
    assert not inside_git_worktree(tmp_path / "x.json")


def test_a_link_into_a_work_tree_counts(tmp_path):
    needs_no_work_tree_above(tmp_path)
    results = make_repo(tmp_path) / "results"
    results.mkdir()
    link = tmp_path / "lab"
    try:
        link.symlink_to(results, target_is_directory=True)
    except OSError:
        pytest.skip("this machine does not let a test make a symbolic link")
    assert inside_git_worktree(link / "x.json")


@pytest.mark.parametrize("state", [EMBARGOED, REPORTED])
def test_a_held_record_is_not_written_into_a_work_tree(tmp_path, monkeypatch, state):
    held = record(LEAKY)
    if state == REPORTED:
        held = mark_reported(held, DATE)
    repo = make_repo(tmp_path)
    with pytest.raises(DisclosureError, match=f"state {state}, not public: .*git work tree"):
        guard_write(held, repo / "results" / "x.json")
    monkeypatch.chdir(repo)
    with pytest.raises(DisclosureError, match="git work tree"):
        guard_write(held, "x.json")


def test_a_held_record_is_written_outside_every_work_tree(tmp_path):
    needs_no_work_tree_above(tmp_path)
    make_repo(tmp_path)
    guard_write(record(LEAKY), tmp_path / "lab" / "x.json")
    guard_write(mark_reported(record(LEAKY), DATE), tmp_path / "lab" / "x.json")


def test_a_publishable_record_is_written_anywhere(tmp_path):
    out = make_repo(tmp_path) / "results" / "x.json"
    for record_ in (v01_record(), record(CLEAN), mark_public(record(LEAKY), [ISSUE])):
        guard_write(record_, out)


@pytest.mark.parametrize(
    "broken",
    [
        record(LEAKY, block("cleared")),
        record(LEAKY, block(NONE)),
        {"tool": {"name": "seamcheck"}, "schema": 2, "channels": LEAKY},
    ],
)
def test_a_record_with_a_broken_disclosure_stays_out_of_a_work_tree(tmp_path, broken):
    with pytest.raises(DisclosureError, match="git work tree"):
        guard_write(broken, make_repo(tmp_path) / "x.json")


# -- what may be committed ------------------------------------------------


def _file_name(text):
    return text.replace(":", "-")


CASES = {
    "schema-1": (v01_record(), True),
    "schema-1-with-a-disclosure-block": ({**v01_record(), "disclosure": block(NONE)}, False),
    "none": (record(CLEAN), True),
    "none-empty-channels": (record([]), True),
    "none-listing-a-leak": (
        record(CLEAN, block(NONE, leaks=[{"channel": "c", "literal_id": 1}])),
        False,
    ),
    "none-without-a-leaks-list": (record(CLEAN, {"state": NONE}), False),
    **{
        f"none-labelled-{_file_name(label)}": (
            record([channel("c", observation(1, label))], block(NONE)),
            label != LEAK,
        )
        for label in LABELS
    },
    **{
        f"state-{state}": (
            record(LEAKY, block(state, leaks=LEAKS, references=[ISSUE])),
            state == PUBLIC,
        )
        for state in STATES
    },
    "embargoed": (record(LEAKY), False),
    "reported": (mark_reported(record(LEAKY), DATE), False),
    "public-from-embargoed": (mark_public(record(LEAKY), [ISSUE]), True),
    "public-from-reported": (
        mark_public(mark_reported(record(LEAKY), DATE), [ISSUE, ADVISORY]),
        True,
    ),
    "public-without-references": (record(LEAKY, block(PUBLIC)), False),
    "public-http": (record(LEAKY, block(PUBLIC, references=["http://example.com/1"])), False),
    "public-one-not-https": (
        record(LEAKY, block(PUBLIC, references=[ISSUE, "ftp://x.org/"])),
        False,
    ),
    "public-not-a-string": (record(LEAKY, block(PUBLIC, references=[1])), False),
    "public-one-string": (record(LEAKY, {**block(PUBLIC), "references": ISSUE}), False),
    "unknown-state": (record(LEAKY, block("cleared")), False),
    "state-not-a-string": (record(CLEAN, {**block(NONE), "state": [NONE]}), False),
    "no-disclosure-block": ({k: v for k, v in record(CLEAN).items() if k != "disclosure"}, False),
    "disclosure-not-an-object": (record(CLEAN, NONE), False),
    "unknown-label": (
        record([channel("c", observation(1, "limit:request-override"))], block(NONE)),
        False,
    ),
    "label-not-a-string": (
        record([channel("c", {**observation(1), "label": 1})], block(NONE)),
        False,
    ),
    "no-channels": ({k: v for k, v in record(CLEAN).items() if k != "channels"}, False),
    "channels-not-a-list": ({**record(CLEAN), "channels": {}}, False),
    "channel-not-an-object": (record(["chat.user"], block(NONE)), False),
    "probes-not-a-list": (record([{"id": "c", "probes": {}}], block(NONE)), False),
    "observation-not-an-object": (record([{"id": "c", "probes": ["x"]}], block(NONE)), False),
    "schema-3": ({**record(CLEAN), "schema": 3}, False),
    "schema-a-string": ({**record(CLEAN), "schema": "2"}, False),
    "schema-a-float": ({**record(CLEAN), "schema": 2.0}, False),
    "schema-true": ({**v01_record(), "schema": True}, False),
    "no-schema": ({k: v for k, v in record(CLEAN).items() if k != "schema"}, False),
    "a-list": ([record(CLEAN)], False),
    "null": (None, False),
    # The label each observation's evidence gives, and the embargo that follows from it.
    "drifted-leak-in-state-none": (record(DRIFTED, block(NONE)), False),
    "drifted-leak": (record(DRIFTED), False),
    "drifted-leak-public": (mark_public(record(DRIFTED), [ISSUE]), True),
    "drifted-limit-in-state-none": (
        record([channel("c", drifted(observation(1, DICT_KEY)))], block(NONE)),
        True,
    ),
    "drifted-keeping-its-label": (
        record([channel("c", {**drifted(observation(1, DICT_KEY)), "label": DICT_KEY})]),
        False,
    ),
    "drifted-without-the-label-it-had": (
        record([channel("c", {**drifted(observation(1, LEAK)), "label_before_drift": None})]),
        False,
    ),
    "label-before-drift-without-a-drift": (
        record([channel("c", {**observation(1, DICT_KEY), "label_before_drift": DICT_KEY})]),
        False,
    ),
    "unknown-label-before-drift": (
        record(
            [channel("c", {**drifted(observation(1)), "label_before_drift": "limit:other"})],
            block(NONE),
        ),
        False,
    ),
    "label-not-its-evidence": (
        record([channel("c", observation(1, DICT_KEY, evidence=EVIDENCE[LEAK]))], block(NONE)),
        False,
    ),
    "leak-label-without-leak-evidence": (
        record([channel("c", observation(1, LEAK, evidence=EVIDENCE[DICT_KEY]))]),
        False,
    ),
    "no-label-where-the-evidence-gives-leak": (
        record([channel("c", observation(1, evidence=EVIDENCE[LEAK]))], block(NONE)),
        False,
    ),
    "leak-label-on-a-raw-prompt": (
        record([channel("c", observation(1, LEAK), raw_prompt=True)]),
        False,
    ),
    "raw-prompt-without-a-label": (
        record([channel("c", observation(1, evidence=EVIDENCE[LEAK]), raw_prompt=True)]),
        True,
    ),
    "leak-label-on-text": (
        record([channel("c", observation(1, LEAK, verdict=TEXT))]),
        False,
    ),
    "negative-control": (record([channel("c", negative_control())]), True),
    "negative-control-labelled": (
        record([channel("c", negative_control(LEAK))], block(NONE)),
        False,
    ),
    "observations-without-evidence": (
        record([channel("c", without(observation(1), "evidence"))]),
        True,
    ),
    "evidence-not-an-object": (
        record([channel("c", observation(1, evidence=[VALUE, True, True]))], block(NONE)),
        False,
    ),
    "evidence-unknown-placement": (
        record(
            [channel("c", observation(1, evidence={**EVIDENCE[None], "placement": "key"}))],
            block(NONE),
        ),
        False,
    ),
    "evidence-control-set-unknown-under-the-sanitizer": (
        record(
            [channel("c", observation(1, evidence={**EVIDENCE[LEAK], "in_control_set": None}))],
            block(NONE),
        ),
        False,
    ),
    "evidence-control-set-unknown-without-the-sanitizer": (
        record([channel("c", observation(1, evidence={**EVIDENCE[None], "in_control_set": None}))]),
        True,
    ),
    "evidence-control-set-not-true-or-false": (
        record(
            [channel("c", observation(1, evidence={**EVIDENCE[LEAK], "in_control_set": "yes"}))],
            block(NONE),
        ),
        False,
    ),
    "evidence-effective-not-true-or-false": (
        record(
            [channel("c", observation(1, evidence={**EVIDENCE[LEAK], "sanitizer_effective": 1}))],
            block(NONE),
        ),
        False,
    ),
    "evidence-without-a-placement": (
        record(
            [channel("c", observation(1, evidence={"in_control_set": True}))],
            block(NONE),
        ),
        False,
    ),
    "evidence-on-an-unknown-verdict": (
        record([channel("c", observation(1, verdict="leaked"))], block(NONE)),
        False,
    ),
    "evidence-without-a-verdict": (
        record([channel("c", without(observation(1), "verdict"))], block(NONE)),
        False,
    ),
    "channel-without-raw-prompt": (
        record([without(channel("c", observation(1)), "raw_prompt")], block(NONE)),
        False,
    ),
    "every-evidence-public": (mark_public(record(EVERY), [ISSUE]), True),
    "every-evidence-in-state-none": (record(EVERY, block(NONE)), False),
    "public-listing-no-leak": (record(LEAKY, block(PUBLIC, references=[ISSUE])), False),
    "public-listing-another-leak": (
        record(
            LEAKY,
            block(
                PUBLIC,
                leaks=[*LEAKS, {"channel": "chat.tools.parameter.key", "literal_id": 10}],
                references=[ISSUE],
            ),
        ),
        False,
    ),
    "public-listing-a-leak-twice": (
        record(LEAKY, block(PUBLIC, leaks=LEAKS * 2, references=[ISSUE])),
        False,
    ),
    "public-without-a-leak": (record(CLEAN, block(PUBLIC, references=[ISSUE])), True),
    "schema-1-with-a-label": (v01_record_with(without(observation(1, LEAK), "evidence")), False),
    "schema-1-with-a-label-before-drift": (
        v01_record_with({"literal": "<a>", "id": 1, "verdict": ERROR, "label_before_drift": LEAK}),
        False,
    ),
    "schema-1-with-evidence": (v01_record_with(observation(1)), False),
    "schema-1-with-a-drift": (
        v01_record_with(
            {"literal": "<a>", "id": 1, "verdict": ERROR, "verdict_before_drift": TEXT}
        ),
        True,
    ),
    "schema-1-channels-not-a-list": ({**v01_record(), "channels": {}}, False),
}


@pytest.mark.parametrize("name", CASES)
def test_publishable(name):
    value, expected = CASES[name]
    assert publishable(value) is expected
    assert (publish_refusal(value) is None) is expected


MISMATCH = "an observation's label is not the one its evidence gives"


@pytest.mark.parametrize(
    "name, reason",
    [
        (
            "drifted-leak-in-state-none",
            "disclosure state none needs no leak and an empty leaks list",
        ),
        ("drifted-leak", "disclosure state embargoed, not public"),
        ("drifted-keeping-its-label", MISMATCH),
        ("drifted-without-the-label-it-had", MISMATCH),
        ("label-before-drift-without-a-drift", MISMATCH),
        ("label-not-its-evidence", MISMATCH),
        ("no-label-where-the-evidence-gives-leak", MISMATCH),
        ("negative-control-labelled", MISMATCH),
        ("unknown-label-before-drift", "an observation carries a label seamcheck does not write"),
        (
            "evidence-unknown-placement",
            "an observation's verdict or evidence is not as seamcheck writes it",
        ),
        ("schema-1-with-a-label", "a schema 1 record with labels or evidence"),
        ("schema-1-with-evidence", "a schema 1 record with labels or evidence"),
        (
            "public-listing-no-leak",
            "disclosure state public lists other leaks than its evidence gives",
        ),
    ],
)
def test_a_record_whose_labels_and_evidence_disagree_is_refused_for_that(name, reason):
    assert publish_refusal(CASES[name][0]) == reason


def run_check(cwd, *args):
    # -S as well: the check must run without site-packages, seamcheck included.
    return subprocess.run(  # noqa: S603 - fixed arguments, the repository's own script
        [sys.executable, "-I", "-S", str(SCRIPT), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def refused_by(run):
    return dict(line.split(": ", 1) for line in run.stdout.splitlines())


def write_cases(tmp_path, names):
    results = tmp_path / "results"
    results.mkdir(exist_ok=True)
    for name in names:
        (results / f"{name}.json").write_text(json.dumps(CASES[name][0]), encoding="utf-8")
    return [f"results/{name}.json" for name in names]


def test_the_commit_check_gives_the_answers_of_publishable(tmp_path):
    paths = write_cases(tmp_path, CASES)
    run = run_check(tmp_path, *paths)
    expected = {
        path: publish_refusal(CASES[name][0]) for path, name in zip(paths, CASES, strict=True)
    }
    assert refused_by(run) == {path: why for path, why in expected.items() if why is not None}
    assert run.returncode == 1
    assert run.stderr == ""


def test_the_commit_check_passes_publishable_records(tmp_path):
    paths = write_cases(tmp_path, [name for name, (_, ok) in CASES.items() if ok])
    run = run_check(tmp_path, *paths)
    assert (run.returncode, run.stdout, run.stderr) == (0, "", "")


def test_the_commit_check_reads_only_json_files_under_results(tmp_path):
    held = json.dumps(record(LEAKY))
    for name in ("results/notes.txt", "other/x.json", "results/sub/x.json"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(held, encoding="utf-8")
    skipped = ["results/notes.txt", "other/x.json", "results/../other/x.json"]
    run = run_check(tmp_path, *skipped, str(tmp_path / "other" / "x.json"))
    assert (run.returncode, run.stdout) == (0, "")
    checked = ["results/sub/x.json", "./results/sub/x.json", str(tmp_path / "results/sub/x.json")]
    run = run_check(tmp_path, *checked)
    assert run.returncode == 1
    assert refused_by(run) == dict.fromkeys(checked, "disclosure state embargoed, not public")


def test_the_commit_check_refuses_a_file_that_is_no_record(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "half.json").write_text('{"schema": 2', encoding="utf-8")
    (results / "latin.json").write_bytes(b'{"schema": 1, "x": "\xff"}')
    run = run_check(tmp_path, "results/half.json", "results/latin.json", "results/gone.json")
    assert run.returncode == 1
    assert refused_by(run) == {
        "results/half.json": "not JSON",
        "results/latin.json": "not UTF-8 text",
        "results/gone.json": "no such file",
    }


def test_the_commit_check_passes_the_committed_records():
    paths = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "results").glob("*.json"))
    assert paths
    assert all(publishable(json.loads((ROOT / p).read_text(encoding="utf-8"))) for p in paths)
    run = run_check(ROOT, *paths)
    assert (run.returncode, run.stdout) == (0, ""), run.stdout


def test_the_commit_check_imports_the_standard_library_only():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None
            imported.add(node.module.split(".")[0])
    assert imported
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}


def test_a_commit_hook_runs_the_commit_check():
    # .pre-commit-config.yaml is generated from a standard kept outside this repository.
    # Without this hook, nothing refuses a record that is not public yet at the commit.
    config = ROOT / ".pre-commit-config.yaml"
    if not config.is_file():
        pytest.skip("no pre-commit config")
    hook = re.search(
        r"-\s+id:\s*check-embargo\b(.*?)(?=\n\s*-\s+(?:id|repo):|\Z)",
        config.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    assert hook is not None, "the pre-commit config has no check-embargo hook"
    lines = {line.strip() for line in hook.group(1).splitlines()}
    assert "entry: python -I scripts/check_embargo.py" in lines
    assert r"files: ^results/.*\.json$" in lines
