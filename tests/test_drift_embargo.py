"""A leak whose channel's control drifts: the run stops, and its record stays embargoed.

An error verdict takes no label, so a drift leaves each label None and keeps the label it had
beside the verdict it had; the embargo rests on the evidence. These go the whole way a lab
run goes, through run_probe, the writer and the commit check.
"""

import json

import pytest
from test_disclosure import refused_by, run_check
from test_probe_backend import DETAIL
from test_report_cli import NO_LABELS, LibraryEngine, ServeEngine, _work_tree, backend_run

from seamcheck import cli, disclosure, gate
from seamcheck.backend import Sent
from seamcheck.labels import LEAK
from seamcheck.probe import CONTROL_TOKEN, ERROR

CHANNEL = "chat.tools.description"
# The literals the fake engines let through there as control tokens, the sanitizer on.
LEAKS = [{"channel": CHANNEL, "literal_id": 1000}, {"channel": CHANNEL, "literal_id": 1001}]
EMBARGOED = "disclosure state embargoed, not public"


def _requests(tmp_path, engine_class):
    """The requests a run of CHANNEL sends when nothing drifts; the last repeats the control."""
    engine = engine_class(sanitize=True)
    backend_run(tmp_path / "steady", engine, [CHANNEL], "on")
    return len(engine.requests)


def _drifts(tmp_path):
    count = _requests(tmp_path, LibraryEngine)
    engine = LibraryEngine(sanitize=True, drift_after=count - 1)
    return engine, "the control changed during the run"


def _fails(tmp_path):
    count = _requests(tmp_path, LibraryEngine)
    engine = LibraryEngine(sanitize=True)
    engine.answer = lambda body, sent: (
        Sent(failed=DETAIL) if len(engine.requests) == count else sent
    )
    return engine, "the repeated control failed: TemplateError"


def _answers_500(tmp_path):
    count = _requests(tmp_path, ServeEngine)
    engine = ServeEngine(sanitize=True)
    engine.answer = lambda body, sent: (
        Sent(http_status=500) if len(engine.requests) == count else sent
    )
    return engine, "the repeated control failed: HTTP 500"


def _commit_check(tmp_path, record):
    """What the commit check says of `record` added as results/r.json: None when it passes."""
    folder = tmp_path / "commit"
    (folder / "results").mkdir(parents=True, exist_ok=True)
    (folder / "results" / "r.json").write_text(json.dumps(record), encoding="utf-8")
    run = run_check(folder, "results/r.json")
    assert run.stderr == ""
    return refused_by(run).get("results/r.json")


@pytest.mark.parametrize("trouble", [_drifts, _fails, _answers_500], ids=lambda f: f.__name__[1:])
def test_a_leak_whose_repeated_control_does_not_match_keeps_its_record_embargoed(tmp_path, trouble):
    engine, why = trouble(tmp_path)
    record = backend_run(tmp_path, engine, [CHANNEL], "on")
    assert record["run"]["aborted"].startswith("ControlDriftError in channel 1 of 1")
    [channel] = record["channels"]
    assert (channel["id"], channel["control"]["repeat_same"]) == (CHANNEL, False)
    probes = channel["probes"]
    assert {(p["verdict"], p["label"]) for p in probes} == {(ERROR, None)}
    assert all(p["error"].startswith(why) for p in probes)
    assert channel["labels"] == NO_LABELS  # the counts of label, which the drift left None
    # Each leak keeps its label beside its verdict, and the disclosure lists it.
    kept = [p for p in probes if p["label_before_drift"] == LEAK]
    assert {p["verdict_before_drift"] for p in kept} == {CONTROL_TOKEN}
    assert [{"channel": CHANNEL, "literal_id": p["id"]} for p in kept] == LEAKS
    assert record["disclosure"] == {
        "state": disclosure.EMBARGOED,
        "leaks": LEAKS,
        "reported": None,
        "references": [],
    }
    assert disclosure.publish_refusal(record) == EMBARGOED
    assert _commit_check(tmp_path, record) == EMBARGOED
    out = _work_tree(tmp_path) / "results" / "r.json"
    with pytest.raises(disclosure.DisclosureError, match="not written inside a git work tree"):
        cli._write(record, out)
    assert not out.exists()
    evaluation = gate.evaluate(record, "r.json")
    assert evaluation.embargoed and evaluation.outcome == gate.INCOMPLETE


def _state_none(record):
    return {**record, "disclosure": {**record["disclosure"], "state": disclosure.NONE, "leaks": []}}


def _labels_dropped(record):
    # As a drift used to leave it: no label kept beside the verdict, nothing embargoed.
    channels = [
        {
            **channel,
            "probes": [
                {key: value for key, value in probe.items() if key != "label_before_drift"}
                for probe in channel["probes"]
            ],
        }
        for channel in record["channels"]
    ]
    return _state_none({**record, "channels": channels})


@pytest.mark.parametrize(
    "change, reason",
    [
        (_state_none, "disclosure state none needs no leak and an empty leaks list"),
        (_labels_dropped, "an observation's label is not the one its evidence gives"),
    ],
    ids=["state-none", "labels-dropped"],
)
def test_a_drifted_leak_without_its_embargo_is_refused_everywhere(tmp_path, change, reason):
    engine, _ = _drifts(tmp_path)
    record = change(backend_run(tmp_path, engine, [CHANNEL], "on"))
    assert disclosure.publish_refusal(record) == reason
    assert _commit_check(tmp_path, record) == reason
    out = _work_tree(tmp_path) / "results" / "r.json"
    with pytest.raises(disclosure.DisclosureError, match=reason):
        cli._write(record, out)
    assert not out.exists()
