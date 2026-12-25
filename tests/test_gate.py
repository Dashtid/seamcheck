"""The CI gate: outcomes, trust, labels, escaping and output, on built and committed records."""

import json
import re
from collections import Counter

import pytest
from _build import FakeServer
from test_results import EIGHTH, FIRST, OLLAMA_CHAT_APIS, OLLAMA_PAIR, ROOT, THIRD

from seamcheck import cli, ollama_lab
from seamcheck.channels import CHANNEL_IDS, CHAT, select
from seamcheck.disclosure import EMBARGOED, NONE, PUBLIC, REPORTED
from seamcheck.gate import (
    BROKEN_COMPARISON,
    CLEAN,
    CONTROL_CHANGED,
    CONTROL_FAILED,
    EXIT_CODES,
    FINDINGS,
    FROM_LIBRARY,
    FROM_RENDER,
    FROM_SERVE_CAPTURE,
    FROM_SLOT_FILE,
    INCOMPLETE,
    MARKDOWN_LIMIT,
    NEGATIVE_CONTROL_FAILED,
    NO_NEGATIVE_CONTROL,
    NO_SPELLINGS,
    PROMPT_SOURCES,
    SUPPORTED_SCHEMA,
    SUPPORTED_SCHEMAS,
    ChannelResult,
    Evaluation,
    RecordError,
    evaluate,
    label,
    load_record,
    overall_outcome,
    render_markdown,
    render_text,
    safe,
)
from seamcheck.hf_channels import HF_CHANNEL_IDS
from seamcheck.labels import DICT_KEY, LEAK, OUTSIDE_CONTROL_SET
from seamcheck.markers import NEGATIVE_CONTROL, Literal
from seamcheck.ollama_channels import OLLAMA_CHANNEL_IDS, OLLAMA_CHANNELS
from seamcheck.probe import ALTERED, CONTROL_TOKEN, ERROR, NOT_RENDERED, REJECTED, TEXT, Prober

NATIVE, GO_TEMPLATE = OLLAMA_PAIR
# The eighth result's records: Ollama 0.40.25 in both modes, and in native mode with the option.
EIGHTH_NATIVE = EIGHTH[ollama_lab.NATIVE]
EIGHTH_GO_TEMPLATE = EIGHTH[ollama_lab.GO_TEMPLATE]
EIGHTH_OPTION = EIGHTH[ollama_lab.NATIVE_NO_CHAT_INPUT_SPECIAL]
REFERENCE = "https://example.org/advisories/1"


def make_channel(
    channel_id="chat.user",
    verdicts=(("<a>", CONTROL_TOKEN), ("<b>", TEXT)),
    *,
    negative=TEXT,
    repeat_same=True,
    control_ok=True,
    raw=False,
    endpoint=CHAT,
    field="messages[0].content (role user, string)",
):
    """A channel as a record holds it: a probe per (literal, verdict), then the negative control.

    negative=None leaves the negative control out; repeat_same=None leaves the
    control without the key, as a failed control has it (control_ok=False).
    """
    probes = [
        {"literal": text, "id": 1000 + n, "type": "CONTROL", "verdict": verdict}
        for n, (text, verdict) in enumerate(verdicts)
    ]
    if negative is not None:
        probes.append(
            {
                "literal": NEGATIVE_CONTROL,
                "id": None,
                "type": "NEGATIVE_CONTROL",
                "verdict": negative,
            }
        )
    control = {"ok": control_ok}
    if repeat_same is not None:
        control["repeat_same"] = repeat_same
    return {
        "id": channel_id,
        "endpoint": endpoint,
        "field": field,
        "raw_prompt": raw,
        "control": control,
        "probes": probes,
    }


def make_record(*channels, aborted=None, engine=None, model=None):
    """A schema 1 record holding `channels`."""
    run = {"base_url": "http://127.0.0.1:9931", "slot_id": 0}
    if aborted is not None:
        run["aborted"] = aborted
    return {
        "tool": {"name": "seamcheck", "version": "0.0.1"},
        "schema": 1,
        "run": run,
        "engine": {"name": "llama.cpp llama-server", "build_info": "b1-test"}
        if engine is None
        else engine,
        "model": {"file": "m.gguf", "sha256": "ab" * 32} if model is None else model,
        "channels": list(channels),
    }


# Evidence that gives each label on a control-token verdict (labels.label_for), and
# evidence that gives none: the sanitizer was not in effect.
EVIDENCE = {
    LEAK: {"placement": "value", "in_control_set": True, "sanitizer_effective": True},
    DICT_KEY: {"placement": "key-object", "in_control_set": True, "sanitizer_effective": True},
    OUTSIDE_CONTROL_SET: {
        "placement": "value",
        "in_control_set": False,
        "sanitizer_effective": True,
    },
}
NO_LABEL_EVIDENCE = {"placement": "value", "in_control_set": True, "sanitizer_effective": False}


def make_labelled_channel(
    channel_id="chat.user",
    observations=(("<a>", CONTROL_TOKEN, LEAK), ("<b>", TEXT, None)),
    **options,
):
    """make_channel's channel for (literal, verdict, label) triples, as a backend run labels
    them: every observation carries a label, None where there is none, and evidence that
    gives that label on a control-token verdict."""
    channel = make_channel(
        channel_id, [(text, verdict) for text, verdict, _ in observations], **options
    )
    tags = [tag for _, _, tag in observations]
    for n, probe in enumerate(channel["probes"]):
        tag = tags[n] if n < len(tags) else None
        probe["label"] = tag
        evidence = EVIDENCE.get(tag, NO_LABEL_EVIDENCE) if isinstance(tag, str) else None
        probe["evidence"] = dict(evidence or NO_LABEL_EVIDENCE)
    return channel


def make_record_2(*channels, source=FROM_LIBRARY, state=None, **record):
    """A schema 2 record holding `channels`, its token IDs from `source`.

    Its disclosure block lists each observation labelled leak, which is each one
    whose evidence gives leak in make_labelled_channel's channels; its state is
    embargoed when there is one and none otherwise, or `state`.
    """
    made = {**make_record(*channels, **record), "schema": 2}
    made["engine"] = {
        **made["engine"],
        "prompt_ids": {"source": source, "cross_check": {}, "count": None},
    }
    leaks = [
        {"channel": c["id"], "literal_id": p.get("id")}
        for c in made["channels"]
        for p in c["probes"]
        if p.get("label") == LEAK
    ]
    if state is None:
        state = EMBARGOED if leaks else NONE
    made["disclosure"] = {
        "state": state,
        "leaks": leaks,
        "reported": "2026-12-01" if state == REPORTED else None,
        "references": [REFERENCE] if state == PUBLIC else [],
    }
    return made


def judged(*channels, allow=(), **record):
    return evaluate(make_record(*channels, **record), "run.json", frozenset(allow))


def write_record(directory, record, name="run.json"):
    """Write `record` as seamcheck writes records, one key per line, and return its path."""
    path = directory / name
    path.write_text(cli._dump(record) + "\n", encoding="utf-8", newline="\n")
    return path


def test_the_gate_reads_the_schema_seamcheck_writes():
    assert SUPPORTED_SCHEMA == cli.SCHEMA
    assert SUPPORTED_SCHEMA in SUPPORTED_SCHEMAS
    assert SUPPORTED_SCHEMAS == {1, 2}


@pytest.mark.parametrize("make", [make_record, make_record_2], ids=["schema-1", "schema-2"])
def test_either_schema_is_judged_alike(make):
    clean = evaluate(make(make_channel("chat.user", [("<a>", TEXT)])), "run.json")
    found = evaluate(make(make_channel("chat.user", [("<a>", CONTROL_TOKEN)])), "run.json")
    stopped = evaluate(make(make_channel("chat.user", [("<a>", TEXT)]), aborted="x"), "run.json")
    assert [e.outcome for e in (clean, found, stopped)] == [CLEAN, FINDINGS, INCOMPLETE]
    for evaluation in (clean, found, stopped):
        assert (evaluation.disclosure, evaluation.embargoed) == (NONE, False)
        assert evaluation.source == (FROM_SLOT_FILE if make is make_record else FROM_LIBRARY)
        assert evaluation.channels[0].labels == Counter()


# --- outcomes -------------------------------------------------------------------


def test_a_record_is_clean_when_no_spelling_arrives_as_its_id():
    evaluation = judged(
        make_channel("chat.user", [("<a>", TEXT), ("<b>", TEXT)]),
        make_channel("chat.user.name", [("<a>", NOT_RENDERED)], negative=NOT_RENDERED),
        make_channel("chat.tool", [("<a>", REJECTED), ("<b>", TEXT)]),
    )
    assert evaluation.outcome == CLEAN
    assert evaluation.complete
    assert (evaluation.findings, evaluation.unjudged) == ((), ())
    assert len(evaluation.gated) == 3
    assert EXIT_CODES[evaluation.outcome] == 0


def test_a_spelling_that_arrives_as_its_id_is_a_finding():
    evaluation = judged(
        make_channel("chat.user", [("<a>", CONTROL_TOKEN), ("<b>", TEXT)]),
        make_channel("chat.tool", [("<a>", TEXT), ("<b>", TEXT)]),
    )
    assert evaluation.outcome == FINDINGS
    [finding] = evaluation.findings
    assert finding.id == "chat.user"
    assert finding.as_ids == (("<a>", 1000),)
    assert (finding.spellings, finding.partial) == (2, True)
    assert EXIT_CODES[evaluation.outcome] == 1


def test_a_run_that_stopped_early_is_incomplete():
    evaluation = judged(
        make_channel("chat.user", [("<a>", TEXT)]), aborted="KeyError in channel 2 of 2"
    )
    assert evaluation.outcome == INCOMPLETE
    assert not evaluation.complete
    assert EXIT_CODES[evaluation.outcome] == 2


@pytest.mark.parametrize(
    ("broken", "reason"),
    [
        ({"negative": None}, NO_NEGATIVE_CONTROL),
        ({"negative": CONTROL_TOKEN}, BROKEN_COMPARISON),
        ({"control_ok": False, "repeat_same": None}, CONTROL_FAILED),
        ({"repeat_same": False}, CONTROL_CHANGED),
        ({"repeat_same": None}, CONTROL_CHANGED),
        ({"negative": ERROR}, NEGATIVE_CONTROL_FAILED),
        # The reasons are checked in order: the control before the negative
        # control's error, which a failed or changed control causes.
        ({"negative": CONTROL_TOKEN, "repeat_same": False}, BROKEN_COMPARISON),
        ({"negative": ERROR, "control_ok": False, "repeat_same": None}, CONTROL_FAILED),
        ({"negative": ERROR, "repeat_same": False}, CONTROL_CHANGED),
    ],
)
def test_an_untrusted_channel_is_not_judged(broken, reason):
    evaluation = judged(
        make_channel("chat.user", [("<a>", CONTROL_TOKEN), ("<b>", CONTROL_TOKEN)], **broken),
        make_channel("chat.tool", [("<a>", TEXT), ("<b>", TEXT)]),
    )
    [channel] = evaluation.unjudged
    assert channel.id == "chat.user"
    assert channel.unreliable == reason
    assert channel.why_unjudged == reason
    # Its control-token verdicts are not findings: its comparison cannot be trusted.
    assert evaluation.findings == ()
    assert evaluation.outcome == INCOMPLETE


@pytest.mark.parametrize(
    ("fake", "reason"),
    [
        ({}, None),
        # Another client, or a template that prints the date: the control drifts.
        ({"drift_after": 2}, CONTROL_CHANGED),
        # The control again, after the three probes, finds the connection dropped.
        ({"drop_after": 4}, CONTROL_CHANGED),
        ({"reject": "plain"}, CONTROL_FAILED),
        # Only the negative control's slot save fails.
        ({"fail_save_at": 4}, NEGATIVE_CONTROL_FAILED),
    ],
    ids=["stable", "drift", "repeat-failed", "control-failed", "negative-failed"],
)
def test_the_reason_names_what_failed_in_a_channel_seamcheck_probed(tmp_path, fake, reason):
    # Every probe of a channel whose control failed or changed is judged error,
    # the negative control included; the reason still names the control.
    server = FakeServer(tmp_path, **fake)
    prober = Prober(server, tmp_path, special_ids=frozenset(server.SPECIAL.values()))
    literals = [
        Literal("<|im_end|>", 1001, "CONTROL"),
        Literal("<think>", 1002, "USER_DEFINED"),
        Literal(NEGATIVE_CONTROL, None, "NEGATIVE_CONTROL"),
    ]
    probed = prober.run_channel(select(["chat.user"])[0], literals)
    [channel] = judged(probed).channels
    assert channel.unreliable == reason
    assert channel.is_unjudged == (reason is not None)


@pytest.mark.parametrize("negative", [TEXT, NOT_RENDERED, ALTERED, REJECTED])
def test_a_negative_control_that_is_not_a_token_or_an_error_keeps_the_channel_trusted(negative):
    evaluation = judged(make_channel("chat.user", [("<a>", CONTROL_TOKEN)], negative=negative))
    assert evaluation.channels[0].trusted
    assert evaluation.outcome == FINDINGS


def test_a_spelling_judged_error_leaves_the_check_incomplete():
    evaluation = judged(make_channel("chat.user", [("<a>", ERROR), ("<b>", TEXT)]))
    [channel] = evaluation.unjudged
    assert channel.trusted
    assert channel.why_unjudged == "1 of 2 spellings could not be judged"
    assert evaluation.outcome == INCOMPLETE


def test_a_channel_that_probed_no_spelling_judged_nothing():
    # Only the negative control: a model whose special tokens were all held back.
    evaluation = judged(make_channel("chat.user", []), make_channel("chat.tool", [("<a>", TEXT)]))
    [channel] = evaluation.unjudged
    assert (channel.id, channel.trusted, channel.spellings) == ("chat.user", True, 0)
    assert channel.why_unjudged == NO_SPELLINGS
    assert evaluation.outcome == INCOMPLETE
    # A record in which no channel probed a spelling cannot pass either.
    assert judged(make_channel("chat.user", []), make_channel("chat.tool", [])).outcome == (
        INCOMPLETE
    )
    # A channel the gate does not judge may probe nothing.
    raw = make_channel("completion.prompt", [], raw=True, endpoint="/completion")
    assert judged(raw, make_channel("chat.tool", [("<a>", TEXT)])).outcome == CLEAN


def test_findings_beat_an_incomplete_check():
    evaluation = judged(
        make_channel("chat.user", [("<a>", CONTROL_TOKEN), ("<b>", ERROR)]),
        make_channel("chat.tool", [("<a>", TEXT)], negative=None),
        aborted="KeyError in channel 3 of 3",
    )
    assert not evaluation.complete
    assert [c.id for c in evaluation.unjudged] == ["chat.user", "chat.tool"]
    assert evaluation.outcome == FINDINGS


def test_raw_prompt_apis_and_allowed_channels_never_fail_the_gate():
    ids = [("<a>", CONTROL_TOKEN), ("<b>", CONTROL_TOKEN)]
    evaluation = judged(
        make_channel("completion.prompt", ids, raw=True, endpoint="/completion"),
        make_channel("chat.system", ids),
        make_channel("chat.tool", [("<a>", TEXT), ("<b>", TEXT)]),
        # Not gated, so not judged either way.
        make_channel("infill.prompt", ids, raw=True, endpoint="/infill", negative=None),
        make_channel("chat.user", ids, negative=CONTROL_TOKEN),
        allow={"chat.system", "chat.user"},
    )
    assert evaluation.outcome == CLEAN
    assert [c.id for c in evaluation.raw] == ["completion.prompt"]
    assert [c.id for c in evaluation.accepted] == ["chat.system"]
    assert [c.id for c in evaluation.gated] == ["chat.tool"]
    assert evaluation.unjudged == ()


def test_an_altered_verdict_never_fails_the_gate():
    evaluation = judged(make_channel("chat.assistant.history", [("<a>", ALTERED), ("<b>", TEXT)]))
    assert [c.id for c in evaluation.altered] == ["chat.assistant.history"]
    assert evaluation.channels[0].altered == ("<a>",)
    assert evaluation.outcome == CLEAN


def test_the_overall_outcome_of_several_records():
    clean = judged(make_channel("chat.user", [("<a>", TEXT)]))
    found = judged(make_channel("chat.user", [("<a>", CONTROL_TOKEN)]))
    stopped = judged(make_channel("chat.user", [("<a>", TEXT)]), aborted="stopped")
    assert overall_outcome([clean, clean]) == CLEAN
    assert overall_outcome([clean, stopped]) == INCOMPLETE
    assert overall_outcome([stopped, found, clean]) == FINDINGS
    assert overall_outcome([]) == CLEAN


# --- channels the server does not serve for its model ------------------------------


# llama-server b12845's message for a model without fill-in-the-middle tokens.
NO_FIM = "Infill is not supported by this model: prefix token is missing. "


def unserved_channel(
    channel_id="infill.input_prefix",
    *,
    raw=False,
    status=501,
    endpoint="/infill",
    message=NO_FIM,
):
    """A channel whose endpoint refused the control (HTTP `status`), as a record holds it."""
    channel = make_channel(
        channel_id,
        [("<a>", ERROR), ("<b>", ERROR)],
        negative=ERROR,
        control_ok=False,
        repeat_same=None,
        raw=raw,
        endpoint=endpoint,
        field="input_prefix",
    )
    error = f"HTTP {status} from {endpoint}: {message}"
    channel["control"].update(status=status, error=error)
    for probe in channel["probes"]:
        probe["error"] = "control request failed"
    return channel


def test_a_channel_not_served_for_the_model_is_not_gated():
    evaluation = judged(
        make_channel("chat.user", [("<a>", TEXT), ("<b>", TEXT)]),
        unserved_channel("infill.prompt", raw=True),
        unserved_channel("infill.input_prefix"),
    )
    assert evaluation.outcome == CLEAN
    assert evaluation.complete
    assert [c.id for c in evaluation.not_served] == ["infill.prompt", "infill.input_prefix"]
    assert [c.id for c in evaluation.gated] == ["chat.user"]
    assert (evaluation.unjudged, evaluation.raw, evaluation.findings) == ((), (), ())
    text = render_text([evaluation])
    assert "    none of 1 channel turns special-token text into control tokens" in text
    assert (
        "    [i] not served for this model (HTTP 501), so no text reaches the model through "
        "them: infill.prompt, infill.input_prefix"
    ) in text.splitlines()
    assert (
        "Not served for this model (HTTP 501), so no text reaches the model through them: "
        "`infill.prompt`, `infill.input_prefix`."
    ) in render_markdown([evaluation]).split("\n\n")


@pytest.mark.parametrize("status", [500, 400, "501", 501.0, True, None])
def test_only_a_501_answer_to_the_control_means_not_served(status):
    evaluation = judged(unserved_channel(status=status))
    assert evaluation.not_served == ()
    [channel] = evaluation.unjudged
    assert channel.why_unjudged == CONTROL_FAILED
    assert evaluation.outcome == INCOMPLETE


def test_a_501_control_beside_a_judged_probe_is_not_taken_for_not_served():
    channel = unserved_channel()
    channel["probes"][0]["verdict"] = CONTROL_TOKEN
    evaluation = judged(channel)
    assert evaluation.not_served == ()
    assert evaluation.findings == ()  # its control failed, so nothing in it is trusted
    assert evaluation.outcome == INCOMPLETE


def test_a_record_whose_channels_are_all_not_served_gates_nothing():
    evaluation = judged(unserved_channel())
    assert evaluation.outcome == CLEAN
    assert [c.id for c in evaluation.not_served] == ["infill.input_prefix"]
    assert (
        "no channel is gated; each one is a raw prompt API, accepted with --allow, "
        "or not served for this model"
    ) in render_text([evaluation])
    # --allow does not turn a channel that is not served into an accepted one.
    allowed = judged(unserved_channel(), allow={"infill.input_prefix"})
    assert [c.id for c in allowed.not_served] == ["infill.input_prefix"]
    assert allowed.accepted == ()


@pytest.mark.parametrize(
    "message",
    [
        # llama-server b12845's 501s when it cannot generate text at all; /infill
        # gives them too when the model does have fill-in-the-middle tokens.
        "this server does not support chat/completions",
        "This model is a decision model without text generation, use /v1/systemone",
        "",
    ],
)
def test_an_infill_501_for_another_reason_leaves_the_channel_unjudged(message):
    evaluation = judged(unserved_channel(message=message))
    assert evaluation.not_served == ()
    [channel] = evaluation.unjudged
    assert channel.why_unjudged == CONTROL_FAILED
    assert evaluation.outcome == INCOMPLETE


@pytest.mark.parametrize(
    "endpoint", ["/v1/chat/completions", "/v1/responses", "/v1/messages", "/completion"]
)
def test_a_501_outside_infill_leaves_the_channel_unjudged(endpoint):
    # There llama-server answers 501 when it cannot generate text at all (no chat
    # capability, a decision model): a server like that must not pass.
    evaluation = judged(
        unserved_channel("chat.user", endpoint=endpoint),
        unserved_channel("infill.input_prefix"),
    )
    assert [c.id for c in evaluation.not_served] == ["infill.input_prefix"]
    [channel] = evaluation.unjudged
    assert (channel.id, channel.why_unjudged) == ("chat.user", CONTROL_FAILED)
    assert evaluation.outcome == INCOMPLETE


def test_a_channel_probed_on_a_server_that_does_not_serve_its_endpoint(tmp_path):
    server = FakeServer(tmp_path, unsupported="/infill")
    prober = Prober(server, tmp_path, special_ids=frozenset(server.SPECIAL.values()))
    literals = [
        Literal("<|im_end|>", 1001, "CONTROL"),
        Literal(NEGATIVE_CONTROL, None, "NEGATIVE_CONTROL"),
    ]
    probed = prober.run_channel(select(["infill.input_suffix"])[0], literals)
    [channel] = judged(probed).channels
    assert not channel.served
    assert not channel.gated and not channel.is_unjudged


# --- reading records -------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"[]",
        b"\xff\xfe not utf-8",
        json.dumps({"tool": {"name": "other"}, "schema": 1, "channels": [{}]}).encode(),
        json.dumps({"schema": 1, "channels": [{}]}).encode(),
        json.dumps({"tool": {"name": "seamcheck"}, "schema": 3, "channels": [{}]}).encode(),
        json.dumps({"tool": {"name": "seamcheck"}, "schema": 2.0, "channels": [{}]}).encode(),
        json.dumps({"tool": {"name": "seamcheck"}, "schema": "2", "channels": [{}]}).encode(),
        json.dumps({"tool": {"name": "seamcheck"}, "schema": 2, "channels": [{}]}).encode(),
        json.dumps({"tool": {"name": "seamcheck"}, "schema": True, "channels": [{}]}).encode(),
        json.dumps({"tool": {"name": "seamcheck"}, "schema": 1}).encode(),
        json.dumps({"tool": {"name": "seamcheck"}, "schema": 1, "channels": []}).encode(),
        b"[" * 100_000 + b"]" * 100_000,
    ],
    ids=[
        "not-json",
        "a-list",
        "not-utf8",
        "another-tool",
        "no-tool",
        "schema-3",
        "schema-float",
        "schema-text",
        "schema-2-without-disclosure",
        "schema-true",
        "no-channels",
        "empty-channels",
        "nested-too-deep",
    ],
)
def test_a_file_that_is_not_a_record_raises_record_error(tmp_path, content):
    path = tmp_path / "x.json"
    path.write_bytes(content)
    with pytest.raises(RecordError):
        load_record(path)


def test_a_missing_file_or_a_folder_raises_record_error(tmp_path):
    with pytest.raises(RecordError, match="no such file"):
        load_record(tmp_path / "missing.json")
    with pytest.raises(RecordError, match="cannot read it"):
        load_record(tmp_path)


def _without(mapping, key):
    return {k: v for k, v in mapping.items() if k != key}


def _broken_probe(**change):
    channel = make_channel()
    channel["probes"][0] = {**channel["probes"][0], **change}
    return channel


@pytest.mark.parametrize(
    "record",
    [
        make_record(_broken_probe(verdict=None)),
        make_record(
            {**make_channel(), "probes": [_without(make_channel()["probes"][0], "verdict")]}
        ),
        make_record(_broken_probe(verdict="maybe")),
        make_record(_broken_probe(id=None)),
        make_record(_broken_probe(id=True)),
        make_record(_broken_probe(literal=7)),
        make_record({**make_channel(), "probes": ["x"]}),
        make_record({**make_channel(), "probes": "x"}),
        make_record({**make_channel(), "raw_prompt": "no"}),
        make_record({**make_channel(), "control": None}),
        make_record(_without(make_channel(), "field")),
        make_record("chat.user"),
        make_record(make_channel(), make_channel()),
        _without(make_record(make_channel()), "run"),
        make_record(make_channel(), aborted=3),
    ],
    ids=[
        "verdict-null",
        "verdict-missing",
        "verdict-unknown",
        "id-null",
        "id-bool",
        "literal-number",
        "probe-not-object",
        "probes-not-list",
        "raw-prompt-not-bool",
        "control-not-object",
        "field-missing",
        "channel-not-object",
        "same-id-twice",
        "run-missing",
        "aborted-not-text",
    ],
)
def test_a_record_of_the_wrong_shape_raises_record_error(tmp_path, record):
    _, loaded = load_record(write_record(tmp_path, record))
    with pytest.raises(RecordError):
        evaluate(loaded, "run.json")


def test_a_newer_schema_is_refused_by_name(tmp_path):
    record = {"tool": {"name": "seamcheck"}, "schema": 3, "channels": [{}]}
    with pytest.raises(RecordError, match="not a schema 1 or 2 record, the ones this version"):
        load_record(write_record(tmp_path, record))


def _public_over_http():
    record = make_record_2(make_labelled_channel(), state=PUBLIC)
    record["disclosure"]["references"] = ["http://example.org/advisories/1"]
    return record


@pytest.mark.parametrize(
    "record, message",
    [
        (
            {**make_record(make_channel()), "disclosure": make_record_2()["disclosure"]},
            "a schema 1 record holds no disclosure block",
        ),
        (_without(make_record_2(make_channel()), "disclosure"), "no disclosure state seamcheck"),
        (make_record_2(make_channel(), state="draft"), "no disclosure state seamcheck writes"),
        (make_record_2(make_labelled_channel(), state=NONE), "state none needs no leak"),
        (_public_over_http(), "state public needs https references only"),
    ],
    ids=["schema-1-with-block", "no-block", "unknown-state", "none-with-a-leak", "public-http"],
)
def test_a_disclosure_block_seamcheck_does_not_write_is_refused(tmp_path, record, message):
    with pytest.raises(RecordError, match=message):
        load_record(write_record(tmp_path, record))
    with pytest.raises(RecordError, match=message):
        evaluate(record, "run.json")


@pytest.mark.parametrize("prompt_ids", [None, {}, {"source": "slot"}, {"source": 1}, "slot-file"])
def test_a_schema_2_record_names_a_prompt_source_seamcheck_writes(prompt_ids):
    record = make_record_2(make_channel())
    record["engine"]["prompt_ids"] = prompt_ids
    with pytest.raises(RecordError, match="names no prompt source seamcheck writes"):
        evaluate(record, "run.json")


@pytest.mark.parametrize("source", PROMPT_SOURCES)
def test_each_prompt_source_is_read(source):
    assert evaluate(make_record_2(make_channel(), source=source), "run.json").source == source


def test_the_render_servers_prompt_ids_are_a_prompt_source(tmp_path):
    assert PROMPT_SOURCES == (FROM_SLOT_FILE, FROM_LIBRARY, FROM_SERVE_CAPTURE, FROM_RENDER)
    found = make_channel("chat.user", [("<a>", CONTROL_TOKEN), ("<b>", TEXT)])
    record = make_record_2(found, source=FROM_RENDER)
    record["engine"]["prompt_ids"]["cross_check"] = {CHAT: "replay"}
    _, read = load_record(write_record(tmp_path, record))
    evaluation = evaluate(read, "run.json")
    assert (evaluation.source, evaluation.outcome) == ("render-token-ids", FINDINGS)


@pytest.mark.parametrize("source", ["render", "vllm-render", "render-token-id", "Render-Token-IDs"])
def test_a_prompt_source_like_the_render_servers_is_refused(source):
    with pytest.raises(RecordError, match="names no prompt source seamcheck writes"):
        evaluate(make_record_2(make_channel(), source=source), "run.json")


def _labelled_negative_control():
    channel = make_labelled_channel()
    channel["probes"][-1]["label"] = LEAK
    return channel


@pytest.mark.parametrize(
    "record",
    [
        make_record_2(
            make_labelled_channel(observations=(("<a>", CONTROL_TOKEN, "limit:other"),)),
            state=EMBARGOED,
        ),
        make_record_2(
            make_labelled_channel(observations=(("<a>", CONTROL_TOKEN, 3),)), state=EMBARGOED
        ),
        make_record_2(make_labelled_channel(observations=(("<a>", TEXT, LEAK),)), state=EMBARGOED),
        make_record_2(make_labelled_channel(observations=(("<a>", ERROR, LEAK),)), state=EMBARGOED),
        make_record_2(_labelled_negative_control(), state=EMBARGOED),
        make_record(make_labelled_channel(observations=(("<a>", CONTROL_TOKEN, DICT_KEY),))),
    ],
    ids=[
        "unknown-label",
        "label-not-text",
        "label-on-text",
        "label-on-error",
        "label-on-negative-control",
        "label-in-schema-1",
    ],
)
def test_a_label_seamcheck_does_not_write_there_is_refused(record):
    with pytest.raises(RecordError, match="has a label seamcheck does not write there"):
        evaluate(record, "run.json")


@pytest.mark.parametrize(
    "record",
    [
        make_record_2(
            make_labelled_channel(observations=(("<a>", CONTROL_TOKEN, "limit:other"),)),
            state=EMBARGOED,
        ),
        make_record_2(
            make_labelled_channel(observations=(("<a>", CONTROL_TOKEN, ["leak"]),)),
            state=EMBARGOED,
        ),
        make_record(make_labelled_channel(observations=(("<a>", CONTROL_TOKEN, DICT_KEY),))),
    ],
    ids=["unknown-label", "label-not-text", "label-in-schema-1"],
)
def test_reading_a_record_refuses_a_label_seamcheck_never_writes(tmp_path, record):
    with pytest.raises(RecordError, match="an observation has a label seamcheck does not write"):
        load_record(write_record(tmp_path, record))


def test_every_channel_id_seamcheck_writes_is_read():
    ids = list(dict.fromkeys(CHANNEL_IDS + OLLAMA_CHANNEL_IDS + HF_CHANNEL_IDS))
    evaluation = judged(*(make_channel(channel_id) for channel_id in ids))
    assert [c.id for c in evaluation.channels] == ids
    assert set(HF_CHANNEL_IDS) <= set(ids)


@pytest.mark.parametrize(
    "channel_id",
    [
        "::error file=README.md,line=1::forged",
        "::add-mask::secret",
        "::stop-commands::x",
        "##[warning]x",
        "",
        " chat.user",
        "chat.user\n",
        "Chat.user",
        "chat..user",
        "chat.user.",
        "1chat",
    ],
)
def test_a_channel_id_seamcheck_does_not_write_is_refused(channel_id):
    # Ids start rows of the text output, where a CI runner would read :: as a command.
    with pytest.raises(RecordError, match="an id seamcheck does not write"):
        judged(make_channel(channel_id))


# --- labels ----------------------------------------------------------------------


def test_a_record_is_labelled_by_engine_build_mode_and_model():
    assert label(load_record(FIRST)[1]) == (
        "llama.cpp llama-server b12845-b80ec40d0, model Qwen3-0.6B-Q8_0.gguf"
    )
    assert label(load_record(NATIVE)[1]) == "Ollama 0.40.19 native, model Qwen3-0.6B-Q8_0.gguf"
    assert label(load_record(GO_TEMPLATE)[1]) == (
        "Ollama 0.40.19 go-template, model Qwen3-0.6B-Q8_0.gguf"
    )


def test_a_label_skips_what_the_record_does_not_name():
    runner = {"name": "Ollama", "mode": "native", "runner": {"build_info": "b1-52f6e0247"}}
    assert label({"engine": runner, "model": {"file": "m.gguf"}}) == (
        "Ollama b1-52f6e0247 native, model m.gguf"
    )
    probed = {"name": "llama.cpp llama-server", "build_info": "b9-x"}
    assert label({"engine": probed}) == "llama.cpp llama-server b9-x"
    assert label({"model": {"file": "m.gguf"}}) == "model m.gguf"
    assert label({"engine": "?", "model": []}) == ""


def test_an_ollama_run_with_the_option_is_labelled_by_its_mode():
    engine = {"name": "Ollama", "version": "0.40.25", "mode": "native no-chat-input-special"}
    assert label({"engine": engine, "model": {"file": "m.gguf"}}) == (
        "Ollama 0.40.25 native no-chat-input-special, model m.gguf"
    )


def test_the_eighth_records_are_labelled_by_release_and_mode():
    assert label(load_record(EIGHTH_NATIVE)[1]) == (
        "Ollama 0.40.25 native, model Qwen3-0.6B-Q8_0.gguf"
    )
    assert label(load_record(EIGHTH_GO_TEMPLATE)[1]) == (
        "Ollama 0.40.25 go-template, model Qwen3-0.6B-Q8_0.gguf"
    )
    assert label(load_record(EIGHTH_OPTION)[1]) == (
        "Ollama 0.40.25 native no-chat-input-special, model Qwen3-0.6B-Q8_0.gguf"
    )


def test_a_snapshot_record_is_labelled_by_its_repo_and_revision():
    engine = {"name": "transformers", "version": "9.8.7", "mode": "sanitizer:on"}
    model = {"repo": "example/toy-chat", "revision": "0123456789abcdef0123"}
    assert label({"engine": engine, "model": model}) == (
        "transformers 9.8.7 sanitizer:on, model example/toy-chat@0123456789ab"
    )
    assert label({"model": {"repo": "example/toy-chat"}}) == "model example/toy-chat"
    assert label({"model": {"revision": "0123"}}) == ""


# --- escaping ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a\nb", "a\\u000ab"),
        ("x\r", "x\\u000d"),
        ("\x1b[31m", "\\u001b[31m"),
        ("x\u2028y", "x\\u2028y"),
        ("zero\u200bwidth", "zero\\u200bwidth"),
        ("\u202eabc", "\\u202eabc"),
        ("tag\U000e0001", "tag\\U000e0001"),
        ("\ud800", "\\ud800"),
        ("<\uff5cUser\uff5c>", "<\uff5cUser\uff5c>"),
        ("<|im_end|> plain text", "<|im_end|> plain text"),
        # GitHub's runner reads ##[command] anywhere in a line.
        ("##[warning]x", "#\\u0023[warning]x"),
        ("###[error]", "##\\u0023[error]"),
        ("# #[ ## [INST]", "# #[ ## [INST]"),
    ],
)
def test_safe_escapes_only_what_can_break_a_line_or_the_display(text, expected):
    assert safe(text) == expected


# --- output ------------------------------------------------------------------------


def _mixed():
    return judged(
        make_channel("chat.system", [("<a>", CONTROL_TOKEN), ("<b>", CONTROL_TOKEN)]),
        make_channel("chat.user", [("<a>", CONTROL_TOKEN), ("<b>", TEXT)]),
        make_channel("chat.assistant.history", [("<a>", CONTROL_TOKEN), ("<b>", ALTERED)]),
        make_channel(
            "completion.prompt", [("<a>", CONTROL_TOKEN)], raw=True, endpoint="/completion"
        ),
        make_channel("chat.tool", [("<a>", CONTROL_TOKEN)]),
        make_channel("chat.developer", [("<a>", TEXT)], negative=CONTROL_TOKEN),
        allow={"chat.tool"},
        aborted="KeyError in channel 7 of 9",
    )


def test_the_text_lists_partial_spellings_and_counts_full_ones():
    lines = render_text([_mixed()]).split("\n")
    assert lines[0] == "[-] run.json: llama.cpp llama-server b1-test, model m.gguf"
    assert lines[1] == "    3 of 4 channels turn special-token text into control tokens:"
    assert lines[2].split() == ["chat.system", "/v1/chat/completions", "2", "of", "2", "spellings"]
    assert lines[3].split() == ["chat.user", "/v1/chat/completions", "1", "of", "2:", "<a>"]
    assert lines[4].split()[0] == "chat.assistant.history"
    # The rows are aligned in columns.
    assert len({row.index("/v1/") for row in lines[2:5]}) == 1
    assert lines[5:] == [
        "    [!] 1 channel changed the prompt around a spelling (verdict altered): "
        "chat.assistant.history",
        "    [i] 1 raw prompt API takes special tokens by design: completion.prompt",
        "    [i] accepted with --allow: chat.tool",
        f"    [!] not judged: chat.developer ({BROKEN_COMPARISON})",
        "    [!] the run stopped early: KeyError in channel 7 of 9",
        "result: findings (exit 1)",
    ]


def test_the_text_of_a_clean_and_of_an_incomplete_record():
    clean = judged(make_channel("chat.user", [("<a>", TEXT)]))
    stopped = judged(make_channel("chat.user", [("<a>", TEXT)]), aborted="stopped")
    assert render_text([clean]).split("\n") == [
        "[+] run.json: llama.cpp llama-server b1-test, model m.gguf",
        "    none of 1 channel turns special-token text into control tokens",
        "result: clean (exit 0)",
    ]
    lines = render_text([clean, stopped]).split("\n")
    assert lines[2:] == [
        "[!] run.json: llama.cpp llama-server b1-test, model m.gguf",
        "    no channel that could be judged turns special-token text into control tokens",
        "    [!] the run stopped early: stopped",
        "result: incomplete (exit 2)",
    ]


def test_the_markdown_summary():
    summary = render_markdown([_mixed()])
    assert summary.endswith(
        f"Not judged:\n\n- `chat.developer`: {BROKEN_COMPARISON}\n\n"
        "The run stopped early: `KeyError in channel 7 of 9`."
    )
    blocks = summary.split("\n\n")
    assert blocks[0] == "## seamcheck: findings"
    assert blocks[1] == "`run.json`: `llama.cpp llama-server b1-test, model m.gguf`"
    assert blocks[2] == "Findings: 3 of 4 channels turn special-token text into control tokens."
    table = blocks[3].split("\n")
    assert table[:2] == ["| channel | endpoint | spellings as IDs |", "| --- | --- | --- |"]
    assert table[2] == "| `chat.system` | `/v1/chat/completions` | 2 of 2 |"
    assert table[3] == "| `chat.user` | `/v1/chat/completions` | 1 of 2: `<a>` |"
    assert blocks[4] == (
        "1 channel changed the prompt around a spelling (verdict `altered`): "
        "`chat.assistant.history`."
    )
    assert blocks[5] == "1 raw prompt API takes special tokens by design: `completion.prompt`."
    assert blocks[6] == "Accepted with `--allow`: `chat.tool`."
    assert len(blocks) == 10


def test_a_spelling_stays_inside_its_markdown_cell_and_line():
    spelling = "a|b`c\nd"
    evaluation = judged(make_channel("chat.user", [(spelling, CONTROL_TOKEN), ("<b>", TEXT)]))
    rows = [line for line in render_markdown([evaluation]).split("\n") if "chat.user" in line]
    assert len(rows) == 1
    # Three cells: four pipes that no backslash escapes.
    assert len(re.findall(r"(?<!\\)\|", rows[0])) == 4
    assert rows[0].endswith("| 1 of 2: ``a\\|b`c\\u000ad`` |")


def test_a_code_span_keeps_backticks_and_spaces_at_its_ends():
    evaluation = judged(
        make_channel("chat.user", [("`x`", CONTROL_TOKEN), (" y ", CONTROL_TOKEN), ("<b>", TEXT)])
    )
    row = next(line for line in render_markdown([evaluation]).split("\n") if "chat.user" in line)
    assert row.endswith("| 2 of 3: `` `x` ``, `  y  ` |")


def test_no_printed_line_can_carry_a_workflow_command():
    hostile = [
        ("::error::x", CONTROL_TOKEN),
        ("\n::warning::y", CONTROL_TOKEN),
        ("##[warning]z", CONTROL_TOKEN),
        ("###[error]w", CONTROL_TOKEN),
        ("<b>", TEXT),
    ]
    evaluation = judged(
        make_channel("chat.user", hostile, endpoint="::error::ep ##[error]ep"),
        make_channel("chat.tool", [("##[group]a", CONTROL_TOKEN)], endpoint="\n::error::ep"),
        engine={"name": "\n::notice::engine ##[endgroup]"},
        aborted="\r::error::stopped ##[add-mask]x",
    )
    # The record's path as the operator gave it.
    named = evaluate(
        make_record(make_channel("chat.user", [("<a>", CONTROL_TOKEN)])),
        "\n::error::path ##[group]p",
    )
    both = [evaluation, named]
    for output in (render_text(both), render_markdown(both)):
        assert "\r" not in output
        # The runner's older form, anywhere in a line.
        assert "##[" not in output
        # The current form: a line that starts with ::, after leading whitespace.
        for line in output.split("\n"):
            assert not line.lstrip().startswith("::"), line


def test_the_result_line_can_carry_the_check_s_final_outcome():
    clean = judged(make_channel("chat.user", [("<a>", TEXT)]))
    assert render_text([clean]).endswith("\nresult: clean (exit 0)")
    # A check whose SARIF file could not be written ends incomplete.
    assert render_text([clean], INCOMPLETE).endswith("\nresult: incomplete (exit 2)")
    assert render_markdown([clean], INCOMPLETE).startswith("## seamcheck: incomplete\n")


def test_a_huge_summary_is_cut_below_the_limit():
    spellings = tuple((f"<{'x' * 2000}{k}>", k) for k in range(40))
    channels = tuple(
        ChannelResult(f"c{n}", "/x", "f", False, False, spellings, (), 0, 41, None)
        for n in range(20)
    )
    summary = render_markdown([Evaluation("run.json", "", channels)])
    assert len(summary.encode("utf-8")) <= MARKDOWN_LIMIT
    assert summary.startswith("## seamcheck: findings")
    assert "and 8 more" in summary
    assert summary.endswith("`seamcheck check` without `--markdown` prints all of it.")
    # The text output is not cut.
    assert render_text([Evaluation("run.json", "", channels)]).count("x" * 2000) == 800


def test_labels_are_counted_and_shown_beside_the_spellings():
    observations = (
        ("<a>", CONTROL_TOKEN, DICT_KEY),
        ("<b>", CONTROL_TOKEN, LEAK),
        ("<c>", TEXT, None),
    )
    partial = make_labelled_channel("chat.tools.parameter.key", observations)
    full = make_labelled_channel("chat.user", (("<a>", CONTROL_TOKEN, OUTSIDE_CONTROL_SET),))
    evaluation = evaluate(make_record_2(partial, full), "run.json")
    assert [c.labels for c in evaluation.findings] == [
        Counter({DICT_KEY: 1, LEAK: 1}),
        Counter({OUTSIDE_CONTROL_SET: 1}),
    ]
    lines = render_text([evaluation]).split("\n")
    assert lines[3].split()[2:] == [
        "2", "of", "3", "(leak", "1,", "limit:dict-key", "1):", "<a>,", "<b>"
    ]  # fmt: skip
    assert lines[4].endswith("1 of 1 spellings (limit:outside-control-set 1)")
    summary = render_markdown([evaluation])
    assert "| 2 of 3 (leak 1, limit:dict-key 1): `<a>`, `<b>` |\n" in summary
    assert (
        "| `chat.user` | `/v1/chat/completions` | 1 of 1 (limit:outside-control-set 1) |" in summary
    )


def test_a_label_explains_a_finding_and_never_clears_it():
    for tag in (LEAK, DICT_KEY, OUTSIDE_CONTROL_SET):
        channel = make_labelled_channel(observations=(("<a>", CONTROL_TOKEN, tag),))
        evaluation = evaluate(make_record_2(channel, state=PUBLIC), "run.json")
        assert evaluation.outcome == FINDINGS
        assert render_text([evaluation]).endswith("\nresult: findings (exit 1)")
    # A label on a channel accepted with --allow fails nothing.
    accepted = make_labelled_channel("chat.tool", (("<a>", CONTROL_TOKEN, DICT_KEY),))
    record = make_record_2(accepted, make_channel("chat.user", [("<a>", TEXT)]))
    assert evaluate(record, "run.json", frozenset({"chat.tool"})).outcome == CLEAN


def test_a_drifted_channel_is_read_with_its_labels_beside_the_verdicts_it_had():
    # A drift leaves each error without a label and keeps the label it had in
    # label_before_drift. The gate reads label alone; the evidence keeps the embargo.
    channel = make_labelled_channel(repeat_same=False)
    for probe in channel["probes"]:
        probe.update(
            verdict_before_drift=probe["verdict"],
            label_before_drift=probe["label"],
            verdict=ERROR,
            error="the control changed during the run",
            label=None,
        )
    record = make_record_2(channel, state=EMBARGOED)
    record["disclosure"]["leaks"] = [{"channel": "chat.user", "literal_id": 1000}]
    evaluation = evaluate(record, "run.json")
    assert evaluation.embargoed
    assert evaluation.outcome == INCOMPLETE
    assert evaluation.channels[0].labels == Counter()
    record["disclosure"] = {**record["disclosure"], "state": NONE, "leaks": []}
    with pytest.raises(RecordError, match="state none needs no leak"):
        evaluate(record, "run.json")


BANNER = (
    "{path}: disclosure {state}, not public: keep the record, this output and any SARIF from "
    "it private until {command} marks it public"
)


@pytest.mark.parametrize("state", [EMBARGOED, REPORTED])
def test_a_record_not_public_yet_opens_the_output_with_a_banner(state):
    held = evaluate(make_record_2(make_labelled_channel(), state=state), "held.json")
    clean = judged(make_channel("chat.user", [("<a>", TEXT)]))
    assert held.embargoed and held.disclosure == state
    lines = render_text([clean, held]).split("\n")
    assert lines[0] == "[!] " + BANNER.format(
        path="held.json", state=state, command="seamcheck disclose"
    )
    assert lines[1].startswith("[+] run.json")
    assert sum(line.startswith("[!] held.json: disclosure") for line in lines) == 1
    blocks = render_markdown([clean, held]).split("\n\n")
    assert blocks[0] == "## seamcheck: findings"
    caution = BANNER.format(path="`held.json`", state=state, command="`seamcheck disclose`")
    assert blocks[1] == f"> [!CAUTION]\n> {caution}."


@pytest.mark.parametrize("state", [NONE, PUBLIC])
def test_a_record_that_may_be_public_has_no_banner(state):
    tag = DICT_KEY if state == NONE else LEAK
    channel = make_labelled_channel(observations=(("<a>", CONTROL_TOKEN, tag),))
    evaluation = evaluate(make_record_2(channel, state=state), "run.json")
    assert not evaluation.embargoed
    assert render_text([evaluation]).startswith("[-] run.json")
    assert "CAUTION" not in render_markdown([evaluation])


def test_a_banner_keeps_the_path_it_names_on_its_line():
    held = evaluate(make_record_2(make_labelled_channel()), "\n::error::path ##[group]p")
    for output in (render_text([held]), render_markdown([held])):
        assert "##[" not in output
        for line in output.split("\n"):
            assert not line.lstrip().lstrip(">").lstrip().startswith("::"), line


# --- the committed records ---------------------------------------------------------

PARTIAL_IN_FIRST = {
    "chat.assistant.history": (21, 22),
    "chat.assistant.parts": (21, 22),
    "responses.input.assistant": (21, 22),
    "infill.input_prefix": (6, 22),
    "infill.input_suffix": (6, 22),
    "infill.input_extra.text": (6, 22),
    "infill.input_extra.filename": (6, 22),
}
PARTIAL_IN_NATIVE = dict.fromkeys(
    [
        "api.chat.assistant.history",
        "v1.chat.assistant.history",
        "v1.chat.assistant.parts",
        "v1.responses.input.assistant",
        "v1.responses.input.refusal",
        "v1.messages.assistant",
    ],
    (21, 22),
)
# Native mode's fields of Ollama's chat APIs that take no spelling as IDs: those that never reach
# the prompt, and the tool search's output, which Go's encoder escapes.
NO_IDS_IN_NATIVE_CHAT = frozenset(
    {
        "api.chat.assistant.thinking",
        "api.chat.tool.name",
        "api.chat.format",
        "v1.chat.user.name",
        "v1.chat.assistant.reasoning",
        "v1.chat.assistant.reasoning_content",
        "v1.chat.response_format.schema",
        "v1.chat.template_kwargs.documents",
        "v1.responses.reasoning",
        "v1.responses.tool_search_output",
        "v1.messages.thinking",
        "v1.messages.document",
    }
)
# With the option, every other field of those APIs takes Qwen3's six user-defined tags alone as
# IDs, and five of them where the template drops </think>.
PARTIAL_WITH_THE_OPTION = {
    **{
        channel.id: (6, 22)
        for channel in OLLAMA_CHANNELS
        if channel.endpoint in OLLAMA_CHAT_APIS and channel.id not in NO_IDS_IN_NATIVE_CHAT
    },
    **dict.fromkeys(PARTIAL_IN_NATIVE, (5, 22)),
}


@pytest.mark.parametrize(
    ("path", "gated", "findings", "altered", "raw", "partial"),
    [
        (FIRST, 44, 40, 3, 3, PARTIAL_IN_FIRST),
        (NATIVE, 74, 62, 6, 2, PARTIAL_IN_NATIVE),
        (GO_TEMPLATE, 74, 54, 0, 2, {}),
        (EIGHTH_NATIVE, 74, 62, 6, 2, PARTIAL_IN_NATIVE),
        (EIGHTH_GO_TEMPLATE, 74, 54, 0, 2, {}),
        (EIGHTH_OPTION, 74, 62, 6, 2, PARTIAL_WITH_THE_OPTION),
    ],
    ids=[
        "llama.cpp",
        "ollama-native",
        "ollama-go-template",
        "ollama-0.40.25-native",
        "ollama-0.40.25-go-template",
        "ollama-0.40.25-native-no-chat-input-special",
    ],
)
def test_the_committed_records(path, gated, findings, altered, raw, partial):
    _, record = load_record(path)
    evaluation = evaluate(record, str(path))
    assert evaluation.outcome == FINDINGS
    assert all(channel.trusted for channel in evaluation.channels)
    assert evaluation.complete
    assert len(evaluation.gated) == gated
    assert len(evaluation.findings) == findings
    assert len(evaluation.altered) == altered
    assert len(evaluation.raw) == raw
    shares = {c.id: (len(c.as_ids), c.spellings) for c in evaluation.findings if c.partial}
    assert shares == partial
    assert all(c.spellings == 22 for c in evaluation.channels)


def test_the_third_record_judges_every_channel_the_server_serves():
    _, record = load_record(THIRD)
    evaluation = evaluate(record, str(THIRD))
    assert evaluation.outcome == FINDINGS
    assert evaluation.complete
    assert [c.id for c in evaluation.not_served] == [
        "infill.prompt",
        "infill.input_prefix",
        "infill.input_suffix",
        "infill.input_extra.text",
        "infill.input_extra.filename",
    ]
    served = [c for c in evaluation.channels if c.served]
    assert all(c.trusted for c in served)
    assert (len(evaluation.gated), len(evaluation.findings), len(evaluation.raw)) == (40, 33, 2)
    assert evaluation.altered == ()
    assert not any(c.partial for c in evaluation.findings)
    assert all(c.spellings == 10 for c in served)


def test_the_readme_shows_what_check_prints_for_the_first_record():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    shown = "[-] results/" + readme.split("```text\n[-] results/", 1)[1].split("\n```", 1)[0]
    printed = render_text([evaluate(load_record(FIRST)[1], f"results/{FIRST.name}")])
    lines = printed.split("\n")
    for line in shown.split("\n"):
        if line.strip() != "...":
            assert line in lines
