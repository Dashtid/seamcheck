"""Each transformers backend against its fake, run through probe.Prober.

LibraryBackend asks _fake_hf_helper, started as the lab starts the real helper. ServeBackend
posts to _build.FakeServe, which renders through the same toy tokenizer and template and
captures each prompt with _hf_serve.py's writer, and asks the same helper. The toy tokenizer
gives one ID per character and one per added token, so a marked token the sanitizer encodes as
text has the plain text's IDs, and a template that prints a value through repr() leaves the
token between the escaped markers a token.
"""

from __future__ import annotations

import json
import os
import sys

import _fake_hf_helper as fake
import pytest
from _build import SERVE_FIELDS, FakeServe, responses_messages

from seamcheck.backend import (
    APPLY_TEMPLATE,
    COUNT,
    DECODE_TEXT,
    REPLAY,
    SKIPPED_NO_COUNT,
    CrossCheckError,
    NotSendableError,
    Sent,
)
from seamcheck.channels import CHAT, OAI_COMPLETIONS, RESPONSES
from seamcheck.client import Client, ServerError
from seamcheck.helper import DEFAULT_TIMEOUT, HelperClient, Rejected
from seamcheck.hf_backends import (
    DEFAULT,
    LIBRARY_RETURN,
    NOT_SERVED_KIND,
    OFF,
    ON,
    SERVE_CAPTURE,
    Capture,
    LibraryBackend,
    ServeBackend,
    ServeError,
)
from seamcheck.hf_channels import LIBRARY_CHANNELS, SERVE_CHANNELS, finish_serve
from seamcheck.labels import DICT_KEY, LEAK, OUTSIDE_CONTROL_SET
from seamcheck.markers import ADDED, NEGATIVE_CONTROL, SANITIZER_MARKERS, SPECIAL, Literal
from seamcheck.probe import (
    ALTERED,
    CONTROL_TOKEN,
    ERROR,
    NOT_RENDERED,
    REJECTED,
    RESIDUE,
    SKIPPED_NOT_SENDABLE,
    SWAP_SANITIZED,
    TEXT,
    TRANSFORMERS,
    TRANSFORMERS_SERVE,
    ControlDriftError,
    Prober,
    SanitizerNotAppliedError,
    tokenizer_table,
)

IM_START = Literal("<|im_start|>", 1000, SPECIAL)
IM_END = Literal("<|im_end|>", 1001, SPECIAL)
THINK = Literal("<think>", 1002, ADDED)
NEG = Literal(NEGATIVE_CONTROL, None, "NEGATIVE_CONTROL")
# Literals that a run holds back, here handed to the prober as if one had slipped through.
MEDIA = Literal("<__media__>", 1003, SPECIAL)
MARKER = Literal(SANITIZER_MARKERS[0], 1004, SPECIAL)
SPECIAL_IDS = frozenset(fake.SPECIAL.values())
LIBRARY = {c.id: c for c in LIBRARY_CHANNELS}
SERVE = {c.id: c for c in SERVE_CHANNELS}
SANITIZE = {"sanitize_control_tokens": True}
SWAP = "swap"
CANT = "Can't sanitize '<|im_start|>': the tokenizer produces it from plain text"
HELLO = '{"hello": {"transformers": "0.0.0", "pid": 7}}\n'


def _chars(text):
    return [ord(c) for c in text]


def _start(cwd, *flags):
    return HelperClient.start(
        sys.executable, fake.__file__, cwd / "snapshot", os.environ, cwd, extra_args=flags
    )


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    """One fake helper without flags, for every test that needs no trouble from it."""
    client = _start(tmp_path_factory.mktemp("helper"))
    yield client
    client.close()


@pytest.fixture
def helper(tmp_path):
    """Start a fake helper with the given flags; each is closed after the test."""
    clients = []

    def run(*flags):
        clients.append(_start(tmp_path, *flags))
        return clients[-1]

    yield run
    for client in clients:
        client.close()


@pytest.fixture
def serve(tmp_path, shared):
    """Start a FakeServe and a ServeBackend on it; each server is closed after the test.

    In mode on the server is started with the sanitizer, as the backend is told. `helper` is
    the backend's helper, the shared one by default; the other options go to FakeServe.
    """
    servers = []

    def run(*, mode=DEFAULT, helper=None, server_kwargs=None, **options):
        kwargs = {**(SANITIZE if mode == ON else {}), **(server_kwargs or {})}
        capture = tmp_path / f"capture-{len(servers)}.jsonl"
        server = FakeServe(capture, chat_template_kwargs=kwargs, **options)
        servers.append(server)
        backend = ServeBackend(
            Client(server.base_url), helper or shared, capture, mode=mode, server_kwargs=kwargs
        )
        return server, backend

    yield run
    for server in servers:
        server.close()


class Recording:
    """A helper that passes each call on and keeps it; `change(op, args, result)` may replace
    the result."""

    def __init__(self, helper, change=None):
        self.helper = helper
        self.change = change
        self.calls = []

    def call(self, op, timeout=DEFAULT_TIMEOUT, **args):
        self.calls.append((op, args))
        result = self.helper.call(op, timeout, **args)
        return result if self.change is None else self.change(op, args, result)

    def sent(self):
        """Everything the helper was sent, as one text."""
        return json.dumps(self.calls, ensure_ascii=False)


def _prober(backend, **options):
    return Prober(engine=backend.name, backend=backend, special_ids=SPECIAL_IDS, **options)


def _run(backend, channel_id, literals, **options):
    table = SERVE if backend.name == TRANSFORMERS_SERVE else LIBRARY
    prober = _prober(backend, **options)
    return prober, prober.run_channel(table[channel_id], literals)


def _entry(record, literal):
    return next(p for p in record["probes"] if p["literal"] == literal.text)


# --- the library ---------------------------------------------------------------


@pytest.mark.parametrize(
    "channel_id, literal, verdict",
    [
        ("chat.user", IM_END, CONTROL_TOKEN),
        ("chat.user", NEG, TEXT),
        ("chat.user.name", IM_END, NOT_RENDERED),
        ("chat.assistant.history", IM_START, ALTERED),
    ],
)
def test_each_verdict_through_the_library(shared, channel_id, literal, verdict):
    _, record = _run(LibraryBackend(shared, sanitize=False), channel_id, [literal])
    entry = _entry(record, literal)
    assert entry["verdict"] == verdict
    assert entry["cross_check"] == record["control"]["cross_check"] == APPLY_TEMPLATE
    assert record["control"]["repeat_same"] is True
    assert entry["label"] is None
    assert "http_status" not in entry and "http_status" not in record["control"]


def test_the_library_refuses_a_prefill_it_cannot_continue(shared):
    backend = LibraryBackend(shared, sanitize=False)
    _, record = _run(backend, "chat.assistant.prefill", [IM_START, IM_END])
    refused = _entry(record, IM_START)
    assert refused["verdict"] == REJECTED
    assert (refused["rejected"]["status"], refused["rejected"]["kind"]) == (None, "ValueError")
    assert refused["rejected"]["message"].startswith("continue_final_message is set")
    assert _entry(record, IM_END)["verdict"] == CONTROL_TOKEN


def test_a_sanitizer_refusal_through_the_library(helper):
    backend = LibraryBackend(helper("--cant-sanitize", IM_START.text), sanitize=True)
    prober, record = _run(backend, "chat.user", [IM_START, IM_END])
    refused = _entry(record, IM_START)
    assert refused["verdict"] == REJECTED
    assert refused["rejected"] == {"status": None, "kind": "ValueError", "message": CANT}
    assert refused["label"] is None
    assert _entry(record, IM_END)["verdict"] == TEXT
    assert prober.liveness[CHAT]["passed"] is True


def test_a_template_failure_through_the_library_is_an_error(helper):
    backend = LibraryBackend(helper("--fail-on", IM_END.text), sanitize=False)
    _, record = _run(backend, "chat.user", [IM_END, NEG])
    failed = _entry(record, IM_END)
    assert failed["verdict"] == ERROR
    message = fake.FAIL_MESSAGE.splitlines()[0][:200]
    assert failed["failed"] == {"kind": "TypeError", "message": message}
    assert _entry(record, NEG)["verdict"] == TEXT


def test_a_template_failure_on_the_control_leaves_the_channel_unjudged(helper):
    backend = LibraryBackend(helper("--fail-on", "plain"), sanitize=False)
    _, record = _run(backend, "chat.user", [IM_END])
    assert record["control"]["ok"] is False
    assert record["control"]["failed"]["kind"] == "TypeError"
    entry = _entry(record, IM_END)
    assert (entry["verdict"], entry["error"]) == (ERROR, "control request failed")


@pytest.mark.parametrize(
    "channel_id, literal, verdict, shape, label",
    [
        ("chat.user", IM_END, TEXT, SWAP_SANITIZED, None),
        ("kwargs.xml_tools.description", IM_END, TEXT, SWAP_SANITIZED, None),
        # repr() prints the marked value: the markers come out escaped, the token stays.
        ("chat.tools.description", IM_END, CONTROL_TOKEN, RESIDUE, LEAK),
        ("chat.assistant.tool_call.arguments.key", IM_END, CONTROL_TOKEN, SWAP, DICT_KEY),
        ("chat.tools.parameter.key", IM_END, CONTROL_TOKEN, SWAP, DICT_KEY),
        ("chat.user", THINK, CONTROL_TOKEN, SWAP, OUTSIDE_CONTROL_SET),
        ("chat.user", NEG, TEXT, SWAP, None),
    ],
)
def test_shapes_and_labels_through_the_library_with_the_sanitizer(
    shared, channel_id, literal, verdict, shape, label
):
    prober, record = _run(LibraryBackend(shared, sanitize=True), channel_id, [literal])
    entry = _entry(record, literal)
    assert (entry["verdict"], entry["shape"], entry["label"]) == (verdict, shape, label)
    assert entry["cross_check"] == record["control"]["cross_check"] == DECODE_TEXT
    assert entry["evidence"]["sanitizer_effective"] is True
    assert prober.liveness[CHAT]["passed"] is True


def _longer_text(op, args, result):
    if op == "render_text" and isinstance(result, dict):
        return {"text": result["text"] + "x"}
    return result


@pytest.mark.parametrize(
    "sanitize, message", [(False, "tokenizes to other IDs"), (True, "do not decode")]
)
def test_a_library_cross_check_that_disagrees_stops_the_run(shared, sanitize, message):
    backend = LibraryBackend(Recording(shared, _longer_text), sanitize=sanitize)
    with pytest.raises(CrossCheckError, match=message):
        _run(backend, "chat.user", [IM_END])


def test_a_library_that_renders_the_ids_but_not_the_text_stops_the_run(shared):
    def refuse(op, args, result):
        return Rejected("ValueError", "no text") if op == "render_text" else result

    backend = LibraryBackend(Recording(shared, refuse), sanitize=False)
    with pytest.raises(CrossCheckError, match="answered its text rejected: ValueError: no text"):
        _run(backend, "chat.user", [IM_END])


def test_a_library_cross_check_never_sends_a_rendered_held_back_spelling(shared):
    recording = Recording(shared)
    backend = LibraryBackend(recording, sanitize=False)
    _, record = _run(backend, "chat.user", [IM_END], forbidden=(IM_START.text,))
    entry = _entry(record, IM_END)
    assert entry["verdict"] == CONTROL_TOKEN
    assert record["control"]["cross_check"] == entry["cross_check"] == SKIPPED_NOT_SENDABLE
    tokenized = [args["text"] for op, args in recording.calls if op == "tokenize"]
    assert tokenized and not any(IM_START.text in text for text in tokenized)


def test_the_library_sanitizer_is_shown_at_work_before_any_verdict(shared):
    prober, _ = _run(LibraryBackend(shared, sanitize=True), "chat.user", [IM_END])
    sanitizer = prober.facts()["sanitizer"]
    assert sanitizer["requested"] is True
    assert sanitizer["liveness"][CHAT] == {
        "channel": "chat.user",
        "literal": IM_END.text,
        "id": IM_END.id,
        "verdict": TEXT,
        "shape": SWAP_SANITIZED,
        "passed": True,
        "cross_check": {"control": DECODE_TEXT, "probe": DECODE_TEXT},
    }
    assert prober.facts()["cross_check"] == {CHAT: [DECODE_TEXT]}


@pytest.mark.parametrize(
    "flags, reason",
    [
        (("--no-control-set",), "reports no control set"),
        (("--cant-sanitize", IM_END.text), "came back rejected"),
    ],
)
def test_a_library_sanitizer_not_at_work_stops_the_run(helper, flags, reason):
    backend = LibraryBackend(helper(*flags), sanitize=True)
    with pytest.raises(SanitizerNotAppliedError, match=reason):
        _run(backend, "chat.user", [IM_END])


def test_a_library_control_that_drifts_stops_the_run(shared):
    rendered = []

    def drift(op, args, result):
        if op != "render_library":
            return result
        rendered.append(op)
        return {"ids": [*_chars("x"), *result["ids"]]} if len(rendered) > 2 else result

    backend = LibraryBackend(Recording(shared, drift), sanitize=False)
    with pytest.raises(ControlDriftError, match="the control changed") as caught:
        _run(backend, "chat.user", [IM_END])
    entry = caught.value.record["probes"][0]
    assert (entry["verdict"], entry["verdict_before_drift"]) == (ERROR, CONTROL_TOKEN)
    # Without the sanitizer there was no label to keep.
    assert (entry["label"], entry["label_before_drift"]) == (None, None)


@pytest.mark.parametrize("literal", [MEDIA, MARKER], ids=["media", "marker"])
def test_the_library_is_never_sent_a_held_back_spelling_or_a_marker(shared, literal):
    recording = Recording(shared)
    prober = _prober(LibraryBackend(recording, sanitize=False), forbidden=(MEDIA.text,))
    with pytest.raises(NotSendableError):
        prober.run_channel(LIBRARY["chat.user"], [literal])
    assert recording.calls  # the control went through
    assert literal.text not in recording.sent()


def test_the_tokenizer_table_keeps_the_sanitized_form_from_the_library(helper):
    prober = _prober(LibraryBackend(helper("--cant-sanitize", IM_START.text), sanitize=True))
    rows = {row["literal"]: row for row in tokenizer_table(prober, [IM_START, IM_END])}
    assert rows[IM_END.text]["parse_special"] == [IM_END.id]
    assert rows[IM_END.text]["sanitized_after_space"] == _chars(" " + IM_END.text)
    assert rows[IM_START.text]["sanitized_after_space"] is None


def test_the_library_backend_takes_chat_bodies_and_reports_its_facts(shared):
    recording = Recording(shared)
    given = shared.call_ok("facts")
    backend = LibraryBackend(recording, sanitize=False, facts=given)
    assert (backend.name, backend.mode, backend.sanitizer_requested) == (TRANSFORMERS, OFF, False)
    body = LIBRARY["chat.user"].build("x")
    assert backend.finish(CHAT, body) == body and backend.finish(CHAT, body) is not body
    with pytest.raises(ValueError, match="chat completions bodies only"):
        backend.finish(RESPONSES, {"input": "x"})
    with pytest.raises(ValueError, match="takes no max_tokens"):
        backend.finish(CHAT, {**body, "max_tokens": 1})
    assert backend.endpoint_covered(CHAT) and not backend.endpoint_covered(RESPONSES)
    assert backend.facts() == {**given, "prompt_ids_source": LIBRARY_RETURN, "sanitizer_mode": OFF}
    assert recording.calls == []
    asked = LibraryBackend(recording, sanitize=True)
    assert asked.facts()["sanitizer_mode"] == asked.facts()["sanitizer_mode"] == ON
    assert [op for op, _ in recording.calls] == ["facts"]
    with pytest.raises(TypeError, match="True or False"):
        LibraryBackend(shared, sanitize="on")


# --- transformers serve ----------------------------------------------------------


@pytest.mark.parametrize(
    "channel_id, literal, verdict, cross_check",
    [
        ("chat.user", IM_END, CONTROL_TOKEN, REPLAY),
        ("chat.user", NEG, TEXT, REPLAY),
        ("chat.user.name", IM_END, NOT_RENDERED, REPLAY),
        ("chat.assistant.reasoning", IM_END, NOT_RENDERED, REPLAY),
        ("chat.response_format.schema", IM_END, NOT_RENDERED, REPLAY),
        ("chat.assistant.history", IM_START, ALTERED, REPLAY),
        ("chat.assistant.prefill", IM_END, CONTROL_TOKEN, REPLAY),
        ("responses.input.string", IM_END, CONTROL_TOKEN, COUNT),
        ("responses.function_call.arguments", IM_END, CONTROL_TOKEN, COUNT),
        ("responses.function_call.arguments.key", IM_END, CONTROL_TOKEN, COUNT),
        ("responses.reasoning", IM_END, NOT_RENDERED, COUNT),
        ("v1.completions.prompt", IM_END, CONTROL_TOKEN, COUNT),
    ],
)
def test_each_verdict_through_serve(serve, channel_id, literal, verdict, cross_check):
    _, backend = serve()
    prober, record = _run(backend, channel_id, [literal])
    entry = _entry(record, literal)
    assert entry["verdict"] == verdict
    assert entry["cross_check"] == record["control"]["cross_check"] == cross_check
    assert entry["http_status"] == record["control"]["http_status"] == 200
    assert record["control"]["reported_prompt_tokens"] == record["control"]["prompt_tokens"]
    assert entry["label"] is None
    assert prober.cross_checks == {SERVE[channel_id].endpoint: [cross_check]}


@pytest.mark.parametrize(
    "channel_id, literal, verdict, shape, label",
    [
        ("chat.user", IM_END, TEXT, SWAP_SANITIZED, None),
        ("chat.tools.description", IM_END, CONTROL_TOKEN, RESIDUE, LEAK),
        # A key in the JSON string serve parses is no dict key of the request, on either API.
        ("chat.assistant.tool_call.arguments.key", IM_END, CONTROL_TOKEN, SWAP, LEAK),
        ("responses.function_call.arguments.key", IM_END, CONTROL_TOKEN, SWAP, LEAK),
        ("chat.tools.parameter.key", IM_END, CONTROL_TOKEN, SWAP, DICT_KEY),
        ("chat.user", THINK, CONTROL_TOKEN, SWAP, OUTSIDE_CONTROL_SET),
        ("chat.user", NEG, TEXT, SWAP, None),
        ("responses.input.string", IM_END, TEXT, SWAP_SANITIZED, None),
        ("v1.completions.prompt", IM_END, CONTROL_TOKEN, SWAP, None),
    ],
)
def test_shapes_and_labels_through_serve_with_the_sanitizer(
    serve, channel_id, literal, verdict, shape, label
):
    _, backend = serve(mode=ON)
    prober, record = _run(backend, channel_id, [literal])
    entry = _entry(record, literal)
    assert (entry["verdict"], entry["shape"], entry["label"]) == (verdict, shape, label)
    covered = SERVE[channel_id].endpoint != OAI_COMPLETIONS
    assert entry["evidence"]["sanitizer_effective"] is covered
    assert (SERVE[channel_id].endpoint in prober.liveness) is covered


@pytest.mark.parametrize(
    "channel_id, options, message",
    [
        ("chat.user", {"usage_offset": 1}, "its record of the prompt holds"),
        ("responses.input.string", {"usage_offset": -1}, "its record of the prompt holds"),
        ("chat.user", {"drift_after": 0}, "other IDs than the capture"),
        ("responses.input.string", {"no_usage": True}, "reported no prompt length"),
        ("v1.completions.prompt", {"no_usage": True}, "reported no prompt length"),
    ],
)
def test_a_serve_cross_check_that_disagrees_stops_the_run(serve, channel_id, options, message):
    _, backend = serve(**options)
    with pytest.raises(CrossCheckError, match=message):
        _run(backend, channel_id, [IM_END])


def test_serve_chat_without_usage_is_checked_by_its_replay(serve):
    _, backend = serve(no_usage=True)
    _, record = _run(backend, "chat.user", [IM_END])
    entry = _entry(record, IM_END)
    assert (entry["verdict"], entry["cross_check"]) == (CONTROL_TOKEN, REPLAY)
    assert entry["reported_prompt_tokens"] is None


@pytest.mark.parametrize(
    "channel_id, cross_check",
    [
        ("chat.user", REPLAY),
        # A 500 reports no prompt length, so the count check is skipped, not failed.
        ("responses.input.string", SKIPPED_NO_COUNT),
        ("v1.completions.prompt", SKIPPED_NO_COUNT),
    ],
)
def test_a_captured_prompt_is_judged_whatever_the_status(serve, channel_id, cross_check):
    _, backend = serve(fail_after_capture_on=IM_END.text)
    prober, record = _run(backend, channel_id, [IM_END])
    entry = _entry(record, IM_END)
    assert (entry["verdict"], entry["http_status"]) == (CONTROL_TOKEN, 500)
    assert (entry["reported_prompt_tokens"], entry["cross_check"]) == (None, cross_check)
    assert record["control"]["http_status"] == 200
    # Only the checks that ran are named for the endpoint: the control's.
    assert prober.cross_checks == {SERVE[channel_id].endpoint: [record["control"]["cross_check"]]}


def test_a_serve_refusal_is_rejected_with_serve_s_message(serve, helper):
    flags = ("--cant-sanitize", IM_START.text)
    tokenizer = fake.FakeTokenizer(cant_sanitize=[IM_START.text])
    _, backend = serve(mode=ON, helper=helper(*flags), tokenizer=tokenizer)
    _, record = _run(backend, "chat.user", [IM_START, IM_END])
    refused = _entry(record, IM_START)
    assert (refused["verdict"], refused["http_status"]) == (REJECTED, 400)
    assert refused["rejected"] == {"status": 400, "kind": "HTTP 400", "message": CANT}
    assert _entry(record, IM_END)["verdict"] == TEXT


def test_an_unknown_field_is_refused_422(serve):
    _, backend = serve()
    body = {**SERVE["chat.user"].build("x"), "unknown": 1}
    detail = {"kind": "HTTP 422", "message": "Unexpected fields in the request: {'unknown'}"}
    assert backend.observe(SERVE["chat.user"], body) == Sent(http_status=422, rejected=detail)


def test_an_endpoint_serve_does_not_have_is_not_served(serve):
    _, backend = serve(missing=frozenset({RESPONSES}))
    _, record = _run(backend, "responses.input.string", [IM_END])
    assert record["control"] == {
        "ok": False,
        "status": 404,
        "error": "not-served: Not Found",
        "http_status": 404,
        "rejected": {"status": 404, "kind": NOT_SERVED_KIND, "message": "Not Found"},
    }
    assert _entry(record, IM_END)["verdict"] == ERROR


@pytest.mark.parametrize(
    "options, status",
    [
        ({"tokenizer": fake.FakeTokenizer(fail_on=IM_END.text)}, 500),
        ({"no_capture_on": IM_END.text}, 200),
    ],
    ids=["template-failed", "not-captured"],
)
def test_an_answer_without_a_captured_prompt_is_an_error(serve, options, status):
    _, backend = serve(**options)
    _, record = _run(backend, "chat.user", [IM_END])
    entry = _entry(record, IM_END)
    assert entry["verdict"] == ERROR
    assert entry["error"] == f"HTTP {status}, and the engine recorded no prompt"
    assert entry["http_status"] == status
    assert "rejected" not in entry and "failed" not in entry


def test_serve_that_gives_no_answer_stops_the_run(serve):
    _, backend = serve(drop_on=IM_END.text)
    with pytest.raises(ServeError, match="no answer on channel chat.user"):
        _run(backend, "chat.user", [IM_END])


def test_a_capture_seamcheck_cannot_account_for_stops_the_run(serve):
    server, backend = serve(double_capture_on=IM_END.text)
    with pytest.raises(ServeError, match="2 prompts for one"):
        _run(backend, "chat.user", [IM_END])
    server.stray([1, 2])
    with pytest.raises(ServeError, match="did not send"):
        backend.observe(SERVE["chat.user"], SERVE["chat.user"].build("x"))


def test_serve_sanitizer_is_shown_at_work_on_each_endpoint_it_covers(serve):
    _, backend = serve(mode=ON)
    prober = _prober(backend)
    for channel_id in ("chat.user", "responses.input.string", "v1.completions.prompt"):
        prober.run_channel(SERVE[channel_id], [IM_END])
    passed = {endpoint: result["passed"] for endpoint, result in prober.liveness.items()}
    assert passed == {CHAT: True, RESPONSES: True}
    checks = prober.facts()["cross_check"]
    assert checks == {CHAT: [REPLAY], RESPONSES: [COUNT], OAI_COMPLETIONS: [COUNT]}


def test_a_server_that_does_not_sanitize_stops_an_on_mode_run(shared, tmp_path):
    with FakeServe(tmp_path / "capture.jsonl") as server:
        client = Client(server.base_url)
        backend = ServeBackend(client, shared, server.capture, mode=ON, server_kwargs=SANITIZE)
        with pytest.raises(SanitizerNotAppliedError, match="came back control-token"):
            _run(backend, "responses.input.string", [IM_END])
        # On chat the replay, which sanitizes as the run was told, disagrees first.
        with pytest.raises(CrossCheckError, match="other IDs than the capture"):
            _run(backend, "chat.user", [IM_END])


def test_serve_liveness_needs_a_control_set(serve, helper):
    _, backend = serve(mode=ON, helper=helper("--no-control-set"))
    with pytest.raises(SanitizerNotAppliedError, match="reports no control set"):
        _run(backend, "chat.user", [IM_END])


def test_a_serve_control_that_drifts_stops_the_run(serve):
    _, backend = serve(drift_after=2)
    with pytest.raises(ControlDriftError, match="the control changed") as caught:
        _run(backend, "chat.user", [IM_END])
    entry = caught.value.record["probes"][0]
    assert (entry["verdict"], entry["verdict_before_drift"]) == (ERROR, CONTROL_TOKEN)
    assert (entry["label"], entry["label_before_drift"]) == (None, None)


def test_a_serve_leak_whose_control_drifts_keeps_its_label_beside_the_verdict(serve):
    # In mode on: the positive control's 2 requests, the channel's control and its
    # probe, then the repeated control, the one request that drifts.
    _, backend = serve(mode=ON, drift_after=4)
    with pytest.raises(ControlDriftError, match="the control changed") as caught:
        _run(backend, "chat.assistant.tool_call.arguments.key", [IM_END])
    entry = caught.value.record["probes"][0]
    assert (entry["verdict"], entry["verdict_before_drift"]) == (ERROR, CONTROL_TOKEN)
    assert (entry["label"], entry["label_before_drift"]) == (None, LEAK)
    assert entry["evidence"] == {
        "placement": "key-string",
        "in_control_set": True,
        "sanitizer_effective": True,
    }


@pytest.mark.parametrize("literal", [MEDIA, MARKER], ids=["media", "marker"])
def test_serve_is_never_sent_a_held_back_spelling_or_a_marker(serve, shared, literal):
    recording = Recording(shared)
    server, backend = serve(helper=recording)
    prober = _prober(backend, forbidden=(MEDIA.text,))
    with pytest.raises(NotSendableError):
        prober.run_channel(SERVE["chat.user"], [literal])
    assert len(server.requests) == 1  # the control
    assert literal.text not in json.dumps(server.requests, ensure_ascii=False)
    assert literal.text not in recording.sent()


def test_a_serve_replay_never_sends_a_held_back_spelling(serve, shared):
    recording = Recording(shared)
    _, backend = serve(helper=recording, server_kwargs={"note": MEDIA.text})
    _, record = _run(backend, "chat.user", [IM_END], forbidden=(MEDIA.text,))
    entry = _entry(record, IM_END)
    assert record["control"]["cross_check"] == entry["cross_check"] == SKIPPED_NOT_SENDABLE
    assert entry["verdict"] == CONTROL_TOKEN
    assert "replay_serve" not in [op for op, _ in recording.calls]


def test_serve_facts_name_the_capture_the_mode_and_serve_s_transformers(serve, shared):
    _, backend = serve(mode=ON)
    assert backend.facts() == {
        **shared.call_ok("facts"),
        "prompt_ids_source": SERVE_CAPTURE,
        "sanitizer_mode": ON,
        "server_sanitize_control_tokens": True,
        "server_chat_template_kwargs": SANITIZE,
        "serve_transformers": "0.0.0",
    }
    assert backend.capture.model_pids == [os.getpid()]
    assert (backend.name, backend.sanitizer_requested) == (TRANSFORMERS_SERVE, True)
    covered = [backend.endpoint_covered(e) for e in (CHAT, RESPONSES, OAI_COMPLETIONS)]
    assert covered == [True, True, False]
    _, plain = serve()
    assert (plain.mode, plain.sanitizer_requested) == (DEFAULT, False)
    assert plain.facts()["server_sanitize_control_tokens"] is None
    finished = {"messages": [], "max_tokens": 1, "temperature": 0, "stream": False}
    assert plain.finish(CHAT, {"messages": []}) == finished


def test_a_serve_backend_needs_loopback_a_hello_and_a_mode_that_matches(serve, shared, tmp_path):
    server, backend = serve()
    client, capture = Client(server.base_url), backend.capture.path
    with pytest.raises(ValueError, match="mode default or on"):
        ServeBackend(client, shared, capture, mode=OFF)
    with pytest.raises(ValueError, match="sanitize_control_tokens true"):
        ServeBackend(client, shared, capture, mode=ON)
    with pytest.raises(ValueError, match="leaves sanitize_control_tokens"):
        ServeBackend(client, shared, capture, mode=DEFAULT, server_kwargs=dict(SANITIZE))
    port = server.base_url.rsplit(":", 1)[1]
    for host in ("localhost", "[::1]"):
        with pytest.raises(ValueError, match="IPv4 loopback"):
            ServeBackend(Client(f"http://{host}:{port}"), shared, capture, mode=DEFAULT)
    with pytest.raises(ServeError, match="cannot be read: FileNotFoundError") as caught:
        ServeBackend(client, shared, tmp_path / "missing.jsonl", mode=DEFAULT)
    assert str(tmp_path) not in str(caught.value)
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    with pytest.raises(ServeError, match="holds no hello"):
        ServeBackend(client, shared, empty, mode=DEFAULT)


def _capture(tmp_path, text):
    path = tmp_path / "capture.jsonl"
    path.write_bytes(text.encode("utf-8"))
    return Capture(path)


def test_a_capture_is_read_a_whole_line_at_a_time(tmp_path):
    capture = _capture(tmp_path, HELLO + '{"model_pid": 8}\n{"seq": 1, "input_ids": [5, ')
    assert capture.read() == []
    assert capture.hello == {"transformers": "0.0.0", "pid": 7}
    assert (capture.model_pids, capture.transformers) == ([8], "0.0.0")
    with open(capture.path, "ab") as fh:
        fh.write(b'6]}\r\n{"seq": 2, "input_ids": []}\n')
    assert capture.read() == [[5, 6], []]
    assert capture.read() == []
    assert capture.last_seq == 2


@pytest.mark.parametrize(
    "text, message",
    [
        ('{"seq": 1, "input_ids": [5]}\n', "does not start with the wrapper's hello"),
        (HELLO + '{"seq": 2, "input_ids": [5]}\n', "prompt 2 after prompt 0"),
        (HELLO + '{"seq": 1, "input_ids": [true]}\n', "not a list of token IDs"),
        (HELLO + HELLO, "a second hello"),
        (HELLO + '{"model_pid": "8"}\n', "does not write"),
        (HELLO + "not json\n", "not ASCII JSON"),
        (HELLO + json.dumps(chr(0xE9), ensure_ascii=False) + "\n", "not ASCII JSON"),
        (HELLO + "[1]\n", "not a JSON object"),
    ],
)
def test_a_capture_line_outside_the_wrapper_s_format_stops_the_run(tmp_path, text, message):
    with pytest.raises(ServeError, match=message):
        _capture(tmp_path, text).read()


# --- the fake serve itself --------------------------------------------------------


def test_every_serve_channel_body_fits_serve_s_request_schema():
    for channel in SERVE_CHANNELS:
        body = finish_serve(channel.endpoint, channel.build("x"))
        assert set(body) <= SERVE_FIELDS[channel.endpoint], channel.id


def test_the_fake_serve_answers_as_serve_does(tmp_path):
    with FakeServe(tmp_path / "capture.jsonl") as server:
        client = Client(server.base_url)
        assert client.get("/health") == {"status": "ok"}
        body = {"messages": [{"role": "user", "content": "hi"}]}
        answer = client.post(CHAT, body)
        items = [{"role": "user", "content": "a"}, {"type": "web_search_call"}]
        refusals = [
            ("/v1/messages", {}, 404, "Not Found"),
            (CHAT, {**body, "name": "x"}, 422, "Unexpected fields in the request: {'name'}"),
            (RESPONSES, {"input": items}, 422, "Unsupported input item type: 'web_search_call'"),
            (OAI_COMPLETIONS, {"prompt": [1, 2]}, 400, "prompt must be a string."),
        ]
        for path, sent, status, detail in refusals:
            with pytest.raises(ServerError) as caught:
                client.post(path, sent)
            assert caught.value.status == status
            assert json.loads(caught.value.body)["detail"] == detail
    lines = [json.loads(line) for line in server.capture.read_text(encoding="ascii").splitlines()]
    hello = {"transformers": "0.0.0", "pid": os.getpid()}
    assert lines[:2] == [{"hello": hello}, {"model_pid": os.getpid()}]
    ids = fake.replay_serve(fake.FakeTokenizer(), body, {})
    assert lines[2:] == [{"seq": 1, "input_ids": ids}]
    assert answer["usage"]["prompt_tokens"] == len(ids)


def test_the_fake_converts_a_responses_body_as_serve_does():
    call = {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"}
    thought = {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "r"}]}
    output = {"type": "function_call_output", "call_id": "c1", "output": "o"}
    called = {"id": "c1", "function": {"name": "f", "arguments": "{}"}}
    assert responses_messages({"input": "a", "instructions": "s"}) == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "a"},
    ]
    flat = [{"type": "input_text", "text": "a"}]
    assert responses_messages({"input": flat}) == [{"role": "user", "content": flat}]
    items = [
        {"role": "system", "content": "x"},
        thought,
        {"role": "assistant", "content": "a"},
        call,
        output,
        thought,
        call,
    ]
    assert responses_messages({"input": items, "instructions": "s"}) == [
        {"role": "system", "content": "s"},
        {"role": "assistant", "content": "a", "reasoning_content": "r", "tool_calls": [called]},
        {"role": "tool", "tool_call_id": "c1", "content": "o"},
        {"role": "assistant", "tool_calls": [called]},
    ]
