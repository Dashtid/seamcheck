"""RenderBackend against _build.FakeRender, run through probe.Prober and cli.run_probe.

FakeRender converts each request with vllm_convert, as REPLAY does, and renders it with the toy
tokenizer and template that the backend's helper (_fake_hf_helper) loads too: the two views
agree unless a knob makes them differ. The port's own steps are tested against vLLM's source in
test_vllm_convert.py. Canned stands in for the server where a test needs an answer FakeRender
never gives.
"""

from __future__ import annotations

import copy
import http.client
import json
import os
import sys
import urllib.error

import _fake_hf_helper as fake
import pytest
from _build import (
    BOS_ID,
    CONTENT_FORMAT_LOG,
    DEVELOPER_LOG,
    DRIFT_ID,
    NO_ROUTE,
    REJECTED_LOG,
    SYSTEM_FIRST_LOG,
    FakeRender,
    vllm_error,
)
from test_report_cli import REPO, REVISION, write_snapshot

from seamcheck.backend import REPLAY, CrossCheckError, NotSendableError, Sent
from seamcheck.channels import ASK, CHAT, MESSAGES, OAI_COMPLETIONS, RESPONSES, Channel
from seamcheck.cli import RENDER_SWITCH, hf_model_info, run_probe
from seamcheck.client import Client, ServerError
from seamcheck.gate import FROM_RENDER
from seamcheck.helper import HelperClient, HelperError
from seamcheck.hf_vocab import read_hf_vocab
from seamcheck.markers import (
    ADDED,
    NEGATIVE_CONTROL,
    SANITIZER_MARKERS,
    SPECIAL,
    Literal,
    control_marker,
    make_marker,
)
from seamcheck.probe import (
    CONTROL_TOKEN,
    REJECTED,
    SKIPPED_NOT_SENDABLE,
    SKIPPED_REJECTED,
    VLLM_RENDER,
    Prober,
    SanitizerRefusedError,
)
from seamcheck.report import table
from seamcheck.vllm_backend import (
    POSSIBLY_APPLIED,
    RENDER_IDS,
    RenderBackend,
    RenderError,
    StartCheckError,
    agreement,
    refusal,
    token_ids,
)
from seamcheck.vllm_channels import (
    OFF,
    RENDER_CHANNELS,
    RENDER_MODES,
    RENDER_PATHS,
    REQUEST,
    SERVER,
    finish_render,
    render_channels,
)
from seamcheck.vllm_convert import OPENAI, STRING, Template, chat_request

IM_START = Literal("<|im_start|>", 1000, SPECIAL)
IM_END = Literal("<|im_end|>", 1001, SPECIAL)
THINK = Literal("<think>", 1002, ADDED)
NEG = Literal(NEGATIVE_CONTROL, None, "NEGATIVE_CONTROL")
LITERALS = [IM_START, IM_END, THINK, NEG]
TEXTS = [IM_START.text, IM_END.text, THINK.text]
SPECIAL_IDS = frozenset(fake.SPECIAL.values())
RENDER = {c.id: c for c in RENDER_CHANNELS}
SANITIZE = {"sanitize_control_tokens": True}
PLAIN = control_marker()
ENCODE = fake.FakeTokenizer().encode
# The toy template's render of one user turn, with the generation prompt.
USER_TURN = f"<|im_start|>user\n{PLAIN}<|im_end|>\n<|im_start|>assistant\n"
TOKENIZE_REFUSED = "`sanitize_control_tokens=True` requires `tokenize=True`."
DIFFERS = "the replay of vLLM's conversion gives other IDs than the render server"
LIVENESS = {CHAT: "chat.user", RESPONSES: "responses.input.string", MESSAGES: "messages.user"}
# A spelling the run holds back.
HELD_BACK = "<__media__>"


def _parts(*texts):
    return [{"type": "text", "text": text} for text in texts]


# A user turn of two text parts, which the two content formats render apart.
TWO_PARTS = Channel(
    "chat.user.two_parts",
    CHAT,
    "messages[0].content[1].text",
    lambda m: {"messages": [{"role": "user", "content": _parts("Note:", m)}]},
)
# A system prompt of two blocks, which vLLM joins into one text (anthropic/serving.py:476-511):
# each block holds half of the held-back spelling.
SPLIT_SYSTEM = Channel(
    "messages.system.split",
    MESSAGES,
    "system[1].text",
    lambda m: {
        "model": "seamcheck",
        "system": _parts(HELD_BACK[:5], HELD_BACK[5:] + m),
        "messages": [{"role": "user", "content": ASK}],
    },
)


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
def render(shared):
    """Start a FakeRender and a RenderBackend on it; each server is closed after the test.

    The backend runs in the server's mode and is told the server's content format and
    developer-role support, but what `told` says. `helper` is the backend's helper, the shared
    one by default; the other options go to FakeRender.
    """
    servers = []

    def run(*, mode=OFF, helper=None, told=None, **options):
        server = FakeRender(mode=mode, **options)
        servers.append(server)
        template = server.template
        told = {
            "content_format": template.content_format,
            "developer_role": template.developer_role,
            **(told or {}),
        }
        backend = RenderBackend(
            Client(server.base_url), helper or shared, mode=mode, merge_inline_system=False, **told
        )
        return server, backend

    yield run
    for server in servers:
        server.close()


class Canned:
    """A client on loopback that answers each path as given, raising an answer that is an
    exception, and keeps each (path, body) it is sent."""

    base_url = "http://127.0.0.1:9"

    def __init__(self, answers):
        self.answers = answers
        self.sent = []

    def get(self, path):
        return self.post(path, None)

    def post(self, path, body):
        self.sent.append((path, body))
        answer = self.answers[path]
        if isinstance(answer, Exception):
            raise answer
        return copy.deepcopy(answer)


class Recording:
    """A helper that passes each call on and keeps it."""

    def __init__(self, helper):
        self.helper = helper
        self.calls = []

    def call(self, op, timeout, **args):
        self.calls.append((op, args))
        return self.helper.call(op, timeout, **args)


def _canned(helper, answers, **options):
    client = Canned(answers)
    told = {"mode": OFF, "content_format": STRING, "developer_role": False, **options}
    return client, RenderBackend(client, helper, merge_inline_system=False, **told)


def _prober(backend, **options):
    return Prober(engine=VLLM_RENDER, backend=backend, special_ids=SPECIAL_IDS, **options)


def _run(backend, channel_id, literals, **options):
    prober = _prober(backend, **options)
    return prober, prober.run_channel(RENDER[channel_id], literals)


def _finished(backend, channel_id, marker=PLAIN):
    channel = RENDER[channel_id]
    return channel, backend.finish(channel.endpoint, channel.build(marker))


def _anything(text):
    """A sendable check that lets every text through."""


# --- what a render route answers -----------------------------------------------------------


@pytest.mark.parametrize("channel_id", [*LIVENESS.values(), "v1.completions.prompt"])
def test_observe_reports_the_prompt_ids_the_render_route_answers(render, channel_id):
    server, backend = render()
    channel, body = _finished(backend, channel_id)
    expected = ENCODE(PLAIN if channel.endpoint == OAI_COMPLETIONS else USER_TURN)
    assert backend.observe(channel, body) == Sent(
        ids=expected, http_status=200, capture_present=True
    )
    assert server.requests == [(RENDER_PATHS[channel.endpoint], body)]


@pytest.mark.parametrize(
    "options, status, rejected",
    [
        (
            {"refuse": {"chat.user"}},
            400,
            {"kind": "BadRequestError", "message": "the fake refuses chat.user"},
        ),
        (
            {"served": ("other",)},
            404,
            {
                "kind": "NotFoundError",
                "message": "The model `seamcheck` does not exist. Valid aliases: other.",
            },
        ),
        ({"status": 500}, 500, None),
    ],
    ids=["refused", "not-served", "failed"],
)
def test_a_4xx_is_a_refusal_with_vllms_error_and_a_5xx_an_error(render, options, status, rejected):
    _, backend = render(**options)
    channel, body = _finished(backend, "chat.user")
    assert backend.observe(channel, body) == Sent(http_status=status, rejected=rejected)


@pytest.mark.parametrize(
    "channel_id, answer",
    [
        ("v1.completions.prompt", []),
        ("v1.completions.prompt", [{"token_ids": [1]}, {"token_ids": [2]}]),
        ("v1.completions.prompt", {"token_ids": [1]}),
        ("chat.user", {"model": "seamcheck"}),
        ("chat.user", {"token_ids": [1, True]}),
        ("chat.user", [{"token_ids": [1]}]),
        ("chat.user", None),
    ],
    ids=["none", "two", "not-a-list", "no-ids", "not-ids", "a-list", "empty"],
)
def test_an_answer_without_one_prompt_is_an_error(shared, channel_id, answer):
    channel = RENDER[channel_id]
    _, backend = _canned(shared, {RENDER_PATHS[channel.endpoint]: answer})
    assert backend.observe(channel, {}) == Sent(http_status=200)


def test_a_render_server_that_gives_no_answer_stops_the_run(shared):
    gone = urllib.error.URLError(ConnectionRefusedError())
    _, backend = _canned(shared, {RENDER_PATHS[CHAT]: gone})
    with pytest.raises(RenderError) as caught:
        _run(backend, "chat.user", [IM_END])
    assert str(caught.value) == (
        f"the render server gave {CHAT} no answer on channel chat.user: URLError"
    )


@pytest.mark.parametrize(
    "status, text, detail",
    [
        (400, json.dumps(vllm_error("bad", "BadRequestError", 400)), ("BadRequestError", "bad")),
        (404, json.dumps(NO_ROUTE), ("HTTP 404", "Not Found")),
        (422, json.dumps({"detail": [{"msg": "x"}]}), ("HTTP 422", '[{"msg": "x"}]')),
        (400, json.dumps({"error": {"message": "m", "type": ""}}), ("HTTP 400", "m")),
        (413, "too large", ("HTTP 413", "too large")),
    ],
    ids=["vllm", "fastapi", "validation", "no-type", "text"],
)
def test_a_refusal_carries_vllms_error_type_and_message(status, text, detail):
    assert refusal(status, text) == {"kind": detail[0], "message": detail[1]}


def test_token_ids_reads_a_prompt_and_a_completions_list_of_one():
    assert token_ids(CHAT, {"model": "seamcheck", "token_ids": [5, 6]}) == [5, 6]
    assert token_ids(OAI_COMPLETIONS, [{"model": "seamcheck", "token_ids": [5]}]) == [5]
    assert token_ids(CHAT, {"token_ids": []}) == []
    assert token_ids(OAI_COMPLETIONS, [{"token_ids": [5]}] * 2) is None


# --- REPLAY -------------------------------------------------------------------------------


@pytest.mark.parametrize("content_format", [STRING, OPENAI])
def test_replay_agrees_with_the_render_server_on_every_channel(render, content_format):
    server, backend = render(content_format=content_format)
    prober = _prober(backend)
    channels, skipped = render_channels(fake.TEMPLATE_VARIABLES, True)
    assert skipped == ("kwargs.python_tools.description",)
    refused = []
    for channel in channels:
        record = prober.run_channel(channel, LITERALS)
        assert record["control"]["cross_check"] == REPLAY, channel.id
        for entry in record["probes"]:
            if entry["verdict"] == REJECTED:
                refused.append((channel.id, entry["literal"], entry["rejected"]["kind"]))
            else:
                assert entry["cross_check"] == REPLAY, (channel.id, entry["literal"])
    # The toy template cannot continue an assistant turn that it splits on <|im_start|>.
    assert refused == [("chat.assistant.prefill", IM_START.text, "BadRequestError")]
    assert prober.cross_checks == {
        endpoint: [REPLAY] for endpoint in (CHAT, RESPONSES, MESSAGES, OAI_COMPLETIONS)
    }
    assert server.log[0] == CONTENT_FORMAT_LOG.format(content_format)
    assert DEVELOPER_LOG in server.log  # chat.developer, which the toy template has no role for


@pytest.mark.parametrize("channel_id", [*LIVENESS.values(), "v1.completions.prompt"])
def test_drift_on_each_endpoint_stops_the_run(render, channel_id):
    server, backend = render(drift={channel_id})
    channel, body = _finished(backend, channel_id)
    with pytest.raises(CrossCheckError) as caught:
        _run(backend, channel_id, [IM_END])
    message = f"channel {channel_id}: {DIFFERS}"
    requests = [(RENDER_PATHS[channel.endpoint], body)]
    if channel.endpoint in (MESSAGES, RESPONSES):
        # The triage aid: the server's chat render of the port's chat body.
        message += (
            "; the chat render of the port's chat body and the helper agree; the endpoint differs"
        )
        requests.append((RENDER_PATHS[CHAT], chat_request(channel.endpoint, body)))
    assert str(caught.value) == message
    assert server.requests == requests


@pytest.mark.parametrize("channel_id", [LIVENESS[MESSAGES], LIVENESS[RESPONSES]])
def test_triage_says_which_of_the_three_views_agree(render, channel_id):
    # drift_on gives every render of the control's marker one more ID, the chat render too.
    _, backend = render(drift_on=PLAIN)
    with pytest.raises(CrossCheckError) as caught:
        _run(backend, channel_id, [IM_END])
    assert str(caught.value).endswith(
        "; the endpoint and the chat render of the port's chat body agree; the helper differs"
    )
    _, backend = render(drift={channel_id}, drift_on=PLAIN)
    with pytest.raises(CrossCheckError) as caught:
        _run(backend, channel_id, [IM_END])
    assert str(caught.value).endswith(
        "; the endpoint, the chat render of the port's chat body and the helper all differ"
    )


@pytest.mark.parametrize(
    "answer, said",
    [
        (
            ServerError(500, RENDER_PATHS[CHAT], "boom"),
            "the chat render of the port's chat body answered HTTP 500",
        ),
        (
            urllib.error.URLError(ConnectionResetError()),
            "the chat render of the port's chat body gave no answer: URLError",
        ),
        ({"model": "seamcheck"}, "the chat render of the port's chat body holds no prompt"),
    ],
    ids=["failed", "no-answer", "no-prompt"],
)
def test_triage_says_what_became_of_the_chat_render(shared, answer, said):
    client, backend = _canned(shared, {RENDER_PATHS[CHAT]: answer})
    channel, body = _finished(backend, "messages.user")
    with pytest.raises(CrossCheckError) as caught:
        backend.cross_check(channel, body, [1, 2, 3], sendable=_anything)
    assert str(caught.value) == f"channel messages.user: {DIFFERS}; {said}"
    assert client.sent == [(RENDER_PATHS[CHAT], chat_request(MESSAGES, body))]


def test_triage_never_sends_a_chat_body_the_run_holds_back(shared):
    refused = "refusing to send a request that contains 'max_tokens'"

    def sendable(text):
        if '"max_tokens"' in text:  # of the texts checked, only the port's chat body holds it
            raise NotSendableError(refused)

    client, backend = _canned(shared, {})
    channel, body = _finished(backend, "messages.user")
    with pytest.raises(CrossCheckError) as caught:
        backend.cross_check(channel, body, [1, 2, 3], sendable=sendable)
    assert str(caught.value) == (
        f"channel messages.user: {DIFFERS}; the port's chat body was not sent: {refused}"
    )
    assert client.sent == []


def test_replay_needs_the_content_format_the_server_detected(render):
    _, backend = render(content_format=OPENAI, told={"content_format": STRING})
    with pytest.raises(CrossCheckError, match=f"channel chat.user.two_parts: {DIFFERS}"):
        _prober(backend).run_channel(TWO_PARTS, [IM_END])
    _, backend = render(content_format=OPENAI)
    record = _prober(backend).run_channel(TWO_PARTS, [IM_END])
    assert record["control"]["cross_check"] == record["probes"][0]["cross_check"] == REPLAY


def test_replay_needs_to_know_whether_the_template_spells_the_developer_role(render):
    server, backend = render(developer_role=True, told={"developer_role": False})
    with pytest.raises(CrossCheckError, match=f"channel chat.developer: {DIFFERS}"):
        _run(backend, "chat.developer", [IM_END])
    assert DEVELOPER_LOG not in server.log
    _, backend = render(developer_role=True)
    _, record = _run(backend, "chat.developer", [IM_END])
    assert record["control"]["cross_check"] == REPLAY


def test_a_replay_the_helper_cannot_render_stops_the_run(render, helper):
    _, backend = render(helper=helper("--fail-on", PLAIN))
    with pytest.raises(CrossCheckError) as caught:
        _run(backend, "chat.user", [IM_END])
    assert str(caught.value).startswith(
        "channel chat.user: the render server rendered the prompt, and the helper's replay of "
        "vLLM's conversion answered failed: TypeError: "
    )


def test_a_replay_that_would_send_a_held_back_spelling_is_skipped(render, shared):
    recording = Recording(shared)
    _, backend = render(helper=recording)
    record = _prober(backend, forbidden=(HELD_BACK,)).run_channel(SPLIT_SYSTEM, [IM_END])
    entry = record["probes"][0]
    assert entry["verdict"] == CONTROL_TOKEN
    assert record["control"]["cross_check"] == entry["cross_check"] == SKIPPED_NOT_SENDABLE
    assert "render_library" not in [op for op, _ in recording.calls]
    assert HELD_BACK not in json.dumps(recording.calls, ensure_ascii=False)


# --- the sanitizer's modes -----------------------------------------------------------------


@pytest.mark.parametrize("mode", [REQUEST, SERVER])
def test_request_and_server_modes_are_refused_on_every_chat_shaped_endpoint(render, mode):
    server, backend = render(mode=mode)
    prober = _prober(backend)
    with pytest.raises(SanitizerRefusedError) as caught:
        prober.check_liveness([CHAT, RESPONSES, MESSAGES, OAI_COMPLETIONS])
    reason = f"its control was refused: BadRequestError: {TOKENIZE_REFUSED}"
    assert str(caught.value) == "sanitizer not applied " + "; ".join(
        f"on {endpoint}: {reason}" for endpoint in LIVENESS
    )
    assert prober.liveness == {
        endpoint: {
            "channel": channel_id,
            "literal": IM_END.text,
            "id": IM_END.id,
            "verdict": REJECTED,
            "shape": None,
            "passed": False,
            "cross_check": {"control": SKIPPED_REJECTED},
            "reason": reason,
        }
        for endpoint, channel_id in LIVENESS.items()
    }
    # One refused control per endpoint, and none for completions, which has no template.
    assert [path for path, _ in server.requests] == [RENDER_PATHS[e] for e in LIVENESS]
    assert server.log.count(REJECTED_LOG.format(TOKENIZE_REFUSED)) == 3
    kwargs = [body.get("chat_template_kwargs") for _, body in server.requests]
    assert kwargs == [SANITIZE if mode == REQUEST else None] * 3


@pytest.mark.parametrize("mode", [REQUEST, SERVER])
@pytest.mark.parametrize("endpoint", list(LIVENESS))
def test_a_sanitizer_that_answered_200_stops_the_run_as_possibly_applied(render, mode, endpoint):
    _, backend = render(mode=mode, sanitize_on_200=True)
    with pytest.raises(CrossCheckError) as caught:
        _prober(backend).check_liveness([endpoint])
    message = f"{POSSIBLY_APPLIED}: channel {LIVENESS[endpoint]}: {DIFFERS}"
    if endpoint != CHAT:
        message += "; the endpoint and the chat render of the port's chat body agree; the helper "
        message += "differs"
    assert str(caught.value) == message
    assert message.startswith("possibly applied: the replay check ran unsanitized; triage: ")


def test_off_mode_asks_for_no_positive_control(render):
    server, backend = render()
    prober = _prober(backend)
    prober.check_liveness([CHAT, RESPONSES, MESSAGES])
    assert (server.requests, prober.liveness) == ([], {})


@pytest.mark.parametrize("mode", [REQUEST, SERVER])
def test_a_request_or_server_run_ends_before_channel_1_and_says_the_sanitizer_refused(
    render, tmp_path, mode
):
    server, backend = render(mode=mode)
    vocab = read_hf_vocab(write_snapshot(tmp_path / "snapshot"))
    record = run_probe(
        Prober(engine=VLLM_RENDER, backend=backend),
        vocab,
        hf_model_info(vocab, REPO, REVISION, weights=False),
        {"name": VLLM_RENDER, "version": "0.35.0"},
        [*LIVENESS.values(), "v1.completions.prompt"],
        channel_table=RENDER_CHANNELS,
        sanitizer_mode=mode,
        base_url=server.base_url,
        start_checks=lambda texts, forbidden: backend.start_checks(texts, forbidden=forbidden),
    )
    assert record["run"]["aborted"] == "SanitizerRefusedError before channel 1 of 4"
    assert record["channels"] == []
    sanitizer = record["engine"]["sanitizer"]
    assert (sanitizer["switch"], sanitizer["refused"]) == (RENDER_SWITCH[mode], True)
    assert {result["verdict"] for result in sanitizer["liveness"].values()} == {REJECTED}
    # The start checks first, then one positive control per chat-shaped endpoint, refused.
    assert backend.facts()["start_checks"] is not None
    paths = [path for path, _ in server.requests]
    assert paths[-4:] == ["/tokenize", *(RENDER_PATHS[endpoint] for endpoint in LIVENESS)]
    assert server.log.count(REJECTED_LOG.format(TOKENIZE_REFUSED)) == 3
    for markdown in (False, True):
        assert table(record, markdown=markdown).endswith("\n\nThe sanitizer refused every request.")


# --- the start checks ----------------------------------------------------------------------


def test_the_start_checks_pass_on_a_server_that_matches_the_helper(render):
    server, backend = render()
    assert backend.facts()["start_checks"] is None
    result = backend.start_checks(TEXTS, forbidden=())
    assert result == {
        "served_models": ["seamcheck"],
        "other_model_status": 404,
        "special_tokens_added": False,
        "tokenizer_agrees": 5,
        "tokenizer_skipped": [],
    }
    assert backend.facts()["start_checks"] == result
    other = {"model": "not-seamcheck", "messages": [{"role": "user", "content": ASK}]}
    assert server.requests[0] == (RENDER_PATHS[CHAT], other)
    assert {path for path, _ in server.requests[1:]} == {"/tokenize"}
    texts = [*(make_marker(text) for text in TEXTS), make_marker(NEGATIVE_CONTROL), PLAIN]
    tokenized = [(body["prompt"], body["add_special_tokens"]) for _, body in server.requests[1:]]
    assert tokenized == [(PLAIN, True), (PLAIN, False), *((text, False) for text in texts)]


@pytest.mark.parametrize(
    "options, match",
    [
        ({"served": ("seamcheck", "other")}, r"serves \['seamcheck', 'other'\], not \['seamcheck'"),
        ({"served": ()}, r"serves \[\], not \['seamcheck'\]"),
        ({"status": 500}, "the model 'not-seamcheck' answered HTTP 500, not 404"),
        ({"add_special": True}, "the render server's tokenizer adds special tokens"),
        (
            {"drift_on": THINK.text},
            rf"tokenizes '{make_marker(THINK.text)}' as \[.*, {DRIFT_ID}\], the helper as",
        ),
    ],
    ids=["two-models", "no-model", "other-model", "special-tokens", "tokenizer"],
)
def test_a_failed_start_check_refuses_the_run(render, options, match):
    _, backend = render(**options)
    with pytest.raises(StartCheckError, match=match):
        backend.start_checks(TEXTS, forbidden=())
    assert backend.facts()["start_checks"] is None


def test_a_start_check_text_the_run_holds_back_is_skipped_and_named(render):
    server, backend = render()
    result = backend.start_checks([*TEXTS, SANITIZER_MARKERS[0]], forbidden=(THINK.text,))
    assert result["tokenizer_skipped"] == [
        make_marker(THINK.text),
        make_marker(SANITIZER_MARKERS[0]),
    ]
    assert result["tokenizer_agrees"] == 4
    sent = json.dumps(server.requests, ensure_ascii=False)
    assert THINK.text not in sent and SANITIZER_MARKERS[0] not in sent


def test_a_start_check_body_the_run_holds_back_stops_the_run(render):
    server, backend = render()
    with pytest.raises(StartCheckError) as caught:
        backend.start_checks(TEXTS, forbidden=(ASK,))
    assert str(caught.value) == (
        f"start check on {RENDER_PATHS[CHAT]}: refusing to send a request that contains {ASK!r}"
    )
    assert server.requests == []


@pytest.mark.parametrize(
    "answers, match",
    [
        ({"/v1/models": urllib.error.URLError(OSError())}, "gave /v1/models no answer: URLError"),
        ({"/v1/models": {"data": None}}, "/v1/models answered HTTP 200 with no model list"),
        (
            {
                "/v1/models": {"data": [{"id": "seamcheck"}]},
                RENDER_PATHS[CHAT]: ServerError(404, RENDER_PATHS[CHAT], "{}"),
                "/tokenize": {"count": 0},
            },
            "/tokenize answered HTTP 200 with no list of token IDs",
        ),
    ],
    ids=["no-answer", "no-models", "no-tokens"],
)
def test_a_start_check_answer_outside_vllms_shape_refuses_the_run(shared, answers, match):
    _, backend = _canned(shared, answers)
    with pytest.raises(StartCheckError, match=match):
        backend.start_checks(TEXTS, forbidden=())


# --- the backend itself --------------------------------------------------------------------


def test_the_backend_runs_in_a_known_mode_with_a_known_content_format_on_ipv4_loopback(shared):
    options = {"content_format": STRING, "developer_role": False, "merge_inline_system": False}
    client = Client("http://127.0.0.1:9")
    for mode in RENDER_MODES:
        backend = RenderBackend(client, shared, mode=mode, **options)
        assert (backend.name, backend.mode) == (VLLM_RENDER, mode)
        assert backend.sanitizer_requested is (mode != OFF)
        assert backend.server_kwargs == (SANITIZE if mode == SERVER else {})
    with pytest.raises(ValueError, match="not 'on'"):
        RenderBackend(client, shared, mode="on", **options)
    with pytest.raises(ValueError, match="unknown content format 'auto'"):
        RenderBackend(client, shared, mode=OFF, **{**options, "content_format": "auto"})
    for host in ("localhost", "[::1]"):
        with pytest.raises(ValueError, match="IPv4 loopback address only"):
            RenderBackend(Client(f"http://{host}:9"), shared, mode=OFF, **options)


def test_finish_and_endpoint_covered_follow_the_render_table(shared):
    _, backend = _canned(shared, {}, mode=REQUEST)
    channel, body = _finished(backend, "chat.user")
    assert body == {**channel.build(PLAIN), "model": "seamcheck", "chat_template_kwargs": SANITIZE}
    endpoints = (CHAT, RESPONSES, MESSAGES, OAI_COMPLETIONS)
    covered = {endpoint: backend.endpoint_covered(endpoint) for endpoint in endpoints}
    assert covered == {CHAT: True, RESPONSES: True, MESSAGES: True, OAI_COMPLETIONS: False}


def test_facts_name_the_render_ids_the_mode_and_what_replay_knows(shared):
    _, backend = _canned(shared, {}, mode=SERVER, content_format=OPENAI, developer_role=True)
    assert backend.facts() == {
        **shared.call_ok("facts"),
        "prompt_ids_source": RENDER_IDS,
        "sanitizer_mode": SERVER,
        "server_chat_template_kwargs": SANITIZE,
        "content_format": OPENAI,
        "developer_role": True,
        "merge_inline_system": False,
        "server_facts": {},
        "start_checks": None,
    }
    assert RENDER_IDS == FROM_RENDER
    variables = frozenset(fake.TEMPLATE_VARIABLES)
    assert backend.template() == Template(variables, developer_role=True, content_format=OPENAI)


def test_replay_needs_the_helper_to_name_the_template_variables(shared):
    _, backend = _canned(shared, {}, facts={"template_variables": None})
    with pytest.raises(HelperError, match="no list of template variables"):
        backend.template()


def test_agreement_says_which_two_of_the_three_views_agree():
    assert agreement([1], [1], [2]).endswith("agree; the helper differs")
    assert agreement([1], [2], [2]).endswith("agree; the endpoint differs")
    assert agreement([1], [2], [3]).endswith("all differ")


# --- the fake render server itself ---------------------------------------------------------


def test_the_fake_logs_what_vllm_logs_at_start_up_and_on_a_refusal():
    with FakeRender(content_format=OPENAI, system_first=True) as server:
        assert server.log == [CONTENT_FORMAT_LOG.format(OPENAI), SYSTEM_FIRST_LOG]
    with FakeRender(mode=REQUEST) as server:
        messages = [{"role": "user", "content": "x"}]
        body = {"model": "seamcheck", "messages": messages, "chat_template_kwargs": SANITIZE}
        with pytest.raises(ServerError) as caught:
            Client(server.base_url).post(RENDER_PATHS[CHAT], body)
        assert caught.value.status == 400
        assert json.loads(caught.value.body) == vllm_error(TOKENIZE_REFUSED, "BadRequestError", 400)
        # vLLM's own line, then uvicorn's access line as the answer goes out.
        rejected, access = server.log[-2:]
        assert rejected == REJECTED_LOG.format(TOKENIZE_REFUSED)
        assert access.endswith(f' - "POST {RENDER_PATHS[CHAT]} HTTP/1.1" 400 Bad Request')


def _health(server):
    """GET /health from a client whose port the test reads: that port."""
    port = int(server.base_url.rpartition(":")[2])
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.request("GET", "/health")
        mine = connection.sock.getsockname()[1]
        assert connection.getresponse().read() == b""
    finally:
        connection.close()
    return mine


def test_the_fake_logs_uvicorns_access_line_for_each_request_from_the_client_it_saw():
    with FakeRender() as server:
        port = _health(server)
        assert server.log[1:] == [f'INFO:     127.0.0.1:{port} - "GET /health HTTP/1.1" 200 OK']
    with FakeRender(access_host="10.0.0.5") as server:
        port = _health(server)
        assert server.log[1:] == [f'INFO:     10.0.0.5:{port} - "GET /health HTTP/1.1" 200 OK']
    with FakeRender(forwarded_host="10.0.0.5") as server:
        port = _health(server)
        Client(server.base_url).get("/v1/models")
        health, models = server.log[1:]
        assert health == f'INFO:     127.0.0.1:{port} - "GET /health HTTP/1.1" 200 OK'
        assert models.startswith("INFO:     10.0.0.5:")
        assert models.endswith(' - "GET /v1/models HTTP/1.1" 200 OK')
    with FakeRender(access_log=False) as server:
        _health(server)
        assert server.log == [CONTENT_FORMAT_LOG.format(STRING)]


def test_the_fake_logs_a_status_without_a_phrase_bare_as_uvicorn_does():
    with FakeRender(status=599) as server:
        with pytest.raises(ServerError) as caught:
            Client(server.base_url).post(RENDER_PATHS[CHAT], {"model": "seamcheck"})
        assert caught.value.status == 599
        assert server.log[-1].endswith(f' - "POST {RENDER_PATHS[CHAT]} HTTP/1.1" 599 ')


def test_the_fake_serves_health_its_model_list_and_tokenize():
    with FakeRender(served=("seamcheck", "other"), add_special=True) as server:
        client = Client(server.base_url)
        assert client.get("/health") is None
        assert [model["id"] for model in client.get("/v1/models")["data"]] == ["seamcheck", "other"]
        answer = client.post("/tokenize", {"model": "seamcheck", "prompt": "ab"})
        assert answer["tokens"] == [BOS_ID, *ENCODE("ab")] and answer["count"] == 3
        with pytest.raises(ServerError) as caught:
            client.get("/v1/unknown")
        assert caught.value.status == 404


def test_the_fake_finds_a_requests_channel_by_its_marker():
    marker = make_marker(THINK.text)
    with FakeRender() as server:
        for channel in RENDER_CHANNELS:
            for mode in (OFF, REQUEST):
                body = finish_render(channel.endpoint, channel.build(marker), mode)
                assert server.channel(channel.endpoint, body) == channel.id
        assert server.channel(CHAT, {"messages": [{"role": "user", "content": ASK}]}) is None
        assert server.channel(CHAT, finish_render(CHAT, TWO_PARTS.build(marker))) is None
