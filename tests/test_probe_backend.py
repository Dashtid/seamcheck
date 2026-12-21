"""The prober's backend path, over an engine held in memory: no subprocess and no HTTP.

FakeEngine reports what the library reports through its helper, and FakeServe what `transformers
serve` reports with each prompt captured, both over _fake_hf_helper's toy tokenizer and template.
Here the tokenizer also merges a space with a following "<" into one token, as byte-pair
tokenizers merge a space into the word after it. The sanitizer encodes a marked token apart from
the text around it, so its encoding of a marker differs from the plain-text one.
"""

from __future__ import annotations

import copy
import json

import _fake_hf_helper as fake
import pytest
from _build import FakeServer

from seamcheck import disclosure
from seamcheck.backend import (
    APPLY_TEMPLATE,
    COUNT,
    DECODE_TEXT,
    ESCAPED_MARKERS,
    REPLAY,
    SKIPPED_NO_COUNT,
    CrossCheckError,
    NotSendableError,
    Sent,
    has_residue,
    strip_residue,
)
from seamcheck.channels import CHANNELS, CHAT, MESSAGES, OAI_COMPLETIONS, RESPONSES
from seamcheck.hf_channels import LIBRARY_CHANNELS, SERVE_CHANNELS, finish_serve, library_args
from seamcheck.labels import DICT_KEY, LEAK, OUTSIDE_CONTROL_SET
from seamcheck.markers import (
    ADDED,
    NEGATIVE_CONTROL,
    SANITIZER_MARKERS,
    SPECIAL,
    Literal,
    control_marker,
)
from seamcheck.probe import (
    ALTERED,
    BACKEND_ENGINES,
    CONTROL_TOKEN,
    ERROR,
    LIVENESS_CHANNELS,
    LLAMA_SERVER,
    NOT_RENDERED,
    RAW,
    REJECTED,
    RESIDUE,
    SKIPPED_NOT_SENDABLE,
    SKIPPED_REJECTED,
    SWAP_SANITIZED,
    TEXT,
    TRANSFORMERS,
    TRANSFORMERS_SERVE,
    VLLM_RENDER,
    ControlDriftError,
    Prober,
    SanitizerNotAppliedError,
    SanitizerRefusedError,
    rebuild_probe_tokens,
    tokenizer_table,
    tokens_sha256,
)

IM_START = Literal("<|im_start|>", 1000, SPECIAL)
IM_END = Literal("<|im_end|>", 1001, SPECIAL)
THINK = Literal("<think>", 1002, ADDED)
NEG = Literal(NEGATIVE_CONTROL, None, "NEGATIVE_CONTROL")
SPECIAL_IDS = frozenset(fake.SPECIAL.values())
SPACE_LT = 2000  # a space and the "<" after it, merged
BACKSLASH = chr(92)
MARKER = SANITIZER_MARKERS[0]
DETAIL = {"kind": "TemplateError", "message": "the template failed\nat line 2"}
# How vLLM's render server refuses a request that asks for the sanitizer: it renders chat,
# Responses and Messages requests with tokenize=False, which the sanitizer does not allow.
REFUSAL = {
    "kind": "BadRequestError",
    "message": "`sanitize_control_tokens=True` requires `tokenize=True`.",
}
LIBRARY = {c.id: c for c in LIBRARY_CHANNELS}
SERVE = {c.id: c for c in SERVE_CHANNELS}


class MergingTokenizer(fake.FakeTokenizer):
    """The fake's tokenizer, with a space and a following "<" of plain text as one token."""

    def encode(self, text, parse_special=True):
        out = []
        for token in super().encode(text, parse_special):
            if token == ord("<") and out and out[-1] == ord(" "):
                out[-1] = SPACE_LT
            else:
                out.append(token)
        return out

    def decode(self, ids):
        spread = []
        for token in ids:
            spread += [ord(" "), ord("<")] if token == SPACE_LT else [token]
        return super().decode(spread)


class FakeEngine:
    """The library through its helper, as a transformers Backend reports it.

    `answer(body, sent)` may change what the engine reports for a request. After `drift_after`
    requests the template starts each prompt with a line it did not write before. With
    `ignore_sanitizer` the run asks for the sanitizer and the engine leaves it off; with
    `plain_forms` the sanitized forms it reports are plain text. A cross-check's rendered
    prompt holds `render_extra` beyond the IDs' text. `sent` keeps every body and text the
    engine was sent, `requests` each request's channel and body.
    """

    name = TRANSFORMERS

    def __init__(
        self,
        *,
        sanitize=False,
        tokenizer=None,
        answer=None,
        drift_after=None,
        ignore_sanitizer=False,
        plain_forms=False,
        no_control_set=False,
        eos="<|im_end|>",
        render_extra="",
        covered=(CHAT,),
    ):
        self.sanitize = sanitize
        self.tokenizer = tokenizer or MergingTokenizer()
        self.answer = answer
        self.drift_after = drift_after
        self.ignore_sanitizer = ignore_sanitizer
        self.plain_forms = plain_forms
        self.no_control_set = no_control_set
        self.eos = eos
        self.render_extra = render_extra
        self.covered = frozenset(covered)
        self.requests = []
        self.sent = []

    @property
    def sanitizer_requested(self):
        return self.sanitize

    def finish(self, endpoint, body):
        return copy.deepcopy(body)

    def _apply(self, body, *, tokenize, sanitize):
        args = library_args(body)
        conversation = args.conversation
        if self.drift_after is not None and len(self.requests) > self.drift_after:
            conversation = [{"role": "system", "content": "Today is another day."}, *conversation]
        return self.tokenizer.apply_chat_template(
            conversation,
            tools=args.tools,
            documents=args.documents,
            add_generation_prompt=not args.prefill,
            continue_final_message=args.prefill,
            tokenize=tokenize,
            sanitize_control_tokens=sanitize,
            **args.kwargs,
        )

    def _ids(self, channel, body):
        sanitize = self.sanitize and not self.ignore_sanitizer
        return self._apply(body, tokenize=True, sanitize=sanitize)

    def _sent(self, ids):
        return Sent(ids=ids)

    def observe(self, channel, body):
        self.requests.append((channel.id, body))
        self.sent.append(json.dumps(body, ensure_ascii=False))
        try:
            ids = self._ids(channel, body)
        except ValueError as err:  # the sanitizer refused the input
            sent = Sent(rejected={"kind": type(err).__name__, "message": str(err)})
        except TypeError as err:  # the template failed on it
            sent = Sent(failed={"kind": type(err).__name__, "message": str(err)})
        else:
            sent = self._sent(ids)
        return sent if self.answer is None else self.answer(body, sent)

    def tokenize(self, text, parse_special):
        self.sent.append(text)
        return self.tokenizer.encode(text, parse_special)

    def detokenize(self, ids):
        return self.tokenizer.decode(ids)

    def sanitized_form(self, text):
        self.sent.append(text)
        if self.plain_forms:
            return self.tokenizer.encode(text, parse_special=False)
        try:
            return self.tokenizer.encode_marked(self.tokenizer.mark(text))
        except ValueError:  # Can't sanitize
            return None

    def cross_check(self, channel, body, ids, *, sendable):
        text = self._apply(body, tokenize=False, sanitize=False) + self.render_extra
        if self.sanitize:
            # Marked tokens were encoded as text: compare the IDs' text instead.
            if strip_residue(self.tokenizer.decode(ids)) != text:
                raise CrossCheckError("the IDs do not decode to the rendered prompt")
            return DECODE_TEXT
        sendable(text)
        self.sent.append(text)
        if self.tokenizer.encode(text) != ids:
            raise CrossCheckError("the rendered prompt tokenizes to other IDs")
        return APPLY_TEMPLATE

    def endpoint_covered(self, endpoint):
        return endpoint in self.covered

    def facts(self):
        added = [
            {"id": token_id, "content": spelling, "special": spelling not in fake.NOT_SPECIAL}
            for spelling, token_id in fake.SPECIAL.items()
        ]
        control = sorted(fake.SPECIAL[spelling] for spelling in self.tokenizer.control_tokens())
        return {
            "added_tokens": added,
            "control_set": None if self.no_control_set else control,
            "eos_token": self.eos,
        }


class FakeServe(FakeEngine):
    """`transformers serve` with its prompts captured: chat built as serve builds it, a Responses
    input string as one user turn, a completions prompt tokenized as it is."""

    name = TRANSFORMERS_SERVE

    def __init__(self, **options):
        options.setdefault("covered", (CHAT, RESPONSES))
        super().__init__(**options)

    def finish(self, endpoint, body):
        return finish_serve(endpoint, body)

    def _serve(self, endpoint, body, sanitize):
        if endpoint == OAI_COMPLETIONS:
            return self.tokenizer.encode(body["prompt"])
        if endpoint == RESPONSES:
            body = {"messages": [{"role": "user", "content": body["input"]}]}
        server_kwargs = {"sanitize_control_tokens": True} if sanitize else {}
        return fake.replay_serve(self.tokenizer, body, server_kwargs)

    def _ids(self, channel, body):
        return self._serve(channel.endpoint, body, self.sanitize and not self.ignore_sanitizer)

    def _sent(self, ids):
        return Sent(ids=ids, http_status=200, reported_count=len(ids), capture_present=True)

    def cross_check(self, channel, body, ids, *, sendable):
        if channel.endpoint != CHAT:
            return COUNT
        replayed = json.dumps(body, ensure_ascii=False)
        sendable(replayed)
        self.sent.append(replayed)
        if self._serve(CHAT, body, self.sanitize) != ids:
            raise CrossCheckError("the replayed request gives other IDs")
        return REPLAY


class RefusingRender(FakeEngine):
    """vLLM's render server asked for the sanitizer: it covers chat, Responses and Messages,
    and answers each of their requests HTTP 400 (REFUSAL)."""

    name = VLLM_RENDER

    def __init__(self, **options):
        options.setdefault("covered", (CHAT, RESPONSES, MESSAGES))
        super().__init__(sanitize=True, **options)

    def observe(self, channel, body):
        self.requests.append((channel.id, body))
        self.sent.append(json.dumps(body, ensure_ascii=False))
        return Sent(http_status=400, rejected=REFUSAL)


def _chars(text):
    return [ord(c) for c in text]


def _on_probe(change, literal=IM_END):
    """An answer hook that changes what the engine reports for the probe of `literal`."""

    def answer(body, sent):
        return change(sent) if literal.text in json.dumps(body, ensure_ascii=False) else sent

    return answer


def _on_control(sent):
    """An answer hook that reports `sent` for each control instead of what the engine recorded."""

    def answer(body, recorded):
        return sent if control_marker() in json.dumps(body, ensure_ascii=False) else recorded

    return answer


def _prober(engine, **options):
    return Prober(engine=engine.name, backend=engine, special_ids=SPECIAL_IDS, **options)


def _run(engine, channel_id, literals, **options):
    table = SERVE if engine.name == TRANSFORMERS_SERVE else LIBRARY
    prober = _prober(engine, **options)
    return prober, prober.run_channel(table[channel_id], literals)


def _entry(record, literal):
    return next(p for p in record["probes"] if p["literal"] == literal.text)


# --- the prober and its backend ----------------------------------------------


def test_a_transformers_engine_needs_a_backend_for_it():
    with pytest.raises(ValueError, match="needs a backend"):
        Prober(engine=TRANSFORMERS)
    with pytest.raises(ValueError, match="for 'transformers-serve', not 'transformers'"):
        Prober(engine=TRANSFORMERS, backend=FakeServe())
    with pytest.raises(ValueError, match="takes no backend"):
        Prober(engine=LLAMA_SERVER, backend=FakeEngine())
    with pytest.raises(ValueError, match="needs a client and a slot folder"):
        Prober(engine=LLAMA_SERVER)


def test_vllms_render_server_is_probed_through_a_backend():
    assert BACKEND_ENGINES == (TRANSFORMERS, TRANSFORMERS_SERVE, VLLM_RENDER)
    with pytest.raises(ValueError, match="a vllm-render prober needs a backend"):
        Prober(engine=VLLM_RENDER)
    with pytest.raises(ValueError, match="for 'transformers', not 'vllm-render'"):
        Prober(engine=VLLM_RENDER, backend=FakeEngine())
    prober = _prober(RefusingRender())
    assert (prober.engine, prober.backend.name) == (VLLM_RENDER, VLLM_RENDER)


def test_a_backend_prober_has_neither_client_nor_slot():
    prober = _prober(FakeEngine())
    with pytest.raises(RuntimeError, match="through its backend"):
        _ = prober.client
    with pytest.raises(RuntimeError, match="no slot"):
        _ = prober.slot_dir
    assert prober.finish(CHAT, {"messages": []}) == {"messages": []}
    assert _prober(FakeServe()).finish(CHAT, {"messages": []})["max_tokens"] == 1


def test_a_backend_adds_no_special_tokens():
    with pytest.raises(ValueError, match="adding no special tokens"):
        _prober(FakeEngine()).tokenize("a", parse_special=True, add_special=True)


# --- verdicts and the status of what the engine reports ----------------------


@pytest.mark.parametrize(
    "channel_id, literal, verdict",
    [
        ("chat.user", IM_END, CONTROL_TOKEN),
        ("chat.user", NEG, TEXT),
        ("chat.user.name", IM_END, NOT_RENDERED),
        ("chat.assistant.history", IM_START, ALTERED),
    ],
)
def test_each_judged_verdict_through_the_library(channel_id, literal, verdict):
    _, record = _run(FakeEngine(), channel_id, [literal])
    entry = _entry(record, literal)
    assert entry["verdict"] == verdict
    assert entry["cross_check"] == record["control"]["cross_check"] == APPLY_TEMPLATE
    assert record["control"]["repeat_same"] is True
    tokens = rebuild_probe_tokens(record["control"]["tokens"], entry)
    assert tokens_sha256(tokens) == entry["prompt_ids_sha256"]
    assert entry["label"] is None
    assert entry["evidence"] == {
        "placement": "value",
        "in_control_set": literal.id is not None,
        "sanitizer_effective": False,
    }
    assert "http_status" not in entry  # the library answers no HTTP


def test_the_record_fields_of_each_verdict():
    _, record = _run(FakeEngine(), "chat.user", [IM_END, NEG])
    token, text = _entry(record, IM_END), _entry(record, NEG)
    assert (token["shape"], token["injected"], token["probe_ids"]) == ("swap", 1, [1001])
    assert (text["shape"], text["spelling"]) == ("swap", RAW)
    assert text["probe_ids"] == [SPACE_LT, *_chars("|seamcheck|>")]
    _, record = _run(FakeEngine(), "chat.assistant.history", [IM_START])
    altered = _entry(record, IM_START)
    assert (altered["probe_text"], altered["control_text"]) == ("", "seamcheck-start plain")
    _, record = _run(FakeEngine(), "chat.user.name", [IM_END])
    assert "shape" not in _entry(record, IM_END)


def test_a_refused_and_a_failed_request_through_the_library():
    tokenizer = MergingTokenizer(cant_sanitize={"<|im_start|>"}, fail_on="<think>")
    engine = FakeEngine(sanitize=True, tokenizer=tokenizer)
    _, record = _run(engine, "chat.user", [IM_START, THINK])
    refused, failed = _entry(record, IM_START), _entry(record, THINK)
    message = "Can't sanitize '<|im_start|>': the tokenizer produces it from plain text"
    assert refused["verdict"] == REJECTED
    assert refused["error"] == f"ValueError: {message}"
    assert refused["rejected"] == {"status": None, "kind": "ValueError", "message": message}
    assert refused["label"] is None
    first_line = fake.FAIL_MESSAGE.splitlines()[0][:200]
    assert len(first_line) == 200  # the message is cut
    assert failed["verdict"] == ERROR
    assert failed["failed"] == {"kind": "TypeError", "message": first_line}
    assert failed["error"] == f"TypeError: {first_line}"
    assert "http_status" not in refused
    assert "http_status" not in failed


@pytest.mark.parametrize(
    "change, expected",
    [
        (
            lambda s: Sent(ids=s.ids, http_status=500),
            {"verdict": CONTROL_TOKEN, "http_status": 500},
        ),
        (
            lambda s: Sent(http_status=422),
            {
                "verdict": REJECTED,
                "status": 422,
                "error": "HTTP 422",
                "http_status": 422,
                "rejected": {"status": 422, "kind": None, "message": None},
            },
        ),
        (
            lambda s: Sent(
                http_status=400, rejected={"kind": "invalid_request", "message": "no\nmore"}
            ),
            {
                "verdict": REJECTED,
                "status": 400,
                "error": "invalid_request: no",
                "http_status": 400,
                "rejected": {"status": 400, "kind": "invalid_request", "message": "no"},
            },
        ),
        (
            lambda s: Sent(rejected={"kind": "ValueError", "message": "Can't sanitize"}),
            {
                "verdict": REJECTED,
                "status": None,
                "error": "ValueError: Can't sanitize",
                "rejected": {"status": None, "kind": "ValueError", "message": "Can't sanitize"},
            },
        ),
        (
            lambda s: Sent(failed=DETAIL),
            {
                "verdict": ERROR,
                "status": None,
                "error": "TemplateError: the template failed",
                "failed": {"kind": "TemplateError", "message": "the template failed"},
            },
        ),
        (
            lambda s: Sent(failed=DETAIL, http_status=500),
            {
                "verdict": ERROR,
                "status": 500,
                "error": "TemplateError: the template failed",
                "http_status": 500,
                "failed": {"kind": "TemplateError", "message": "the template failed"},
            },
        ),
        (
            lambda s: Sent(http_status=500),
            {
                "verdict": ERROR,
                "status": 500,
                "error": "HTTP 500, and the engine recorded no prompt",
                "http_status": 500,
            },
        ),
        (
            lambda s: Sent(http_status=200),
            {
                "verdict": ERROR,
                "status": 200,
                "error": "HTTP 200, and the engine recorded no prompt",
                "http_status": 200,
            },
        ),
        (
            lambda s: Sent(),
            {"verdict": ERROR, "status": None, "error": "the engine recorded no prompt"},
        ),
        (
            lambda s: Sent(ids=[], http_status=200),
            {
                "verdict": ERROR,
                "status": 200,
                "error": "the engine recorded an empty prompt",
                "http_status": 200,
            },
        ),
    ],
)
def test_what_the_engine_reports_decides_the_verdict(change, expected):
    _, record = _run(FakeEngine(answer=_on_probe(change)), "chat.user", [IM_END])
    entry = _entry(record, IM_END)
    assert {key: entry.get(key) for key in expected} == expected
    assert not ({"http_status", "rejected", "failed"} - set(expected)) & set(entry)


def test_a_reported_prompt_length_that_is_not_the_ids_count_stops_the_run():
    change = _on_probe(lambda s: Sent(ids=s.ids, http_status=200, reported_count=len(s.ids) + 1))
    with pytest.raises(CrossCheckError, match="prompt tokens; its record of the prompt holds"):
        _run(FakeServe(answer=change), "chat.user", [IM_END])


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"ids": [1, True]}, "list of token IDs"),
        ({"ids": (1, 2)}, "list of token IDs"),
        ({"http_status": "200"}, "integer"),
        ({"reported_count": 1.0}, "integer"),
        ({"rejected": {"kind": "ValueError"}}, "kind and a message"),
        ({"failed": "the template failed"}, "kind and a message"),
        ({"rejected": DETAIL, "failed": DETAIL}, "not both"),
        ({"ids": [1], "failed": DETAIL}, "neither rejected nor failed"),
        ({"capture_present": True}, "a capture holds"),
        ({"rejected": DETAIL, "http_status": 500}, "only a 4xx"),
        ({"failed": DETAIL, "http_status": 404}, "report it as rejected"),
    ],
)
def test_sent_refuses_what_no_engine_reports(fields, message):
    with pytest.raises(ValueError, match=message):
        Sent(**fields)


def test_serve_records_its_http_status_and_cross_checks():
    prober = _prober(FakeServe())
    for channel_id in ("chat.user", "responses.input.string", "v1.completions.prompt"):
        record = prober.run_channel(SERVE[channel_id], [IM_END])
        entry = _entry(record, IM_END)
        assert entry["verdict"] == CONTROL_TOKEN
        assert record["control"]["http_status"] == entry["http_status"] == 200
        assert entry["reported_prompt_tokens"] == entry["prompt_tokens"]
    assert prober.facts()["cross_check"] == {
        CHAT: [REPLAY],
        RESPONSES: [COUNT],
        OAI_COMPLETIONS: [COUNT],
    }


# --- the sanitizer's shapes --------------------------------------------------


def test_the_sanitizer_own_encoding_is_swap_sanitized():
    prober, record = _run(FakeEngine(sanitize=True), "chat.user", [IM_END, NEG])
    entry = _entry(record, IM_END)
    assert (entry["verdict"], entry["shape"], entry["label"]) == (TEXT, SWAP_SANITIZED, None)
    # Kept apart from the space before it, the literal is no plain-text swap.
    assert entry["probe_ids"] == _chars("<|im_end|>")
    control = record["control"]["tokens"]
    tokens = rebuild_probe_tokens(control, entry)
    assert prober.shape(tokens, control, IM_END) == "irregular"
    assert prober.shape(tokens, control, IM_END, verdict=TEXT, sanitized=True) == SWAP_SANITIZED
    # The sanitizer leaves the negative control alone: a plain swap.
    assert _entry(record, NEG)["shape"] == "swap"


def test_a_marked_value_printed_through_repr_is_residue():
    _, record = _run(FakeEngine(sanitize=True), "chat.tools.description", [IM_END, NEG])
    entry = _entry(record, IM_END)
    assert (entry["verdict"], entry["shape"], entry["label"]) == (CONTROL_TOKEN, RESIDUE, LEAK)
    expected = f"{BACKSLASH}U000f0000<|im_end|>{BACKSLASH}U000f0001"
    assert (entry["probe_text"], entry["control_text"]) == (expected, "plain")
    assert entry["cross_check"] == DECODE_TEXT
    assert disclosure.initial([record]) == {
        "state": disclosure.EMBARGOED,
        "leaks": [{"channel": "chat.tools.description", "literal_id": 1001}],
        "reported": None,
        "references": [],
    }
    # Without the sanitizer the same window is a plain swap, and no label applies.
    _, record = _run(FakeEngine(), "chat.tools.description", [IM_END])
    entry = _entry(record, IM_END)
    assert (entry["verdict"], entry["shape"], entry["label"]) == (CONTROL_TOKEN, "swap", None)
    assert disclosure.initial([record])["state"] == disclosure.NONE


def test_escaped_markers_are_the_python_and_json_spellings():
    assert ESCAPED_MARKERS == (
        BACKSLASH + "U000f0000",
        BACKSLASH + "U000f0001",
        BACKSLASH + "udb80" + BACKSLASH + "udc00",
        BACKSLASH + "udb80" + BACKSLASH + "udc01",
    )
    text = f"a {ESCAPED_MARKERS[2]}<|im_end|>{ESCAPED_MARKERS[3]} b"
    assert has_residue(text)
    assert strip_residue(text) == "a <|im_end|> b"
    assert not has_residue(strip_residue(text))


# --- labels ------------------------------------------------------------------


@pytest.mark.parametrize(
    "engine_type, options, channel_id, literal, label, placement",
    [
        (FakeEngine, {}, "chat.user", THINK, OUTSIDE_CONTROL_SET, "value"),
        (FakeEngine, {}, "chat.tools.parameter.key", IM_END, DICT_KEY, "key-object"),
        # A dict key comes first, inside the control set or outside it.
        (FakeEngine, {}, "chat.tools.parameter.key", THINK, DICT_KEY, "key-object"),
        (FakeServe, {}, "chat.assistant.tool_call.arguments.key", IM_END, LEAK, "key-string"),
        (
            FakeEngine,
            {"marks_kwargs": False},
            "kwargs.xml_tools.description",
            IM_END,
            LEAK,
            "kwarg",
        ),
    ],
)
def test_labels_under_the_sanitizer(engine_type, options, channel_id, literal, label, placement):
    engine = engine_type(sanitize=True, tokenizer=MergingTokenizer(**options))
    _, record = _run(engine, channel_id, [literal])
    entry = _entry(record, literal)
    assert entry["verdict"] == CONTROL_TOKEN
    assert entry["label"] == label
    assert entry["evidence"] == {
        "placement": placement,
        "in_control_set": literal is IM_END,
        "sanitizer_effective": True,
    }


def test_a_marked_template_variable_arrives_as_text():
    _, record = _run(FakeEngine(sanitize=True), "kwargs.xml_tools.description", [IM_END])
    entry = _entry(record, IM_END)
    assert (entry["verdict"], entry["shape"], entry["label"]) == (TEXT, SWAP_SANITIZED, None)


def test_no_label_on_a_raw_prompt_or_for_the_negative_control():
    _, record = _run(FakeServe(sanitize=True), "v1.completions.prompt", [IM_END, NEG])
    raw, negative = _entry(record, IM_END), _entry(record, NEG)
    assert (raw["verdict"], raw["label"]) == (CONTROL_TOKEN, None)
    # serve's sanitizer never acts on a completions prompt.
    assert raw["evidence"] == {
        "placement": "value",
        "in_control_set": True,
        "sanitizer_effective": False,
    }
    assert negative["label"] is None
    assert negative["evidence"]["in_control_set"] is False


# --- the positive control ----------------------------------------------------


def test_the_positive_control_runs_once_per_endpoint_before_its_channels():
    engine = FakeEngine(sanitize=True)
    prober = _prober(engine)
    prober.run_channel(LIBRARY["chat.system"], [IM_END])
    prober.run_channel(LIBRARY["chat.tools.description"], [IM_END])
    channels = [channel_id for channel_id, _ in engine.requests]
    assert channels[:2] == ["chat.user", "chat.user"]
    assert channels.count("chat.user") == 2
    passed = {
        "channel": "chat.user",
        "literal": "<|im_end|>",
        "id": 1001,
        "verdict": TEXT,
        "shape": SWAP_SANITIZED,
        "passed": True,
        "cross_check": {"control": DECODE_TEXT, "probe": DECODE_TEXT},
    }
    assert prober.facts() == {
        "sanitizer": {"requested": True, "liveness": {CHAT: passed}},
        "cross_check": {CHAT: [DECODE_TEXT]},
    }


def test_serve_shows_the_sanitizer_on_chat_and_responses_only():
    prober = _prober(FakeServe(sanitize=True))
    for channel_id in ("chat.user", "responses.input.string", "v1.completions.prompt"):
        prober.run_channel(SERVE[channel_id], [IM_END])
    assert sorted(prober.liveness) == [CHAT, RESPONSES]
    assert prober.liveness[RESPONSES]["channel"] == "responses.input.string"
    assert all(result["passed"] for result in prober.liveness.values())


def test_no_positive_control_without_the_sanitizer():
    engine = FakeEngine()
    prober = _prober(engine)
    prober.run_channel(LIBRARY["chat.system"], [IM_END])
    assert [channel_id for channel_id, _ in engine.requests] == ["chat.system"] * 3
    assert prober.facts() == {
        "sanitizer": {"requested": False, "liveness": {}},
        "cross_check": {CHAT: [APPLY_TEMPLATE]},
    }


@pytest.mark.parametrize(
    "options, tokenizer_options, reason, error",
    [
        (
            {"ignore_sanitizer": True},
            {},
            "<|im_end|> came back control-token, shape swap",
            SanitizerNotAppliedError,
        ),
        (
            {"plain_forms": True},
            {},
            "<|im_end|> came back text, shape irregular",
            SanitizerNotAppliedError,
        ),
        (
            {},
            {"cant_sanitize": {"<|im_end|>"}},
            "it came back rejected: ValueError: Can't sanitize '<|im_end|>'",
            SanitizerRefusedError,
        ),
        (
            {"no_control_set": True},
            {},
            "the engine reports no control set",
            SanitizerNotAppliedError,
        ),
        (
            {"eos": "<think>"},
            {},
            "the engine names no end-of-turn token in its control set",
            SanitizerNotAppliedError,
        ),
    ],
)
def test_a_sanitizer_not_shown_at_work_stops_the_run(options, tokenizer_options, reason, error):
    tokenizer = MergingTokenizer(**tokenizer_options)
    engine = FakeEngine(sanitize=True, tokenizer=tokenizer, **options)
    prober = _prober(engine)
    with pytest.raises(SanitizerNotAppliedError) as caught:
        prober.run_channel(LIBRARY["chat.system"], [IM_END])
    assert type(caught.value) is error
    assert str(caught.value).startswith(f"sanitizer not applied on {CHAT}: {reason}")
    assert prober.liveness[CHAT]["passed"] is False
    assert {channel_id for channel_id, _ in engine.requests} <= {"chat.user"}
    sent = len(engine.requests)
    with pytest.raises(SanitizerNotAppliedError):
        prober.run_channel(LIBRARY["chat.user"], [IM_END])
    assert len(engine.requests) == sent  # the positive control is not sent again


def test_an_endpoint_the_sanitizer_covers_needs_a_positive_control():
    engine = FakeEngine(sanitize=True, covered=(CHAT, OAI_COMPLETIONS))
    prober = _prober(engine)
    channel = next(c for c in CHANNELS if c.endpoint == OAI_COMPLETIONS)
    with pytest.raises(SanitizerNotAppliedError, match="no positive control for this endpoint"):
        prober.run_channel(channel, [IM_END])
    assert engine.requests == []
    assert prober.liveness[OAI_COMPLETIONS]["channel"] is None


def test_each_chat_shaped_endpoint_has_a_positive_control():
    assert LIVENESS_CHANNELS == {
        CHAT: "chat.user",
        RESPONSES: "responses.input.string",
        MESSAGES: "messages.user",
    }
    by_id = {c.id: c for c in CHANNELS}
    assert {by_id[c].endpoint: c for c in LIVENESS_CHANNELS.values()} == LIVENESS_CHANNELS


@pytest.mark.parametrize(
    "sent, error",
    [
        (Sent(http_status=400, rejected=REFUSAL), f"BadRequestError: {REFUSAL['message']}"),
        (Sent(http_status=422), "HTTP 422"),
        (Sent(rejected={"kind": "ValueError", "message": "refused"}), "ValueError: refused"),
    ],
    ids=["400", "422", "library"],
)
def test_a_refused_positive_control_is_rejected_and_its_check_skipped(sent, error):
    engine = FakeEngine(sanitize=True, answer=_on_control(sent))
    prober = _prober(engine)
    with pytest.raises(SanitizerRefusedError) as caught:
        prober.check_liveness([CHAT])
    reason = f"its control was refused: {error}"
    assert str(caught.value) == f"sanitizer not applied on {CHAT}: {reason}"
    assert prober.liveness[CHAT] == {
        "channel": "chat.user",
        "literal": "<|im_end|>",
        "id": 1001,
        "verdict": REJECTED,
        "shape": None,
        "passed": False,
        "cross_check": {"control": SKIPPED_REJECTED},
        "reason": reason,
    }
    assert [channel_id for channel_id, _ in engine.requests] == ["chat.user"]  # no probe
    assert prober.facts()["cross_check"] == {}  # a skipped check is none the engine passed


@pytest.mark.parametrize(
    "sent, error",
    [
        (Sent(http_status=500), "HTTP 500, and the engine recorded no prompt"),
        (Sent(http_status=500, failed=DETAIL), "TemplateError: the template failed"),
        (Sent(failed=DETAIL), "TemplateError: the template failed"),
        (Sent(), "the engine recorded no prompt"),
    ],
    ids=["5xx", "5xx-failed", "library-failed", "no-prompt"],
)
def test_a_positive_control_that_failed_otherwise_is_an_error(sent, error):
    engine = FakeEngine(sanitize=True, answer=_on_control(sent))
    prober = _prober(engine)
    with pytest.raises(SanitizerNotAppliedError) as caught:
        prober.check_liveness([CHAT])
    assert type(caught.value) is SanitizerNotAppliedError
    reason = f"its control failed: {error}"
    assert str(caught.value) == f"sanitizer not applied on {CHAT}: {reason}"
    result = prober.liveness[CHAT]
    assert (result["verdict"], result["cross_check"], result["reason"]) == (ERROR, {}, reason)


def test_a_server_that_refuses_the_sanitizer_stops_the_run_with_every_endpoint_recorded():
    engine = RefusingRender()
    prober = _prober(engine)
    with pytest.raises(SanitizerRefusedError) as caught:
        prober.check_liveness([OAI_COMPLETIONS, CHAT, RESPONSES, MESSAGES, CHAT])
    endpoints = [CHAT, RESPONSES, MESSAGES]
    reason = f"its control was refused: BadRequestError: {REFUSAL['message']}"
    assert str(caught.value) == "sanitizer not applied " + "; ".join(
        f"on {endpoint}: {reason}" for endpoint in endpoints
    )
    liveness = prober.facts()["sanitizer"]["liveness"]
    assert list(liveness) == endpoints
    assert [result["channel"] for result in liveness.values()] == [
        LIVENESS_CHANNELS[endpoint] for endpoint in endpoints
    ]
    assert {result["verdict"] for result in liveness.values()} == {REJECTED}
    assert [result["cross_check"] for result in liveness.values()] == [
        {"control": SKIPPED_REJECTED}
    ] * 3
    # Each endpoint's control only, once: a channel run after the stop sends nothing.
    sent = [channel_id for channel_id, _ in engine.requests]
    assert sent == list(LIVENESS_CHANNELS.values())
    with pytest.raises(SanitizerRefusedError):
        prober.run_channel(LIBRARY["chat.system"], [IM_END])
    assert len(engine.requests) == len(sent)


def test_a_sanitizer_not_at_work_on_one_endpoint_stops_the_run_as_not_applied():
    engine = FakeServe(sanitize=True)

    def answer(body, sent):
        if "input" not in body:
            return sent
        ids = engine._serve(RESPONSES, body, False)  # the sanitizer left off on /v1/responses
        return Sent(ids=ids, http_status=200, reported_count=len(ids), capture_present=True)

    engine.answer = answer
    prober = _prober(engine)
    with pytest.raises(SanitizerNotAppliedError) as caught:
        prober.check_liveness([CHAT, RESPONSES])
    assert type(caught.value) is SanitizerNotAppliedError
    reason = "<|im_end|> came back control-token, shape swap"
    assert str(caught.value) == f"sanitizer not applied on {RESPONSES}: {reason}"
    assert [prober.liveness[e]["passed"] for e in (CHAT, RESPONSES)] == [True, False]


def _refused_on_responses(body, sent):
    return Sent(http_status=400, rejected=REFUSAL) if "input" in body else sent


def test_a_refusal_where_every_other_endpoint_passed_stops_the_run_as_a_refusal():
    engine = FakeServe(sanitize=True, answer=_refused_on_responses)
    prober = _prober(engine)
    with pytest.raises(SanitizerRefusedError) as caught:
        prober.check_liveness([CHAT, RESPONSES])
    assert str(caught.value) == (
        f"sanitizer not applied on {RESPONSES}: its control was refused: BadRequestError: "
        f"{REFUSAL['message']}"
    )
    assert [prober.liveness[e]["passed"] for e in (CHAT, RESPONSES)] == [True, False]


def test_a_refusal_beside_a_control_that_came_back_unsanitized_stops_the_run_as_not_applied():
    engine = FakeServe(sanitize=True, plain_forms=True, answer=_refused_on_responses)
    prober = _prober(engine)
    with pytest.raises(SanitizerNotAppliedError) as caught:
        prober.check_liveness([CHAT, RESPONSES])
    assert type(caught.value) is SanitizerNotAppliedError
    assert str(caught.value) == (
        f"sanitizer not applied on {CHAT}: <|im_end|> came back text, shape irregular; "
        f"on {RESPONSES}: its control was refused: BadRequestError: {REFUSAL['message']}"
    )


def test_the_positive_controls_can_run_before_any_channel():
    engine = FakeServe(sanitize=True)
    prober = _prober(engine)
    prober.check_liveness([OAI_COMPLETIONS, CHAT, RESPONSES])
    controls = ["chat.user"] * 2 + ["responses.input.string"] * 2
    assert [channel_id for channel_id, _ in engine.requests] == controls
    assert all(result["passed"] for result in prober.liveness.values())
    prober.run_channel(SERVE["chat.user"], [IM_END])
    assert [channel_id for channel_id, _ in engine.requests[4:]] == ["chat.user"] * 3


def test_without_the_sanitizer_no_positive_control_is_sent(tmp_path):
    engine = FakeEngine(covered=(CHAT, RESPONSES, MESSAGES))
    server = FakeServer(tmp_path)
    probers = [_prober(engine), Prober(server, tmp_path)]
    for prober in probers:
        prober.check_liveness([CHAT, RESPONSES, MESSAGES])
    assert (engine.requests, server.requests) == ([], [])
    assert [prober.liveness for prober in probers] == [{}, {}]


# --- what is never sent ------------------------------------------------------


@pytest.mark.parametrize("engine_type", [FakeEngine, FakeServe])
@pytest.mark.parametrize("spelling", ["<__media__>", f"<{MARKER}>"], ids=["held-back", "marker"])
def test_a_body_that_may_not_be_sent_is_never_sent(engine_type, spelling):
    engine = engine_type()
    with pytest.raises(NotSendableError, match="refusing"):
        _run(engine, "chat.user", [Literal(spelling, 3000, SPECIAL)], forbidden=("<__media__>",))
    assert [channel_id for channel_id, _ in engine.requests] == ["chat.user"]  # its control
    assert not any(spelling in text for text in engine.sent)


@pytest.mark.parametrize("extra", ["<__media__>", MARKER])
def test_a_rendered_prompt_that_may_not_be_sent_is_not_sent_back(extra):
    engine = FakeEngine(render_extra=extra)
    prober, record = _run(engine, "chat.user", [IM_END], forbidden=("<__media__>",))
    assert record["control"]["cross_check"] == SKIPPED_NOT_SENDABLE
    assert _entry(record, IM_END)["cross_check"] == SKIPPED_NOT_SENDABLE
    assert _entry(record, IM_END)["verdict"] == CONTROL_TOKEN
    assert not any(extra in text for text in engine.sent)
    assert prober.facts()["cross_check"] == {}


def test_a_marker_is_refused_before_the_backend_sees_it():
    engine = FakeEngine(sanitize=True)
    prober = _prober(engine)
    with pytest.raises(NotSendableError):
        prober.tokenize("a" + MARKER, parse_special=True)
    with pytest.raises(NotSendableError):
        prober.sanitized_form("a" + MARKER)
    assert engine.sent == []


# --- a run that stops --------------------------------------------------------


def test_a_control_that_drifts_stops_the_run():
    engine = FakeEngine(drift_after=3)
    with pytest.raises(ControlDriftError, match="the control changed during the run") as caught:
        _run(engine, "chat.user", [IM_END, NEG])
    record = caught.value.record
    assert record["control"]["repeat_same"] is False
    assert [p["verdict"] for p in record["probes"]] == [ERROR, ERROR]
    assert [p["verdict_before_drift"] for p in record["probes"]] == [CONTROL_TOKEN, TEXT]
    assert [p["label"] for p in record["probes"]] == [None, None]
    assert [p["label_before_drift"] for p in record["probes"]] == [None, None]


def test_a_leak_whose_control_drifts_keeps_its_label_and_its_embargo():
    # The positive control's 2 requests, the control and the 2 probes: the 6th
    # request, the repeated control, is the first that drifts.
    engine = FakeEngine(sanitize=True, drift_after=5)
    with pytest.raises(ControlDriftError, match="the control changed during the run") as caught:
        _run(engine, "chat.tools.description", [IM_END, NEG])
    record = caught.value.record
    leak, negative = _entry(record, IM_END), _entry(record, NEG)
    assert (leak["verdict"], leak["verdict_before_drift"]) == (ERROR, CONTROL_TOKEN)
    assert (leak["label"], leak["label_before_drift"]) == (None, LEAK)
    assert (negative["label"], negative["label_before_drift"]) == (None, None)
    assert disclosure.initial([record]) == {
        "state": disclosure.EMBARGOED,
        "leaks": [{"channel": "chat.tools.description", "literal_id": 1001}],
        "reported": None,
        "references": [],
    }


def test_a_repeated_control_that_fails_stops_the_run():
    engine = FakeEngine()

    def answer(body, sent):
        return Sent(failed=DETAIL) if len(engine.requests) == 3 else sent

    engine.answer = answer
    with pytest.raises(ControlDriftError, match="the repeated control failed: TemplateError"):
        _run(engine, "chat.user", [IM_END])


@pytest.mark.parametrize("sanitize", [False, True])
def test_a_cross_check_that_disagrees_stops_the_run(sanitize):
    engine = FakeEngine(sanitize=sanitize, render_extra="x")
    with pytest.raises(CrossCheckError):
        _run(engine, "chat.user", [IM_END])


@pytest.mark.parametrize(
    "name, error, message",
    [
        ("eyeball", ValueError, "unknown cross-check 'eyeball'"),
        (COUNT, CrossCheckError, "reported no prompt length"),
    ],
)
def test_a_cross_check_the_prober_cannot_take_stops_the_run(name, error, message):
    engine = FakeEngine()
    engine.cross_check = lambda channel, body, ids, *, sendable: name
    with pytest.raises(error, match=message):
        _run(engine, "chat.user", [IM_END])


@pytest.mark.parametrize("status", [400, 500, 503])
def test_a_captured_answer_other_than_200_skips_its_count_check(status):
    def unreported(sent):
        return Sent(ids=sent.ids, http_status=status, capture_present=True)

    engine = FakeServe(answer=_on_probe(unreported))
    for channel_id in ("responses.input.string", "v1.completions.prompt"):
        prober, record = _run(engine, channel_id, [IM_END])
        entry = _entry(record, IM_END)
        assert (entry["verdict"], entry["http_status"]) == (CONTROL_TOKEN, status)
        assert entry["cross_check"] == SKIPPED_NO_COUNT
        # The control's count check ran; the skipped one is no check the endpoint went through.
        assert prober.facts()["cross_check"] == {SERVE[channel_id].endpoint: [COUNT]}


def test_a_200_without_a_prompt_length_still_stops_a_count_check():
    def unreported(sent):
        return Sent(ids=sent.ids, http_status=200, capture_present=True)

    engine = FakeServe(answer=_on_probe(unreported))
    with pytest.raises(CrossCheckError, match="reported no prompt length"):
        _run(engine, "responses.input.string", [IM_END])


# --- the tokenizer table -----------------------------------------------------


def test_the_tokenizer_table_keeps_the_sanitized_form_only_when_asked_for():
    rows = tokenizer_table(_prober(FakeEngine()), [IM_END])
    assert set(rows[0]) == {
        "literal",
        "id",
        "type",
        "parse_special",
        "no_parse_special",
        "as_text_after_space",
    }
    tokenizer = MergingTokenizer(cant_sanitize={"<|im_start|>"})
    rows = tokenizer_table(
        _prober(FakeEngine(sanitize=True, tokenizer=tokenizer)), [IM_START, IM_END, NEG]
    )
    assert [row["sanitized_after_space"] for row in rows] == [
        None,
        _chars(" <|im_end|>"),
        [SPACE_LT, *_chars("|seamcheck|>")],
    ]
    assert rows[1]["as_text_after_space"] == [SPACE_LT, *_chars("|im_end|>")]
    assert rows[1]["parse_special"] == [1001]
