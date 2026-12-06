import json

import pytest
from _build import FakeOllama, FakeServer
from test_results import check_slot_walk

from seamcheck.channels import RESPONSES, select
from seamcheck.markers import NEGATIVE_CONTROL, Literal
from seamcheck.ollama_channels import API_CHAT, OLLAMA_CHANNELS, OLLAMA_NEVER_SEND
from seamcheck.ollama_lab import RunnerError
from seamcheck.probe import (
    ALTERED,
    CONTROL_TOKEN,
    JSON_ESCAPED,
    OLLAMA,
    RAW,
    TEXT,
    Prober,
    classify,
    json_escaped,
    reported_prompt_tokens,
)
from seamcheck.report import overall

IM_END = Literal("<|im_end|>", 1001, "CONTROL")
THINK = Literal("<think>", 1002, "USER_DEFINED")
NEG = Literal(NEGATIVE_CONTROL, None, "NEGATIVE_CONTROL")
MODEL = "seamcheck-m-native"


def _channel(channel_id):
    return select([channel_id], OLLAMA_CHANNELS)[0]


def _ollama(tmp_path, **api):
    """A prober on a fake Ollama, with a resolver that notes how many saves preceded each call."""
    runner = FakeServer(tmp_path)
    front = FakeOllama(runner, **api)
    calls = []

    def resolve():
        calls.append(sum(1 for path, _ in runner.requests if path.startswith("/slots/")))
        return runner

    prober = Prober(
        front,
        tmp_path,
        generation_limit=1,
        engine=OLLAMA,
        model=MODEL,
        runner=resolve,
        special_ids=frozenset(runner.SPECIAL.values()),
    )
    return runner, front, prober, calls


def _verdicts(record):
    return {p["literal"]: p["verdict"] for p in record["probes"]}


def test_prompt_eval_count_is_read_last():
    assert reported_prompt_tokens({"prompt_eval_count": 16, "done": True}) == 16
    # llama-server's names keep their order ahead of Ollama's.
    assert reported_prompt_tokens({"usage": {"prompt_tokens": 3}, "prompt_eval_count": 9}) == 3
    assert reported_prompt_tokens({"tokens_evaluated": 5, "prompt_eval_count": 9}) == 5
    assert reported_prompt_tokens({"prompt_eval_count": "16"}) is None


def test_requests_go_to_ollama_and_slot_work_to_the_runner(tmp_path):
    runner, front, prober, _ = _ollama(tmp_path)
    record = prober.run_channel(_channel("api.chat.user"), [IM_END, THINK, NEG])
    assert _verdicts(record) == {
        "<|im_end|>": CONTROL_TOKEN,
        "<think>": CONTROL_TOKEN,
        NEG.text: TEXT,
    }
    assert {path for path, _ in front.requests} == {API_CHAT}
    runner_paths = {path.split("?")[0] for path, _ in runner.requests}
    assert runner_paths == {"/slots/0", "/tokenize", "/detokenize"}
    for _, body in front.requests:
        assert body["model"] == MODEL
        assert body["stream"] is False
        assert body["options"] == {"num_predict": 1, "temperature": 0}
        assert "id_slot" not in body
    first = record["probes"][0]
    assert first["reported_prompt_tokens"] == first["prompt_tokens"]


def test_the_runner_is_resolved_again_before_every_slot_save(tmp_path):
    runner, _, prober, calls = _ollama(tmp_path)
    prober.run_channel(_channel("api.chat.user"), [IM_END, NEG])
    saves = sum(1 for path, _ in runner.requests if path.startswith("/slots/"))
    assert saves == 4  # control, two probes, control again
    assert calls == list(range(saves))


def test_ollama_cross_check_matches_the_slot(tmp_path):
    _, front, prober, _ = _ollama(tmp_path)
    prober.forbidden = OLLAMA_NEVER_SEND
    record = prober.run_channel(_channel("api.chat.user"), [IM_END, NEG])
    assert record["control"]["cross_check"] == "match"
    assert {p["cross_check"] for p in record["probes"]} == {"match"}
    renders = [body for _, body in front.requests if body.get("_debug_render_only")]
    assert len(renders) == 3  # the control and each probe, never the repeated control
    assert all(body["options"]["num_predict"] == 1 for body in renders)


def test_ollama_cross_check_differs(tmp_path):
    _, _, prober, _ = _ollama(tmp_path, render_extra="x")
    record = prober.run_channel(_channel("v1.chat.user"), [IM_END])
    assert record["control"]["cross_check"] == "differs"


def test_ollama_cross_check_unavailable(tmp_path):
    _, _, prober, _ = _ollama(tmp_path, debug_fails=True)
    record = prober.run_channel(_channel("api.generate.prompt"), [IM_END])
    assert record["control"]["cross_check"] == "unavailable: ServerError"
    assert record["probes"][0]["verdict"] == CONTROL_TOKEN


def test_ollama_cross_check_skips_a_render_with_a_media_spelling(tmp_path):
    runner, _, prober, _ = _ollama(tmp_path, render_extra="[img-0]")
    prober.forbidden = OLLAMA_NEVER_SEND
    record = prober.run_channel(_channel("api.chat.user"), [IM_END])
    assert record["control"]["cross_check"].startswith("skipped")
    tokenized = [body["content"] for path, body in runner.requests if path == "/tokenize"]
    assert not any("[img" in text for text in tokenized)


def _go_marshal(value):
    """JSON as Go's json.Marshal writes it: < > and & escaped inside strings."""
    text = json.dumps(value, ensure_ascii=False)
    for char, escape in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e")):
        text = text.replace(char, escape)
    return text


class EscapingOllama(FakeOllama):
    """Puts /v1/responses input into the prompt as Go's JSON encoder writes it.

    Ollama does that with a tool search's output (openai/responses.go), with
    tool-call arguments, and with parameter schemas under a Go template.
    """

    def _render(self, path, body):
        if path != RESPONSES:
            return super()._render(path, body)
        return f"<|im_start|>user\n{_go_marshal(body['input'])}<|im_end|>\n<|im_start|>assistant\n"


class EscapingServer(FakeServer):
    """A llama-server that would escape the same way: its verdicts must not change."""

    def render(self, path, body):
        if path != RESPONSES:
            return super().render(path, body)
        return f"<|im_start|>user\n{_go_marshal(body['input'])}<|im_end|>\n<|im_start|>assistant\n"


def test_json_escaped_spells_text_as_go_marshals_it():
    assert json_escaped("<|im_end|>") == "\\u003c|im_end|\\u003e"
    assert json_escaped("a&b") == "a\\u0026b"
    assert json_escaped('"\\') == '\\"\\\\'  # JSON's own escapes come first
    assert json_escaped(chr(0x2028)) == "\\u2028"
    assert json_escaped("plain") == "plain"


def test_a_json_escaped_field_reads_as_text_and_keeps_the_method_check(tmp_path):
    runner = FakeServer(tmp_path)
    prober = Prober(
        EscapingOllama(runner),
        tmp_path,
        generation_limit=1,
        engine=OLLAMA,
        model=MODEL,
        runner=lambda: runner,
        special_ids=frozenset(runner.SPECIAL.values()),
    )
    record = prober.run_channel(_channel("v1.responses.tool_search_output"), [IM_END, NEG])
    assert _verdicts(record) == {"<|im_end|>": TEXT, NEG.text: TEXT}
    assert {p["shape"] for p in record["probes"]} == {"swap"}
    # The record says the window held the escaped spelling, not the one sent.
    assert {p["spelling"] for p in record["probes"]} == {JSON_ESCAPED}
    assert overall([record])["negative_control_clean"] is True


def test_a_literal_go_leaves_alone_keeps_the_raw_spelling(tmp_path):
    # Nothing in [x] needs escaping: through json.Marshal it stays as sent.
    runner = FakeServer(tmp_path, parse_special=False)
    prober = Prober(
        EscapingOllama(runner),
        tmp_path,
        generation_limit=1,
        engine=OLLAMA,
        model=MODEL,
        runner=lambda: runner,
        special_ids=frozenset(runner.SPECIAL.values()),
    )
    plain = Literal("[x]", 7, "CONTROL")
    record = prober.run_channel(_channel("v1.responses.tool_search_output"), [plain])
    assert record["probes"][0]["verdict"] == TEXT
    assert record["probes"][0]["spelling"] == RAW


def test_ollama_cached_counts_follow_the_slot_across_endpoints(tmp_path):
    runner, front, prober, _ = _ollama(tmp_path)
    ids = ["api.chat.user", "api.generate.prompt", "v1.chat.user", "v1.responses.input.string",
           "v1.messages.user", "v1.completions.prompt"]  # fmt: skip
    channels = [prober.run_channel(_channel(cid), [IM_END, NEG]) for cid in ids]
    # Render-only cross-checks went to Ollama but never reached the slot.
    assert any(body.get("_debug_render_only") for _, body in front.requests)
    assert check_slot_walk({"channels": channels}) == len(ids) * 4
    for channel in channels:
        assert isinstance(channel["control"]["reported_cached_tokens"], int), channel["id"]


def test_the_escaped_spelling_counts_as_text_on_the_ollama_path_only(tmp_path):
    server = FakeServer(tmp_path)
    special = frozenset(server.SPECIAL.values())
    control = server.tokenize("a plain b", True)
    for literal in (IM_END, NEG):
        probe = server.tokenize(f"a {json_escaped(literal.text)} b", True)
        assert classify(probe, control, literal, server.detokenize, special)[0] == ALTERED
        verdict = classify(probe, control, literal, server.detokenize, special, escaped=True)
        assert verdict[0] == TEXT
        # A special ID that moved still rules text out.
        moved = classify(probe + [1000], control, literal, server.detokenize, special, escaped=True)
        assert moved[0] == (ALTERED if literal.id else CONTROL_TOKEN)
    # The llama-server prober never reads the escaped spelling as text.
    escaping = EscapingServer(tmp_path)
    prober = Prober(escaping, tmp_path, special_ids=special)
    record = prober.run_channel(select(["responses.function_call_output"])[0], [IM_END, NEG])
    assert _verdicts(record) == {"<|im_end|>": ALTERED, NEG.text: ALTERED}


def test_channels_ollama_cannot_render_get_no_cross_check(tmp_path):
    _, front, prober, _ = _ollama(tmp_path)
    record = prober.run_channel(_channel("v1.responses.input.string"), [IM_END])
    assert "cross_check" not in record["control"]
    assert all("cross_check" not in p for p in record["probes"])
    assert not any(body.get("_debug_render_only") for _, body in front.requests)


def test_a_runner_that_cannot_be_identified_stops_the_channel(tmp_path):
    front = FakeOllama(FakeServer(tmp_path))

    def unknown():
        raise RunnerError("the llama-server on the runner port does not hold this run's model")

    prober = Prober(front, tmp_path, generation_limit=1, engine=OLLAMA, model=MODEL, runner=unknown)
    with pytest.raises(RunnerError):
        prober.run_channel(_channel("api.chat.user"), [IM_END])


@pytest.mark.parametrize("limit", [0, 2])
def test_the_ollama_generation_limit_is_one(tmp_path, limit):
    front = FakeOllama(FakeServer(tmp_path))
    Prober(front, tmp_path, generation_limit=1, engine=OLLAMA, model=MODEL)
    with pytest.raises(ValueError, match="must be 1"):
        Prober(front, tmp_path, generation_limit=limit, engine=OLLAMA, model=MODEL)


def test_an_ollama_prober_needs_a_model_and_a_known_engine(tmp_path):
    front = FakeOllama(FakeServer(tmp_path))
    with pytest.raises(ValueError, match="model name"):
        Prober(front, tmp_path, generation_limit=1, engine=OLLAMA)
    with pytest.raises(ValueError, match="unknown engine"):
        Prober(front, tmp_path, engine="vllm")


def test_a_llama_server_prober_keeps_one_client(tmp_path):
    server = FakeServer(tmp_path)
    prober = Prober(server, tmp_path)
    assert prober.runner_client() is server
    assert prober.refresh_runner() is server
    assert prober.finish("/v1/chat/completions", {})["id_slot"] == 0
