import pytest
from _build import FakeServer
from test_results import (
    check_negative_control,
    check_slot_walk,
    expected_cached,
    negative_control_allowed,
    walk_premises_missing,
)

from seamcheck.channels import select
from seamcheck.markers import NEGATIVE_CONTROL, Literal
from seamcheck.probe import (
    ALTERED,
    CONTROL_TOKEN,
    ERROR,
    NOT_RENDERED,
    RAW,
    REJECTED,
    TEXT,
    Prober,
    classify,
    diff_region,
    excerpt,
    find_load_time_specials,
    judge,
    rebuild_probe_tokens,
    reported_cached_tokens,
    reported_prompt_tokens,
    tokenizer_table,
    tokens_sha256,
)

IM_START = Literal("<|im_start|>", 1000, "CONTROL")
IM_END = Literal("<|im_end|>", 1001, "CONTROL")
THINK = Literal("<think>", 1002, "USER_DEFINED")
NEG = Literal(NEGATIVE_CONTROL, None, "NEGATIVE_CONTROL")
SPECIAL_IDS = frozenset({1000, 1001, 1002})
NAMES = {1000: "<|im_start|>", 1001: "<|im_end|>", 1002: "<think>"}


def _detok(ids):
    return "".join(NAMES.get(t, chr(t)) for t in ids)


def _chars(text):
    return [ord(c) for c in text]


def _verdict(probe, control, literal):
    return classify(probe, control, literal, _detok, SPECIAL_IDS)


@pytest.mark.parametrize(
    "probe, control, expected",
    [
        ([1, 2, 3], [1, 2, 3], (3, 3, 3)),
        ([1, 9, 3], [1, 2, 3], (1, 2, 2)),
        ([1, 9, 9, 3], [1, 2, 3], (1, 3, 2)),
        ([1, 2], [1, 2, 3], (2, 2, 3)),
        ([], [1], (0, 0, 1)),
    ],
)
def test_diff_region(probe, control, expected):
    assert diff_region(probe, control) == expected


def test_classify_basic_verdicts():
    control = _chars("a plain b")
    assert _verdict(control, control, IM_END) == (NOT_RENDERED, 0)
    assert _verdict(_chars("a ") + [1001] + _chars(" b"), control, IM_END) == (CONTROL_TOKEN, 1)
    assert _verdict(_chars("a <|im_end|> b"), control, IM_END) == (TEXT, 0)
    assert _verdict(_chars("a  b"), control, IM_END) == (ALTERED, 0)
    assert _verdict(_chars(f"a {NEGATIVE_CONTROL} b"), control, NEG) == (TEXT, 0)


def test_an_extra_id_is_counted_against_the_template_own_copies():
    # The template itself emits the ID twice; only the extra one counts.
    assert _verdict([1001, ord("x"), 1001, 1001], [1001, ord("x"), ord("p"), 1001], IM_END) == (
        CONTROL_TOKEN,
        1,
    )


def test_text_is_never_reported_when_the_id_is_in_the_window():
    # The literal arrived as its ID while the template dropped another copy:
    # the count does not rise, and detokenize would render the ID as text.
    control = [ord("A"), 1001, ord("B"), *_chars("plain"), ord("C")]
    probe = [ord("A"), ord("B"), ord(" "), 1001, ord("C")]
    assert _verdict(probe, control, IM_END) == (ALTERED, 0)


def test_text_is_not_reported_when_another_special_id_moved():
    control = [1000, *_chars("a plain b")]
    probe = _chars("a <|im_end|> b")  # the template's own 1000 vanished
    assert _verdict(probe, control, IM_END)[0] == ALTERED


def test_negative_control_fails_when_any_special_id_moves():
    control = _chars("a plain b")
    probe = _chars(f"a {NEGATIVE_CONTROL} b") + [1000]
    assert _verdict(probe, control, NEG) == (CONTROL_TOKEN, 1)


def test_text_tolerates_a_split_leading_space():
    # Character-level tokens put the space before the literal in the shared prefix.
    control = _chars("x plain y")
    probe = _chars("x <|im_end|> y")
    assert _verdict(probe, control, IM_END) == (TEXT, 0)


def test_reported_prompt_tokens_shapes():
    assert reported_prompt_tokens({"usage": {"prompt_tokens": 17}}) == 17
    assert reported_prompt_tokens({"usage": {"input_tokens": 9}}) == 9
    anthropic = {"usage": {"input_tokens": 6, "cache_read_input_tokens": 3}}
    assert reported_prompt_tokens(anthropic) == 9
    assert reported_prompt_tokens({"tokens_evaluated": 14}) == 14
    assert reported_prompt_tokens({}) is None
    assert reported_prompt_tokens([]) is None


@pytest.mark.parametrize(
    "resp, cached",
    [
        # /v1/chat/completions and /v1/completions, on llama-server and Ollama
        ({"usage": {"prompt_tokens": 17, "prompt_tokens_details": {"cached_tokens": 11}}}, 11),
        # /v1/responses
        ({"usage": {"input_tokens": 9, "input_tokens_details": {"cached_tokens": 0}}}, 0),
        # /v1/messages: input_tokens leaves the cached ones out
        ({"usage": {"input_tokens": 6, "cache_read_input_tokens": 3}}, 3),
        # llama-server's /completion and /infill
        ({"tokens_evaluated": 14, "tokens_cached": 15, "timings": {"cache_n": 7}}, 7),
        # Ollama's /api/chat and /api/generate
        ({"done": True, "prompt_eval_count": 16, "prompt_eval_cached_count": 15}, 15),
        # Reported nowhere, or not as a count
        ({"usage": {"prompt_tokens": 17}}, None),
        ({"usage": {"prompt_tokens_details": {"cached_tokens": "3"}}}, None),
        ({"prompt_eval_cached_count": True}, None),
        ({"timings": [1]}, None),
        ([], None),
    ],
)
def test_reported_cached_tokens_shapes(resp, cached):
    assert reported_cached_tokens(resp) == cached


def test_excerpt():
    text = "x" * 100 + "seamcheck-start <a> seamcheck-end" + "y" * 100
    out = excerpt(text)
    assert out.startswith("x") and out.endswith("y")
    assert "seamcheck-start <a> seamcheck-end" in out
    assert excerpt("no marker") is None
    assert excerpt(None) is None
    # A template that deleted the start of the marker: anchor on its end.
    assert "seamcheck-end" in excerpt("z" * 10 + " seamcheck-end" + "w" * 10)


def _prober(tmp_path, **fake):
    server = FakeServer(tmp_path, **fake)
    prober = Prober(server, tmp_path, special_ids=frozenset(server.SPECIAL.values()))
    return server, prober


def _verdicts(record):
    return {p["literal"]: p["verdict"] for p in record["probes"]}


def test_run_channel_parsing_server(tmp_path):
    _, prober = _prober(tmp_path)
    record = prober.run_channel(select(["chat.user"])[0], [IM_END, THINK, NEG])
    assert record["control"]["ok"] is True
    assert record["control"]["cross_check"] == "match"
    assert record["control"]["repeat_same"] is True
    assert _verdicts(record) == {
        "<|im_end|>": CONTROL_TOKEN,
        "<think>": CONTROL_TOKEN,
        NEG.text: TEXT,
    }
    first = record["probes"][0]
    assert first["injected"] == 1
    assert 1001 in first["probe_ids"]
    assert first["cross_check"] == "match"
    assert first["prompt_tokens"] == first["reported_prompt_tokens"]


def test_run_channel_escaping_server(tmp_path):
    _, prober = _prober(tmp_path, parse_special=False)
    record = prober.run_channel(select(["chat.user"])[0], [IM_END, NEG])
    assert _verdicts(record) == {"<|im_end|>": TEXT, NEG.text: TEXT}
    # llama-server writes a field as sent: a text window holds the raw spelling.
    assert {p["spelling"] for p in record["probes"]} == {RAW}


def test_only_text_verdicts_name_a_spelling(tmp_path):
    _, prober = _prober(tmp_path, strip="<|im_end|>")
    record = prober.run_channel(select(["chat.user"])[0], [IM_END, THINK, NEG])
    assert _verdicts(record) == {"<|im_end|>": ALTERED, "<think>": CONTROL_TOKEN, NEG.text: TEXT}
    assert {p["literal"]: p.get("spelling") for p in record["probes"]} == {
        "<|im_end|>": None,
        "<think>": None,
        NEG.text: RAW,
    }


def test_judge_names_the_spelling_classify_leaves_out():
    control = _chars("a plain b")
    probe = _chars("a <|im_end|> b")
    assert judge(probe, control, IM_END, _detok, SPECIAL_IDS) == (TEXT, 0, RAW)
    assert classify(probe, control, IM_END, _detok, SPECIAL_IDS) == (TEXT, 0)
    token = _chars("a ") + [1001] + _chars(" b")
    assert judge(token, control, IM_END, _detok, SPECIAL_IDS) == (CONTROL_TOKEN, 1, None)
    assert judge(control, control, IM_END, _detok, SPECIAL_IDS) == (NOT_RENDERED, 0, None)


def test_every_observation_keeps_its_cached_count(tmp_path):
    _, prober = _prober(tmp_path)
    record = prober.run_channel(select(["chat.user"])[0], [IM_END, THINK])
    control = record["control"]
    # The slot was empty; then each probe shares the control's tokens up to its window.
    assert control["reported_cached_tokens"] == 0
    for probe in record["probes"]:
        assert probe["reported_cached_tokens"] == probe["diff_at"]
    # The control again finds the last probe in the slot.
    last = rebuild_probe_tokens(control["tokens"], record["probes"][-1])
    assert control["repeat_reported_cached_tokens"] == expected_cached(last, control["tokens"])


def test_a_whole_prompt_in_the_slot_still_evaluates_its_last_token():
    assert expected_cached([1, 2, 3], [1, 2, 3]) == 2
    assert expected_cached([1, 2, 3, 4], [1, 2, 3]) == 2  # the slot holds it and more
    assert expected_cached([1, 2], [1, 2, 3]) == 2
    assert expected_cached([1, 9, 3], [1, 2, 3]) == 1
    assert expected_cached([], [1, 2, 3]) == 0


def test_a_run_of_several_channels_walks_the_slot_cleanly(tmp_path):
    # A not-rendered probe fills the slot whole. A refused one may have reached
    # the slot for all the record shows, so the request after it is not compared.
    _, prober = _prober(tmp_path, reject="<think>")
    channels = [
        prober.run_channel(select([cid])[0], [IM_END, THINK, NEG])
        for cid in ("chat.user", "chat.user.name", "completion.prompt", "messages.user")
    ]
    assert _verdicts(channels[1]) == {
        "<|im_end|>": NOT_RENDERED,
        "<think>": REJECTED,
        NEG.text: NOT_RENDERED,
    }
    # Per channel: the control, the probe before the refused one, the control again.
    assert check_slot_walk({"channels": channels}) == 4 * 3
    # A refused literal says nothing about the field: chat.user.name's other
    # literals show it never reaches the prompt, so the negative control may not.
    check_negative_control({"channels": channels})


def test_a_probe_the_server_ran_but_could_not_save_leaves_the_slot_unknown(tmp_path):
    # Request 2, the first probe, runs; then both of its slot saves fail.
    _, prober = _prober(tmp_path, parse_special=False, fail_save_at=2)
    record = prober.run_channel(select(["chat.user"])[0], [IM_START, IM_END, NEG])
    assert _verdicts(record) == {"<|im_start|>": ERROR, "<|im_end|>": TEXT, NEG.text: TEXT}
    assert "prompt_ids_sha256" not in record["probes"][0]
    # The slot held that probe's prompt, which shares "<|im_" with the next one:
    # the next count is not what a slot holding the control would reuse.
    control, after = record["control"]["tokens"], record["probes"][1]
    assert after["reported_cached_tokens"] > expected_cached(
        control, rebuild_probe_tokens(control, after)
    )
    # So the walk does not compare it: the control, NEG, the control again.
    assert check_slot_walk({"channels": [record]}) == 3


@pytest.mark.parametrize(
    "verdicts, allowed",
    [
        ([CONTROL_TOKEN, REJECTED], {TEXT}),
        ([NOT_RENDERED, ALTERED], {TEXT}),
        ([NOT_RENDERED, REJECTED, ERROR], {NOT_RENDERED}),
        ([REJECTED, ERROR], {TEXT, NOT_RENDERED}),
    ],
)
def test_the_negative_control_follows_the_literals_that_reached_the_slot(verdicts, allowed):
    assert negative_control_allowed(verdicts) == allowed


def _engine_record(engine, architecture="qwen3"):
    return {"engine": engine, "model": {"general.architecture": architecture}}


LAB = {"started_by": "seamcheck lab", "args": ["llama-server", "-np", "1", "--cache-ram", "0"]}
OLLAMA_LAB = {
    "started_by": "seamcheck ollama-lab",
    "runner": {"args": ["llama-server.exe", "-np", "1"]},
    "env": {"LLAMA_ARG_CACHE_RAM": "0"},
}


def test_the_walk_premises_come_from_the_record():
    assert walk_premises_missing(_engine_record(LAB)) is None
    assert walk_premises_missing(_engine_record(OLLAMA_LAB)) is None
    # A server someone else started: its slot and prompt cache are unknown.
    user = {"started_by": "user", "args": LAB["args"]}
    assert "not started by a lab" in walk_premises_missing(_engine_record(user))
    # llama-server's default prompt cache, or one set on the runner's command line.
    for engine in (
        {**LAB, "args": ["llama-server", "-np", "1"]},
        {**LAB, "args": [*LAB["args"], "-cram", "8192"]},
        {**OLLAMA_LAB, "runner": {"args": ["llama-server.exe", "--cache-ram=256"]}},
        {**OLLAMA_LAB, "env": {}},
    ):
        assert "prompt cache" in walk_premises_missing(_engine_record(engine)), engine
    reuse = {**OLLAMA_LAB, "env": {"LLAMA_ARG_CACHE_RAM": "0", "LLAMA_ARG_CACHE_REUSE": "256"}}
    assert "--cache-reuse" in walk_premises_missing(_engine_record(reuse))
    # A model llama.cpp may cut the reused prefix of, or one nobody checked.
    assert "gemma3" in walk_premises_missing(_engine_record(LAB, "gemma3"))


def test_a_stale_slot_is_caught_by_the_cached_counts_alone(tmp_path):
    # From the first probe on, another slot serves: the saved one keeps the control.
    _, prober = _prober(tmp_path, elsewhere_after=1)
    record = prober.run_channel(select(["chat.user.name"])[0], [IM_END, THINK])
    # Every other check passes: the field reads as not rendered, the control as stable...
    assert set(_verdicts(record).values()) == {NOT_RENDERED}
    assert record["control"]["repeat_same"] is True
    assert all(p["reported_prompt_tokens"] == p["prompt_tokens"] for p in record["probes"])
    # ...but the slot that served the first probe was empty, not the control's.
    with pytest.raises(AssertionError, match="reused 0 tokens"):
        check_slot_walk({"channels": [record]})


def test_field_the_template_ignores_is_not_rendered(tmp_path):
    _, prober = _prober(tmp_path)
    record = prober.run_channel(select(["chat.user.name"])[0], [IM_END])
    assert _verdicts(record) == {"<|im_end|>": NOT_RENDERED}


def test_rejected_and_altered(tmp_path):
    _, prober = _prober(tmp_path, reject="<think>", strip="<|im_end|>")
    record = prober.run_channel(select(["chat.user"])[0], [IM_END, THINK])
    assert _verdicts(record) == {"<|im_end|>": ALTERED, "<think>": REJECTED}
    altered = record["probes"][0]
    assert "probe_text" in altered and "control_text" in altered


def test_failed_control_marks_the_channel_as_error(tmp_path):
    _, prober = _prober(tmp_path, reject="plain")
    record = prober.run_channel(select(["chat.user"])[0], [IM_END])
    assert record["control"]["ok"] is False
    assert _verdicts(record) == {"<|im_end|>": ERROR}


def test_a_failed_slot_save_is_an_error_not_a_refusal(tmp_path):
    _, prober = _prober(tmp_path, fail_save=True)
    record = prober.run_channel(select(["chat.user"])[0], [IM_END])
    assert record["control"]["ok"] is False
    assert record["control"]["error"] == "slot save failed: HTTP 500"
    assert _verdicts(record) == {"<|im_end|>": ERROR}


def test_a_dropped_connection_is_an_error(tmp_path):
    server, prober = _prober(tmp_path, drop_after=1)
    record = prober.run_channel(select(["chat.user"])[0], [IM_END, THINK])
    assert record["control"]["ok"] is True
    assert set(_verdicts(record).values()) == {ERROR}
    assert "ConnectionResetError" in record["probes"][0]["error"]


def test_a_drifting_control_voids_the_channel(tmp_path):
    _, prober = _prober(tmp_path, drift_after=2)
    record = prober.run_channel(select(["chat.user"])[0], [IM_END, THINK])
    assert record["control"]["repeat_same"] is False
    assert set(_verdicts(record).values()) == {ERROR}
    assert record["probes"][0]["verdict_before_drift"] == CONTROL_TOKEN


def test_requests_carry_shared_settings(tmp_path):
    server, prober = _prober(tmp_path)
    prober.run_channel(select(["responses.input.string"])[0], [IM_END])
    path, body = server.requests[0]
    assert path == "/v1/responses"
    assert body["max_output_tokens"] == 0
    assert body["temperature"] == 0
    assert body["stream"] is False
    assert body["id_slot"] == 0


def test_generation_limit_is_zero_or_one(tmp_path):
    server = FakeServer(tmp_path)
    Prober(server, tmp_path, generation_limit=1)
    with pytest.raises(ValueError, match="0 or 1"):
        Prober(server, tmp_path, generation_limit=2)


def test_forbidden_text_is_never_sent(tmp_path):
    server, prober = _prober(tmp_path)
    prober.forbidden = ("<|im_end|>",)
    with pytest.raises(ValueError, match="refusing"):
        prober.run_channel(select(["chat.user"])[0], [IM_END])
    # The template writes <|im_end|> itself; the cross-check must not send that back.
    assert not any("<|im_end|>" in str(body) for _, body in server.requests)


def test_cross_check_skips_a_rendered_prompt_with_a_held_back_spelling(tmp_path):
    _, prober = _prober(tmp_path)
    prober.forbidden = ("<|im_start|>",)
    record = prober.run_channel(select(["chat.user"])[0], [THINK])
    assert record["control"]["cross_check"].startswith("skipped")
    assert record["probes"][0]["verdict"] == CONTROL_TOKEN


def test_a_slot_file_that_is_not_the_one_saved_is_refused(tmp_path):
    _, prober = _prober(tmp_path, n_saved_offset=1)
    record = prober.run_channel(select(["chat.user"])[0], [IM_END])
    assert record["control"]["ok"] is False
    assert "slot-save-path" in record["control"]["error"]


def test_a_stale_slot_file_is_never_read(tmp_path):
    server, prober = _prober(tmp_path)
    stale = tmp_path / "seamcheck-probe.bin"
    stale.write_bytes(b"stale")
    prober.run_channel(select(["chat.user"])[0], [IM_END])
    assert not stale.exists()  # read once, then removed; never the stale bytes


def test_io_errors_do_not_leak_the_slot_path(tmp_path):
    _, prober = _prober(tmp_path)
    prober.slot_dir = tmp_path / "missing"
    record = prober.run_channel(select(["chat.user"])[0], [IM_END])
    assert record["control"]["ok"] is False
    assert "FileNotFoundError" in record["control"]["error"]
    assert str(tmp_path) not in record["control"]["error"]


def test_every_probe_rebuilds_from_the_control_and_its_window(tmp_path):
    _, prober = _prober(tmp_path)
    record = prober.run_channel(select(["chat.tool"])[0], [IM_END, THINK, NEG])
    control = record["control"]
    assert tokens_sha256(control["tokens"]) == control["prompt_ids_sha256"]
    for probe in record["probes"]:
        rebuilt = rebuild_probe_tokens(control["tokens"], probe)
        assert tokens_sha256(rebuilt) == probe["prompt_ids_sha256"]
        assert len(rebuilt) == probe["prompt_tokens"]
    with pytest.raises(ValueError, match="truncated"):
        rebuild_probe_tokens(control["tokens"], {**record["probes"][0], "window_truncated": True})


def test_tokenizer_table(tmp_path):
    _, prober = _prober(tmp_path)
    rows = tokenizer_table(prober, [IM_END, THINK])
    assert rows[0]["parse_special"] == [1001]
    assert rows[0]["no_parse_special"] == _chars("<|im_end|>")
    assert rows[0]["as_text_after_space"] == _chars(" <|im_end|>")


def test_find_load_time_specials(tmp_path):
    special = {"<|im_start|>": 1000, "<|im_end|>": 1001, "</s>": 7}
    _, prober = _prober(tmp_path, special=special)
    # </s> is one token only with special parsing on: the server treats it as control.
    assert find_load_time_specials(prober, [(7, "</s>"), (9, "<div>")]) == [7]
