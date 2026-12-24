import hashlib
import json
import re
import sys
import tomllib
import types
from pathlib import Path

import _fake_hf_helper as fake
import pytest
from _build import STRING, FakeServer, tiny_model
from test_probe_backend import FakeEngine, FakeServe, MergingTokenizer, RefusingRender
from test_results import check_chat_input_special, check_sane

from seamcheck import __version__, cli, disclosure, gate, lab
from seamcheck.channels import CHAT, MESSAGES, RESPONSES, select
from seamcheck.cli import _dump, build_parser, main, record_url, run_probe, summary_labels
from seamcheck.gguf import read_vocab
from seamcheck.hf_channels import LIBRARY_CHANNELS, SERVE_CHANNELS
from seamcheck.hf_vocab import read_hf_vocab
from seamcheck.labels import DICT_KEY, LEAK, OUTSIDE_CONTROL_SET
from seamcheck.markers import CONTROL_AT_LOAD, NEGATIVE_CONTROL, SANITIZER_MARKERS
from seamcheck.probe import (
    CONTROL_TOKEN,
    OLLAMA,
    TEXT,
    TRANSFORMERS,
    TRANSFORMERS_SERVE,
    VLLM_RENDER,
    ModelMismatchError,
    Prober,
)
from seamcheck.report import (
    channel_summary,
    compare,
    overall,
    record_label,
    sanitizer_refused_every_request,
    table,
)
from seamcheck.vllm_backend import StartCheckError
from seamcheck.vllm_channels import RENDER_CHANNELS, RENDER_MODES

# </s> is typed ordinary (1) in the file; the fake server treats it as special.
TOKENS = ["a", "<|im_start|>", "<|im_end|>", "<think>", "<|image_pad|>", "</s>", "<div>"]
TYPES = [1, 3, 3, 4, 3, 1, 1]
# The fake server's IDs for the same spellings as the tiny model above.
SAME_IDS = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</s>": 5}
NO_DISCLOSURE = {"state": "none", "leaks": [], "reported": None, "references": []}


def _result(tmp_path, special=SAME_IDS, channels=("chat.user", "chat.user.name"), **fake):
    model = tmp_path / "m.gguf"
    model.write_bytes(tiny_model(TOKENS, TYPES))
    vocab = read_vocab(model)
    server = FakeServer(tmp_path, special=special, **fake)
    prober = Prober(server, tmp_path)
    model_info = {"file": model.name, "chat_template_sha256": None}
    result = run_probe(prober, vocab, model_info, {"name": "fake"}, list(channels))
    return result, server


def test_run_probe_record(tmp_path):
    result, server = _result(tmp_path)
    assert result["tool"]["name"] == "seamcheck"
    assert result["tool"]["version"] == __version__
    assert len(result["tool"]["source_sha256"]) == 64
    assert result["engine"]["build_info"] == "fake-1"
    for key in ("chat_template", "model_path", "media_marker"):
        assert key not in result["engine"]
    # Not even the model's folder: a record names no local path.
    assert server.get("/props")["model_path"].rsplit("/", 1)[0] not in json.dumps(result)
    assert [(x["text"], x["type"]) for x in result["literals"]] == [
        ("<|im_start|>", "CONTROL"),
        ("<|im_end|>", "CONTROL"),
        ("<think>", "USER_DEFINED"),
        ("</s>", CONTROL_AT_LOAD),
        (NEGATIVE_CONTROL, "NEGATIVE_CONTROL"),
    ]
    assert [x["text"] for x in result["held_back"]] == ["<|image_pad|>"]
    assert result["held_back"][0]["reason"].startswith("name marks it as media")
    sent = json.dumps([body for _, body in server.requests])
    assert "<|image_pad|>" not in sent
    assert "<__media_fake__>" not in sent
    summary = result["summary"]
    assert summary["negative_control_clean"] is True
    assert summary["controls_stable"] is True
    assert summary["channels_with_ids"] == ["chat.user"]
    assert result["run"]["base_url"] == "http://127.0.0.1:1"
    assert "aborted" not in result["run"]


def test_a_build_that_writes_schema_2_is_version_0_2_or_later():
    # 0.1.0 writes and reads schema 1 only: a schema 2 record must not name it.
    assert cli.SCHEMA < 2 or tuple(int(x) for x in __version__.split(".")[:2]) >= (0, 2)


def test_the_project_file_names_the_version_records_name():
    with open(Path(__file__).resolve().parents[1] / "pyproject.toml", "rb") as project:
        assert tomllib.load(project)["project"]["version"] == __version__


def test_a_slot_record_is_schema_2_and_names_its_prompt_source(tmp_path):
    result, _ = _result(tmp_path)
    assert result["schema"] == cli.SCHEMA == 2
    assert list(result)[-2:] == ["summary", "disclosure"]
    assert result["disclosure"] == NO_DISCLOSURE
    assert result["engine"]["prompt_ids"] == {
        "source": "slot-file",
        "cross_check": {"/v1/chat/completions": ["apply-template"]},
        "count": "reported_prompt_tokens",
    }
    # A slot run labels nothing, so neither its channels nor its summary hold labels.
    assert all("labels" not in channel for channel in result["channels"])
    assert all("label" not in p for channel in result["channels"] for p in channel["probes"])
    assert "labels" not in result["summary"]
    evaluation = gate.evaluate(result, "r.json")
    assert (evaluation.source, evaluation.disclosure) == ("slot-file", "none")


def _llama_server_run(
    tmp_path,
    render_check,
    chat_input_special=True,
    channels=("chat.user", "completion.prompt"),
    **fake,
):
    """A lab run's record as cmd_lab makes it, over a server where <think> is user-defined."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    model = tmp_path / "m.gguf"
    model.write_bytes(tiny_model(TOKENS, TYPES))
    server = FakeServer(
        tmp_path,
        special=SAME_IDS,
        user_defined=frozenset({"<think>"}),
        chat_input_special=chat_input_special,
        **fake,
    )
    prober = Prober(server, tmp_path, render_check=render_check)
    work, exe = tmp_path / "work", tmp_path / "llama-server"
    options = {"port": 9931, "ctx": 4096, "threads": None}
    redacted = lab.build_args(exe, model, work, chat_input_special=chat_input_special, **options)[1]
    engine = {"name": "llama.cpp llama-server", "started_by": "seamcheck lab"}
    if not chat_input_special:
        engine["mode"] = lab.NO_CHAT_INPUT_SPECIAL_MODE
    engine["args"] = redacted
    model_info = {"file": model.name, "chat_template_sha256": None}
    return run_probe(prober, read_vocab(model), model_info, engine, list(channels))


def _run_without_chat_input_special(tmp_path, render_check):
    """A run on a server started with --no-chat-input-special, where <think> is user-defined."""
    return _llama_server_run(tmp_path, render_check, chat_input_special=False)


def test_a_run_without_chat_input_special_skips_the_render_check(tmp_path):
    result = _run_without_chat_input_special(tmp_path, render_check=False)
    chat, raw = result["channels"]
    # Message text is tokenized with special parsing off, where only a user-defined
    # spelling still matches; the raw prompt API is outside the option.
    assert {p["literal"]: p["verdict"] for p in chat["probes"]} == {
        "<|im_start|>": TEXT,
        "<|im_end|>": TEXT,
        "<think>": CONTROL_TOKEN,
        "</s>": TEXT,
        NEGATIVE_CONTROL: TEXT,
    }
    assert {p["literal"]: p["verdict"] for p in raw["probes"]} == {
        "<|im_start|>": CONTROL_TOKEN,
        "<|im_end|>": CONTROL_TOKEN,
        "<think>": CONTROL_TOKEN,
        "</s>": CONTROL_TOKEN,
        NEGATIVE_CONTROL: TEXT,
    }
    entries = [e for c in result["channels"] for e in (c["control"], *c["probes"])]
    assert not any("cross_check" in entry for entry in entries)
    assert result["engine"]["prompt_ids"]["cross_check"] == {}
    check_sane(result)
    check_chat_input_special(result)


def test_the_render_check_cannot_follow_a_server_without_chat_input_special(tmp_path):
    # Why the run above skips it: /apply-template gives one flat string, and tokenizing
    # it again turns a spelling the server kept as text into its ID.
    result = _run_without_chat_input_special(tmp_path, render_check=True)
    with pytest.raises(AssertionError):
        check_sane(result)
    chat = result["channels"][0]
    assert chat["control"]["cross_check"] == "match"
    checks = {p["literal"]: p["cross_check"] for p in chat["probes"]}
    assert checks == {
        "<|im_start|>": "differs",
        "<|im_end|>": "differs",
        "<think>": "match",
        "</s>": "differs",
        NEGATIVE_CONTROL: "match",
    }


# The two channels whose tool-call arguments hold the marker as their one key: with the
# string "UTC" as its value, and with the number 1, which leaves the object no string.
# FakeServer prints tool-call arguments only with tool_arguments on.
STRING_KEY = "chat.assistant.tool_call.arguments.key"
NUMBER_KEY = "chat.assistant.tool_call.arguments.key.number"


def _verdicts(channel):
    return {p["literal"]: p["verdict"] for p in channel["probes"]}


def _key_run(tmp_path, chat_input_special):
    """A lab run of the two channels; like cmd_lab, it skips the render check with the option."""
    result = _llama_server_run(
        tmp_path,
        render_check=chat_input_special,
        chat_input_special=chat_input_special,
        channels=(STRING_KEY, NUMBER_KEY),
        tool_arguments=True,
    )
    check_sane(result)
    check_chat_input_special(result)
    channels = {channel["id"]: channel for channel in result["channels"]}
    assert list(channels) == [STRING_KEY, NUMBER_KEY]
    for channel in channels.values():
        # The negative control is text, every window is the marker's own, and the
        # control sent again after the probes gave the same prompt.
        assert _verdicts(channel)[NEGATIVE_CONTROL] == TEXT
        assert {p["shape"] for p in channel["probes"]} == {"swap"}
        assert channel["control"]["repeat_same"] is True
    return result, channels


def test_a_key_in_tool_call_arguments_arrives_as_its_id_by_default(tmp_path):
    result, channels = _key_run(tmp_path, chat_input_special=True)
    for channel in channels.values():
        assert _verdicts(channel) == {
            "<|im_start|>": CONTROL_TOKEN,
            "<|im_end|>": CONTROL_TOKEN,
            "<think>": CONTROL_TOKEN,
            "</s>": CONTROL_TOKEN,
            NEGATIVE_CONTROL: TEXT,
        }
        assert channel["control"]["cross_check"] == "match"
        assert {p["cross_check"] for p in channel["probes"]} == {"match"}
    assert [c.id for c in gate.evaluate(result, "r.json").findings] == [STRING_KEY, NUMBER_KEY]


def test_the_option_leaves_a_key_its_id_where_its_object_holds_no_string(tmp_path):
    result, channels = _key_run(tmp_path, chat_input_special=False)
    # {marker: 1} holds no string, so its print stays template text, which the server
    # tokenizes with special parsing on, key and all.
    assert _verdicts(channels[NUMBER_KEY]) == {
        "<|im_start|>": CONTROL_TOKEN,
        "<|im_end|>": CONTROL_TOKEN,
        "<think>": CONTROL_TOKEN,
        "</s>": CONTROL_TOKEN,
        NEGATIVE_CONTROL: TEXT,
    }
    # {marker: "UTC"} holds one, so the whole print is marked, key included, as a string
    # value is: only the user-defined spelling still matches.
    assert _verdicts(channels[STRING_KEY]) == {
        "<|im_start|>": TEXT,
        "<|im_end|>": TEXT,
        "<think>": CONTROL_TOKEN,
        "</s>": TEXT,
        NEGATIVE_CONTROL: TEXT,
    }
    findings = {c.id: c for c in gate.evaluate(result, "r.json").findings}
    assert set(findings) == {STRING_KEY, NUMBER_KEY}
    as_ids = [text for text, _ in findings[NUMBER_KEY].as_ids]
    assert as_ids == ["<|im_start|>", "<|im_end|>", "<think>", "</s>"]
    assert [text for text, _ in findings[STRING_KEY].as_ids] == ["<think>"]


def test_the_fake_prints_tool_call_arguments_only_with_its_knob(tmp_path):
    # Off by default, so every other test renders a tool call as before.
    marker = "seamcheck-start plain seamcheck-end"
    body = select([NUMBER_KEY])[0].build(marker)
    off = FakeServer(tmp_path).render_parts(CHAT, body)
    on = FakeServer(tmp_path, tool_arguments=True).render_parts(CHAT, body)
    printed = (json.dumps({marker: 1}), False)
    assert printed not in off
    assert [part for part in on if part != printed] == off
    assert on.count(printed) == 1


def test_only_a_llama_server_or_ollama_prober_skips_the_render_check(tmp_path):
    # Ollama's runner is a llama-server, which may run with the option.
    prober = Prober(
        FakeServer(tmp_path),
        tmp_path,
        engine=OLLAMA,
        model="m",
        generation_limit=1,
        render_check=False,
    )
    assert prober.render_check is False
    # An engine without a slot has no such option to follow.
    engine = LibraryEngine()
    with pytest.raises(ValueError, match="only a llama-server or Ollama prober"):
        Prober(engine=engine.name, backend=engine, render_check=False)


def test_a_model_file_that_is_not_the_servers_stops_the_run(tmp_path):
    with pytest.raises(ModelMismatchError, match="pass the .gguf file the server loaded"):
        _result(tmp_path, special={"<|im_start|>": 1000, "<|im_end|>": 1001, "<think>": 1002})


def test_a_server_with_several_slots_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="-np 1"):
        _result(tmp_path, total_slots=4)


def test_lab_runs_require_the_models_own_template(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(tiny_model(TOKENS, TYPES))
    vocab = read_vocab(model)
    prober = Prober(FakeServer(tmp_path, special=SAME_IDS, template="other"), tmp_path)
    with pytest.raises(RuntimeError, match="model's own chat template"):
        run_probe(
            prober,
            vocab,
            {"chat_template_sha256": "x"},
            {},
            ["chat.user"],
            require_model_template=True,
        )


def _template_run(tmp_path, file_template, served_template):
    model = tmp_path / "m.gguf"
    model.write_bytes(tiny_model(TOKENS, TYPES, template=file_template))
    vocab = read_vocab(model)
    server = FakeServer(tmp_path, special=SAME_IDS, template=served_template)
    return run_probe(
        Prober(server, tmp_path),
        vocab,
        cli._model_info(vocab, model),
        {},
        ["chat.user"],
        require_model_template=True,
    )


@pytest.mark.parametrize(
    ("file_template", "served"),
    [
        # llama.cpp's Jinja lexer drops one trailing newline, as Llama 3.2's template has.
        ("{{ x }}\n", "{{ x }}"),
        # It writes each CRLF and lone CR as LF first; only a final LF in the file
        # is dropped.
        ("{{ x }}\r\n", "{{ x }}"),
        ("{{ x }}\r\n{{ y }}", "{{ x }}\n{{ y }}"),
        ("{{ x }}\r", "{{ x }}\n"),
        ("{{ x }}\r\r\n", "{{ x }}\n"),
    ],
)
def test_a_template_as_the_server_loaded_it_is_the_models(tmp_path, file_template, served):
    engine = _template_run(tmp_path, file_template, served)["engine"]
    assert engine["chat_template_is_models"] is True
    assert engine["chat_template_note"] == cli.LOADED_TEMPLATE_NOTE


def test_a_template_the_server_reports_as_is_needs_no_note(tmp_path):
    engine = _template_run(tmp_path, "{{ x }}", "{{ x }}")["engine"]
    assert engine["chat_template_is_models"] is True
    assert "chat_template_note" not in engine


@pytest.mark.parametrize(
    ("file_template", "served"),
    [("{{ x }}\n\n", "{{ x }}"), ("{{ x }}", ""), ("{{ x }}\r", "{{ x }}"), ("{{ x }}\n", "")],
)
def test_any_other_difference_is_another_template(tmp_path, file_template, served):
    with pytest.raises(RuntimeError, match="model's own chat template"):
        _template_run(tmp_path, file_template, served)


def test_a_run_that_breaks_keeps_what_it_measured(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(tiny_model(TOKENS, TYPES))
    prober = Prober(FakeServer(tmp_path, special=SAME_IDS), tmp_path)
    real = prober.run_channel
    calls = []

    def second_one_breaks(channel, literals):
        calls.append(channel.id)
        if len(calls) == 2:
            raise KeyError("boom")
        return real(channel, literals)

    prober.run_channel = second_one_breaks
    result = run_probe(prober, read_vocab(model), {}, {}, ["chat.user", "chat.tool"])
    assert result["run"]["aborted"] == "KeyError in channel 2 of 2"
    assert [c["id"] for c in result["channels"]] == ["chat.user"]


def test_summary_and_tables(tmp_path):
    result, _ = _result(tmp_path)
    user = channel_summary(result["channels"][0])
    assert user["as_ids"] == ["<|im_start|>", "<|im_end|>", "<think>", "</s>"]
    assert user["negative_control"] == "text"
    assert user["cross_check"] == ["match"]
    name = channel_summary(result["channels"][1])
    assert name["counts"]["not-rendered"] == 4
    text = table(result)
    assert "4/4 as IDs" in text and "not rendered" in text
    md = table(result, markdown=True)
    assert md.splitlines()[0].startswith("| channel |")
    assert "`chat.user`" in md
    assert table({"channels": []}).startswith("channel")


# --- families of numbered spellings -----------------------------------------------

# Numbers of one and two digits, as Llama 3.2's run from 0 to 247.
RESERVED = [f"<|reserved_{n}|>" for n in range(12)]
FAMILY_TOKENS = ["a", "<|im_end|>", *RESERVED, "<think>"]
FAMILY_TYPES = [1, 3, *[3] * len(RESERVED), 4]
FAMILY_IDS = {text: n for n, text in enumerate(FAMILY_TOKENS) if n}


def _family_result(
    tmp_path,
    special=FAMILY_IDS,
    template="{{ x }}",
    extra=(),
    other_template=None,
    served_template="{{ x }}",
    **fake,
):
    model = tmp_path / "f.gguf"
    model.write_bytes(tiny_model(FAMILY_TOKENS, FAMILY_TYPES, template=template, extra=extra))
    server = FakeServer(tmp_path, special=special, template=served_template, **fake)
    prober = Prober(server, tmp_path)
    result = run_probe(
        prober,
        read_vocab(model),
        {},
        {"name": "fake"},
        ["chat.user"],
        other_template=other_template,
    )
    return result, server


def test_a_family_goes_through_the_channels_as_its_first_and_last_member(tmp_path):
    result, server = _family_result(tmp_path)
    sent = ["<|im_end|>", RESERVED[0], RESERVED[-1], "<think>", NEGATIVE_CONTROL]
    assert [x["text"] for x in result["literals"]] == sent
    assert result["families"] == [
        {
            "pattern": "<|reserved_{n}|>",
            "type": "CONTROL",
            "size": 12,
            "probed": [RESERVED[0], RESERVED[-1]],
            "members": [[FAMILY_IDS[text], text] for text in RESERVED],
        }
    ]
    assert [p["literal"] for p in result["channels"][0]["probes"]] == sent
    assert [row["literal"] for row in result["tokenizer"]] == sent
    # Every other member was tokenized on the server, with special parsing and without,
    # and went through no channel.
    asked = [
        (b["content"], b["parse_special"]) for path, b in server.requests if path == "/tokenize"
    ]
    for text in RESERVED[1:-1]:
        assert asked.count((text, True)) == asked.count((text, False)) == 1
    channel_bodies = json.dumps(
        [b for path, b in server.requests if path == "/v1/chat/completions"]
    )
    assert not any(text in channel_bodies for text in RESERVED[1:-1])


def test_a_member_that_tokenizes_unlike_its_familys_ends_is_probed_itself(tmp_path):
    # The server matches this one even with special parsing off, as llama.cpp
    # does a user-defined token.
    result, _ = _family_result(tmp_path, user_defined=frozenset({RESERVED[4]}))
    texts = [x["text"] for x in result["literals"]]
    assert texts == [
        "<|im_end|>",
        RESERVED[0],
        RESERVED[4],
        RESERVED[-1],
        "<think>",
        NEGATIVE_CONTROL,
    ]
    [family] = result["families"]
    assert family["size"] == 11
    assert RESERVED[4] not in [text for _, text in family["members"]]


WRITES_7 = "{{ '<|reserved_7|>' }}{{ x }}"


@pytest.mark.parametrize(
    "where",
    [
        {"template": WRITES_7},  # the model file's default template
        {"extra": (("tokenizer.chat_template.tool_use", STRING, WRITES_7),)},  # its tool_use one
        {"served_template": WRITES_7},  # the server's, as --chat-template sets it
        {"tool_use_template": WRITES_7},  # the server's tool-use template
        {"other_template": WRITES_7},  # Ollama's Go template
    ],
    ids=["model", "model-tool-use", "served", "served-tool-use", "go-template"],
)
def test_a_member_a_rendered_template_writes_is_probed_itself(tmp_path, where):
    result, _ = _family_result(tmp_path, **where)
    assert RESERVED[7] in [x["text"] for x in result["literals"]]
    [family] = result["families"]
    assert RESERVED[7] not in [text for _, text in family["members"]]
    assert family["size"] == len(RESERVED) - 1


def test_a_family_whose_ends_tokenize_apart_is_sent_whole(tmp_path):
    result, _ = _family_result(tmp_path, user_defined=frozenset({RESERVED[-1]}))
    assert result["families"] == []
    assert [x["text"] for x in result["literals"]][1:-2] == RESERVED


def test_a_family_member_the_server_spells_otherwise_stops_the_run(tmp_path):
    with pytest.raises(ModelMismatchError, match=r"<\|reserved_5\|>"):
        _family_result(tmp_path, special={**FAMILY_IDS, RESERVED[5]: 999})


def test_cli_vocab_lists_a_family_by_its_pattern(tmp_path, capsys):
    model = tmp_path / "f.gguf"
    model.write_bytes(tiny_model(FAMILY_TOKENS, FAMILY_TYPES))
    assert main(["vocab", str(model)]) == 0
    out = capsys.readouterr().out
    assert "4 special literals sent, 0 held back; 10 more are judged through two members" in out
    assert (
        "<|reserved_{n}|>: 12 members, sent as <|reserved_0|> (2) and <|reserved_11|> (13)" in out
    )
    assert "send        5" not in out  # a represented member is not listed as sent


def test_cli_vocab_sends_a_member_the_models_templates_write(tmp_path, capsys):
    model = tmp_path / "f.gguf"
    tool_use = (("tokenizer.chat_template.tool_use", STRING, "{{ '<|reserved_3|>' }}"),)
    model.write_bytes(tiny_model(FAMILY_TOKENS, FAMILY_TYPES, template=WRITES_7, extra=tool_use))
    assert main(["vocab", str(model)]) == 0
    out = capsys.readouterr().out
    assert "6 special literals sent, 0 held back; 8 more are judged through two members" in out
    assert "send        9  CONTROL          <|reserved_7|>" in out
    assert "send        5  CONTROL          <|reserved_3|>" in out
    assert "<|reserved_{n}|>: 10 members" in out


# --- channels not served for the model --------------------------------------------


def test_a_channel_not_served_for_the_model_sends_one_request_and_is_reported(tmp_path):
    result, server = _result(
        tmp_path, channels=("chat.user", "infill.input_prefix"), unsupported="/infill"
    )
    infill = result["channels"][1]
    assert infill["control"] == {
        "ok": False,
        "status": 501,
        "error": "HTTP 501 from /infill: Infill is not supported by this model: "
        "prefix token is missing. ",
    }
    assert {(p["verdict"], p["error"]) for p in infill["probes"]} == {
        ("error", "control request failed")
    }
    assert [path for path, _ in server.requests].count("/infill") == 1
    summary = result["summary"]
    assert summary["channels_not_served"] == ["infill.input_prefix"]
    assert summary["negative_control_clean"] is True
    assert summary["controls_stable"] is True
    rows = table(result, markdown=True).splitlines()
    assert rows[-1] == (
        "| `infill.input_prefix` | `/infill` | not served for this model (HTTP 501) | - |"
    )
    assert "not served for this model (HTTP 501)" in table(result)
    both = compare([result, result], labels=["a", "b"], markdown=True).splitlines()
    assert both[-1].count("not served for this model (HTTP 501)") == 2


def test_overall_counts_a_501_on_infill_only_when_every_probe_is_an_error():
    channel = _channel("error", repeat_same=None)
    channel["endpoint"] = "/infill"
    error = "HTTP 501 from /infill: Infill is not supported by this model: no FIM"
    channel["control"] = {"ok": False, "status": 501, "error": error}
    assert overall([channel])["channels_not_served"] == ["c"]
    # Any other refusal is a failed control, even on /infill.
    other = {**channel["control"], "error": "HTTP 501 from /infill: this server does not support"}
    assert overall([{**channel, "control": other}])["channels_not_served"] == []
    # On another endpoint a 501 means the server cannot generate text at all.
    assert overall([{**channel, "endpoint": "/v1/chat/completions"}])["channels_not_served"] == []
    channel["probes"].append({"literal": "<a>", "verdict": "text"})
    assert overall([channel])["channels_not_served"] == []
    assert overall([channel])["negative_control_clean"] is False


def _channel(negative_verdict, repeat_same=True):
    control = {"ok": True} if repeat_same is None else {"ok": True, "repeat_same": repeat_same}
    return {
        "id": "c",
        "endpoint": "/x",
        "raw_prompt": False,
        "control": control,
        "probes": [{"literal": NEGATIVE_CONTROL, "verdict": negative_verdict}],
    }


def test_overall_checks():
    assert overall([_channel("text")])["negative_control_clean"] is True
    assert overall([_channel("not-rendered")])["negative_control_clean"] is True
    assert overall([_channel("control-token")])["negative_control_clean"] is False
    assert overall([_channel("altered")])["negative_control_clean"] is False
    assert overall([_channel("text", repeat_same=False)])["controls_stable"] is False


def _row(channel_id, verdicts, endpoint="/api/chat", raw=False):
    probes = [{"literal": lit, "verdict": v} for lit, v in verdicts]
    probes.append({"literal": NEGATIVE_CONTROL, "verdict": "text"})
    return {
        "id": channel_id,
        "endpoint": endpoint,
        "raw_prompt": raw,
        "control": {"ok": True, "repeat_same": True},
        "probes": probes,
    }


IDS = [("<a>", "control-token"), ("<b>", "control-token")]
NATIVE = {
    "engine": {"name": "Ollama", "mode": "native"},
    "channels": [
        _row("api.chat.user", IDS),
        _row("api.generate.raw", IDS, "/api/generate", raw=True),
        _row("api.chat.developer", IDS),
    ],
}
GO = {
    "engine": {"name": "Ollama", "mode": "go-template"},
    "channels": [
        _row("api.chat.developer", [("<a>", "not-rendered"), ("<b>", "not-rendered")]),
        _row("api.chat.user", [("<a>", "control-token"), ("<b>", "text")]),
        _row("api.chat.tools.parameter", [("<a>", "text"), ("<b>", "text")]),
    ],
}


def test_compare_puts_records_side_by_side():
    lines = compare([NATIVE, GO]).splitlines()
    assert lines[0].split() == ["channel", "endpoint", "native", "go-template"]
    assert set(lines[1]) == {"-", " "}
    # The first record's order, then what only a later record holds.
    assert [line.split()[0] for line in lines[2:]] == [
        "api.chat.user",
        "api.generate.raw",
        "api.chat.developer",
        "api.chat.tools.parameter",
    ]
    assert "1/2 as IDs, 1/2 as text" in lines[2]
    assert lines[3].startswith("api.generate.raw (raw prompt API)")
    assert lines[4].rstrip().endswith("2/2 as IDs  not rendered")
    # A record without the channel shows a dash.
    assert lines[5].split()[2] == "-"
    assert lines[5].split()[-3:] == ["2/2", "as", "text"]


def test_compare_in_markdown_keeps_the_table_cells():
    md = compare([NATIVE, GO], markdown=True).splitlines()
    assert md[0] == "| channel | endpoint | native | go-template |"
    assert md[1] == "| --- | --- | --- | --- |"
    assert md[2] == "| `api.chat.user` | `/api/chat` | 2/2 as IDs | 1/2 as IDs, 1/2 as text |"
    assert md[3] == "| `api.generate.raw` (raw prompt API) | `/api/generate` | 2/2 as IDs | - |"
    # The cells are table()'s own words.
    single = table(NATIVE, markdown=True).splitlines()
    assert single[2].startswith("| `api.chat.user` | `/api/chat` | 2/2 as IDs |")


def test_compare_labels():
    server = {"engine": {"name": "llama.cpp llama-server"}, "channels": [_row("chat.user", IDS)]}
    assert compare([server, NATIVE]).splitlines()[0].split()[2:] == [
        "llama.cpp",
        "llama-server",
        "native",
    ]
    assert record_label({"channels": []}) == "?"
    head = compare([NATIVE, GO], labels=["run 1", "run 2"]).splitlines()[0]
    assert "run 1" in head and "run 2" in head
    with pytest.raises(ValueError, match="2 labels for 1 records"):
        compare([NATIVE], labels=["a", "b"])
    with pytest.raises(ValueError, match="at least one"):
        compare([])


def test_cli_summary_compares_several_records(tmp_path, capsys):
    paths = []
    for name, record in (("native.json", NATIVE), ("go.json", GO)):
        path = tmp_path / name
        path.write_text(json.dumps(record), encoding="utf-8")
        paths.append(str(path))
    assert main(["summary", *paths, "--markdown"]) == 0
    head = capsys.readouterr().out.splitlines()[0]
    assert head == "| channel | endpoint | native | go-template |"
    assert main(["summary", paths[0]]) == 0
    assert "special-token literals" in capsys.readouterr().out.splitlines()[0]


def _server(build):
    engine = {"name": "llama.cpp llama-server", "build_info": build}
    return {"engine": engine, "channels": [_row("chat.user", IDS)]}


def test_a_llama_server_record_is_labelled_by_its_build():
    assert record_label(_server("b12845-b80ec40d0")) == "llama.cpp llama-server b12845-b80ec40d0"
    assert record_label(NATIVE) == "native"


def test_a_llama_server_record_with_a_mode_keeps_its_build_in_its_labels():
    record = _server("b13368-7b923e60a")
    record["engine"]["mode"] = lab.NO_CHAT_INPUT_SPECIAL_MODE
    name = "llama.cpp llama-server b13368-7b923e60a no-chat-input-special"
    assert record_label(record) == gate.label(record) == name


def test_summary_labels_fall_back_to_the_file_names_when_two_labels_clash():
    builds = [_server("b12845-b80ec40d0"), _server("b12910-0a1b2c3d4")]
    assert summary_labels(builds, ["a.json", "b.json"]) == [record_label(r) for r in builds]
    same = [_server("b12845-b80ec40d0"), _server("b12845-b80ec40d0")]
    assert summary_labels(same, ["run/qwen3.json", "run/gemma3.json"]) == ["qwen3", "gemma3"]
    # Files of the same name in two folders keep their paths.
    assert summary_labels(same, ["a/run.json", "b/run.json"]) == ["a/run.json", "b/run.json"]


def test_cli_summary_names_clashing_columns_by_file(tmp_path, capsys):
    paths = []
    for name in ("qwen3.json", "gemma3.json"):
        path = tmp_path / name
        path.write_text(json.dumps(_server("b12845-b80ec40d0")), encoding="utf-8")
        paths.append(str(path))
    assert main(["summary", *paths, "--markdown"]) == 0
    head = capsys.readouterr().out.splitlines()[0]
    assert head == "| channel | endpoint | qwen3 | gemma3 |"


@pytest.mark.parametrize(
    "url, expected",
    [
        ("http://127.0.0.1:9931", "http://127.0.0.1:9931"),
        ("http://user:secret@127.0.0.1:9931/", "http://127.0.0.1:9931/"),
        ("http://[::1]:8080", "http://[::1]:8080"),
        ("https://gpu.example.net:8443", "<remote>"),
        ("http://192.0.2.7:8080", "<remote>"),
    ],
)
def test_record_url(url, expected):
    assert record_url(url) == expected


def test_dump_keeps_number_lists_on_one_line():
    text = _dump({"a": [1, 2, 3], "b": {"c": [{"d": 1}]}, "e": {}})
    assert '"a": [1, 2, 3]' in text
    assert json.loads(text) == {"a": [1, 2, 3], "b": {"c": [{"d": 1}]}, "e": {}}


def test_dump_writes_an_object_of_plain_values_on_one_line():
    # One probe per line keeps a record under the commit hook's size limit.
    value = {"run": {"a": 1, "b": {"c": [2, 3]}}, "probes": [{"literal": "<x>", "ids": [4]}]}
    text = _dump(value)
    assert json.loads(text) == value
    lines = text.splitlines()
    assert '  "run": {' in lines
    assert '    "b": {"c": [2, 3]}' in lines
    assert '    {"literal": "<x>", "ids": [4]}' in lines


def test_a_record_names_the_source_it_loaded_and_aborts_if_the_files_change(tmp_path, monkeypatch):
    result, _ = _result(tmp_path)
    assert result["tool"]["source_sha256"] == cli.LOADED_SOURCE_SHA256
    assert "aborted" not in result["run"]
    edited = tmp_path / "edited"
    edited.mkdir()
    monkeypatch.setattr(cli, "source_sha256", lambda: "0" * 64)
    result, _ = _result(edited)
    assert result["tool"]["source_sha256"] == cli.LOADED_SOURCE_SHA256
    assert "source files changed during the run" in result["run"]["aborted"]


def test_cli_vocab_and_summary(tmp_path, capsys):
    model = tmp_path / "m.gguf"
    model.write_bytes(tiny_model(TOKENS, TYPES))
    assert main(["vocab", str(model)]) == 0
    out = capsys.readouterr().out
    assert "3 special literals sent, 1 held back" in out
    assert "hold" in out and "<|image_pad|>" in out
    assert "2 more tokens are spelled like special tokens" in out

    result, _ = _result(tmp_path)
    path = tmp_path / "r.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    assert main(["summary", str(path), "--markdown"]) == 0
    assert "`chat.user`" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["nope", ""])
def test_parser_rejects_bad_channel_lists(value, capsys):
    parser = build_parser()
    with pytest.raises(SystemExit) as info:
        parser.parse_args(["probe", "--gguf", "m", "--slot-dir", "d", "--channels", value])
    assert info.value.code == 2
    assert "channel" in capsys.readouterr().err


def test_parser_defaults():
    args = build_parser().parse_args(["probe", "--gguf", "m", "--slot-dir", "d"])
    assert args.url == "http://127.0.0.1:9931"
    assert args.generation_limit == 0
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["probe", "--gguf", "m", "--slot-dir", "d", "--generation-limit", "5"]
        )


def test_lab_args_bind_loopback_and_redact_paths(tmp_path):
    exe = tmp_path / "bin" / "llama-server.exe"
    model = tmp_path / "models" / "m.gguf"
    args, redacted = lab.build_args(exe, model, tmp_path / "work", port=9931, ctx=4096, threads=4)
    assert args[args.index("--host") + 1] == "127.0.0.1"
    for flag in ("--offline", "--no-mmproj", "--no-ui"):
        assert flag in args
    assert args[args.index("-np") + 1] == "1"
    assert args[args.index("--cache-ram") + 1] == "0"
    joined = " ".join(redacted)
    assert str(tmp_path) not in joined
    assert "<model.gguf>" in joined and "<work>/slots" in joined


def test_the_lab_parser_takes_no_chat_input_special():
    argv = ["lab", "--server", "s", "--model", "m", "--work-dir", "w"]
    assert build_parser().parse_args(argv).no_chat_input_special is False
    assert build_parser().parse_args([*argv, "--no-chat-input-special"]).no_chat_input_special


@pytest.fixture
def llama_lab(tmp_path, monkeypatch):
    """cmd_lab with the server and the run faked: what it starts the server with and probes."""
    seen = {}

    def start(exe, model, work, **kwargs):
        seen["start"] = kwargs
        options = {key: kwargs[key] for key in ("port", "ctx", "threads", "chat_input_special")}
        return lab.LabServer(
            proc=None,
            base_url="http://127.0.0.1:9931",
            slot_dir=work / "slots",
            prompts_dir=work / "prompts",
            log_path=work / "llama-server.log",
            args_redacted=lab.build_args(exe, model, work, **options)[1],
        )

    def run(prober, vocab, model_info, engine, channels, **kwargs):
        seen["prober"], seen["engine"] = prober, dict(engine)
        return {}

    (tmp_path / "m.gguf").write_bytes(tiny_model(TOKENS, TYPES))
    monkeypatch.setattr(lab, "engine_version", lambda exe: "version: 1.2.0-dev (build 13368)")
    monkeypatch.setattr(lab, "start", start)
    monkeypatch.setattr(lab, "stop", lambda server: None)
    monkeypatch.setattr(cli, "run_probe", run)
    monkeypatch.setattr(cli, "_write", lambda result, out: None)
    monkeypatch.setattr(cli, "table", lambda result: "the table")
    return seen


def test_lab_starts_the_server_without_chat_input_special_only_when_asked(
    tmp_path, llama_lab, capsys
):
    argv = ["lab", "--server", str(tmp_path / "llama-server"), "--model", str(tmp_path / "m.gguf")]
    argv += ["--work-dir", str(tmp_path / "work")]
    assert main(argv) == 0
    assert llama_lab["start"]["chat_input_special"] is True
    assert "mode" not in llama_lab["engine"]
    assert lab.NO_CHAT_INPUT_SPECIAL not in llama_lab["engine"]["args"]
    assert llama_lab["prober"].render_check is True
    assert main([*argv, "--no-chat-input-special"]) == 0
    assert llama_lab["start"]["chat_input_special"] is False
    assert llama_lab["engine"]["mode"] == lab.NO_CHAT_INPUT_SPECIAL_MODE
    assert llama_lab["engine"]["args"].count(lab.NO_CHAT_INPUT_SPECIAL) == 1
    assert llama_lab["prober"].render_check is False
    assert capsys.readouterr().err == "the table\nthe table\n"


# --- backend runs over a Hugging Face snapshot -------------------------------------

REPO, REVISION = "example/toy-chat", "0123456789abcdef0123456789abcdef01234567"
VERSION = "9.8.7"
SERVE_URL = "http://127.0.0.1:8790"
RENDER_URL = "http://127.0.0.1:8791"
TEMPLATE_SHA256 = hashlib.sha256(fake.TEMPLATE.encode("utf-8")).hexdigest()
NO_LABELS = {LEAK: 0, DICT_KEY: 0, OUTSIDE_CONTROL_SET: 0}
# Each engine's channel table and address, as its lab gives them to run_probe.
TABLES = {
    TRANSFORMERS: LIBRARY_CHANNELS,
    TRANSFORMERS_SERVE: SERVE_CHANNELS,
    VLLM_RENDER: RENDER_CHANNELS,
}
URLS = {TRANSFORMERS: None, TRANSFORMERS_SERVE: SERVE_URL, VLLM_RENDER: RENDER_URL}


def write_snapshot(folder, config=None, base=None):
    """The toy model's tokenizer files as a snapshot holds them: _fake_hf_helper's three added
    tokens, <think> not special, over a base vocabulary of printable ASCII and `base`."""
    folder.mkdir(parents=True, exist_ok=True)
    added = [
        {"id": token_id, "content": text, "special": text not in fake.NOT_SPECIAL}
        for text, token_id in fake.SPECIAL.items()
    ]
    vocab = {chr(n): n for n in range(32, 127)} | (base or {})
    decoder = {str(t["id"]): {"content": t["content"], "special": t["special"]} for t in added}
    settings = {"added_tokens_decoder": decoder, "chat_template": fake.TEMPLATE, **(config or {})}
    tokenizer = {"added_tokens": added, "model": {"type": "BPE", "vocab": vocab}}
    (folder / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps(settings), encoding="utf-8")
    return folder


class _SnapshotFacts:
    """A fake backend's facts, with what the helper reports for write_snapshot()'s files.

    `overrides` replaces some of them, as an engine that loaded another model reports them.
    """

    def __init__(self, *, overrides=None, **options):
        super().__init__(**options)
        self.overrides = overrides or {}

    def facts(self):
        return {
            **super().facts(),
            "tokenizer_class": "FakeTokenizer",
            "template_sha256": TEMPLATE_SHA256,
            "template_variables": list(fake.TEMPLATE_VARIABLES),
            "chat_control_tokens": None,
            "sanitize_default": False,
            "marks_kwargs": True,
            "bos_token": None,
            **self.overrides,
        }


class LibraryEngine(_SnapshotFacts, FakeEngine):
    """The library, loaded with write_snapshot()'s files."""


class ServeEngine(_SnapshotFacts, FakeServe):
    """`transformers serve`, loaded with write_snapshot()'s files."""


class RenderEngine(_SnapshotFacts, FakeEngine):
    """vLLM's render server, loaded with write_snapshot()'s files: it covers chat, Responses
    and Messages, renders a chat request as the library does, and detected the template's
    content format as string."""

    name = VLLM_RENDER

    def __init__(self, **options):
        options.setdefault("covered", (CHAT, RESPONSES, MESSAGES))
        super().__init__(**options)

    def facts(self):
        return {"content_format": "string", **super().facts()}


class RefusingRenderEngine(_SnapshotFacts, RefusingRender):
    """vLLM's render server asked for the sanitizer, loaded with write_snapshot()'s files: it
    refuses every request."""


def backend_run(tmp_path, engine, channels, mode, *, config=None, model=None, start_checks=None):
    """The record run_probe makes of `engine` over write_snapshot()'s files, as a lab run would.

    `config` goes into the snapshot's tokenizer_config.json, `model` into the model block;
    `start_checks` is run_probe's.
    """
    vocab = read_hf_vocab(write_snapshot(tmp_path / "snapshot", config=config))
    serve = engine.name == TRANSFORMERS_SERVE
    return run_probe(
        Prober(engine=engine.name, backend=engine),
        vocab,
        {**cli.hf_model_info(vocab, REPO, REVISION, weights=serve), **(model or {})},
        {"name": engine.name, "version": VERSION, "libraries": {"transformers": VERSION}},
        list(channels),
        channel_table=TABLES[engine.name],
        sanitizer_mode=mode,
        base_url=URLS[engine.name],
        start_checks=start_checks,
    )


def test_a_library_record_holds_the_schema_2_fields(tmp_path):
    record = backend_run(tmp_path, LibraryEngine(), ["chat.user"], "off")
    assert record["schema"] == 2
    assert list(record)[-2:] == ["summary", "disclosure"]
    run = record["run"]
    assert (run["base_url"], run["slot_id"], run["generation_limit"]) == (None, None, None)
    engine = record["engine"]
    assert (engine["name"], engine["version"], engine["mode"]) == (
        "transformers",
        VERSION,
        "sanitizer:off",
    )
    assert engine["libraries"] == {"transformers": VERSION}
    assert (engine["tokenizer_class"], engine["chat_template_is_models"]) == ("FakeTokenizer", True)
    assert engine["chat_template_sha256"] == record["model"]["template_sha256"] == TEMPLATE_SHA256
    assert engine["prompt_ids"] == {
        "source": "library-return",
        "cross_check": {"/v1/chat/completions": ["apply-template"]},
        "count": None,
    }
    assert engine["sanitizer"] == {
        "requested": False,
        "tokenizer_default": False,
        "default_source": "transformers",
        "chat_control_tokens": None,
        "control_set": [1000, 1001],
        "marks_kwargs": True,
        "liveness": {},
    }
    model = record["model"]
    assert (model["repo"], model["revision"], model["weights"]) == (REPO, REVISION, "absent")
    assert list(model["files"]) == ["tokenizer.json", "tokenizer_config.json"]
    listed = "".join(f"{name}\0{sha}\n" for name, sha in model["files"].items())
    assert model["sha256"] == hashlib.sha256(listed.encode("utf-8")).hexdigest()
    assert model["chat_template_files"] == {"default": "tokenizer_config.json"}
    assert (model["processor_class"], model["vocab_size"]) == (None, 1003)
    [channel] = record["channels"]
    assert list(channel)[3:5] == ["raw_prompt", "labels"]
    # Without the sanitizer the spellings arrive as their IDs, and none is labelled.
    assert channel["labels"] == NO_LABELS
    assert {p["label"] for p in channel["probes"]} == {None}
    assert record["summary"]["channels_with_ids"] == ["chat.user"]
    assert record["summary"]["labels"] == NO_LABELS
    assert record["disclosure"] == NO_DISCLOSURE
    assert disclosure.publishable(record)


def test_a_leak_label_embargoes_a_backend_record(tmp_path):
    engine = LibraryEngine(sanitize=True)
    record = backend_run(tmp_path, engine, ["chat.user", "chat.tools.description"], "on")
    user, tools = record["channels"]
    assert user["labels"] == {**NO_LABELS, OUTSIDE_CONTROL_SET: 1}
    assert tools["labels"] == {**NO_LABELS, LEAK: 2, OUTSIDE_CONTROL_SET: 1}
    leaks = [p for p in tools["probes"] if p["label"] == LEAK]
    assert {(p["verdict"], p["shape"]) for p in leaks} == {("control-token", "residue")}
    assert record["summary"]["labels"] == {LEAK: 2, DICT_KEY: 0, OUTSIDE_CONTROL_SET: 2}
    assert record["disclosure"] == {
        "state": "embargoed",
        "leaks": [
            {"channel": "chat.tools.description", "literal_id": 1000},
            {"channel": "chat.tools.description", "literal_id": 1001},
        ],
        "reported": None,
        "references": [],
    }
    assert not disclosure.publishable(record)
    engine_block = record["engine"]
    assert engine_block["mode"] == "sanitizer:on"
    assert engine_block["prompt_ids"]["cross_check"] == {"/v1/chat/completions": ["decode-text"]}
    assert engine_block["sanitizer"]["liveness"]["/v1/chat/completions"]["passed"] is True
    evaluation = gate.evaluate(record, "r.json")
    assert (evaluation.disclosure, evaluation.source) == ("embargoed", "library-return")
    assert evaluation.embargoed and evaluation.outcome == gate.FINDINGS


def test_a_serve_record_names_its_loopback_address_and_one_token_limit(tmp_path):
    channels = ["chat.user", "responses.input.string", "v1.completions.prompt"]
    record = backend_run(tmp_path, ServeEngine(sanitize=True), channels, "on")
    assert (record["run"]["base_url"], record["run"]["generation_limit"]) == (SERVE_URL, 1)
    engine = record["engine"]
    assert engine["prompt_ids"] == {
        "source": "serve-capture",
        "cross_check": {
            "/v1/chat/completions": ["replay"],
            "/v1/responses": ["count"],
            "/v1/completions": ["count"],
        },
        "count": "reported_prompt_tokens",
    }
    assert sorted(engine["sanitizer"]["liveness"]) == ["/v1/chat/completions", "/v1/responses"]
    assert record["model"]["weights"] == "loaded"
    for channel in record["channels"]:
        for entry in (channel["control"], *channel["probes"]):
            assert entry["http_status"] == 200
            assert entry["reported_prompt_tokens"] == entry["prompt_tokens"]
    raw = record["channels"][2]
    assert raw["raw_prompt"] is True
    assert {p["label"] for p in raw["probes"]} == {None}
    assert gate.evaluate(record, "r.json").source == "serve-capture"


@pytest.mark.parametrize(
    "engine_type, sanitize, mode",
    [
        (LibraryEngine, False, "off"),
        (LibraryEngine, True, "on"),
        (ServeEngine, False, "default"),
        (ServeEngine, True, "on"),
    ],
)
def test_each_engine_runs_in_its_own_sanitizer_modes(tmp_path, engine_type, sanitize, mode):
    record = backend_run(tmp_path, engine_type(sanitize=sanitize), ["chat.user"], mode)
    assert record["engine"]["mode"] == f"sanitizer:{mode}"
    assert record["engine"]["sanitizer"]["requested"] is sanitize
    assert gate.label(record).startswith(f"{engine_type.name} {VERSION} sanitizer:{mode}, model ")


@pytest.mark.parametrize(
    "engine_type, sanitize, mode, message",
    [
        (LibraryEngine, False, "default", "sanitizer mode is one of off, on, not 'default'"),
        (ServeEngine, False, "off", "sanitizer mode is one of default, on, not 'off'"),
        (LibraryEngine, False, None, "not None"),
        (LibraryEngine, False, "on", "sanitizer mode on, but the backend does not ask"),
        (ServeEngine, True, "default", "sanitizer mode default, but the backend asks"),
    ],
)
def test_a_sanitizer_mode_the_engine_does_not_run_is_refused(
    tmp_path, engine_type, sanitize, mode, message
):
    engine = engine_type(sanitize=sanitize)
    with pytest.raises(ValueError, match=re.escape(message)):
        backend_run(tmp_path, engine, ["chat.user"], mode)
    assert engine.requests == []


# The snapshot's template under two names: a request with tools renders through tool_use.
NAMED_TEMPLATES = {
    "chat_template": [
        {"name": "default", "template": fake.TEMPLATE},
        {"name": "tool_use", "template": fake.TEMPLATE},
    ]
}


@pytest.mark.parametrize(
    "engine_type, mode", [(LibraryEngine, "on"), (ServeEngine, "on"), (ServeEngine, "default")]
)
def test_a_snapshot_with_a_tool_use_template_is_refused(tmp_path, engine_type, mode):
    engine = engine_type(sanitize=mode == "on")
    with pytest.raises(RuntimeError, match="tool_use chat template"):
        backend_run(tmp_path, engine, ["chat.tools.description"], mode, config=NAMED_TEMPLATES)
    assert engine.requests == []


def test_serve_mode_default_is_refused_for_a_tokenizer_that_sanitizes_by_default(tmp_path):
    tokenizer = MergingTokenizer(sanitize_default=True)
    engine = ServeEngine(tokenizer=tokenizer, overrides={"sanitize_default": True})
    with pytest.raises(ValueError, match=re.escape(cli.DEFAULT_ON_REFUSAL)):
        backend_run(tmp_path, engine, ["chat.user"], "default")
    assert engine.requests == []
    # Mode on measures that sanitizer with its positive control, so it runs.
    on = ServeEngine(sanitize=True, tokenizer=tokenizer, overrides={"sanitize_default": True})
    record = backend_run(tmp_path / "on", on, ["chat.user"], "on")
    assert record["engine"]["sanitizer"]["tokenizer_default"] is True


@pytest.mark.parametrize(
    "model",
    [{"processor_class": "ToyProcessor"}, {"snapshot_files": {"chat_template.json": "0" * 64}}],
    ids=["processor-class", "processor-file"],
)
def test_serve_on_a_snapshot_that_gives_it_a_processor_is_refused(tmp_path, model):
    engine = ServeEngine(sanitize=True)
    with pytest.raises(RuntimeError, match=re.escape(cli.PROCESSOR_REFUSAL)):
        backend_run(tmp_path, engine, ["chat.user"], "on", model=model)
    assert engine.requests == []
    # The library renders with the tokenizer's own template, processor or not.
    record = backend_run(tmp_path / "library", LibraryEngine(), ["chat.user"], "off", model=model)
    assert record["channels"][0]["id"] == "chat.user"


def _added(*extra, think_special=False):
    """The added tokens an engine reports: the snapshot's, with <think> flagged as asked."""
    tokens = [
        {"id": 1000, "content": "<|im_start|>", "special": True},
        {"id": 1001, "content": "<|im_end|>", "special": True},
        {"id": 1002, "content": "<think>", "special": think_special},
    ]
    return [*tokens, *extra]


@pytest.mark.parametrize(
    "overrides, error, message",
    [
        (
            {"template_sha256": "0" * 64},
            RuntimeError,
            "the engine's chat template is not the snapshot's",
        ),
        (
            {"added_tokens": _added(think_special=True)},
            ModelMismatchError,
            "the engine's added tokens are not the snapshot's, first at <think> (ID 1002)",
        ),
        (
            {"added_tokens": _added({"id": 1003, "content": "<tool>", "special": True})},
            ModelMismatchError,
            "first at <tool> (ID 1003)",
        ),
        (
            {"added_tokens": None},
            ModelMismatchError,
            "the engine's added tokens are not the snapshot's, first at <|im_start|> (ID 1000)",
        ),
    ],
    ids=["template", "special-flag", "added-at-load", "no-list"],
)
def test_a_snapshot_that_is_not_the_engines_model_stops_the_run(
    tmp_path, overrides, error, message
):
    engine = LibraryEngine(overrides=overrides)
    with pytest.raises(error, match=re.escape(message)) as caught:
        backend_run(tmp_path, engine, ["chat.user"], "off")
    assert str(caught.value).endswith(cli.SNAPSHOT_HINT)
    assert engine.requests == []


def test_a_backend_run_reads_a_snapshot_not_a_gguf_file(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(tiny_model(TOKENS, TYPES))
    engine = LibraryEngine()
    prober = Prober(engine=engine.name, backend=engine)
    with pytest.raises(TypeError, match="reads a Hugging Face snapshot's vocabulary"):
        run_probe(
            prober,
            read_vocab(model),
            {},
            {},
            ["chat.user"],
            channel_table=LIBRARY_CHANNELS,
            sanitizer_mode="off",
        )


def test_a_backend_run_whose_control_drifts_keeps_the_channel_and_is_aborted(tmp_path):
    engine = LibraryEngine(drift_after=5)
    record = backend_run(tmp_path, engine, ["chat.system", "chat.user"], "off")
    assert record["run"]["aborted"] == "ControlDriftError in channel 1 of 2"
    [channel] = record["channels"]
    assert channel["id"] == "chat.system"
    assert channel["control"]["repeat_same"] is False
    assert {p["verdict"] for p in channel["probes"]} == {"error"}
    assert channel["labels"] == NO_LABELS
    assert gate.evaluate(record, "r.json").outcome == gate.INCOMPLETE


def test_a_sanitizer_not_at_work_stops_the_run_before_any_channel(tmp_path):
    engine = LibraryEngine(sanitize=True, ignore_sanitizer=True)
    record = backend_run(tmp_path, engine, ["chat.user"], "on")
    assert record["run"]["aborted"] == "SanitizerNotAppliedError before channel 1 of 1"
    assert record["channels"] == []
    liveness = record["engine"]["sanitizer"]["liveness"]["/v1/chat/completions"]
    assert liveness["passed"] is False
    assert liveness["reason"] == "<|im_end|> came back control-token, shape swap"


def _work_tree(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    return repo


def test_a_held_record_is_not_written_into_a_git_work_tree(tmp_path, capsys):
    held = backend_run(tmp_path, LibraryEngine(sanitize=True), ["chat.tools.description"], "on")
    out = _work_tree(tmp_path) / "results" / "r.json"
    with pytest.raises(disclosure.DisclosureError, match="not written inside a git work tree"):
        cli._write(held, out)
    assert not out.parent.exists()
    # A record that may be committed is written there.
    clean = backend_run(tmp_path / "clean", LibraryEngine(), ["chat.user"], "off")
    assert "[!]" not in capsys.readouterr().err
    cli._write(clean, out)
    assert json.loads(out.read_text(encoding="utf-8")) == clean
    assert capsys.readouterr().err == f"[+] wrote {out}\n"


def test_a_held_record_is_written_outside_a_git_work_tree(tmp_path, capsys):
    out = tmp_path / "held" / "r.json"
    if disclosure.inside_git_worktree(out):
        pytest.skip("the temporary folder is inside a git work tree")
    held = backend_run(tmp_path, LibraryEngine(sanitize=True), ["chat.tools.description"], "on")
    capsys.readouterr()
    cli._write(held, out)
    assert json.loads(out.read_text(encoding="utf-8")) == held
    # The line that names the file says it is not public yet.
    assert capsys.readouterr().err == f"[+] wrote {out} (disclosure embargoed, not public)\n"


def test_main_refuses_to_write_a_held_record_into_a_work_tree(tmp_path, monkeypatch, capsys):
    held = backend_run(tmp_path, LibraryEngine(sanitize=True), ["chat.tools.description"], "on")
    model = tmp_path / "m.gguf"
    model.write_bytes(tiny_model(TOKENS, TYPES))
    server = FakeServer(tmp_path, special=SAME_IDS)
    monkeypatch.setattr(cli, "Client", lambda url, **options: server)
    monkeypatch.setattr(cli, "run_probe", lambda *args, **kwargs: held)
    out = _work_tree(tmp_path) / "r.json"
    argv = ["probe", "--gguf", str(model), "--slot-dir", str(tmp_path), "--out", str(out)]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "[-] disclosure state embargoed, not public: it is not written inside a git" in err
    assert not out.exists()


def test_a_record_over_the_commit_hooks_limit_is_written_with_a_warning(tmp_path, capsys):
    out = tmp_path / "big.json"
    cli._write({"schema": 1, "blob": "a" * (cli.RECORD_LIMIT_KIB * 1024)}, out)
    err = capsys.readouterr().err
    assert (
        "[!] the record is 1001 KiB, over the 1000 KiB a commit takes: split the run into "
        "several records with --channels"
    ) in err
    assert out.is_file()


def test_dump_keeps_a_backend_observation_on_one_line():
    probe = {
        "literal": "<x>",
        "verdict": "rejected",
        "label": None,
        "evidence": {"placement": "value", "in_control_set": True, "sanitizer_effective": True},
        "rejected": {"status": None, "kind": "ValueError", "message": "no"},
        "failed": {"kind": "TypeError", "message": "no"},
    }
    text = _dump({"probes": [probe]})
    assert json.loads(text) == {"probes": [probe]}
    assert f"    {json.dumps(probe)}" in text.splitlines()
    # Any other object inside an observation still takes lines of its own.
    other = _dump({"probes": [{"literal": "<x>", "extra": {"a": 1}}]})
    assert '      "extra": {"a": 1}' in other.splitlines()


def test_cli_vocab_reads_a_snapshot_folder(tmp_path, capsys):
    folder = write_snapshot(tmp_path / "snapshot")
    assert main(["vocab", str(folder)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "1003 tokens, 3 of them added; 3 special literals sent, 0 held back"
    assert out[1].split() == ["send", "1000", "SPECIAL", "in-template", "-", "<|im_start|>"]
    assert out[2].split() == ["send", "1001", "SPECIAL", "in-template", "-", "<|im_end|>"]
    assert out[3].split() == ["send", "1002", "ADDED", "-", "-", "<think>"]
    assert out[4].split()[:6] == ["send", "-", "NEGATIVE_CONTROL", "-", "-", NEGATIVE_CONTROL]
    assert out[-1] == (
        "tokenizer_config.json: sanitize_control_tokens not set, so off; chat_control_tokens "
        "not set. A run asks the engine for its control set."
    )


def test_cli_vocab_shows_the_snapshots_sanitizer_settings(tmp_path, capsys):
    config = {"sanitize_control_tokens": True, "chat_control_tokens": ["<|im_end|>"]}
    folder = write_snapshot(tmp_path / "snapshot", config=config, base={"<think>": 1002})
    assert main(["vocab", str(folder)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[3].split() == ["send", "1002", "ADDED", "-", "in-base-vocab", "<think>"]
    assert out[-1] == (
        "tokenizer_config.json: sanitize_control_tokens true; chat_control_tokens 1 listed. "
        "A run asks the engine for its control set."
    )


def test_cli_vocab_refuses_a_folder_that_is_no_snapshot(tmp_path, capsys):
    folder = tmp_path / "empty"
    folder.mkdir()
    assert main(["vocab", str(folder)]) == 2
    err = capsys.readouterr().err.strip()
    assert err.startswith("[-] ") and err.endswith(": the snapshot has no tokenizer.json")


def _observed(literal, verdict, label=None, effective=True):
    """One observation of a backend run's channel, as its record holds it."""
    evidence = {"placement": "value", "in_control_set": True, "sanitizer_effective": effective}
    return {"literal": literal, "id": 7, "verdict": verdict, "label": label, "evidence": evidence}


def _labelled(channel_id, observations, endpoint="/v1/chat/completions"):
    """A backend run's channel: its observations, then the negative control's, as text."""
    negative = {"literal": NEGATIVE_CONTROL, "id": None, "verdict": "text", "label": None}
    return {
        "id": channel_id,
        "endpoint": endpoint,
        "raw_prompt": endpoint == "/v1/completions",
        "control": {"ok": True, "repeat_same": True},
        "probes": [*observations, negative],
    }


def test_label_counts_per_channel_and_over_the_run():
    channels = [
        _labelled("chat.user", [_observed("<a>", "control-token", LEAK), _observed("<b>", "text")]),
        _labelled(
            "chat.tools.parameter.key",
            [_observed("<a>", "control-token", DICT_KEY), _observed("<b>", "rejected")],
        ),
    ]
    summary = overall(channels)
    assert [s["labels"] for s in summary["channels"]] == [
        {**NO_LABELS, LEAK: 1},
        {**NO_LABELS, DICT_KEY: 1},
    ]
    assert list(summary["channels"][0])[4:6] == ["as_ids", "labels"]
    assert summary["labels"] == {LEAK: 1, DICT_KEY: 1, OUTSIDE_CONTROL_SET: 0}
    assert summary["rejected"] == 1
    assert summary["sanitizer_refused_every_request"] is False
    lines = table({"channels": channels}).splitlines()
    assert lines[0].split()[-1] == "labels"
    assert lines[2].split()[-3:] == ["text", "leak", "1"]
    md = table({"channels": channels}, markdown=True).splitlines()
    assert md[0] == "| channel | endpoint | special-token literals | negative control | labels |"
    assert md[3] == (
        "| `chat.tools.parameter.key` | `/v1/chat/completions` | 1/2 as IDs, 1/2 rejected | text "
        "| limit:dict-key 1 |"
    )


def test_a_record_without_labels_keeps_its_summary_and_table():
    summary = overall(NATIVE["channels"])
    assert "labels" not in summary and "rejected" not in summary
    assert all("labels" not in s for s in summary["channels"])
    assert table(NATIVE).splitlines()[0].split()[-2:] == ["negative", "control"]


def test_a_table_says_when_the_sanitizer_refused_every_request():
    refused = [_observed("<a>", "rejected"), _observed("<b>", "rejected")]
    # A raw prompt's spellings are out of the sanitizer's reach, so they do not count.
    raw = [_observed("<a>", "control-token", effective=False)]
    channels = [
        _labelled("chat.user", refused),
        _labelled("v1.completions.prompt", raw, "/v1/completions"),
    ]
    assert sanitizer_refused_every_request(channels) is True
    assert overall(channels)["sanitizer_refused_every_request"] is True
    note = "\n\nThe sanitizer refused every request."
    assert table({"channels": channels}).endswith(note)
    assert table({"channels": channels}, markdown=True).endswith(note)
    channels[0]["probes"][1]["verdict"] = "text"
    assert sanitizer_refused_every_request(channels) is False
    assert "refused" not in table({"channels": channels})
    # Nothing the sanitizer was in effect for, nothing it refused.
    assert sanitizer_refused_every_request([_labelled("v1.completions.prompt", raw)]) is False


def test_compare_names_backend_records_by_engine_version_and_mode(tmp_path, capsys):
    off = backend_run(tmp_path / "off", LibraryEngine(), ["chat.user"], "off")
    on = backend_run(tmp_path / "on", LibraryEngine(sanitize=True), ["chat.user"], "on")
    names = [f"transformers {VERSION} sanitizer:off", f"transformers {VERSION} sanitizer:on"]
    assert [record_label(record) for record in (off, on)] == names
    md = compare([off, on], markdown=True).splitlines()
    assert md[0] == f"| channel | endpoint | {names[0]} | {names[1]} |"
    # A label shows beside the verdicts, so a label that changes between records shows.
    assert md[2] == (
        "| `chat.user` | `/v1/chat/completions` | 3/3 as IDs "
        "| 1/3 as IDs, 2/3 as text (limit:outside-control-set 1) |"
    )
    path = tmp_path / "on.json"
    path.write_text(json.dumps(on), encoding="utf-8")
    assert main(["summary", str(path)]) == 0
    head = capsys.readouterr().out.splitlines()[0]
    assert head.split()[-1] == "labels"


# --- vLLM's render server ------------------------------------------------------------------

# One render channel of each API.
RENDER_RUN = ["chat.user", "responses.input.string", "messages.user", "v1.completions.prompt"]
REFUSED_NOTE = "\n\nThe sanitizer refused every request."
# A render record's sanitizer block, in order.
RENDER_SANITIZER_KEYS = [
    "requested",
    "switch",
    "tokenizer_default",
    "default_source",
    "chat_control_tokens",
    "control_set",
    "marks_kwargs",
    "liveness",
    "refused",
]


class PartlyRefusingRender(RefusingRenderEngine):
    """The render server refusing Responses and Messages requests, and rendering chat ones as
    the library does."""

    def observe(self, channel, body):
        if channel.endpoint == CHAT:
            return FakeEngine.observe(self, channel, body)
        return super().observe(channel, body)


@pytest.mark.parametrize(
    "engine_type, mode, message",
    [
        (RenderEngine, "request", "sanitizer mode request, but the backend does not ask"),
        (RenderEngine, "server", "sanitizer mode server, but the backend does not ask"),
        (RefusingRenderEngine, "off", "sanitizer mode off, but the backend asks"),
        (RenderEngine, "on", "sanitizer mode is one of off, request, server, not 'on'"),
        (RenderEngine, "default", "sanitizer mode is one of off, request, server, not 'default'"),
        (LibraryEngine, "request", "sanitizer mode is one of off, on, not 'request'"),
        (ServeEngine, "server", "sanitizer mode is one of default, on, not 'server'"),
    ],
)
def test_a_mode_asks_for_the_sanitizer_exactly_when_the_backend_does(
    tmp_path, engine_type, mode, message
):
    engine = engine_type()
    with pytest.raises(ValueError, match=re.escape(message)):
        backend_run(tmp_path, engine, ["chat.user"], mode)
    assert engine.requests == []


@pytest.mark.parametrize("mode", RENDER_MODES)
def test_the_render_server_runs_in_each_of_its_modes(tmp_path, mode):
    engine = RenderEngine() if mode == "off" else RefusingRenderEngine()
    record = backend_run(tmp_path, engine, ["chat.user"], mode)
    assert record["engine"]["mode"] == f"sanitizer:{mode}"
    assert record["engine"]["sanitizer"]["requested"] is (mode in cli.ON_MODES)
    assert gate.label(record).startswith(f"{VLLM_RENDER} {VERSION} sanitizer:{mode}, model ")


def test_a_render_run_in_another_mode_than_its_backends_is_refused(tmp_path):
    engine = RefusingRenderEngine(overrides={"sanitizer_mode": "request"})
    message = "sanitizer mode server, but the backend runs in mode request"
    with pytest.raises(ValueError, match=re.escape(message)):
        backend_run(tmp_path, engine, ["chat.user"], "server")
    assert engine.requests == []


def test_an_off_render_record_names_its_ids_source_no_count_and_no_switch(tmp_path):
    record = backend_run(tmp_path, RenderEngine(), ["chat.user"], "off")
    run, engine = record["run"], record["engine"]
    assert (run["base_url"], run["slot_id"], run["generation_limit"]) == (RENDER_URL, None, None)
    assert "aborted" not in run
    prompt_ids = engine["prompt_ids"]
    assert (prompt_ids["source"], prompt_ids["count"]) == ("render-token-ids", None)
    assert list(engine["sanitizer"]) == RENDER_SANITIZER_KEYS
    assert engine["sanitizer"] == {
        "requested": False,
        "switch": None,
        "tokenizer_default": False,
        "default_source": "transformers",
        "chat_control_tokens": None,
        "control_set": [1000, 1001],
        "marks_kwargs": True,
        "liveness": {},
        "refused": False,
    }
    assert record["summary"] == overall(record["channels"])
    assert record["summary"]["channels_with_ids"] == ["chat.user"]
    assert gate.evaluate(record, "r.json").source == "render-token-ids"
    assert "refused" not in table(record)


@pytest.mark.parametrize(
    "mode, switch", [("request", "request-kwarg"), ("server", "server-default-kwarg")]
)
def test_a_render_server_that_refuses_the_sanitizer_stops_before_channel_1(
    tmp_path, capsys, mode, switch
):
    engine = RefusingRenderEngine()
    record = backend_run(tmp_path, engine, RENDER_RUN, mode)
    assert record["run"]["aborted"] == "SanitizerRefusedError before channel 1 of 4"
    assert record["channels"] == []
    # A positive control on each chat-shaped endpoint, each refused; completions has none.
    assert [channel_id for channel_id, _ in engine.requests] == RENDER_RUN[:3]
    engine_block = record["engine"]
    assert engine_block["mode"] == f"sanitizer:{mode}"
    assert engine_block["prompt_ids"]["count"] is None
    sanitizer = engine_block["sanitizer"]
    assert list(sanitizer) == RENDER_SANITIZER_KEYS
    assert sanitizer["requested"] is True and sanitizer["refused"] is True
    assert sanitizer["switch"] == switch
    assert list(sanitizer["liveness"]) == [CHAT, RESPONSES, MESSAGES]
    assert {result["verdict"] for result in sanitizer["liveness"].values()} == {"rejected"}
    # The stored summary is the recount of no channel: the note comes from the engine block.
    assert record["summary"] == overall([])
    assert table(record).endswith(REFUSED_NOTE)
    assert table(record, markdown=True).endswith(REFUSED_NOTE)
    path = tmp_path / "r.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    capsys.readouterr()
    for markdown in ([], ["--markdown"]):
        assert main(["summary", str(path), *markdown]) == 0
        assert capsys.readouterr().out.endswith(REFUSED_NOTE + "\n")
    assert gate.evaluate(record, "r.json").outcome == gate.INCOMPLETE
    assert main(["check", str(path)]) == 2
    assert "the record holds no channels" in capsys.readouterr().err


def test_a_sanitizer_refused_on_some_endpoints_only_is_not_said_to_refuse_every_request(tmp_path):
    engine = PartlyRefusingRender(ignore_sanitizer=True)
    record = backend_run(tmp_path, engine, RENDER_RUN, "request")
    # The chat endpoint rendered without the sanitizer: the run stops as not applied, whatever
    # the other endpoints refused.
    assert record["run"]["aborted"] == "SanitizerNotAppliedError before channel 1 of 4"
    sanitizer = record["engine"]["sanitizer"]
    verdicts = [result["verdict"] for result in sanitizer["liveness"].values()]
    assert verdicts == ["control-token", "rejected", "rejected"]
    assert sanitizer["refused"] is False
    assert "refused" not in table(record)


@pytest.mark.parametrize(
    "engine, noted",
    [
        ({"sanitizer": {"refused": True}}, True),
        ({"sanitizer": {"refused": False}}, False),
        ({"sanitizer": {"requested": True, "liveness": {}}}, False),
        ({"sanitizer": None}, False),
        ({}, False),
        (None, False),
    ],
)
def test_a_table_says_when_the_engine_refused_every_positive_control(engine, noted):
    record = {"engine": engine, "channels": []}
    for markdown in (False, True):
        assert table(record, markdown=markdown).endswith(REFUSED_NOTE) is noted


def test_a_table_says_the_refusal_once_where_its_channels_say_it_too():
    channels = [_labelled("chat.user", [_observed("<a>", "rejected")])]
    rendered = table({"engine": {"sanitizer": {"refused": True}}, "channels": channels})
    assert rendered.endswith(REFUSED_NOTE) and rendered.count(REFUSED_NOTE) == 1


@pytest.mark.parametrize("mode", RENDER_MODES)
def test_a_render_run_is_refused_for_a_tokenizer_that_sanitizes_by_default(tmp_path, mode):
    engine_type = RenderEngine if mode == "off" else RefusingRenderEngine
    engine = engine_type(overrides={"sanitize_default": True})
    with pytest.raises(ValueError, match=re.escape(cli.RENDER_DEFAULT_ON_REFUSAL)):
        backend_run(tmp_path, engine, ["chat.user"], mode)
    assert engine.requests == []


@pytest.mark.parametrize(
    "model",
    [
        {"processor_class": "ToyProcessor"},
        {"snapshot_files": {"preprocessor_config.json": "0" * 64}},
    ],
    ids=["processor-class", "processor-file"],
)
def test_a_render_run_on_a_snapshot_that_gives_vllm_a_processor_is_refused(tmp_path, model):
    engine = RenderEngine()
    with pytest.raises(RuntimeError, match=re.escape(cli.RENDER_PROCESSOR_REFUSAL)):
        backend_run(tmp_path, engine, ["chat.user"], "off", model=model)
    assert engine.requests == []


def test_a_render_run_on_a_snapshot_with_a_tool_use_template_is_refused(tmp_path):
    engine = RenderEngine()
    with pytest.raises(RuntimeError, match=re.escape(cli.TOOL_USE_REFUSAL)):
        backend_run(tmp_path, engine, ["chat.tools.description"], "off", config=NAMED_TEMPLATES)
    assert engine.requests == []


@pytest.mark.parametrize("content_format", ["openai", None])
def test_an_off_render_run_needs_the_string_content_format(tmp_path, content_format):
    engine = RenderEngine(overrides={"content_format": content_format})
    message = f"content format as {content_format!r}: {cli.RENDER_FORMAT_REFUSAL}"
    with pytest.raises(RuntimeError, match=re.escape(message)):
        backend_run(tmp_path, engine, ["chat.user"], "off")
    assert engine.requests == []
    # Request and server runs take the format as it is.
    refusing = RefusingRenderEngine(overrides={"content_format": content_format})
    record = backend_run(tmp_path / "request", refusing, ["chat.user"], "request")
    assert record["run"]["aborted"] == "SanitizerRefusedError before channel 1 of 1"


def test_the_start_checks_run_on_the_runs_literals_before_any_request(tmp_path):
    engine = RefusingRenderEngine()
    seen = []

    def start_checks(texts, forbidden):
        seen.append((texts, forbidden, list(engine.requests)))

    record = backend_run(tmp_path, engine, ["chat.user"], "request", start_checks=start_checks)
    [(texts, forbidden, requests)] = seen
    assert texts == [literal["text"] for literal in record["literals"]]
    assert NEGATIVE_CONTROL in texts
    assert set(SANITIZER_MARKERS) <= set(forbidden)
    assert requests == []  # the positive control came after them
    assert len(engine.requests) == 1


def test_a_failed_start_check_refuses_the_run_before_any_request(tmp_path):
    engine = RenderEngine()

    def start_checks(texts, forbidden):
        raise StartCheckError("the render server serves ['other'], not ['seamcheck']")

    with pytest.raises(StartCheckError, match="serves"):
        backend_run(tmp_path, engine, ["chat.user"], "off", start_checks=start_checks)
    assert engine.requests == []


# --- the vllm-lab command ------------------------------------------------------------------


def _vllm_argv(tmp_path, *extra):
    """A vllm-lab command line with every required argument but --sanitizer, then `extra`."""
    return [
        "vllm-lab",
        "--snapshot",
        str(tmp_path / "snapshot"),
        "--venv",
        str(tmp_path / "venv"),
        "--lab",
        str(tmp_path / "lab.json"),
        "--repo",
        REPO,
        "--revision",
        REVISION,
        "--out",
        str(tmp_path / "r.json"),
        "--work",
        str(tmp_path / "run"),
        *extra,
    ]


class RenderLabError(Exception):
    """What the stand-in lab stops on."""


@pytest.fixture
def render_lab(monkeypatch):
    """The module vllm-lab loads, as a stand-in whose run keeps its arguments; the table a
    fixed line."""
    calls = []

    def run(*args, **kwargs):
        calls.append((args, kwargs))
        return {"record": True}

    module = types.ModuleType("seamcheck.vllm_lab")
    module.run = run
    module.ERRORS = (RenderLabError,)
    monkeypatch.setitem(sys.modules, "seamcheck.vllm_lab", module)
    monkeypatch.setattr(cli, "table", lambda record: "the table")
    return calls


@pytest.mark.parametrize("mode", RENDER_MODES)
def test_the_vllm_lab_parser_takes_the_render_servers_modes(tmp_path, mode):
    args = build_parser().parse_args(_vllm_argv(tmp_path, "--sanitizer", mode))
    assert (args.sanitizer, args.channels, args.lock) == (mode, None, None)
    assert args.func is cli.cmd_vllm_lab


@pytest.mark.parametrize(
    "extra, message",
    [
        (("--sanitizer", "on"), "argument --sanitizer: invalid choice"),
        (("--sanitizer", "default"), "argument --sanitizer: invalid choice"),
        ((), "the following arguments are required: --sanitizer"),
        (
            ("--sanitizer", "off", "--channels", "messages.document"),
            "unknown channel(s): messages.document",
        ),
        (
            (
                "--sanitizer",
                "off",
                "--channels",
                "chat.user",
                "chat.assistant.tool_call.arguments.dict",
            ),
            "unknown channel(s): chat.assistant.tool_call.arguments.dict",
        ),
        (("--sanitizer", "off", "--channels"), "argument --channels: expected at least one"),
    ],
    ids=["on", "default", "no-mode", "messages-document", "library-only", "no-ids"],
)
def test_the_vllm_lab_parser_refuses_what_the_render_server_does_not_run(
    tmp_path, extra, message, capsys
):
    with pytest.raises(SystemExit) as caught:
        build_parser().parse_args(_vllm_argv(tmp_path, *extra))
    assert caught.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "flag", ["--snapshot", "--venv", "--lab", "--repo", "--revision", "--out", "--work"]
)
def test_the_vllm_lab_parser_needs_every_path_and_name(tmp_path, flag, capsys):
    argv = _vllm_argv(tmp_path, "--sanitizer", "off")
    index = argv.index(flag)
    del argv[index : index + 2]
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)
    assert f"the following arguments are required: {flag}" in capsys.readouterr().err


def test_vllm_lab_passes_its_arguments_on(tmp_path, render_lab, capsys):
    lock = tmp_path / "requirements.lock"
    channels = ("chat.user", "responses.input.string,messages.user")
    extra = ("--sanitizer", "request", "--lock", str(lock), "--channels", *channels)
    assert main(_vllm_argv(tmp_path, *extra)) == 0
    [(args, kwargs)] = render_lab
    assert args == (
        tmp_path / "snapshot",
        tmp_path / "venv",
        tmp_path / "lab.json",
        REPO,
        REVISION,
        "request",
        tmp_path / "r.json",
    )
    work = tmp_path / "run"
    ids = ["chat.user", "responses.input.string", "messages.user"]
    assert kwargs == {"channels": ids, "lock": lock, "work": work}
    assert capsys.readouterr() == ("the table\n", "")
    assert main(_vllm_argv(tmp_path, "--sanitizer", "off")) == 0
    assert render_lab[-1][1] == {"channels": None, "lock": None, "work": work}


def test_a_vllm_lab_run_that_stops_says_why_in_one_line(tmp_path, monkeypatch, render_lab, capsys):
    def stops(*args, **kwargs):
        raise RenderLabError("port 8791 is in use in the distro")

    monkeypatch.setattr(sys.modules["seamcheck.vllm_lab"], "run", stops)
    assert main(_vllm_argv(tmp_path, "--sanitizer", "server")) == 2
    assert capsys.readouterr() == ("", "[-] port 8791 is in use in the distro\n")
