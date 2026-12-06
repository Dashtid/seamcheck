import json

import pytest
from _build import STRING, FakeServer, tiny_model

from seamcheck import __version__, cli, lab
from seamcheck.cli import _dump, build_parser, main, record_url, run_probe, summary_labels
from seamcheck.gguf import read_vocab
from seamcheck.markers import CONTROL_AT_LOAD, NEGATIVE_CONTROL
from seamcheck.probe import ModelMismatchError, Prober
from seamcheck.report import channel_summary, compare, overall, record_label, table

# </s> is typed ordinary (1) in the file; the fake server treats it as special.
TOKENS = ["a", "<|im_start|>", "<|im_end|>", "<think>", "<|image_pad|>", "</s>", "<div>"]
TYPES = [1, 3, 3, 4, 3, 1, 1]
# The fake server's IDs for the same spellings as the tiny model above.
SAME_IDS = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</s>": 5}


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
    assert "/srv/private" not in json.dumps(result)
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
