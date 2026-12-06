import json

import pytest
from _build import FakeServer, tiny_model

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


def _channel(negative_verdict, repeat_same=True):
    return {
        "id": "c",
        "endpoint": "/x",
        "raw_prompt": False,
        "control": {"ok": True, "repeat_same": repeat_same},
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
