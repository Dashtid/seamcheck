import dataclasses
import json

import pytest
from _build import FakeOllama, FakeServer, runner_line, tiny_model
from test_results import BANNED_KEYS, LOCAL, OLLAMA_PAIR, check_slot_walk

from seamcheck import cli, gate, ollama_lab
from seamcheck.cli import build_parser, main, run_probe
from seamcheck.client import ServerError
from seamcheck.gguf import read_vocab
from seamcheck.ollama_channels import OLLAMA_CHANNELS, OLLAMA_NEVER_SEND
from seamcheck.ollama_lab import GO_TEMPLATE, NATIVE, ModelSetup, OllamaLab, RunnerWatch, lab_env
from seamcheck.probe import OLLAMA, Prober
from seamcheck.report import overall, table

# </s> is typed ordinary (1) in the file; the fake runner treats it as special.
TOKENS = ["a", "<|im_start|>", "<|im_end|>", "<think>", "<|image_pad|>", "</s>", "<div>"]
TYPES = [1, 3, 3, 4, 3, 1, 1]
SAME_IDS = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</s>": 5}
SHA = "ab" * 32
RECORD_KEYS = [
    "tool",
    "schema",
    "run",
    "engine",
    "model",
    "literals",
    "held_back",
    "families",
    "tokenizer",
    "channels",
    "summary",
    "disclosure",
]
NO_DISCLOSURE = {"state": "none", "leaks": [], "reported": None, "references": []}


def _strings(value, keys):
    if isinstance(value, dict):
        for key, item in value.items():
            keys.append(key)
            yield from _strings(item, keys)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item, keys)
    elif isinstance(value, str):
        yield value


def _assert_no_local_detail(record):
    keys: list[str] = []
    for text in _strings(record, keys):
        assert not LOCAL.search(text), text
    assert not BANNED_KEYS & set(keys)


def _model(tmp_path, tokens=TOKENS, types=TYPES):
    model = tmp_path / "m.gguf"
    model.write_bytes(tiny_model(tokens, types))
    return model


def _ollama_prober(tmp_path, special=SAME_IDS):
    runner = FakeServer(tmp_path, special=special)
    front = FakeOllama(runner)
    prober = Prober(
        front,
        tmp_path,
        generation_limit=1,
        engine=OLLAMA,
        model="seamcheck-m-native",
        runner=lambda: runner,
    )
    return runner, front, prober


def test_an_ollama_record_keeps_the_record_layout(tmp_path):
    model = _model(tmp_path)
    runner, front, prober = _ollama_prober(tmp_path)
    engine = {"name": "Ollama", "runner": {"args": ["<ollama>/lib/ollama/llama-server.exe"]}}
    result = run_probe(
        prober,
        read_vocab(model),
        {"file": model.name, "chat_template_sha256": None},
        engine,
        ["api.chat.user", "v1.responses.input.string"],
        channel_table=OLLAMA_CHANNELS,
        runner_key="runner",
        never_send=OLLAMA_NEVER_SEND,
    )
    assert list(result) == RECORD_KEYS
    assert result["schema"] == 2
    assert result["disclosure"] == NO_DISCLOSURE
    # The IDs come from the saved slot; only /api/chat's requests are rendered again.
    prompt_ids = result["engine"]["prompt_ids"]
    assert prompt_ids == {
        "source": "slot-file",
        "cross_check": {"/api/chat": ["apply-template"]},
        "count": "reported_prompt_tokens",
    }
    block = result["engine"]["runner"]
    assert block["args"] == ["<ollama>/lib/ollama/llama-server.exe"]
    assert block["build_info"] == "fake-1"
    assert block["total_slots"] == 1
    assert "build_info" not in result["engine"]
    assert result["run"]["base_url"] == "http://127.0.0.1:11500"
    assert result["run"]["generation_limit"] == 1
    assert [c["id"] for c in result["channels"]] == ["api.chat.user", "v1.responses.input.string"]
    summary = overall(result["channels"])
    assert summary["negative_control_clean"] is True
    assert summary["controls_stable"] is True
    assert "`api.chat.user`" in table(result, markdown=True)
    _assert_no_local_detail(result)
    sent = json.dumps([body for _, body in front.requests + runner.requests], ensure_ascii=False)
    for bad in OLLAMA_NEVER_SEND:
        assert bad not in sent


def test_a_committed_schema_1_record_and_a_new_one_read_alike(tmp_path):
    # Both hold the slot's IDs; only the new one says so, beside its disclosure block.
    _, old = gate.load_record(OLLAMA_PAIR[0])
    model = _model(tmp_path)
    _, _, prober = _ollama_prober(tmp_path)
    new = run_probe(
        prober,
        read_vocab(model),
        {"file": model.name, "chat_template_sha256": None},
        {"name": "Ollama", "mode": NATIVE},
        ["api.chat.user"],
        channel_table=OLLAMA_CHANNELS,
        runner_key="runner",
        never_send=OLLAMA_NEVER_SEND,
    )
    assert (old["schema"], new["schema"]) == (1, 2)
    assert "prompt_ids" not in old["engine"] and "disclosure" not in old
    for record in (old, new):
        evaluation = gate.evaluate(record, "r.json")
        assert (evaluation.engine, evaluation.mode, evaluation.source) == (
            "Ollama",
            NATIVE,
            "slot-file",
        )
        assert (evaluation.disclosure, evaluation.embargoed) == ("none", False)


def test_a_literal_with_an_ollama_media_spelling_is_held_back(tmp_path):
    tokens = ["a", "<|im_start|>", "<|im_end|>", "<|unused_200054|>"]
    model = _model(tmp_path, tokens, [1, 3, 3, 3])
    special = {"<|im_start|>": 1, "<|im_end|>": 2, "<|unused_200054|>": 3}
    runner, _, prober = _ollama_prober(tmp_path, special)
    result = run_probe(
        prober,
        read_vocab(model),
        {"chat_template_sha256": None},
        {"name": "Ollama"},
        ["api.chat.user"],
        channel_table=OLLAMA_CHANNELS,
        runner_key="runner",
        never_send=OLLAMA_NEVER_SEND,
    )
    held = {h["text"]: h["reason"] for h in result["held_back"]}
    assert held["<|unused_200054|>"] == "contains a media spelling of the engine (never sent)"
    assert "<|unused_200054|>" not in [x["text"] for x in result["literals"]]
    assert "<|unused_200054|>" not in json.dumps([body for _, body in runner.requests])


class _Runner(FakeServer):
    """A fake runner whose /props names the run's model blob."""

    def __init__(self, slot_dir, blob, template):
        super().__init__(slot_dir, special=SAME_IDS, template=template)
        self.blob = blob

    def get(self, path):
        return {**super().get(path), "model_path": self.blob}


def _fake_lab(tmp_path, mode):
    work = tmp_path / "work"
    exe = tmp_path / "ollama" / "ollama.exe"
    (work / "slots").mkdir(parents=True)
    blob = work / "models" / "blobs" / f"sha256-{SHA}"
    cmd = f"{exe.parent / 'lib' / 'ollama' / 'llama-server.exe'} --model {blob} --port 60254"
    if mode == GO_TEMPLATE:
        cmd += " --no-jinja --chat-template chatml"
    log = work / "serve.log"
    log.write_text(runner_line(cmd) + "\n", encoding="utf-8")
    # The GGUF's template in native mode; llama.cpp's chatml placeholder otherwise.
    runner = _Runner(work / "slots", str(blob), "{{ x }}" if mode == NATIVE else "chatml")
    go = mode == GO_TEMPLATE
    lab = OllamaLab(
        proc=None,
        base_url="http://127.0.0.1:11500",
        port=11500,
        exe=exe,
        work_dir=work,
        log_path=log,
        mode=mode,
        env=lab_env(work),
        watch=RunnerWatch(log, model_sha256=SHA, mode=mode, connect=lambda url: runner),
        version="0.40.19",
        model=ModelSetup(
            "seamcheck-m-gotemplate" if go else "seamcheck-m-native",
            SHA,
            "go_template" if go else "gguf_chat_template",
            "cd" * 32 if go else None,
            1723 if go else None,
            capabilities=("completion", "tools", "thinking"),
        ),
    )
    return lab, FakeOllama(runner)


@pytest.mark.parametrize("mode", [NATIVE, GO_TEMPLATE])
def test_cli_ollama_lab_writes_a_clean_record(tmp_path, monkeypatch, mode):
    model = _model(tmp_path)
    template = tmp_path / "library-template.txt"
    template.write_text("{{ .Prompt }}", encoding="utf-8")
    lab, front = _fake_lab(tmp_path, mode)
    started, stopped = [], []

    def fake_start(*args, **kwargs):
        started.append((args, kwargs))
        lab.watch.client()
        return lab

    monkeypatch.setattr(ollama_lab, "start", fake_start)
    monkeypatch.setattr(ollama_lab, "stop", stopped.append)
    monkeypatch.setattr(cli, "Client", lambda url: front)
    out = tmp_path / "r.json"
    argv = [
        "ollama-lab",
        "--ollama",
        str(lab.exe),
        "--model",
        str(model),
        "--work-dir",
        str(lab.work_dir),
        "--mode",
        mode,
        "--channels",
        "api.chat.user,v1.messages.user",
        "--out",
        str(out),
    ]
    if mode == GO_TEMPLATE:
        argv += ["--template", str(template)]
    assert main(argv) == 0
    assert stopped == [lab]
    args, kwargs = started[0]
    assert args[3] == mode
    assert kwargs["template_file"] == (template.resolve() if mode == GO_TEMPLATE else None)
    assert (kwargs["port"], kwargs["ctx"]) == (11500, 4096)
    # The template file is checked against the model's held-back spellings too.
    assert "<|image_pad|>" in kwargs["forbidden"]

    record = json.loads(out.read_text(encoding="utf-8"))
    assert list(record) == RECORD_KEYS
    assert (record["schema"], record["disclosure"]) == (2, NO_DISCLOSURE)
    assert "aborted" not in record["run"]
    engine = record["engine"]
    assert (engine["name"], engine["mode"], engine["version"]) == ("Ollama", mode, "0.40.19")
    assert engine["runner"]["build_info"] == "fake-1"
    args = engine["runner"]["args"]
    assert args[0] == "<ollama>/lib/ollama/llama-server.exe"
    assert args[args.index("--port") + 1] == "<port>"
    assert engine["env"]["LLAMA_ARG_SLOT_SAVE_PATH"] == "<work>/slots"
    assert engine["runner_starts"] == 1
    assert engine["capabilities"] == ["completion", "tools", "thinking"]
    assert engine["think_note"] == ollama_lab.THINK_NOTE
    if mode == GO_TEMPLATE:
        assert engine["chat_template_is_models"] is False
        assert "by design" in engine["chat_template_note"]
        # Raw /api/generate posts its prompt as sent, and a caller's template
        # replaces the model's: the note must not claim those rows too.
        note = engine["chat_template_note"]
        assert "raw and caller-template /api/generate requests excepted" in note
        assert engine["template_bytes"] == 1723
    else:
        assert engine["chat_template_is_models"] is True
        assert "chat_template_note" not in engine
    assert record["run"]["generation_limit"] == 1
    assert [c["id"] for c in record["channels"]] == ["api.chat.user", "v1.messages.user"]
    assert record["channels"][0]["control"]["cross_check"] == "match"
    assert "cross_check" not in record["channels"][1]["control"]
    # Every request found the slot holding the previous one's prompt.
    assert check_slot_walk(record) == 2 * (1 + len(record["literals"]) + 1)
    _assert_no_local_detail(record)


def test_cli_ollama_lab_hands_the_run_the_go_template_ollama_got(tmp_path, monkeypatch):
    # A numbered spelling the Go template writes out must join no family, so the
    # run needs the text that start() checked and gave Ollama.
    model = _model(tmp_path)
    template = tmp_path / "library-template.txt"
    template.write_text("{{ .Prompt }}", encoding="utf-8")
    lab, front = _fake_lab(tmp_path, GO_TEMPLATE)
    lab.model = dataclasses.replace(lab.model, template_text="{{ .Prompt }} as Ollama got it")

    def fake_start(*args, **kwargs):
        lab.watch.client()
        return lab

    seen = {}
    real_run_probe = cli.run_probe

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_run_probe(*args, **kwargs)

    monkeypatch.setattr(ollama_lab, "start", fake_start)
    monkeypatch.setattr(ollama_lab, "stop", lambda server: None)
    monkeypatch.setattr(cli, "Client", lambda url: front)
    monkeypatch.setattr(cli, "run_probe", spy)
    argv = [
        "ollama-lab",
        "--ollama",
        str(lab.exe),
        "--model",
        str(model),
        "--work-dir",
        str(lab.work_dir),
        "--mode",
        GO_TEMPLATE,
        "--template",
        str(template),
        "--channels",
        "api.chat.user",
        "--out",
        str(tmp_path / "r.json"),
    ]
    assert main(argv) == 0
    assert seen["other_template"] == "{{ .Prompt }} as Ollama got it"


class _RunnerDies(FakeOllama):
    """The runner dies under request number `at`: Ollama answers HTTP 500 and starts
    a new runner on the next request, after which everything works again."""

    def __init__(self, runner, lab, at):
        super().__init__(runner)
        self.lab, self.at, self.served = lab, at, 0

    def post(self, path, body):
        self.served += 1
        if self.served == self.at:
            stopped = json.dumps({"error": "model runner has unexpectedly stopped"})
            raise ServerError(500, path, stopped)
        if self.served == self.at + 1:
            restarted = self.lab.watch.cmd.replace("--port 60254", "--port 61000")
            with open(self.lab.log_path, "a", encoding="utf-8") as fh:
                fh.write(runner_line(restarted) + "\n")
        return super().post(path, body)


def test_a_runner_restart_during_the_run_marks_the_record_aborted(tmp_path, monkeypatch):
    model = _model(tmp_path)
    lab, plain = _fake_lab(tmp_path, NATIVE)
    front = _RunnerDies(plain.runner, lab, at=2)  # the first probe, after the control

    def fake_start(*args, **kwargs):
        lab.watch.client()
        return lab

    monkeypatch.setattr(ollama_lab, "start", fake_start)
    monkeypatch.setattr(ollama_lab, "stop", lambda lab: None)
    monkeypatch.setattr(cli, "Client", lambda url: front)
    out = tmp_path / "r.json"
    argv = ["ollama-lab", "--ollama", str(lab.exe), "--model", str(model), "--work-dir",
            str(lab.work_dir), "--channels", "v1.messages.user", "--out", str(out)]  # fmt: skip
    assert main(argv) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    probes = record["channels"][0]["probes"]
    # The dead runner's answer reads as a refusal, and the rest of the run looks clean...
    assert probes[0]["verdict"] == "rejected"
    assert record["channels"][0]["control"]["repeat_same"] is True
    assert overall(record["channels"])["negative_control_clean"] is True
    # ...so the restart itself must fail the record.
    assert record["engine"]["runner_starts"] == 2
    assert "new runner" in record["run"]["aborted"]


def test_ollama_lab_parser_defaults():
    args = build_parser().parse_args(
        ["ollama-lab", "--ollama", "o", "--model", "m", "--work-dir", "w"]
    )
    assert (args.mode, args.port, args.ctx) == (NATIVE, 11500, 4096)
    assert args.template is None and args.channels is None and args.out is None
    args = build_parser().parse_args(
        ["ollama-lab", "--ollama", "o", "--model", "m", "--work-dir", "w", "--channels",
         "v1.chat.user,api.chat.user"]
    )  # fmt: skip
    assert args.channels == ["v1.chat.user", "api.chat.user"]


@pytest.mark.parametrize(
    "argv",
    [
        ["ollama-lab", "--ollama", "o", "--model", "m", "--work-dir", "w", "--channels",
         "chat.user"],
        ["probe", "--gguf", "m", "--slot-dir", "d", "--channels", "api.chat.user"],
        ["ollama-lab", "--ollama", "o", "--model", "m", "--work-dir", "w", "--mode", "jinja"],
    ],
)  # fmt: skip
def test_channel_ids_and_modes_belong_to_their_command(argv, capsys):
    with pytest.raises(SystemExit) as info:
        build_parser().parse_args(argv)
    assert info.value.code == 2


def test_the_template_goes_with_go_template_mode(capsys):
    base = ["ollama-lab", "--ollama", "o", "--model", "m", "--work-dir", "w"]
    assert main([*base, "--mode", "go-template"]) == 2
    assert main([*base, "--template", "t"]) == 2
    assert "--template" in capsys.readouterr().err
