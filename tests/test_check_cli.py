"""seamcheck check on the command line: exit codes, the three outputs, and bad input."""

import json
from pathlib import Path

import pytest
from test_gate import make_channel, make_record, unserved_channel, write_record

from seamcheck.cli import build_parser, main
from seamcheck.probe import CONTROL_TOKEN, TEXT


def _records(tmp_path):
    clean = make_record(make_channel("chat.user", [("<a>", TEXT)]))
    found = make_record(make_channel("chat.user", [("<a>", CONTROL_TOKEN)]))
    stopped = make_record(make_channel("chat.user", [("<a>", TEXT)]), aborted="stopped")
    return {
        name: str(write_record(tmp_path, record, f"{name}.json"))
        for name, record in (("clean", clean), ("found", found), ("stopped", stopped))
    }


def test_the_exit_code_says_clean_findings_or_incomplete(tmp_path, capsys):
    paths = _records(tmp_path)
    assert main(["check", paths["clean"]]) == 0
    assert capsys.readouterr().out.rstrip().endswith("result: clean (exit 0)")
    assert main(["check", paths["found"]]) == 1
    assert main(["check", paths["stopped"]]) == 2
    assert main(["check", paths["clean"], paths["stopped"]]) == 2
    assert main(["check", paths["stopped"], paths["found"], paths["clean"]]) == 1
    assert capsys.readouterr().out.rstrip().endswith("result: findings (exit 1)")


def test_allow_accepts_known_channels_only(tmp_path, capsys):
    paths = _records(tmp_path)
    assert main(["check", paths["found"], "--allow", "chat.user"]) == 0
    assert "[i] accepted with --allow: chat.user" in capsys.readouterr().out
    # Ollama's channel ids are known too.
    assert main(["check", paths["found"], "--allow", "api.chat.user,chat.system"]) == 1
    with pytest.raises(SystemExit) as info:
        main(["check", paths["found"], "--allow", "nope"])
    assert info.value.code == 2
    assert "unknown channel(s): nope" in capsys.readouterr().err


def test_channels_not_served_for_the_model_leave_the_check_complete(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    record = make_record(
        make_channel("chat.user", [("<a>", TEXT)]), unserved_channel("infill.input_prefix")
    )
    path = write_record(tmp_path, record)
    assert main(["check", str(path), "--sarif", "out.sarif"]) == 0
    out = capsys.readouterr().out
    assert "[i] not served for this model (HTTP 501)" in out
    assert out.rstrip().endswith("result: clean (exit 0)")
    sarif = json.loads((tmp_path / "out.sarif").read_text(encoding="utf-8"))
    assert sarif["runs"][0]["results"] == []


def test_a_server_that_refuses_every_channel_with_501_fails_closed(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    record = make_record(
        unserved_channel("chat.user", endpoint="/v1/chat/completions"),
        unserved_channel("infill.input_prefix"),
    )
    path = write_record(tmp_path, record)
    assert main(["check", str(path), "--sarif", "out.sarif"]) == 2
    captured = capsys.readouterr()
    assert "[!] not judged: chat.user (its control request failed)" in captured.out
    assert "no SARIF written" in captured.err
    assert not (tmp_path / "out.sarif").exists()


def test_markdown_is_a_job_summary(tmp_path, capsys):
    paths = _records(tmp_path)
    assert main(["check", paths["found"], "--markdown"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("## seamcheck: findings")
    assert "| `chat.user` | `/v1/chat/completions` | 1 of 1 |" in out


def test_sarif_is_written_as_json(tmp_path, capsys):
    paths = _records(tmp_path)
    out = tmp_path / "reports" / "seamcheck.sarif"
    assert main(["check", paths["found"], "--sarif", str(out)]) == 1
    assert f"[+] wrote {out}" in capsys.readouterr().err
    data = out.read_bytes()
    assert b"\r\n" not in data and data.endswith(b"}\n")
    sarif = json.loads(data.decode("utf-8"))
    assert sarif["version"] == "2.1.0"
    assert [r["ruleId"] for r in sarif["runs"][0]["results"]] == ["seamcheck/control-token"]


def test_a_sarif_file_that_cannot_be_written_leaves_the_check_incomplete(
    tmp_path, capsys, monkeypatch
):
    paths = _records(tmp_path)
    monkeypatch.chdir(tmp_path)
    # The SARIF path is a folder, so the file cannot be written.
    assert main(["check", paths["clean"], "--sarif", str(tmp_path)]) == 2
    captured = capsys.readouterr()
    # The result line says the exit code the check returns.
    assert captured.out.rstrip().endswith("result: incomplete (exit 2)")
    assert captured.err.startswith(f"[-] could not write {tmp_path}: ")
    assert main(["check", paths["found"], "--sarif", str(tmp_path), "--markdown"]) == 1
    captured = capsys.readouterr()
    assert captured.out.startswith("## seamcheck: findings")
    assert captured.err.startswith(f"[-] could not write {tmp_path}: ")
    assert "Traceback" not in captured.err


def test_a_sarif_path_that_names_a_record_is_refused(tmp_path, capsys, monkeypatch):
    found = Path(_records(tmp_path)["found"])
    before = found.read_bytes()
    monkeypatch.chdir(tmp_path)
    # The same file, named another way.
    for sarif in (str(found), found.name):
        assert main(["check", str(found), "--sarif", sarif]) == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == f"[-] the --sarif file is one of the records: {sarif}\n"
    assert found.read_bytes() == before


def test_a_record_that_probed_no_spelling_cannot_pass(tmp_path, capsys):
    # Every channel holds only its negative control.
    record = make_record(make_channel("chat.user", []), make_channel("chat.tool", []))
    path = write_record(tmp_path, record)
    out = tmp_path / "s.sarif"
    assert main(["check", str(path), "--sarif", str(out)]) == 2
    assert not out.exists()
    captured = capsys.readouterr()
    assert "    [!] not judged: chat.user (no spelling was probed)" in captured.out
    assert "[!] no SARIF written: the check is incomplete" in captured.err


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"tool": {"name": "other"}, "schema": 1, "channels": [{}]}),
        "not json",
        json.dumps(make_record({**make_channel(), "probes": [{"literal": "<a>"}]})),
    ],
    ids=["another-tool", "not-json", "probe-without-verdict"],
)
def test_a_file_that_is_not_a_seamcheck_record_exits_2(tmp_path, capsys, content):
    path = tmp_path / "other.json"
    path.write_text(content, encoding="utf-8")
    out = tmp_path / "s.sarif"
    assert main(["check", str(path), "--sarif", str(out)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith(f"[-] {path}: ")
    assert "Traceback" not in captured.err
    assert not out.exists()


def test_every_bad_record_is_named(tmp_path, capsys):
    good = _records(tmp_path)["clean"]
    assert main(["check", str(tmp_path / "a.json"), good, str(tmp_path / "b.json")]) == 2
    assert capsys.readouterr().err.splitlines() == [
        f"[-] {tmp_path / 'a.json'}: no such file",
        f"[-] {tmp_path / 'b.json'}: no such file",
    ]


def test_a_crash_exits_2_and_never_reads_as_a_finding(tmp_path, capsys, monkeypatch):
    found = _records(tmp_path)["found"]

    def crash(*args, **kwargs):
        raise RuntimeError("a bug")

    monkeypatch.setattr("seamcheck.gate.evaluate", crash)
    assert main(["check", found]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("[-] check stopped on an unexpected error")
    assert "RuntimeError: a bug" in captured.err


def test_check_parser_defaults():
    args = build_parser().parse_args(["check", "run.json"])
    assert (args.records, args.allow, args.sarif, args.markdown) == (
        ["run.json"],
        None,
        None,
        False,
    )
    with pytest.raises(SystemExit):
        build_parser().parse_args(["check"])
