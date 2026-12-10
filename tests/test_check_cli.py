"""seamcheck check and disclose on the command line: exit codes, outputs, and bad input."""

import json
from pathlib import Path

import pytest
from test_gate import (
    REFERENCE,
    make_channel,
    make_labelled_channel,
    make_record,
    make_record_2,
    unserved_channel,
    write_record,
)

from seamcheck import cli, disclosure
from seamcheck.cli import build_parser, main
from seamcheck.probe import CONTROL_TOKEN, TEXT

BANNER = (
    "disclosure {state}, not public: keep the record, this output and any SARIF from it "
    "private until seamcheck disclose marks it public"
)


def _records(tmp_path, make=make_record):
    clean = make(make_channel("chat.user", [("<a>", TEXT)]))
    found = make(make_channel("chat.user", [("<a>", CONTROL_TOKEN)]))
    stopped = make(make_channel("chat.user", [("<a>", TEXT)]), aborted="stopped")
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


def test_a_schema_2_record_exits_as_a_schema_1_record_does(tmp_path, capsys):
    paths = _records(tmp_path, make_record_2)
    assert main(["check", paths["clean"]]) == 0
    assert main(["check", paths["found"]]) == 1
    assert main(["check", paths["stopped"]]) == 2
    assert main(["check", paths["stopped"], paths["found"], paths["clean"]]) == 1
    # Nothing in them is held back, so no output opens with a banner.
    assert "disclosure" not in capsys.readouterr().out


def test_a_record_not_public_yet_is_judged_under_a_banner(tmp_path, capsys):
    path = write_record(tmp_path, make_record_2(make_labelled_channel()), "held.json")
    assert main(["check", str(path)]) == 1
    out = capsys.readouterr().out
    assert out.startswith(f"[!] {path}: {BANNER.format(state='embargoed')}\n[-] {path}: ")
    assert out.rstrip().endswith("result: findings (exit 1)")
    assert main(["check", str(path), "--markdown"]) == 1
    assert capsys.readouterr().out.startswith("## seamcheck: findings\n\n> [!CAUTION]\n> ")


def test_summary_names_each_record_not_public_yet_under_its_table(tmp_path, capsys):
    held = _held(tmp_path)
    reported = disclosure.mark_reported(make_record_2(make_labelled_channel()), "2026-12-08")
    reported_path = write_record(tmp_path, reported, "reported.json")
    clean = write_record(tmp_path, make_record_2(make_channel()), "clean.json")
    assert main(["summary", str(held)]) == 0
    out, err = capsys.readouterr()
    assert "disclosure" not in out
    assert err == f"[!] {held}: {BANNER.format(state='embargoed')}\n"
    assert main(["summary", str(clean), str(reported_path), str(held)]) == 0
    assert capsys.readouterr().err == (
        f"[!] {reported_path}: {BANNER.format(state='reported')}\n"
        f"[!] {held}: {BANNER.format(state='embargoed')}\n"
    )
    assert main(["summary", str(clean)]) == 0
    assert capsys.readouterr().err == ""


def test_allow_takes_the_hugging_face_channel_ids(tmp_path, capsys):
    channel = make_channel("kwargs.xml_tools.description", [("<a>", CONTROL_TOKEN)])
    path = str(write_record(tmp_path, make_record_2(channel)))
    assert main(["check", path]) == 1
    assert main(["check", path, "--allow", "kwargs.xml_tools.description"]) == 0
    assert main(["check", path, "--allow", "v1.completions.prompt,chat.user"]) == 1
    capsys.readouterr()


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


def _without_disclosure():
    record = make_record_2(make_channel())
    del record["disclosure"]
    return record


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"tool": {"name": "other"}, "schema": 1, "channels": [{}]}),
        "not json",
        json.dumps(make_record({**make_channel(), "probes": [{"literal": "<a>"}]})),
        json.dumps({**make_record(make_channel()), "schema": 3}),
        json.dumps(_without_disclosure()),
        json.dumps(make_record_2(make_labelled_channel(), state="none")),
        json.dumps(make_record_2(make_labelled_channel(observations=(("<a>", TEXT, "leak"),)))),
        json.dumps(make_record(make_labelled_channel())),
    ],
    ids=[
        "another-tool",
        "not-json",
        "probe-without-verdict",
        "schema-3",
        "schema-2-without-disclosure",
        "none-with-a-leak",
        "label-on-text",
        "label-in-schema-1",
    ],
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
    assert args.allow_embargoed is False
    with pytest.raises(SystemExit):
        build_parser().parse_args(["check"])


# --- disclose ------------------------------------------------------------------------

OTHER_REFERENCE = "https://example.org/issues/2"


def _held(folder, name="held.json"):
    """An embargoed record, written as seamcheck writes records."""
    folder.mkdir(parents=True, exist_ok=True)
    return write_record(folder, make_record_2(make_labelled_channel()), name)


def test_disclose_moves_a_record_to_reported_then_to_public(tmp_path, capsys):
    path = _held(tmp_path)
    if disclosure.inside_git_worktree(path):
        pytest.skip("the temporary folder is inside a git work tree")
    leaks = json.loads(path.read_text(encoding="utf-8"))["disclosure"]["leaks"]
    assert main(["disclose", str(path), "--reported", "2026-12-08"]) == 0
    assert capsys.readouterr().err == f"[+] {path}: disclosure reported\n"
    text = path.read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["disclosure"] == {
        "state": "reported",
        "leaks": leaks,
        "reported": "2026-12-08",
        "references": [],
    }
    # Rewritten in place, as seamcheck writes records, and judged under its new state.
    assert text == cli._dump(record) + "\n"
    assert main(["check", str(path)]) == 1
    assert capsys.readouterr().out.startswith(f"[!] {path}: {BANNER.format(state='reported')}")
    argv = ["disclose", str(path), "--public", REFERENCE, "--public", OTHER_REFERENCE]
    assert main(argv) == 0
    disclosed = json.loads(path.read_text(encoding="utf-8"))["disclosure"]
    assert (disclosed["state"], disclosed["reported"]) == ("public", "2026-12-08")
    assert disclosed["references"] == [REFERENCE, OTHER_REFERENCE]
    assert main(["check", str(path)]) == 1
    assert capsys.readouterr().out.startswith(f"[-] {path}: ")
    assert [p.name for p in tmp_path.iterdir()] == ["held.json"]


def test_an_embargoed_record_can_go_public_at_once(tmp_path, capsys):
    path = _held(tmp_path)
    assert main(["disclose", str(path), "--public", REFERENCE]) == 0
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["disclosure"]["state"] == "public"
    assert record["disclosure"]["reported"] is None
    assert disclosure.publishable(record)
    capsys.readouterr()


@pytest.mark.parametrize(
    "step, message",
    [
        (["--reported", "2026-13-01"], "not a YYYY-MM-DD date: '2026-13-01'"),
        (["--reported", "yesterday"], "not a YYYY-MM-DD date: 'yesterday'"),
        (["--public", "http://example.org/a"], "not an https URL: 'http://example.org/a'"),
    ],
)
def test_disclose_refuses_a_bad_date_or_reference(tmp_path, capsys, step, message):
    path = _held(tmp_path)
    before = path.read_bytes()
    assert main(["disclose", str(path), *step]) == 2
    assert capsys.readouterr().err == f"[-] {path}: {message}\n"
    assert path.read_bytes() == before


def test_disclose_moves_only_a_record_that_is_held(tmp_path, capsys):
    v1 = write_record(tmp_path, make_record(make_channel()), "v1.json")
    assert main(["disclose", str(v1), "--reported", "2026-12-08"]) == 2
    err = capsys.readouterr().err
    assert (
        err
        == f"[-] {v1}: a record becomes reported only from embargoed; this is in no known state\n"
    )
    clean = write_record(tmp_path, make_record_2(make_channel()), "clean.json")
    assert main(["disclose", str(clean), "--public", REFERENCE]) == 2
    err = capsys.readouterr().err
    assert err.endswith("a record becomes public only from embargoed or reported; this is none\n")
    public = write_record(tmp_path, make_record_2(make_labelled_channel(), state="public"))
    assert main(["disclose", str(public), "--reported", "2026-12-08"]) == 2
    assert capsys.readouterr().err.endswith("; this is public\n")
    assert main(["disclose", str(tmp_path / "missing.json"), "--reported", "2026-12-08"]) == 2
    assert capsys.readouterr().err == f"[-] {tmp_path / 'missing.json'}: no such file\n"
    unknown = make_labelled_channel(observations=(("<a>", CONTROL_TOKEN, "limit:other"),))
    odd = write_record(tmp_path, make_record_2(unknown, state="embargoed"), "odd.json")
    before = odd.read_bytes()
    assert main(["disclose", str(odd), "--reported", "2026-12-08"]) == 2
    assert capsys.readouterr().err.endswith(
        ": an observation has a label seamcheck does not write\n"
    )
    assert odd.read_bytes() == before


def test_disclose_inside_a_git_work_tree_writes_only_a_publishable_record(tmp_path, capsys):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    path = _held(repo / "results")
    before = path.read_bytes()
    assert main(["disclose", str(path), "--reported", "2026-12-08"]) == 2
    assert capsys.readouterr().err == (
        f"[-] {path}: disclosure state reported, not public: it is not written inside a git "
        "work tree\n"
    )
    assert path.read_bytes() == before
    assert main(["disclose", str(path), "--public", REFERENCE]) == 0
    assert json.loads(path.read_text(encoding="utf-8"))["disclosure"]["state"] == "public"
    capsys.readouterr()


def test_disclose_leaves_the_record_whole_when_the_rewrite_fails(tmp_path, capsys, monkeypatch):
    path = _held(tmp_path)
    before = path.read_bytes()

    def refuse(source, target):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(cli.os, "replace", refuse)
    assert main(["disclose", str(path), "--public", REFERENCE]) == 2
    assert capsys.readouterr().err == f"[-] could not rewrite {path}: Permission denied\n"
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["held.json"]


def test_disclose_takes_exactly_one_step():
    parser = build_parser()
    for argv in (
        ["disclose", "r.json"],
        ["disclose", "r.json", "--reported", "2026-12-08", "--public", REFERENCE],
        ["disclose", "--reported", "2026-12-08"],
    ):
        with pytest.raises(SystemExit) as info:
            parser.parse_args(argv)
        assert info.value.code == 2
    args = parser.parse_args(["disclose", "r.json", "--public", "a", "--public", "b"])
    assert (args.record, args.reported, args.public) == ("r.json", None, ["a", "b"])
