"""SARIF for GitHub code scanning: shape, rules, locations, fingerprints, and when it is written."""

import json
import os
import re
import urllib.parse
from collections import Counter

import pytest
from test_gate import (
    judged,
    make_channel,
    make_labelled_channel,
    make_record,
    make_record_2,
    write_record,
)
from test_results import FIRST, OLLAMA_PAIR, ROOT

from seamcheck import __version__
from seamcheck.channels import CHANNELS, select
from seamcheck.cli import _dump, main
from seamcheck.disclosure import EMBARGOED, PUBLIC, REPORTED
from seamcheck.gate import (
    FROM_LIBRARY,
    FROM_RENDER,
    FROM_SERVE_CAPTURE,
    FROM_SLOT_FILE,
    PROMPT_SOURCES,
    evaluate,
    load_record,
)
from seamcheck.hf_channels import SERVE_CHANNELS
from seamcheck.labels import DICT_KEY, LEAK
from seamcheck.ollama_lab import NATIVE, NATIVE_NO_CHAT_INPUT_SPECIAL, VERIFIED_VERSION
from seamcheck.probe import ALTERED, CONTROL_TOKEN, TEXT
from seamcheck.sarif import (
    FINGERPRINT,
    RECORD_IN_SHORT,
    RECORD_OF_THE_PROMPT,
    RULE_IDS,
    SCHEMA_URI,
    artifact_uri,
    build_sarif,
    channel_lines,
    inside,
    rules,
)

RECORDS = (FIRST, *OLLAMA_PAIR)
CONTROL, ALTERED_RULE, RAW = RULE_IDS
# Results per rule in each committed record, counted from the records independently.
COUNTS = {
    FIRST.name: {CONTROL: 40, ALTERED_RULE: 3, RAW: 3},
    OLLAMA_PAIR[0].name: {CONTROL: 62, ALTERED_RULE: 6, RAW: 2},
    OLLAMA_PAIR[1].name: {CONTROL: 54, RAW: 2},
}


@pytest.fixture(scope="module")
def committed():
    """One SARIF log for the three committed records, and each record's lines by file name."""
    evaluations, texts = [], []
    for path in RECORDS:
        text, record = load_record(path)
        evaluations.append(evaluate(record, str(path)))
        texts.append(text)
    lines = {path.name: text.split("\n") for path, text in zip(RECORDS, texts, strict=True)}
    return build_sarif(evaluations, texts, ROOT), lines


def _channels_array(lines):
    """The 1-based line numbers of the top-level channels array, its brackets excluded."""
    start = lines.index('  "channels": [') + 1
    end = next(n for n in range(start, len(lines)) if lines[n] in ("  ]", "  ],"))
    return range(start + 1, end + 1)


def test_one_run_of_sarif_2_1_0(committed):
    sarif, _ = committed
    assert sarif["$schema"] == SCHEMA_URI
    assert sarif["version"] == "2.1.0"
    [run] = sarif["runs"]
    assert run["tool"]["driver"]["name"] == "seamcheck"
    assert run["tool"]["driver"]["semanticVersion"] == __version__
    # GitHub's upload-sarif honours its category input only where the file names none.
    assert "automationDetails" not in run
    assert run["invocations"] == [{"executionSuccessful": True, "exitCode": 1}]
    assert [r["outcome"] for r in run["properties"]["records"]] == ["findings"] * 3
    assert run["properties"]["allowed"] == []
    json.dumps(sarif, ensure_ascii=False).encode("utf-8")


def test_the_rules_fit_what_github_reads(committed):
    sarif, _ = committed
    [run] = sarif["runs"]
    rules = run["tool"]["driver"]["rules"]
    ids = [rule["id"] for rule in rules]
    assert ids == list(RULE_IDS)
    assert len(set(ids)) == len(ids)
    for rule in rules:
        assert len(rule["name"]) <= 255
        assert 0 < len(rule["shortDescription"]["text"]) <= 1024
        assert 0 < len(rule["fullDescription"]["text"]) <= 1024
        assert rule["help"]["text"] and rule["help"]["markdown"]
        assert "`" not in rule["help"]["text"]
        assert len(rule["properties"]["tags"]) <= 10
        assert "helpUri" not in rule
    severities = {rule["id"]: rule["properties"].get("security-severity") for rule in rules}
    assert severities[ALTERED_RULE] is None and severities[RAW] is None
    # A string, as GitHub reads it; 7.0 to 8.9 counts as High.
    assert severities[CONTROL] == "8.0"
    assert "security" in rules[0]["properties"]["tags"]
    assert [rule["defaultConfiguration"]["level"] for rule in rules] == ["error", "warning", "note"]
    for result in run["results"]:
        assert rules[result["ruleIndex"]]["id"] == result["ruleId"]


def test_results_per_rule_match_the_records(committed):
    sarif, _ = committed
    [run] = sarif["runs"]
    counts = Counter(
        (r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"], r["ruleId"])
        for r in run["results"]
    )
    for name, expected in COUNTS.items():
        found = {
            rule: counts[(f"results/{name}", rule)]
            for rule in RULE_IDS
            if counts[(f"results/{name}", rule)]
        }
        assert found == expected, name


def test_every_result_points_at_its_channel_in_the_record(committed):
    sarif, lines = committed
    [run] = sarif["runs"]
    for result in run["results"]:
        [location] = result["locations"]
        uri = location["physicalLocation"]["artifactLocation"]["uri"]
        # Relative: no drive letter, no scheme, no root, no Windows separator.
        assert ":" not in uri and "\\" not in uri and not uri.startswith("/")
        name = uri.rsplit("/", 1)[-1]
        assert uri == f"results/{name}"
        assert name in COUNTS
        region = location["physicalLocation"]["region"]
        number = region["startLine"]
        line = lines[name][number - 1]
        channel = result["properties"]["channel"]
        assert line == f'      "id": "{channel}",'
        assert number in _channels_array(lines[name])
        assert (region["startColumn"], region["endLine"], region["endColumn"]) == (
            1,
            number,
            len(line) + 1,
        )
        assert location["message"]["text"].startswith(result["properties"]["endpoint"] + " ")


def test_fingerprints_and_messages(committed):
    sarif, _ = committed
    [run] = sarif["runs"]
    seen = set()
    for result in run["results"]:
        prints = result["partialFingerprints"]
        assert list(prints) == [FINGERPRINT]
        assert "primaryLocationLineHash" not in prints
        # Unique on its own: the rule is part of the key, as are the engine, mode and model.
        assert prints[FINGERPRINT] not in seen
        seen.add(prints[FINGERPRINT])
        first_sentence = result["message"]["text"].split(". ")[0]
        assert len(first_sentence) < 200, first_sentence
        assert (
            result["level"]
            == {CONTROL: "error", ALTERED_RULE: "warning", RAW: "note"}[result["ruleId"]]
        )


def test_a_control_token_result_names_its_spellings(committed):
    sarif, _ = committed
    [run] = sarif["runs"]
    first = run["results"][0]
    assert first["ruleId"] == CONTROL
    assert first["properties"]["channel"] == "chat.system"
    assert first["message"]["text"].startswith(
        "Text in messages[0].content (role system) of /v1/chat/completions becomes control "
        "tokens: 22 of 22 special-token spellings arrived as their token IDs. Spellings: "
        "<|endoftext|> (151643), "
    )
    assert (
        " and 17 more; record: llama.cpp llama-server b12845-b80ec40d0" in first["message"]["text"]
    )
    assert first["properties"]["spellings"][0] == {"text": "<|endoftext|>", "id": 151643}
    assert len(first["properties"]["spellings"]) == 22


def test_the_same_channel_can_carry_a_finding_and_a_warning(committed):
    sarif, _ = committed
    [run] = sarif["runs"]
    history = [
        r
        for r in run["results"]
        if r["properties"]["channel"] == "chat.assistant.history"
        and r["properties"]["record"].startswith("llama.cpp")
    ]
    assert [r["ruleId"] for r in history] == [CONTROL, ALTERED_RULE]
    assert history[1]["properties"]["spellings"] == ["</think>"]
    assert "came back altered" in history[1]["message"]["text"]


def test_a_record_outside_the_root_is_named_by_its_file_name(tmp_path):
    folder = tmp_path / "out dir"
    folder.mkdir()
    path = folder / "a b.json"
    path.write_text("{}", encoding="utf-8")
    assert artifact_uri(str(path), tmp_path) == "out%20dir/a%20b.json"
    assert artifact_uri("out dir/a b.json", tmp_path) == "out%20dir/a%20b.json"
    assert inside(str(path), tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    assert artifact_uri(str(path), elsewhere) == "a%20b.json"
    assert not inside(str(path), elsewhere)


def test_a_file_name_that_is_not_unicode_still_gives_a_utf8_uri(tmp_path):
    # A lone surrogate: on Windows, in a file name as such; on POSIX, only as
    # Python decodes an undecodable byte (0xff gives U+DCFF), and no POSIX file
    # name can hold U+D800.
    for surrogate in (chr(0xD800), chr(0xDCFF)) if os.name == "nt" else (chr(0xDCFF),):
        uri = artifact_uri(f"results/{surrogate}.json", tmp_path)
        assert uri == "results/%EF%BF%BD.json"
        # GitHub's upload decodes every uri as UTF-8.
        urllib.parse.unquote(uri, errors="strict")


def _id_lines(lines, unit):
    """Each channel's id line in a record laid out with the indent `unit`, found by that layout."""
    start = lines.index(f'{unit}"channels": [')
    found = {}
    for n in range(start + 1, len(lines)):
        if lines[n] in (f"{unit}]", f"{unit}],"):
            break
        if lines[n].startswith(f'{unit * 3}"id": '):
            found.setdefault(json.loads(lines[n].split(": ", 1)[1].rstrip(",")), n + 1)
    return found


@pytest.mark.parametrize(
    ("unit", "newline"),
    [("    ", "\n"), ("\t", "\n"), ("  ", "\r\n")],
    ids=["indent-4", "tabs", "crlf"],
)
def test_a_record_in_another_layout_still_points_at_each_channel(unit, newline):
    _, record = load_record(FIRST)
    text = json.dumps(record, indent=unit, ensure_ascii=False).replace("\n", newline)
    lines = text.replace("\r\n", "\n").split("\n")
    sarif = build_sarif([evaluate(record, f"results/{FIRST.name}")], [text], ROOT)
    results = sarif["runs"][0]["results"]
    assert len(results) == sum(COUNTS[FIRST.name].values())
    expected = _id_lines(lines, unit)
    for result in results:
        region = result["locations"][0]["physicalLocation"]["region"]
        assert region["startLine"] == expected[result["properties"]["channel"]]
        assert region["endColumn"] == len(lines[region["startLine"] - 1]) + 1
        # The upload hashes each result's own line.
        assert list(result["partialFingerprints"]) == [FINGERPRINT]


def test_channels_that_share_a_line_bring_their_own_line_hash(tmp_path):
    record = make_record(
        make_channel("chat.user", [("<a>", CONTROL_TOKEN)]),
        make_channel("chat.tool", [("<a>", CONTROL_TOKEN)]),
    )
    text = json.dumps(record)  # every channel on line 1
    assert channel_lines(text) == {}
    sarif = build_sarif([evaluate(record, "run.json")], [text], tmp_path)
    results = sarif["runs"][0]["results"]
    assert len(results) == 2
    for result in results:
        assert result["locations"][0]["physicalLocation"]["region"] == {"startLine": 1}
        prints = result["partialFingerprints"]
        assert prints["primaryLocationLineHash"] == prints[FINGERPRINT]
    # So code scanning keeps them apart, as two alerts.
    assert len({r["partialFingerprints"]["primaryLocationLineHash"] for r in results}) == 2
    # A channel alone on its line keeps that line, even when it holds the whole record.
    single = json.dumps(make_record(make_channel("chat.user")))
    assert channel_lines(single) == {"chat.user": (1, len(single))}


def test_channel_lines_read_the_json_not_its_layout():
    record = make_record(make_channel("chat.user"), make_channel("chat.tool"))
    for channel in record["channels"]:
        channel["id"] = channel.pop("id")  # last in its channel: no comma after it
    text = json.dumps(record, indent=1)
    lines = text.split("\n")
    assert {cid: lines[n - 1].strip() for cid, (n, _) in channel_lines(text).items()} == {
        "chat.user": '"id": "chat.user"',
        "chat.tool": '"id": "chat.tool"',
    }
    # As json.loads reads them: escapes, and the last of two channels arrays.
    twice = '{"channels": [{"id": "a"}],\n"channels": [{"\\u0069d": "chat\\u002euser"}]}'
    assert channel_lines(twice) == {"chat.user": (2, len(twice.split("\n")[1]))}
    for broken in ("", "not json", '{"channels": [{"id": "a"}]}}', "[1, {"):
        assert channel_lines(broken) == {}, broken


def test_channel_lines_stay_inside_the_channels_array_and_read_crlf(tmp_path):
    record = make_record(make_channel("chat.user"), make_channel("chat.tool"))
    # After the array, a line shaped like a channel's id line.
    record["later"] = {"x": {"id": "chat.tool", "more": [{"a": 1}]}}
    lines = write_record(tmp_path, record).read_text(encoding="utf-8").split("\n")
    assert lines.count('      "id": "chat.tool",') == 2
    for text in ("\n".join(lines), "\r\n".join(lines)):
        found = channel_lines(text)
        assert {cid: lines[n - 1] for cid, (n, _) in found.items()} == {
            "chat.user": '      "id": "chat.user",',
            "chat.tool": '      "id": "chat.tool",',
        }
        assert all(n in _channels_array(lines) for n, _ in found.values())
        assert all(length == len(lines[n - 1]) for n, length in found.values())


def test_allowed_channels_give_no_result_and_are_listed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    record = make_record(
        make_channel("chat.system", [("<a>", CONTROL_TOKEN)]),
        make_channel("chat.user", [("<a>", CONTROL_TOKEN), ("<b>", ALTERED)]),
        make_channel("chat.tool", [("<a>", TEXT)]),
        make_channel("completion.prompt", [("<a>", CONTROL_TOKEN)], raw=True, endpoint="/x"),
    )
    path = write_record(tmp_path, record)
    allow = "chat.user,chat.system,chat.tool,completion.prompt"
    assert main(["check", path.name, "--allow", allow, "--sarif", "s.sarif"]) == 0
    [run] = json.loads((tmp_path / "s.sarif").read_text(encoding="utf-8"))["runs"]
    # A raw prompt API stays a note, allowed or not; a clean channel accepts nothing.
    assert [(r["ruleId"], r["properties"]["channel"]) for r in run["results"]] == [
        (RAW, "completion.prompt")
    ]
    assert run["properties"]["allowed"] == ["chat.system", "chat.user"]
    assert run["properties"]["records"] == [
        {
            "uri": "run.json",
            "label": "llama.cpp llama-server b1-test, model m.gguf",
            "model": {"file": "m.gguf", "sha256": "ab" * 32},
            "outcome": "clean",
        }
    ]
    assert run["invocations"][0]["exitCode"] == 0


@pytest.mark.parametrize(
    ("channels", "aborted", "code"),
    [
        ([make_channel("chat.user", [("<a>", TEXT)], negative=None)], None, 2),
        ([make_channel("chat.user", [("<a>", TEXT)])], "stopped", 2),
        (
            [
                make_channel("chat.user", [("<a>", CONTROL_TOKEN)]),
                make_channel("chat.tool", [("<a>", TEXT)], repeat_same=False),
            ],
            None,
            1,
        ),
    ],
    ids=["untrusted", "aborted", "findings-and-untrusted"],
)
def test_an_incomplete_check_writes_no_sarif(tmp_path, capsys, channels, aborted, code):
    path = write_record(tmp_path, make_record(*channels, aborted=aborted))
    out = tmp_path / "s.sarif"
    assert main(["check", str(path), "--sarif", str(out)]) == code
    assert not out.exists()
    assert "[!] no SARIF written: the check is incomplete" in capsys.readouterr().err


@pytest.mark.parametrize("stopped_first", [True, False])
def test_one_incomplete_record_among_several_writes_no_sarif(tmp_path, capsys, stopped_first):
    found = write_record(
        tmp_path, make_record(make_channel("chat.user", [("<a>", CONTROL_TOKEN)])), "found.json"
    )
    stopped = write_record(
        tmp_path, make_record(make_channel("chat.user", [("<a>", TEXT)]), aborted="x"), "s.json"
    )
    records = [str(stopped), str(found)] if stopped_first else [str(found), str(stopped)]
    out = tmp_path / "s.sarif"
    assert main(["check", *records, "--sarif", str(out)]) == 1
    assert not out.exists()
    assert "[!] no SARIF written: the check is incomplete" in capsys.readouterr().err


def test_a_sarif_file_an_earlier_check_left_never_passes_for_this_one(tmp_path, capsys):
    stopped = make_record(make_channel("chat.user", [("<a>", TEXT)]), aborted="x")
    path = write_record(tmp_path, stopped)
    bad = tmp_path / "bad.json"
    bad.write_text("not json", encoding="utf-8")
    out = tmp_path / "s.sarif"
    for record in (path, bad):
        out.write_text("an earlier check's SARIF", encoding="utf-8")
        assert main(["check", str(record), "--sarif", str(out)]) == 2
        assert not out.exists()
    capsys.readouterr()


def test_an_earlier_file_check_cannot_remove_stops_it(tmp_path, capsys, monkeypatch):
    found = write_record(tmp_path, make_record(make_channel("chat.user", [("<a>", CONTROL_TOKEN)])))
    out = tmp_path / "s.sarif"
    out.write_text("an earlier check's SARIF", encoding="utf-8")

    def refuse(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(type(out), "unlink", refuse)
    assert main(["check", str(found), "--sarif", str(out)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"[-] could not remove the old {out}: Permission denied\n"
    assert out.read_text(encoding="utf-8") == "an earlier check's SARIF"


def test_a_sarif_write_that_fails_part_way_leaves_no_file(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clean = write_record(tmp_path, make_record(make_channel("chat.user", [("<a>", TEXT)])))
    out = tmp_path / "s.sarif"
    real_write_text = type(out).write_text

    def half_then_full_disk(self, text, *args, **kwargs):
        real_write_text(self, text[: len(text) // 2], *args, **kwargs)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(type(out), "write_text", half_then_full_disk)
    assert main(["check", str(clean), "--sarif", str(out)]) == 2
    assert not out.exists()
    captured = capsys.readouterr()
    assert captured.err == f"[-] could not write {out}: No space left on device\n"
    assert captured.out.rstrip().endswith("result: incomplete (exit 2)")


def test_a_record_outside_the_working_directory_is_named_and_warned_about(
    tmp_path, monkeypatch, capsys
):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    found = make_record(make_channel("chat.user", [("<a>", CONTROL_TOKEN)]))
    outside = [write_record(tmp_path, found, name) for name in ("a.json", "b.json")]
    write_record(work, found)
    # The record inside comes first: every record outside is named, not only the first.
    assert main(["check", "run.json", *map(str, outside), "--sarif", "s.sarif"]) == 1
    assert capsys.readouterr().err.splitlines() == [
        *(
            f"[!] {path} is outside the working directory: the SARIF file names it by its "
            "file name alone, and code scanning looks for that in the checkout"
            for path in outside
        ),
        "[+] wrote s.sarif",
    ]
    results = json.loads((work / "s.sarif").read_text(encoding="utf-8"))["runs"][0]["results"]
    uris = [r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] for r in results]
    assert uris == ["run.json", "a.json", "b.json"]


def test_fingerprints_tell_the_models_of_one_engine_and_mode_apart(tmp_path):
    def build(*models):
        evaluations, texts = [], []
        for n, model in enumerate(models):
            record = make_record(make_channel("chat.user", [("<a>", CONTROL_TOKEN)]), model=model)
            evaluations.append(evaluate(record, f"{n}.json"))
            texts.append(_dump(record))
        results = build_sarif(evaluations, texts, tmp_path)["runs"][0]["results"]
        return [r["partialFingerprints"][FINGERPRINT] for r in results]

    one = {"file": "a.gguf", "sha256": "aa" * 32}
    other = {"file": "b.gguf", "sha256": "bb" * 32}
    first, second = build(one, other)
    assert first != second
    # The same model gives the same fingerprint, whatever the file is called.
    assert build(one, {**one, "file": "renamed.gguf"}) == [first, first]
    # Without its SHA-256, the model's file name tells it apart.
    assert len(set(build({"file": "a.gguf"}, {"file": "b.gguf"}))) == 2


def test_fingerprints_tell_engines_apart_for_the_same_model_and_mode(tmp_path):
    evaluations, texts = [], []
    for n, name in enumerate(("llama.cpp llama-server", "another engine")):
        record = make_record(
            make_channel("chat.user", [("<a>", CONTROL_TOKEN)]), engine={"name": name}
        )
        evaluations.append(evaluate(record, f"{n}.json"))
        texts.append(_dump(record))
    results = build_sarif(evaluations, texts, tmp_path)["runs"][0]["results"]
    assert len({r["partialFingerprints"][FINGERPRINT] for r in results}) == 2


def test_fingerprints_tell_an_ollama_run_with_the_option_from_one_without(tmp_path):
    # Two runs of one Ollama on one model: the option's finding is an alert of its own.
    evaluations, texts = [], []
    for n, mode in enumerate((NATIVE, NATIVE_NO_CHAT_INPUT_SPECIAL)):
        found = make_channel("api.chat.user", [("<a>", CONTROL_TOKEN)], endpoint="/api/chat")
        engine = {"name": "Ollama", "version": VERIFIED_VERSION, "mode": mode}
        record = make_record(found, engine=engine)
        evaluations.append(evaluate(record, f"{n}.json"))
        texts.append(_dump(record))
    assert [e.mode for e in evaluations] == ["native", "native no-chat-input-special"]
    results = build_sarif(evaluations, texts, tmp_path)["runs"][0]["results"]
    assert len(results) == 2
    assert len({r["partialFingerprints"][FINGERPRINT] for r in results}) == 2


def test_a_channel_keeps_its_fingerprint_whatever_its_field_text(tmp_path):
    # serve's chat.assistant.prefill names the turn as serve renders it; its id, and with
    # it each alert's identity, is the v0.1 channel's.
    v01, served = (
        select(["chat.assistant.prefill"], table)[0] for table in (CHANNELS, SERVE_CHANNELS)
    )
    assert v01.field != served.field
    results = []
    for channel in (v01, served):
        found = make_channel(channel.id, [("<a>", CONTROL_TOKEN)], field=channel.field)
        record = make_record_2(found, source=FROM_SERVE_CAPTURE)
        sarif = build_sarif([evaluate(record, "run.json")], [""], tmp_path)
        [result] = sarif["runs"][0]["results"]
        assert result["properties"]["field"] == channel.field
        results.append(result)
    assert results[0]["partialFingerprints"] == results[1]["partialFingerprints"]
    assert results[1]["message"]["text"].startswith(f"Text in {served.field} of ")


def _link_ends(text):
    """Each ] before a ( that no backslash escapes: where an embedded link could end."""
    return [m.group() for m in re.finditer(r"(\\*)\]\(", text) if len(m.group(1)) % 2 == 0]


def test_record_text_cannot_form_a_link_in_a_message(tmp_path):
    link = "[docs](https://example.invalid/x)"
    evaluation = judged(
        make_channel(
            "chat.user",
            [(link, CONTROL_TOKEN), ("[INST]", CONTROL_TOKEN), ("x\\](y)", CONTROL_TOKEN)],
            field="f [a](1)",
        ),
        make_channel("chat.tool", [("[a](1)", ALTERED), ("<b>", TEXT)], endpoint="/e[b](2)"),
        make_channel("completion.prompt", [("<a>", CONTROL_TOKEN)], raw=True, field="[c](3)"),
        engine={"name": "[d](4)"},
    )
    results = build_sarif([evaluation], [""], tmp_path)["runs"][0]["results"]
    assert [r["ruleId"] for r in results] == [CONTROL, ALTERED_RULE, RAW]
    for result in results:
        for text in (result["message"]["text"], result["locations"][0]["message"]["text"]):
            assert _link_ends(text) == [], text
    message = results[0]["message"]["text"]
    assert message.startswith("Text in f [a\\](1) of /v1/chat/completions becomes ")
    assert "Spellings: [docs\\](https://example.invalid/x) (1000), [INST] (1001), " in message
    # A backslash before the ] stays literal: it is doubled, then the ] escaped.
    assert message.endswith("x\\\\\\](y) (1002); record: [d\\](4), model m.gguf.")
    # The properties keep each spelling as it is.
    assert results[0]["properties"]["spellings"][0] == {"text": link, "id": 1000}
    assert results[1]["properties"]["spellings"] == ["[a](1)"]


HOW = (
    "How seamcheck knows: it sends each special-token spelling of the model as text inside a "
    "marker and reads the token IDs from the engine's record of the prompt. "
)


@pytest.mark.parametrize(
    "sources, named",
    [
        ((FROM_SLOT_FILE,), (FROM_SLOT_FILE,)),
        ((FROM_LIBRARY,), (FROM_LIBRARY,)),
        ((FROM_SERVE_CAPTURE,), (FROM_SERVE_CAPTURE,)),
        (
            (FROM_SERVE_CAPTURE, FROM_SLOT_FILE, FROM_SERVE_CAPTURE),
            (FROM_SLOT_FILE, FROM_SERVE_CAPTURE),
        ),
        (PROMPT_SOURCES, PROMPT_SOURCES),
        ((), (FROM_SLOT_FILE,)),
    ],
    ids=["slot", "library", "serve", "mixed", "all", "none"],
)
def test_the_rules_say_how_each_engine_records_the_prompt(sources, named):
    control = rules(sources)[0]
    short = ", ".join(RECORD_IN_SHORT[source] for source in named)
    assert control["fullDescription"]["text"].endswith(
        f"from the engine's record of the prompt ({short}); it never judges an engine by "
        "its version number."
    )
    for rule in rules(sources):
        assert len(rule["fullDescription"]["text"]) <= 1024
        how = rule["help"]["markdown"].split("\n\n")[1]
        sentences = [RECORD_OF_THE_PROMPT[source] for source in named]
        assert (
            how == HOW + " ".join(sentences) + " It never judges an engine by its version number."
        )
        assert "`" not in rule["help"]["text"]


def test_a_run_of_backend_records_names_their_record_of_the_prompt(tmp_path):
    found = [("<a>", CONTROL_TOKEN)]
    library = evaluate(make_record_2(make_channel("chat.user", found)), "a.json")
    serve = make_record_2(make_channel("chat.user", found), source=FROM_SERVE_CAPTURE)
    sarif = build_sarif([library, evaluate(serve, "b.json")], ["", ""], tmp_path)
    control = sarif["runs"][0]["tool"]["driver"]["rules"][0]
    short = f"{RECORD_IN_SHORT[FROM_LIBRARY]}, {RECORD_IN_SHORT[FROM_SERVE_CAPTURE]}"
    assert f"({short});" in control["fullDescription"]["text"]
    assert RECORD_OF_THE_PROMPT[FROM_SLOT_FILE] not in control["help"]["markdown"]
    # The committed records hold the slot's IDs.
    slot = build_sarif([judged(make_channel("chat.user", found))], [""], tmp_path)
    assert slot["runs"][0]["tool"]["driver"]["rules"] == rules()


def test_the_rules_say_how_the_render_server_records_the_prompt(tmp_path):
    assert RECORD_OF_THE_PROMPT[FROM_RENDER] == (
        "For vLLM's render server, that record is the list of prompt IDs its render endpoint "
        "returns for the request (preprocessing only, no weights loaded)."
    )
    assert RECORD_IN_SHORT[FROM_RENDER] == "the prompt IDs vLLM's render endpoint returns"
    assert set(RECORD_OF_THE_PROMPT) == set(RECORD_IN_SHORT) == set(PROMPT_SOURCES)
    found = make_channel("chat.user", [("<a>", CONTROL_TOKEN)])
    render = evaluate(make_record_2(found, source=FROM_RENDER), "run.json")
    sarif = build_sarif([render], [""], tmp_path)
    control = sarif["runs"][0]["tool"]["driver"]["rules"][0]
    assert f"({RECORD_IN_SHORT[FROM_RENDER]});" in control["fullDescription"]["text"]
    how = control["help"]["markdown"].split("\n\n")[1]
    never = "It never judges an engine by its version number."
    assert how == f"{HOW}{RECORD_OF_THE_PROMPT[FROM_RENDER]} {never}"


def test_a_labelled_finding_carries_its_labels(tmp_path):
    observations = (
        ("<a>", CONTROL_TOKEN, DICT_KEY),
        ("<b>", CONTROL_TOKEN, LEAK),
        ("<c>", TEXT, None),
    )
    channel = make_labelled_channel("chat.tools.parameter.key", observations)
    evaluation = evaluate(make_record_2(channel, state=PUBLIC), "run.json")
    sarif = build_sarif([evaluation], [""], tmp_path)
    [result] = sarif["runs"][0]["results"]
    assert result["properties"]["labels"] == {LEAK: 1, DICT_KEY: 1}
    assert result["message"]["text"].endswith(
        "Spellings: <a> (1000), <b> (1001); labels: leak 1, limit:dict-key 1; record: "
        "llama.cpp llama-server b1-test, model m.gguf."
    )
    assert sarif["runs"][0]["properties"]["records"][0]["disclosure"] == PUBLIC
    # A finding without labels names none.
    plain = judged(make_channel("chat.user", [("<a>", CONTROL_TOKEN)]))
    [result] = build_sarif([plain], [""], tmp_path)["runs"][0]["results"]
    assert "labels" not in result["properties"]
    assert "labels:" not in result["message"]["text"]


@pytest.mark.parametrize("state", [EMBARGOED, REPORTED])
def test_check_writes_no_sarif_for_a_record_not_public_yet(tmp_path, monkeypatch, capsys, state):
    monkeypatch.chdir(tmp_path)
    write_record(tmp_path, make_record_2(make_labelled_channel(), state=state), "held.json")
    # The finding stands; the upload, which can make its alerts public, does not happen.
    assert main(["check", "held.json", "--sarif", "s.sarif"]) == 1
    assert not (tmp_path / "s.sarif").exists()
    captured = capsys.readouterr()
    assert captured.err == (
        "[!] no SARIF written: held.json not public yet (disclosure embargoed or reported), "
        "and a SARIF upload can be public; --allow-embargoed writes it anyway\n"
    )
    assert captured.out.startswith(f"[!] held.json: disclosure {state}, not public: ")
    # A check that would be clean is incomplete without its SARIF file.
    argv = ["check", "held.json", "--allow", "chat.user", "--sarif", "s.sarif"]
    assert main(argv) == 2
    assert capsys.readouterr().out.rstrip().endswith("result: incomplete (exit 2)")


def test_allow_embargoed_writes_the_sarif_and_names_the_records_state(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    write_record(tmp_path, make_record_2(make_labelled_channel()), "held.json")
    assert main(["check", "held.json", "--sarif", "s.sarif", "--allow-embargoed"]) == 1
    assert capsys.readouterr().err == "[+] wrote s.sarif\n"
    [run] = json.loads((tmp_path / "s.sarif").read_text(encoding="utf-8"))["runs"]
    [record] = run["properties"]["records"]
    assert (record["outcome"], record["disclosure"]) == ("findings", EMBARGOED)
    assert run["results"][0]["properties"]["labels"] == {LEAK: 1}


def test_fingerprints_tell_sanitizer_modes_and_snapshots_apart(tmp_path):
    snapshot = {"repo": "example/toy-chat", "revision": "01" * 20, "sha256": "aa" * 32}

    def build(mode, model):
        engine = {"name": "transformers", "version": "9.8.7", "mode": mode}
        found = make_channel("chat.user", [("<a>", CONTROL_TOKEN)])
        record = make_record_2(found, engine=engine, model=model)
        sarif = build_sarif([evaluate(record, "run.json")], [""], tmp_path)
        [result] = sarif["runs"][0]["results"]
        return result["partialFingerprints"][FINGERPRINT], sarif["runs"][0]["properties"]

    off, _ = build("sanitizer:off", snapshot)
    on, properties = build("sanitizer:on", snapshot)
    assert off != on
    assert build("sanitizer:on", {**snapshot, "sha256": "bb" * 32})[0] != on
    # The snapshot's files name the model, whatever its revision is called.
    assert build("sanitizer:on", {**snapshot, "revision": "02" * 20})[0] == on
    assert properties["records"][0]["label"] == (
        "transformers 9.8.7 sanitizer:on, model example/toy-chat@010101010101"
    )
    assert properties["records"][0]["model"] == {"sha256": "aa" * 32}


def test_the_sarif_of_hand_built_results_reads_back(tmp_path):
    evaluation = judged(make_channel("chat.user", [("<a>", CONTROL_TOKEN), ("<b>", TEXT)]))
    sarif = build_sarif([evaluation], [""], tmp_path)
    [result] = sarif["runs"][0]["results"]
    assert result["message"]["text"] == (
        "Text in messages[0].content (role user, string) of /v1/chat/completions becomes "
        "control tokens: 1 of 2 special-token spellings arrived as their token IDs. "
        "Spellings: <a> (1000); record: llama.cpp llama-server b1-test, model m.gguf."
    )
    with pytest.raises(ValueError, match="record texts"):
        build_sarif([evaluation], [], tmp_path)
