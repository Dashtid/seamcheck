"""The committed run records and tracked files: well formed, sane, and free of local detail.

The rules are functions, so that schema 2 records run_probe makes over the fakes are held to
them too, for each prompt source, beside the committed schema 1 records.
"""

import hashlib
import ipaddress
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path

import pytest

from seamcheck import __version__, cli, disclosure, ollama_lab
from seamcheck.backend import APPLY_TEMPLATE, COUNT, CROSS_CHECKS, REPLAY, SKIPPED_NO_COUNT, Sent
from seamcheck.channels import (
    CHANNEL_IDS,
    CHANNELS,
    CHAT,
    KEY_STRING,
    MESSAGES,
    OAI_COMPLETIONS,
    RESPONSES,
    VALUE,
)
from seamcheck.client import Client
from seamcheck.gate import (
    CLEAN,
    FINDINGS,
    FROM_LIBRARY,
    FROM_RENDER,
    FROM_SERVE_CAPTURE,
    FROM_SLOT_FILE,
    PROMPT_SOURCES,
    evaluate,
    load_record,
)
from seamcheck.gguf import TOKEN_TYPE_NAMES, USER_DEFINED
from seamcheck.helper import HelperClient
from seamcheck.hf_channels import LIBRARY_CHANNELS, SERVE_CHANNELS
from seamcheck.lab import NO_CHAT_INPUT_SPECIAL, NO_CHAT_INPUT_SPECIAL_MODE
from seamcheck.labels import (
    DICT_KEY,
    KEY_OBJECT,
    LABELS,
    LEAK,
    OUTSIDE_CONTROL_SET,
    PLACEMENTS,
    label_for,
)
from seamcheck.markers import NEGATIVE_CONTROL, control_marker
from seamcheck.ollama_channels import (
    API_CHAT,
    API_GENERATE,
    OLLAMA_CHANNEL_IDS,
    OLLAMA_CHANNELS,
    QWEN3_LIBRARY_TEMPLATE_SHA256,
    finish,
    json_escaped_channels,
)
from seamcheck.ollama_lab import (
    CHAT_INPUT_SPECIAL_ENV,
    CHAT_INPUT_SPECIAL_FLAGS,
    GO_TEMPLATE,
    NATIVE,
    NATIVE_NO_CHAT_INPUT_SPECIAL,
    PORT_PLACEHOLDER,
    RECORD_MODES,
    RENDER_MODE,
    lab_env,
)
from seamcheck.probe import (
    ALTERED,
    CONTROL_TOKEN,
    ERROR,
    JSON_ESCAPED,
    NOT_RENDERED,
    NOT_SUPPORTED_STATUS,
    RAW,
    REJECTED,
    RESIDUE,
    SKIPPED_NOT_SENDABLE,
    SWAP_SANITIZED,
    TEXT,
    VERDICTS,
    diff_region,
    not_served,
    rebuild_probe_tokens,
    specials_moved,
    tokens_sha256,
)
from seamcheck.report import compare, overall, record_label, table
from seamcheck.vllm_backend import RenderBackend
from seamcheck.vllm_channels import RENDER_CHANNELS

ROOT = Path(__file__).resolve().parent.parent
RECORDS = sorted((ROOT / "results").glob("*.json"))
FIRST = ROOT / "results" / "2026-12-03-llama.cpp-b12845-qwen3-0.6b-q8_0.json"
# The second result: one Ollama record per mode, native first, side by side in the README.
OLLAMA_PAIR = (
    ROOT / "results" / "2026-12-05-ollama-0.40.19-qwen3-0.6b-q8_0-native.json",
    ROOT / "results" / "2026-12-05-ollama-0.40.19-qwen3-0.6b-q8_0-go-template.json",
)
# The third result: a second model family on the first result's engine.
THIRD = ROOT / "results" / "2026-12-06-llama.cpp-b12845-llama-3.2-1b-instruct-q4_k_m.json"
# Made before observations kept their cached-token counts and text verdicts
# their spelling; every later record carries both.
PREDATES_CACHED_AND_SPELLING = frozenset({FIRST})
# Made before records listed numbered-spelling families and their summaries
# the channels not served for the model; every later record carries both.
PREDATES_FAMILIES = frozenset({FIRST, *OLLAMA_PAIR})
OLLAMA = "Ollama"
# The record schemas seamcheck writes: 0.1 wrote 1.
SCHEMAS = frozenset({1, 2})
# The modes that ask for the sanitizer, by engine: on for the library and serve, and the render
# server's request (each request asks) and server (the server's default asks).
SANITIZER_ON = {
    "transformers": frozenset({"sanitizer:on"}),
    "transformers-serve": frozenset({"sanitizer:on"}),
    "vllm-render": frozenset({"sanitizer:request", "sanitizer:server"}),
}
# The prompt sources whose engine reports no prompt length: the library, and the render server,
# which answers no usage.
UNCOUNTED = (FROM_LIBRARY, FROM_RENDER)

# Local paths, on decoded strings (one backslash is one backslash): a drive
# path, a user home in either slash style, a UNC share, WSL's share in either
# slash style and its mounts, a Unix system folder, and anything under a
# home's .ssh.
LOCAL = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?![\\/])"
    r"|[\\/]Users[\\/]"
    r"|/home/(?!runner/)[^/\s]"
    r"|(?<![\\])\\\\[A-Za-z0-9][\w$.-]*\\"
    r"|[\\/]{2}wsl(?:\$|\.localhost)"
    r"|(?<![\w.])/mnt/[a-z]/"
    r"|(?<![\w.])/(?:root|opt|srv|tmp|var)/"
    r"|~[\\/]\.ssh",
    re.IGNORECASE,
)
# /props fields that can carry a local path or a secret, and the backend's: a
# captured prompt's file, the snapshot's folder, a Hugging Face token.
BANNED_KEYS = {
    "model_path",
    "model_alias",
    "connect_code",
    "ui_settings",
    "media_marker",
    "capture",
    "snapshot_path",
    "hf_token",
}
# Local paths tracked tests hold on purpose, each in the one file that needs it: a
# fake server's model path that a record must drop, and a URL the client refuses.
SYNTHETIC_PATHS = {
    "tests/_build.py": ("/srv/private/model.gguf",),
    "tests/test_client.py": ("file:///tmp/x",),
}


def _walk(value, keys):
    if isinstance(value, dict):
        for key, item in value.items():
            keys.append(key)
            yield from _walk(item, keys)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item, keys)
    elif isinstance(value, str):
        yield value


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _is_ollama(record):
    return record.get("engine", {}).get("name") == OLLAMA


OLLAMA_RECORDS = [p for p in RECORDS if _is_ollama(_load(p))]


def test_the_first_record_is_committed():
    assert FIRST in RECORDS


def test_the_ollama_records_are_committed():
    assert set(OLLAMA_PAIR) <= set(RECORDS)
    records = [_load(path) for path in OLLAMA_PAIR]
    assert [record["engine"]["mode"] for record in records] == [NATIVE, GO_TEMPLATE]
    # The README claims the slot walk for both, so its premises must be on record.
    assert [walk_premises_missing(record) for record in records] == [None, None]


def prompt_source(record):
    """Where the record's token IDs come from (gate.PROMPT_SOURCES); schema 1 holds a slot's."""
    if record["schema"] == 1:
        assert "prompt_ids" not in record["engine"]
        return FROM_SLOT_FILE
    source = record["engine"]["prompt_ids"]["source"]
    assert source in PROMPT_SOURCES, source
    return source


def _ipv4_loopback(host):
    try:
        address = ipaddress.ip_address(host)
    except ValueError:  # a name, or nothing
        return False
    return address.version == 4 and address.is_loopback


def check_base_url(source, base_url):
    """The library has no server and so no address; any other engine has an IPv4 loopback one."""
    if source == FROM_LIBRARY:
        assert base_url is None, base_url
        return
    assert isinstance(base_url, str), base_url
    assert _ipv4_loopback(urllib.parse.urlsplit(base_url).hostname or ""), base_url


def check_no_local_detail(record):
    """Assert no string, value or key, holds a local path, no key is one that can, and the
    address is loopback. Schema 2 keys maps by file name, which must never be a path."""
    keys: list[str] = []
    for text in _walk(record, keys):
        assert not LOCAL.search(text), f"local path in {text[:80]!r}"
    for key in keys:
        assert not LOCAL.search(key), f"local path in the key {key[:80]!r}"
    assert not BANNED_KEYS & set(keys)
    check_base_url(prompt_source(record), record["run"]["base_url"])


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_record_has_no_local_detail(path):
    check_no_local_detail(_load(path))


def allowed_cross_checks(record):
    """What an entry's cross_check may say: a slot run's render matched; a backend's check
    (backend.CROSS_CHECKS) passed, or was skipped for a text it may not send back or, a
    count check, for an answer other than HTTP 200, which reports no prompt length."""
    if prompt_source(record) == FROM_SLOT_FILE:
        return {"match"}
    return {*CROSS_CHECKS, SKIPPED_NOT_SENDABLE, SKIPPED_NO_COUNT}


EVIDENCE_KEYS = {"placement", "in_control_set", "sanitizer_effective"}


def evidence_label(probe, raw_prompt, where):
    """The label labels.label_for gives an observation over its evidence and the verdict it
    had before any drift; None for the negative control or an observation without evidence."""
    evidence = probe.get("evidence")
    if probe["literal"] == NEGATIVE_CONTROL or evidence is None:
        return None
    assert isinstance(evidence, dict) and set(evidence) == EVIDENCE_KEYS, where
    assert evidence["placement"] in PLACEMENTS, where
    assert isinstance(evidence["sanitizer_effective"], bool), where
    in_control_set = evidence["in_control_set"]
    assert isinstance(in_control_set, bool) or (
        in_control_set is None and not evidence["sanitizer_effective"]
    ), where
    return label_for(
        probe.get("verdict_before_drift", probe["verdict"]),
        sanitizer_effective=evidence["sanitizer_effective"],
        raw_prompt=raw_prompt,
        placement=evidence["placement"],
        in_control_set=in_control_set,
    )


def check_observation(record, probe, where, raw_prompt=False):
    """Assert an observation's window shape and label agree with its verdict and evidence.

    swap-sanitized is the sanitizer's own encoding of a spelling that arrived as text, so it
    needs the sanitizer in effect; residue is a marked value printed with its markers, so it
    goes with the label leak. A label is one of labels.LABELS, on a real spelling's
    control-token verdict where the sanitizer was in effect, and it is the one label_for
    gives over the observation's evidence and its channel's `raw_prompt`. A drift leaves
    the label None and keeps it in label_before_drift. Schema 1 has none of these.
    """
    verdict = probe.get("verdict_before_drift", probe["verdict"])
    drifted = "verdict_before_drift" in probe
    evidence = probe.get("evidence")
    effective = isinstance(evidence, dict) and evidence.get("sanitizer_effective") is True
    shape = probe.get("shape")
    if shape == SWAP_SANITIZED:
        assert effective and verdict == TEXT, where
    elif shape == RESIDUE:
        assert probe.get("label_before_drift" if drifted else "label") == LEAK, where
    elif verdict in (CONTROL_TOKEN, TEXT):
        # Nothing around the marker changed: the window is its own tokens.
        assert shape == "swap", where
    if record["schema"] == 1:
        assert not {"label", "label_before_drift", "evidence"} & set(probe), where
        return
    label = probe.get("label")
    if label is not None:
        assert label in LABELS and effective, where
        assert probe["verdict"] == CONTROL_TOKEN and probe["literal"] != NEGATIVE_CONTROL, where
    expected = evidence_label(probe, raw_prompt, where)
    stored = (label, probe.get("label_before_drift"))
    assert stored == ((None, expected) if drifted else (expected, None)), where


def check_channel_labels(record, channel):
    """A backend run's channel counts its observations' labels; any other channel has none."""
    if not any("label" in probe for probe in channel["probes"]):
        assert "labels" not in channel, channel["id"]
        return
    assert record["schema"] != 1, channel["id"]
    counts = {name: sum(p.get("label") == name for p in channel["probes"]) for name in LABELS}
    assert channel["labels"] == counts, channel["id"]


def check_sane(record):
    """Assert the run finished, its method's checks held, and each observation is consistent."""
    assert record["schema"] in SCHEMAS
    assert "aborted" not in record["run"]
    summary = overall(record["channels"])
    assert summary["negative_control_clean"] is True
    assert summary["controls_stable"] is True
    cross_checks = allowed_cross_checks(record)
    held = [h["text"] for h in record["held_back"]]
    for channel in record["channels"]:
        check_channel_labels(record, channel)
        for probe in channel["probes"]:
            check_observation(
                record, probe, (channel["id"], probe["literal"]), channel["raw_prompt"]
            )
        if not_served(channel):
            # The endpoint refused the control as not supported for the model,
            # so nothing more went through it, and each probe says why.
            assert channel["control"]["status"] == NOT_SUPPORTED_STATUS, channel["id"]
            assert {p["error"] for p in channel["probes"]} == {"control request failed"}
            continue
        assert channel["control"]["ok"] is True, channel["id"]
        assert channel["control"]["repeat_same"] is True, channel["id"]
        if "cross_check" in channel["control"]:
            assert channel["control"]["cross_check"] in cross_checks, channel["id"]
        for probe in channel["probes"]:
            where = (channel["id"], probe["literal"])
            assert probe["verdict"] in VERDICTS
            assert probe["literal"] not in held
            assert not any(h in (probe.get("excerpt") or "") for h in held)
            if "cross_check" in probe:
                assert probe["cross_check"] in cross_checks, where
    if record["schema"] != 1:
        check_schema_2(record)


def check_schema_2(record):
    """Assert what a schema 2 record says of its run agrees with its observations.

    A backend run records evidence for every observation. The engine names, per endpoint,
    the checks its entries and its positive control went through, skipped ones left out; a
    slot run's one check is its render (apply-template), which its entries record as
    matched. A mode of its engine's SANITIZER_ON goes with the sanitizer requested, and an
    observation with the sanitizer in effect with a positive control that passed on its
    endpoint. The disclosure lists exactly the leaks the evidence gives, in every state: none
    lists none, and public keeps them listed.
    """
    engine = record["engine"]
    source = prompt_source(record)
    ran: dict[str, set[str]] = {}
    leaks = []
    if source != FROM_SLOT_FILE:
        allowed = allowed_cross_checks(record)
        for endpoint, result in engine["sanitizer"]["liveness"].items():
            checks = result["cross_check"]
            assert isinstance(checks, dict) and set(checks) <= {"control", "probe"}, endpoint
            assert set(checks.values()) <= allowed, endpoint
            ran.setdefault(endpoint, set()).update(set(checks.values()) & set(CROSS_CHECKS))
    for channel in record["channels"]:
        for entry in (channel["control"], *channel["probes"]):
            if "cross_check" in entry:
                names = ran.setdefault(channel["endpoint"], set())
                if source == FROM_SLOT_FILE:
                    names.add(APPLY_TEMPLATE)
                elif entry["cross_check"] in CROSS_CHECKS:
                    names.add(entry["cross_check"])
        for probe in channel["probes"]:
            where = (channel["id"], probe["literal"])
            if source != FROM_SLOT_FILE:
                assert set(probe.get("evidence") or ()) == EVIDENCE_KEYS, where
            if (probe.get("evidence") or {}).get("sanitizer_effective") is True:
                liveness = engine["sanitizer"]["liveness"].get(channel["endpoint"]) or {}
                assert liveness.get("passed") is True, where
            if evidence_label(probe, channel["raw_prompt"], where) == LEAK:
                leaks.append({"channel": channel["id"], "literal_id": probe.get("id")})
    recorded = engine["prompt_ids"]["cross_check"]
    for names in recorded.values():
        assert len(set(names)) == len(names) and set(names) <= set(CROSS_CHECKS), names
    assert {endpoint: set(names) for endpoint, names in recorded.items()} == {
        endpoint: names for endpoint, names in ran.items() if names
    }
    if source != FROM_SLOT_FILE:
        requested = engine["sanitizer"]["requested"]
        assert isinstance(requested, bool)
        assert (engine["mode"] in SANITIZER_ON[engine["name"]]) is requested
    assert record["disclosure"]["leaks"] == leaks


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_record_is_sane(path):
    check_sane(_load(path))


LLAMA_SERVER_NAME = "llama.cpp llama-server"
TEMPLATED_CHAT = frozenset(channel.id for channel in CHANNELS if channel.templated_chat)
OLLAMA_TEMPLATED_CHAT = frozenset(c.id for c in OLLAMA_CHANNELS if c.templated_chat)
# llama.cpp also takes the option from this variable, set to any value.
NO_CHAT_INPUT_SPECIAL_ENV = "LLAMA_ARG_NO_CHAT_INPUT_SPECIAL"


def _long_flags(args):
    """A command line's arguments as llama.cpp reads them: a long flag's underscores are dashes."""
    if not isinstance(args, list):
        return set()
    return {arg.replace("_", "-") if arg.startswith("--") else arg for arg in map(str, args)}


def _check_render_checks_kept(record, templated):
    """Assert each observation of the `templated` channels that holds a prompt, and each
    such channel's control that passed, holds a render check."""
    for channel in record["channels"]:
        if channel["id"] not in templated:
            continue
        if channel["control"].get("ok") is True:
            assert "cross_check" in channel["control"], channel["id"]
        for probe in channel["probes"]:
            if "prompt_ids_sha256" in probe:
                assert "cross_check" in probe, (channel["id"], probe["literal"])


def _check_render_checks_skipped(record, started_by):
    """Assert a slot run of the option, started by `started_by`, names no render check and
    holds none."""
    engine = record["engine"]
    assert engine["started_by"] == started_by
    assert prompt_source(record) == FROM_SLOT_FILE
    assert engine["prompt_ids"]["cross_check"] == {}
    for channel in record["channels"]:
        for entry in (channel["control"], *channel["probes"]):
            assert "cross_check" not in entry, channel["id"]


def _check_ollama_chat_input_special(record):
    """check_chat_input_special for an Ollama record: the option comes from Ollama's
    environment alone. Its mode names the option exactly where the record's environment holds
    LLAMA_ARG_CHAT_INPUT_SPECIAL=0, a default record's holds no such key, and no runner
    command line holds a flag that would beat it."""
    engine = record["engine"]
    mode = engine.get("mode")
    assert mode in RECORD_MODES, mode
    flagged = mode == NATIVE_NO_CHAT_INPUT_SPECIAL
    env = engine.get("env", {})
    assert isinstance(env, dict)
    assert (env.get(CHAT_INPUT_SPECIAL_ENV) == "0") is flagged, env.get(CHAT_INPUT_SPECIAL_ENV)
    if not flagged:
        assert CHAT_INPUT_SPECIAL_ENV not in env
    assert NO_CHAT_INPUT_SPECIAL_ENV not in env
    for args in (engine.get("args"), (engine.get("runner") or {}).get("args")):
        assert not CHAT_INPUT_SPECIAL_FLAGS & _long_flags(args), args
    if flagged:
        _check_render_checks_skipped(record, "seamcheck ollama-lab")
    elif prompt_source(record) == FROM_SLOT_FILE:
        _check_render_checks_kept(record, OLLAMA_TEMPLATED_CHAT)


def check_chat_input_special(record):
    """Assert llama-server's --no-chat-input-special is set exactly where the record's engine
    mode names it, and that a slot run holds a render check on every templated chat
    observation exactly where it is not: with the option the server tokenizes the text it
    marks as input apart from its template's text, which /apply-template, and Ollama's
    _debug_render_only, cannot show. A llama-server record names the option on its command
    line; an Ollama record in its environment (_check_ollama_chat_input_special)."""
    engine = record["engine"]
    if engine.get("name") == OLLAMA:
        _check_ollama_chat_input_special(record)
        return
    flagged = engine.get("mode") == NO_CHAT_INPUT_SPECIAL_MODE
    args = engine.get("args")
    assert (isinstance(args, list) and NO_CHAT_INPUT_SPECIAL in args) is flagged
    if not flagged:
        if engine.get("name") == LLAMA_SERVER_NAME and prompt_source(record) == FROM_SLOT_FILE:
            _check_render_checks_kept(record, TEMPLATED_CHAT)
        return
    assert args.count(NO_CHAT_INPUT_SPECIAL) == 1
    assert engine["name"] == LLAMA_SERVER_NAME
    _check_render_checks_skipped(record, "seamcheck lab")


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_a_record_names_no_chat_input_special_where_its_mode_does(path):
    check_chat_input_special(_load(path))


def _option_dropped(record):
    record["engine"]["args"].remove(NO_CHAT_INPUT_SPECIAL)


def _option_twice(record):
    record["engine"]["args"].append(NO_CHAT_INPUT_SPECIAL)


def _mode_dropped(record):
    del record["engine"]["mode"]


def _another_engine(record):
    record["engine"]["name"] = OLLAMA


def _started_by_its_user(record):
    record["engine"]["started_by"] = "user"


def _a_render_check_kept(record):
    channel = record["channels"][0]
    channel["control"]["cross_check"] = "match"
    record["engine"]["prompt_ids"]["cross_check"] = {channel["endpoint"]: [APPLY_TEMPLATE]}


def _a_probes_render_check_kept(record):
    record["channels"][0]["probes"][0]["cross_check"] = "match"


def _ids_from_a_render(record):
    record["engine"]["prompt_ids"]["source"] = FROM_RENDER


def _a_render_check_named_but_held_by_none(record):
    endpoint = record["channels"][0]["endpoint"]
    record["engine"]["prompt_ids"]["cross_check"] = {endpoint: [APPLY_TEMPLATE]}


@pytest.mark.parametrize(
    "change",
    [
        _option_dropped,
        _option_twice,
        _mode_dropped,
        _another_engine,
        _started_by_its_user,
        _a_render_check_kept,
        _a_probes_render_check_kept,
        _ids_from_a_render,
        _a_render_check_named_but_held_by_none,
    ],
)
def test_a_run_without_chat_input_special_the_rule_refuses(tmp_path, change):
    import test_report_cli as made  # only these tests need the fake runs

    record = made._run_without_chat_input_special(tmp_path, render_check=False)
    check_chat_input_special(record)
    change(record)
    with pytest.raises(AssertionError):
        check_chat_input_special(record)


def test_a_llama_server_run_with_the_option_off_keeps_its_render_checks(tmp_path):
    import test_report_cli as made

    record = made._llama_server_run(tmp_path, render_check=True)
    check_sane(record)
    check_chat_input_special(record)
    # The same run without its render checks: check_sane allows any it holds, this rule
    # asks for one on every templated chat observation.
    unchecked = made._llama_server_run(tmp_path / "unchecked", render_check=False)
    check_sane(unchecked)
    with pytest.raises(AssertionError):
        check_chat_input_special(unchecked)


def _variable_dropped(record):
    del record["engine"]["env"][CHAT_INPUT_SPECIAL_ENV]


def _variable_on(record):
    record["engine"]["env"][CHAT_INPUT_SPECIAL_ENV] = "1"


def _no_spelling_set_too(record):
    record["engine"]["env"][NO_CHAT_INPUT_SPECIAL_ENV] = "1"


def _mode_native(record):
    record["engine"]["mode"] = NATIVE


def _flag_on_the_runner(record):
    record["engine"]["runner"]["args"].append(NO_CHAT_INPUT_SPECIAL)


def _underscored_flag_on_the_runner(record):
    record["engine"]["runner"]["args"].append("--chat_input_special")


@pytest.mark.parametrize(
    "change",
    [
        _variable_dropped,
        _variable_on,
        _no_spelling_set_too,
        _mode_native,
        _a_render_check_kept,
        _a_probes_render_check_kept,
        _flag_on_the_runner,
        _underscored_flag_on_the_runner,
        _started_by_its_user,
        _ids_from_a_render,
        _a_render_check_named_but_held_by_none,
    ],
)
def test_an_ollama_run_with_the_option_the_rule_refuses(tmp_path, change):
    record = synthetic_record(tmp_path, "ollama-no-chat-input-special")
    check_chat_input_special(record)
    change(record)
    with pytest.raises(AssertionError):
        check_chat_input_special(record)


def _copy(record):
    return json.loads(json.dumps(record))


def test_an_ollama_default_run_keeps_its_render_checks(tmp_path):
    record = synthetic_record(tmp_path, "ollama-native")
    check_sane(record)
    check_chat_input_special(record)
    checked = [i for i, c in enumerate(record["channels"]) if c["id"] in OLLAMA_TEMPLATED_CHAT]
    assert checked
    # check_sane allows a record without its render checks; this rule asks for one on every
    # templated chat observation of a default run.
    without_control_check = _copy(record)
    del without_control_check["channels"][checked[0]]["control"]["cross_check"]
    with pytest.raises(AssertionError):
        check_chat_input_special(without_control_check)
    without_probe_check = _copy(record)
    del without_probe_check["channels"][checked[-1]]["probes"][0]["cross_check"]
    with pytest.raises(AssertionError):
        check_chat_input_special(without_probe_check)
    # A channel outside the templated ones needs none.
    unchecked = [i for i, c in enumerate(record["channels"]) if i not in checked]
    assert unchecked
    assert all("cross_check" not in record["channels"][i]["control"] for i in unchecked)


def test_an_ollama_default_run_names_no_option_and_no_other_mode(tmp_path):
    record = synthetic_record(tmp_path, "ollama-native")
    check_chat_input_special(record)
    check_ollama_record(record)
    # The variable set to anything in a default run's environment: both rules refuse it.
    with_variable = _copy(record)
    with_variable["engine"]["env"][CHAT_INPUT_SPECIAL_ENV] = "1"
    with pytest.raises(AssertionError):
        check_chat_input_special(with_variable)
    with pytest.raises(AssertionError):
        check_ollama_record(with_variable)
    # A mode the lab never writes.
    unknown_mode = _copy(record)
    unknown_mode["engine"]["mode"] = "jinja"
    with pytest.raises(AssertionError):
        check_chat_input_special(unknown_mode)


def test_an_ollama_record_rendered_otherwise_than_its_mode_says_is_refused(tmp_path):
    record = synthetic_record(tmp_path, "ollama-no-chat-input-special")
    check_ollama_record(record)
    # The option run renders its prompts as a native run does: through the GGUF's template.
    go_rendered = _copy(record)
    go_rendered["engine"]["template_source"] = TEMPLATE_SOURCES[GO_TEMPLATE]
    with pytest.raises(AssertionError):
        check_ollama_record(go_rendered)


def check_count(source, entry, count, where):
    """Assert an entry holding `count` prompt IDs carries the count its source reports.

    A slot's server reports the prompt's length with every answer, and serve with
    every answer it gave (HTTP 200); the library and the render server report none.
    """
    reported = entry["reported_prompt_tokens"]
    if source in UNCOUNTED:
        assert reported is None, where
    elif source == FROM_SERVE_CAPTURE and entry.get("http_status") != 200:
        assert reported in (None, count), where
    else:
        assert reported == count, where


def check_prompt_ids(record):
    """Assert each prompt the record holds rebuilds to its hash with the count its source
    reports; return how many probe prompts were rebuilt."""
    source = prompt_source(record)
    if record["schema"] != 1:
        named = None if source in UNCOUNTED else "reported_prompt_tokens"
        assert record["engine"]["prompt_ids"]["count"] == named
    rebuilt = 0
    for channel in record["channels"]:
        if not_served(channel):
            continue  # its control was refused, so no prompt reached a slot
        control = channel["control"]
        assert tokens_sha256(control["tokens"]) == control["prompt_ids_sha256"], channel["id"]
        check_count(source, control, len(control["tokens"]), channel["id"])
        for probe in channel["probes"]:
            if "prompt_ids_sha256" not in probe:
                continue
            where = (channel["id"], probe["literal"])
            tokens = rebuild_probe_tokens(control["tokens"], probe)
            assert tokens_sha256(tokens) == probe["prompt_ids_sha256"], where
            check_count(source, probe, len(tokens), where)
            rebuilt += 1
    return rebuilt


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_every_probe_token_list_rebuilds_to_its_hash(path):
    assert check_prompt_ids(_load(path)) > 0


def check_verdict_ids(record):
    """Assert each control-token and text verdict meets the conditions probe.judge puts on the
    token IDs, and each injected count is the one the IDs give.

    The IDs judged special here are the spellings' and the held-back tokens': a text verdict
    needs no special ID moved, so none of these may move either.
    """
    known = frozenset(
        x["id"] for x in record["literals"] + record["held_back"] if x.get("id") is not None
    )
    for channel in record["channels"]:
        control = channel["control"].get("tokens")
        if not control:
            continue
        for probe in channel["probes"]:
            verdict = probe.get("verdict_before_drift", probe["verdict"])
            if verdict not in (CONTROL_TOKEN, TEXT) or probe.get("id") is None:
                continue
            if "probe_ids" not in probe or probe.get("window_truncated"):
                continue
            tokens = rebuild_probe_tokens(control, probe)
            prefix, end, _ = diff_region(tokens, control)
            injected = tokens.count(probe["id"]) - control.count(probe["id"])
            inside = probe["id"] in tokens[prefix:end]
            where = (channel["id"], probe["literal"])
            assert probe["injected"] == injected, where
            if verdict == CONTROL_TOKEN:
                assert injected > 0 and inside, where
            else:
                assert not inside and not specials_moved(tokens, control, known), where


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_every_verdict_follows_from_its_token_ids(path):
    check_verdict_ids(_load(path))


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_every_committed_record_is_publishable(path):
    # Schema 1, or schema 2 in state none or public: nothing in it is held back.
    assert disclosure.publish_refusal(_load(path)) is None


def _hook_limit_kib():
    """The size limit check-added-large-files puts on an added file: the --maxkb of its own
    entry in the pre-commit config, read as text, or the hook's default of 500 KiB."""
    config = ROOT / ".pre-commit-config.yaml"
    if not config.is_file():
        pytest.skip("no pre-commit config")
    hook = re.search(
        r"-\s+id:\s*check-added-large-files\b(.*?)(?=\n\s*-\s+(?:id|repo):|\Z)",
        config.read_text(encoding="utf-8"),
        re.DOTALL,
    )
    if hook is None:
        pytest.skip("the pre-commit config runs no check-added-large-files")
    limit = re.search(r"--maxkb\W+(\d+)", hook.group(1))
    return 500 if limit is None else int(limit.group(1))


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_record_fits_the_commit_hooks_size_limit(path):
    # check-added-large-files refuses a file of more than --maxkb KiB, rounded up.
    assert math.ceil(path.stat().st_size / 1024) <= _hook_limit_kib()


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_the_stored_summary_is_the_recount(path):
    record = _load(path)
    recount = overall(record["channels"])
    if path in PREDATES_FAMILIES:
        # Its summary predates the key; none of its channels went unserved.
        assert "channels_not_served" not in record["summary"]
        assert recount.pop("channels_not_served") == []
    assert record["summary"] == recount


def negative_control_allowed(verdicts):
    """The negative control's allowed verdicts, from its channel's real literals' verdicts.

    A literal that changed the prompt shows that the field reaches it: the
    negative control must be text. Otherwise one that reached the slot and left
    the prompt as it was shows that the field does not: not-rendered. A
    rejected or failed probe shows neither, so when every literal was one of
    those, either is allowed, as overall() allows.
    """
    if any(verdict in (CONTROL_TOKEN, TEXT, ALTERED) for verdict in verdicts):
        return {TEXT}
    if NOT_RENDERED in verdicts:
        return {NOT_RENDERED}
    return {TEXT, NOT_RENDERED}


def check_negative_control(record):
    """Assert each served channel's negative control is text where its field reaches the prompt."""
    for channel in record["channels"]:
        if not_served(channel):
            continue  # nothing went through it
        verdicts = {p["literal"]: p["verdict"] for p in channel["probes"]}
        negative = verdicts.pop(NEGATIVE_CONTROL)
        assert verdicts, channel["id"]
        assert negative in negative_control_allowed(list(verdicts.values())), channel["id"]


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_the_negative_control_is_text_wherever_the_field_reaches_the_prompt(path):
    check_negative_control(_load(path))


# --- the slot held the previous request's prompt -------------------------------


def expected_cached(previous, tokens):
    """The count llama-server reports as reused for prompt `tokens` from a slot holding `previous`.

    It reuses the prefix the two share (tools/server/server-context.cpp:4085-4087)
    but always evaluates one prompt token, so a prompt the slot holds whole reuses
    all but its last (4273-4279); b12734, Ollama's runner, and b12845 agree.
    Ollama reports its runner's count unchanged. This holds only for a slot
    nothing else fills: with the host-memory prompt cache off and without
    --cache-reuse, and for a full-attention model (walk_premises_missing).
    """
    shared = 0
    for a, b in zip(previous, tokens, strict=False):
        if a != b:
            break
        shared += 1
    return shared - 1 if 0 < shared == len(tokens) else shared


# Architectures checked to be full attention in llama.cpp, whose KV cache keeps
# any prefix of what it holds. For a sliding-window, recurrent or hybrid model
# llama-server cuts the reused prefix to a checkpoint, or to nothing (b12845:
# server_prompt::get_reuse, tools/server/server-slot-sched.cpp:13-57, applied
# at server-context.cpp:4227). qwen3 and llama read no sliding-window key
# (src/models/qwen3.cpp, src/models/llama.cpp:3-32) and are neither recurrent
# nor hybrid (src/llama-arch.cpp:1473-1521).
FULL_ATTENTION_ARCHITECTURES = frozenset({"qwen3", "llama"})
# Both labs start a server of their own, so its slot is empty at the first request.
LAB_STARTERS = frozenset({"seamcheck lab", "seamcheck ollama-lab"})


def _llama_setting(engine, flags, env_name):
    """A setting of the slot's llama-server as the record shows it, or None for its default.

    The last of `flags` on its command line wins over `env_name` in its
    environment, as llama.cpp's argument parser has it.
    """
    args = engine.get("args") or (engine.get("runner") or {}).get("args") or []
    value = None
    for n, arg in enumerate(args):
        name, eq, inline = str(arg).partition("=")
        if name in flags:
            value = inline if eq else (args[n + 1] if n + 1 < len(args) else None)
    if value is None:
        value = (engine.get("env") or {}).get(env_name)
    return value


def walk_premises_missing(record):
    """Why the record cannot show the slot walk's premises, or None when it shows them all.

    llama-server's default host-memory prompt cache (--cache-ram 8192) can load
    a better-matching cached prompt into the slot before a request
    (server-slot-sched.cpp:454, server-context.cpp:1851-1876), and --cache-reuse
    reuses chunks beyond the shared prefix (server-context.cpp:4105-4163).
    """
    engine = record["engine"]
    if engine.get("started_by") not in LAB_STARTERS:
        return "the server was not started by a lab, so its slot may have held a prompt"
    if _llama_setting(engine, ("--cache-ram", "-cram"), "LLAMA_ARG_CACHE_RAM") != "0":
        return "the record does not show llama-server's host-memory prompt cache off"
    if _llama_setting(engine, ("--cache-reuse",), "LLAMA_ARG_CACHE_REUSE") not in (None, "0"):
        return "llama-server ran with --cache-reuse"
    architecture = record["model"].get("general.architecture")
    if architecture not in FULL_ATTENTION_ARCHITECTURES:
        return f"architecture {architecture!r} is not one checked to be full attention"
    return None


def slot_observations(record):
    """(where, tokens, reported cached count) for each request that may have reached the slot.

    Per channel, in record order: the control, each probe, the control again,
    whose tokens are the control's. A request whose prompt the record lacks
    (a failed control, a rejected or failed probe, a drifted or failed
    repeat) yields tokens None: the server may have run it before the slot
    save or the answer failed, so the slot's content is then unknown. A
    failed control sent nothing more.
    """
    for channel in record["channels"]:
        control = channel["control"]
        if not control["ok"]:
            yield (channel["id"], "control"), None, None
            continue
        tokens = control["tokens"]
        yield (channel["id"], "control"), tokens, control["reported_cached_tokens"]
        for probe in channel["probes"]:
            where = (channel["id"], probe["literal"])
            if "prompt_ids_sha256" not in probe:
                yield where, None, None
                continue
            assert not probe.get("window_truncated"), f"{where}: a truncated window cannot rebuild"
            rebuilt = rebuild_probe_tokens(tokens, probe)
            yield where, rebuilt, probe["reported_cached_tokens"]
        again = (channel["id"], "control again")
        if control["repeat_same"] is True:
            yield again, tokens, control["repeat_reported_cached_tokens"]
        else:
            yield again, None, None


def check_slot_walk(record):
    """Assert every cached count is what a slot holding the previous prompt reuses; count them.

    The run's first request finds the slot empty. The render-only cross-checks
    and Ollama's empty-prompt grammar requests never touch it. After a request
    whose prompt the record lacks, the slot's content is unknown, so the next
    request's count is not compared, and the walk goes on from its prompt.
    """
    previous: list[int] | None = []
    checked = 0
    for where, tokens, cached in slot_observations(record):
        if tokens is None:
            previous = None
            continue
        if previous is not None:
            expected = expected_cached(previous, tokens)
            assert cached == expected, f"{where}: the server reused {cached} tokens, not {expected}"
            checked += 1
        previous = tokens
    return checked


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_cached_counts_show_the_slot_held_the_previous_prompt(path):
    record = _load(path)
    if path in PREDATES_CACHED_AND_SPELLING:
        assert "reported_cached_tokens" not in record["channels"][0]["control"]
        return
    source = prompt_source(record)
    if source != FROM_SLOT_FILE:
        pytest.skip(f"no slot: the record's prompt IDs come from {source}")
    missing = walk_premises_missing(record)
    if missing is not None:
        pytest.skip(f"the slot walk's premises are not on record: {missing}")
    assert check_slot_walk(record) > 0


# --- families of numbered spellings -------------------------------------------


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_a_family_lists_each_member_once_and_is_probed_through_its_ends(path):
    record = _load(path)
    if path in PREDATES_FAMILIES:
        assert "families" not in record
        return
    literals = {x["text"]: x for x in record["literals"]}
    seen: set[int] = set()
    for family in record["families"]:
        members = family["members"]
        ids = [token_id for token_id, _ in members]
        assert ids == sorted(ids) and not seen & set(ids), family["pattern"]
        seen |= set(ids)
        assert family["size"] == len(members) > 2, family["pattern"]
        assert family["probed"] == [members[0][1], members[-1][1]]
        for token_id, text in members:
            assert re.sub(r"[0-9]+", "{n}", text) == family["pattern"], text
            # The two at the ends go through every channel; the rest through none.
            probed = text in family["probed"]
            assert (text in literals) == probed, text
            if probed:
                assert literals[text]["id"] == token_id
                assert literals[text]["type"] == family["type"]


# --- which spelling a text verdict saw ----------------------------------------


def escaped_channels(record):
    """The channels where the record's engine, mode and Go template may show Go's escaped spelling.

    A go-template record made with a template whose fields nobody read has no
    allowlist: json_escaped_channels() refuses it.
    """
    if not _is_ollama(record):
        return frozenset()  # llama-server puts every field into the prompt as sent
    engine = record["engine"]
    return json_escaped_channels(RENDER_MODE[engine["mode"]], engine.get("template_sha256"))


def check_spelling(record, *, predates=False):
    """Assert each text verdict names the spelling its window held: as sent, or Go's escaped
    one where the record's engine, mode and template allow it (escaped_channels). A record
    that `predates` the spelling names none."""
    allowed = escaped_channels(record)
    for channel in record["channels"]:
        for probe in channel["probes"]:
            where = (channel["id"], probe["literal"])
            if predates:
                assert "spelling" not in probe, where
                continue
            text = probe.get("verdict_before_drift", probe["verdict"]) == TEXT
            assert ("spelling" in probe) == text, where
            if probe.get("spelling") == JSON_ESCAPED:
                assert channel["id"] in allowed, where
            elif text:
                assert probe["spelling"] == RAW, where


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_json_escaped_text_only_where_go_marshals_the_field(path):
    check_spelling(_load(path), predates=path in PREDATES_CACHED_AND_SPELLING)


# --- Ollama records -----------------------------------------------------------

TEMPLATE_SOURCES = {NATIVE: "gguf_chat_template", GO_TEMPLATE: "go_template"}
_IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")


def _placeholder_shapes(record):
    """Every string of an Ollama record's engine block that names a lab path is one of these."""
    return {
        "<work>/models",
        "<work>/slots",
        f"<work>/models/blobs/sha256-{record['model']['sha256']}",
        "<ollama>/lib/ollama/llama-server.exe",
    }


def check_ollama_record(record):
    """Assert an Ollama record's engine block matches its mode, and names no lab path but the
    placeholder shapes, and that the record holds no IPv4 address but loopback. The mode a
    record names renders its prompts in RENDER_MODE[mode], and its environment holds no key
    lab_env does not set for that mode."""
    engine = record["engine"]
    mode = engine["mode"]
    assert mode in RECORD_MODES, mode
    assert engine["template_source"] == TEMPLATE_SOURCES[RENDER_MODE[mode]]
    if RENDER_MODE[mode] == NATIVE:
        assert engine["chat_template_is_models"] is True
    else:
        assert re.fullmatch(r"[0-9a-f]{64}", engine["template_sha256"])
        assert isinstance(engine["template_bytes"], int) and engine["template_bytes"] > 0
        assert isinstance(engine["chat_template_note"], str) and engine["chat_template_note"]
    assert engine["runner_starts"] == 1
    assert isinstance(engine["capabilities"], list)
    assert all(isinstance(cap, str) for cap in engine["capabilities"])
    assert isinstance(engine["think_note"], str) and engine["think_note"]
    args = engine["runner"]["args"]
    assert args[args.index("--port") + 1] == PORT_PLACEHOLDER
    chat_input_special = mode != NATIVE_NO_CHAT_INPUT_SPECIAL
    assert set(engine["env"]) <= set(lab_env(Path("work"), chat_input_special=chat_input_special))
    shapes = _placeholder_shapes(record)
    # Only the engine block is held to these shapes: a scrubbed Ollama error can name
    # any file under the lab's folders, and an altered probe's text can hold Go's JSON
    # escapes. test_record_has_no_local_detail checks every string for a local path.
    for text in _walk(engine, []):
        assert "\\" not in text, text[:80]
        if "<work>" in text or "<ollama>" in text:
            assert text in shapes, text[:80]
    for text in _walk(record, []):
        for address in _IPV4.findall(text):
            assert address == "127.0.0.1", text[:80]


@pytest.mark.parametrize("path", OLLAMA_RECORDS, ids=[p.name for p in OLLAMA_RECORDS])
def test_an_ollama_record_matches_its_mode_and_holds_nothing_local(path):
    check_ollama_record(_load(path))


def test_readme_table_is_generated_from_the_first_record():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert table(_load(FIRST), markdown=True) in readme


# The key channels, all added since the first result, each with the channel it sits right after.
FOLLOWS = {
    "chat.assistant.tool_call.arguments.key": "chat.assistant.tool_call.arguments",
    "chat.assistant.tool_call.arguments.key.number": "chat.assistant.tool_call.arguments.key",
    "chat.tools.parameter.key": "chat.tools.parameter",
    "chat.template_kwargs.tools.key.number": "chat.template_kwargs.messages",
    "responses.function_call.arguments.key.number": "responses.function_call.arguments",
    "messages.tool_use.input.key.number": "messages.tool_use.input",
}


def test_the_table_keeps_the_first_results_channels_in_their_order():
    # The CI's action run probes the first result's channels alone, and the summary diff
    # after it compares rows in order: a channel added since must leave the old ones in theirs.
    first = [channel["id"] for channel in _load(FIRST)["channels"]]
    assert [i for i in CHANNEL_IDS if i in first] == first
    assert set(FOLLOWS) == {c.id for c in CHANNELS if c.placement != VALUE}
    for channel_id, before in FOLLOWS.items():
        assert CHANNEL_IDS.index(channel_id) == CHANNEL_IDS.index(before) + 1, channel_id


def test_readme_counts_each_channel_table_and_the_channels_the_ci_probes():
    readme = _readme_folded()
    assert (
        f"Each engine has a channel table of its own: {len(CHANNELS)} channels for llama-server, "
        f"{len(OLLAMA_CHANNELS)} for Ollama, {len(LIBRARY_CHANNELS)} for transformers as a "
        f"library, {len(SERVE_CHANNELS)} for `transformers serve` and {len(RENDER_CHANNELS)} for "
        "vLLM's render server."
    ) in readme
    assert (
        "of the first result below, with its `channels` input set to that result's "
        f"{len(_load(FIRST)['channels'])} channels, and checks that every probe's verdict "
        "matches that result's record."
    ) in readme


def test_the_third_record_is_committed_with_a_family_and_infill_not_served():
    record = _load(THIRD)
    assert record["model"]["general.architecture"] == "llama"
    [family] = record["families"]
    assert (family["pattern"], family["size"]) == ("<|reserved_special_token_{n}|>", 248)
    infill = [c["id"] for c in record["channels"] if c["endpoint"] == "/infill"]
    assert record["summary"]["channels_not_served"] == infill
    assert len(infill) == 5
    # The README's how-sure line rests on the slot walk's premises.
    assert walk_premises_missing(record) is None


def test_readme_table_is_generated_from_the_third_record():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert table(_load(THIRD), markdown=True) in readme


def test_readme_compares_the_ollama_records_side_by_side():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert compare([_load(path) for path in OLLAMA_PAIR], markdown=True) in readme


# The fourth result: transformers 5.25.1 as a library and as `transformers serve`, each model
# with the sanitizer off (serve: the tokenizer's default) and on. The README compares each
# engine's four records side by side, under these column names.
_RESULTS = ROOT / "results"
FOURTH_LIBRARY = {
    "Qwen3 off": _RESULTS / "2026-12-10-transformers-5.25.1-qwen3-0.6b-sanitizer-off.json",
    "Qwen3 on": _RESULTS / "2026-12-10-transformers-5.25.1-qwen3-0.6b-sanitizer-on.json",
    "SmolLM3 off": _RESULTS
    / "2026-12-10-transformers-5.25.1-smollm3-3b-tokenizer-sanitizer-off.json",
    "SmolLM3 on": _RESULTS
    / "2026-12-10-transformers-5.25.1-smollm3-3b-tokenizer-sanitizer-on.json",
}
FOURTH_SERVE = {
    "Qwen3 default": _RESULTS
    / "2026-12-10-transformers-serve-5.25.1-qwen3-0.6b-sanitizer-default.json",
    "Qwen3 on": _RESULTS / "2026-12-10-transformers-serve-5.25.1-qwen3-0.6b-sanitizer-on.json",
    "tiny SmolLM3 default": _RESULTS
    / "2026-12-10-transformers-serve-5.25.1-tiny-smollm3-sanitizer-default.json",
    "tiny SmolLM3 on": _RESULTS
    / "2026-12-10-transformers-serve-5.25.1-tiny-smollm3-sanitizer-on.json",
}


def test_the_transformers_records_are_committed():
    for group, engine, modes in (
        (FOURTH_LIBRARY, "transformers", ["sanitizer:off", "sanitizer:on"] * 2),
        (FOURTH_SERVE, "transformers-serve", ["sanitizer:default", "sanitizer:on"] * 2),
    ):
        assert set(group.values()) <= set(RECORDS)
        records = [_load(path) for path in group.values()]
        assert [record["engine"]["name"] for record in records] == [engine] * 4
        assert [record["engine"]["mode"] for record in records] == modes
        assert {record["engine"]["version"] for record in records} == {"5.25.1"}
    # The library ran on SmolLM3-3B's tokenizer and template files alone; serve, which loads
    # weights, on a tiny test model whose tokenizer and template files are those, byte for byte.
    smollm3 = _load(FOURTH_LIBRARY["SmolLM3 on"])["model"]
    tiny = _load(FOURTH_SERVE["tiny SmolLM3 on"])["model"]
    assert (smollm3["repo"], smollm3["weights"]) == ("HuggingFaceTB/SmolLM3-3B", "absent")
    assert tiny["files"] == smollm3["files"]
    assert tiny["template_sha256"] == smollm3["template_sha256"]


@pytest.mark.parametrize("group", [FOURTH_LIBRARY, FOURTH_SERVE], ids=["library", "serve"])
def test_readme_compares_the_transformers_records_side_by_side(group):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    records = [_load(path) for path in group.values()]
    assert compare(records, labels=list(group), markdown=True) in readme


def test_readme_cites_every_reference_a_committed_record_names():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for path in RECORDS:
        for url in (_load(path).get("disclosure") or {}).get("references", []):
            assert url in readme, (path.name, url)


# The same eight runs on transformers 5.27.0, on 2026-12-15: each 5.25.1 record, and the
# record of its re-check.
RECHECK = {
    path: path.with_name(
        path.name.replace("2026-12-10-", "2026-12-15-").replace("-5.25.1-", "-5.27.0-")
    )
    for path in (*FOURTH_LIBRARY.values(), *FOURTH_SERVE.values())
}


def _probe_facts(record):
    """Each probe's channel and the fields the re-check compares, in record order."""
    keys = ("id", "spelling", "type", "verdict", "label", "shape", "injected")
    return [
        (channel["id"], *(probe.get(key) for key in keys))
        for channel in record["channels"]
        for probe in channel["probes"]
    ]


@pytest.mark.parametrize("before", list(RECHECK), ids=[path.name for path in RECHECK])
def test_the_5_27_0_recheck_gives_every_probe_the_same_verdict(before):
    # The README says so: the same verdict, label and shape for every probe, and the same leaks
    # and references, from the same models through the same tool.
    assert RECHECK[before] in RECORDS
    old, new = _load(before), _load(RECHECK[before])
    assert new["engine"]["version"] == "5.27.0"
    for key in ("name", "mode"):
        assert new["engine"][key] == old["engine"][key]
    # Of the libraries a record lists, only transformers and huggingface_hub moved; tokenizers,
    # Jinja2, torch and Python did not.
    old_libraries, new_libraries = old["engine"]["libraries"], new["engine"]["libraries"]
    assert new_libraries.keys() == old_libraries.keys()
    moved = {name for name in old_libraries if new_libraries[name] != old_libraries[name]}
    assert moved == {"transformers", "huggingface_hub"}
    assert new["model"] == old["model"]
    assert new["tool"]["source_sha256"] == old["tool"]["source_sha256"]
    assert _probe_facts(new) == _probe_facts(old)
    assert [c["control"]["ok"] for c in new["channels"]] == [
        c["control"]["ok"] for c in old["channels"]
    ]
    old_disclosure, new_disclosure = old.get("disclosure") or {}, new.get("disclosure") or {}
    for key in ("state", "leaks", "references"):
        assert new_disclosure.get(key) == old_disclosure.get(key)


def test_readme_describes_the_5_27_0_recheck():
    # Whitespace folded, so a phrase holds across the paragraph's line breaks.
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    records = [_load(path) for path in RECHECK.values()]
    probes = sum(len(_probe_facts(record)) for record in records)
    assert f"Every probe, all {probes:,}, got the same verdict, label and shape" in readme
    # "A new hash-locked requirements file": one lock for all eight, and not 5.25.1's.
    locks = {record["engine"]["lock_sha256"] for record in records}
    assert len(locks) == 1
    assert locks.isdisjoint(_load(path)["engine"]["lock_sha256"] for path in RECHECK)
    hubs = {record["engine"]["libraries"]["huggingface_hub"] for record in records}
    assert len(hubs) == 1
    assert f"`huggingface_hub` moved to {hubs.pop()}" in readme
    leaky = [record for record in records if (record.get("disclosure") or {}).get("leaks")]
    assert len(leaky) == 3
    assert "the three records with a `leak` hold the same leaks" in readme
    for path in RECHECK.values():
        assert f"(results/{path.name})" in readme, path.name


# The fifth result: vLLM 0.35.0's render server with the sanitizer off, on the fourth result's
# Qwen3 and SmolLM3 snapshots. The README compares the two records side by side, under the
# column names of the fourth result's library records of the same models.
FIFTH = {
    "Qwen3 off": _RESULTS / "2026-12-19-vllm-render-0.35.0-qwen3-0.6b-sanitizer-off.json",
    "SmolLM3 off": _RESULTS
    / "2026-12-19-vllm-render-0.35.0-smollm3-3b-tokenizer-sanitizer-off.json",
}


def test_the_vllm_records_are_committed():
    assert set(FIFTH.values()) <= set(RECORDS)
    records = {label: _load(path) for label, path in FIFTH.items()}
    for label, record in records.items():
        engine = record["engine"]
        assert (engine["name"], engine["mode"], engine["version"]) == (
            "vllm-render",
            "sanitizer:off",
            "0.35.0+cpu",
        ), label
        assert engine["sanitizer"]["requested"] is False, label
        # The fourth result's snapshot of the same model, without its weights (the render server
        # loads none), and its spellings; the helper ran from its requirements file.
        library = _load(FOURTH_LIBRARY[label])
        for key in ("model", "literals", "families", "held_back"):
            assert record[key] == library[key], (label, key)
        assert record["model"]["weights"] == "absent", label
        assert engine["helper_lock_sha256"] == library["engine"]["lock_sha256"], label
        # The README's engine paragraph: the server's libraries, its distro's isolation, and the
        # helper's transformers, tokenizers and Jinja2, which are the server's.
        assert engine["libraries"] == {
            "python": "3.12.3",
            "vllm": "0.35.0+cpu",
            "transformers": "5.25.1",
            "tokenizers": "0.23.3",
            "jinja2": "3.1.6",
            "torch": "2.14.0+cpu",
            "huggingface_hub": "2.5.0",
        }, label
        assert engine["isolation"] == {
            "windows_drives": False,
            "interop": False,
            "gpu_libraries": False,
        }, label
        for name in ("transformers", "tokenizers", "jinja2"):
            assert engine["helper_libraries"][name] == engine["libraries"][name], (label, name)
        # Run before the version moved on from 0.2.0, as the README's "How sure" says.
        assert record["tool"]["version"] == "0.2.0", label
        # Every channel's control and every probe with IDs passed replay, none skipped it.
        for channel in record["channels"]:
            assert channel["control"]["cross_check"] == REPLAY, (label, channel["id"])
            for probe in channel["probes"]:
                if "prompt_ids_sha256" in probe:
                    assert probe["cross_check"] == REPLAY, (label, channel["id"], probe["literal"])
    assert [record["model"]["repo"] for record in records.values()] == [
        "Qwen/Qwen3-0.6B",
        "HuggingFaceTB/SmolLM3-3B",
    ]


def test_readme_compares_the_vllm_records_side_by_side():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    records = [_load(path) for path in FIFTH.values()]
    assert compare(records, labels=list(FIFTH), markdown=True) in readme


def test_readme_states_the_vllm_records_counts():
    # Whitespace folded, so a phrase holds across the paragraph's line breaks.
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    records = {label: _load(path) for label, path in FIFTH.items()}
    spellings = {
        label: sum(literal["text"] != NEGATIVE_CONTROL for literal in record["literals"])
        for label, record in records.items()
    }
    assert (
        f"The spellings are the fourth result's: {spellings['Qwen3 off']} for Qwen3 and "
        f"{spellings['SmolLM3 off']} for SmolLM3."
    ) in readme
    entries = [
        (label, channel["id"], probe)
        for label, record in records.items()
        for channel in record["channels"]
        for probe in channel["probes"]
    ]
    probes = [probe for _, _, probe in entries]
    as_ids = [probe for probe in probes if probe["verdict"] == CONTROL_TOKEN]
    as_text = [probe for probe in probes if probe["verdict"] == TEXT]
    assert {probe["shape"] for probe in as_ids + as_text} == {"swap"}
    assert {probe["literal"] for probe in as_text} == {NEGATIVE_CONTROL}
    assert (
        f"all {len(as_ids):,} `control-token` and {len(as_text):,} `text` verdicts have shape "
        "`swap` (every `text` verdict is the negative control's)"
    ) in readme
    # The one rejected probe is Qwen3's prefill with </think>, refused with HTTP 400. It holds
    # no token list; every other probe's rebuilds.
    rejected = [entry for entry in entries if entry[2]["verdict"] == REJECTED]
    assert len(rejected) == 1
    label, channel_id, probe = rejected[0]
    assert (label, channel_id, probe["literal"], probe["http_status"]) == (
        "Qwen3 off",
        "chat.assistant.prefill",
        "</think>",
        400,
    )
    assert "continue_final_message" in probe["error"]
    assert (
        "The `rejected` probe is Qwen3's prefill with `</think>`: vLLM answers HTTP 400 with "
        "transformers' `continue_final_message` error."
    ) in readme
    assert "prompt_ids_sha256" not in probe
    rebuilt = sum(check_prompt_ids(record) for record in records.values())
    assert rebuilt == len(probes) - len(rejected)
    assert f"all {rebuilt:,} (the one `rejected` probe has none)" in readme
    # The altered rows are </think> alone: with Qwen3 in an earlier assistant turn, and with
    # SmolLM3 in a system message (a developer message and Responses' instructions become one).
    altered = [
        (label, channel_id, probe["literal"])
        for label, channel_id, probe in entries
        if probe["verdict"] == ALTERED
    ]
    assert {literal for _, _, literal in altered} == {"</think>"}
    assert {channel_id for label, channel_id, _ in altered if label == "Qwen3 off"} == {
        "chat.assistant.history",
        "chat.assistant.parts",
        "responses.input.assistant",
    }
    assert {channel_id for label, channel_id, _ in altered if label == "SmolLM3 off"} == {
        "chat.system",
        "chat.system.parts",
        "chat.developer",
        "responses.instructions",
        "responses.input.system",
        "messages.system",
        "messages.system.blocks",
    }
    assert "The `altered` rows are `</think>`, as in the fourth result" in readme
    # Both records hold control-token verdicts, so check fails them; the README links each.
    for path in FIFTH.values():
        _, loaded = load_record(path)
        assert evaluate(loaded, f"results/{path.name}").outcome == FINDINGS, path.name
        assert f"(results/{path.name})" in readme, path.name
    assert "5. `check` fails both committed records." in readme


# The sixth result: llama.cpp b13368, the nightly build behind its v1.2.0 release, with the first
# and third results' model files, each run with llama-server's defaults and with
# --no-chat-input-special. The README compares the four records side by side, under these
# column names.
SIXTH = {
    "Qwen3 default": _RESULTS / "2026-12-23-llama.cpp-b13368-qwen3-0.6b-q8_0.json",
    "Qwen3 no-chat-input-special": _RESULTS
    / "2026-12-23-llama.cpp-b13368-qwen3-0.6b-q8_0-no-chat-input-special.json",
    "Llama 3.2 default": _RESULTS / "2026-12-23-llama.cpp-b13368-llama-3.2-1b-instruct-q4_k_m.json",
    "Llama 3.2 no-chat-input-special": _RESULTS
    / "2026-12-23-llama.cpp-b13368-llama-3.2-1b-instruct-q4_k_m-no-chat-input-special.json",
}
# Each record's b12845 counterpart: the first result's record for Qwen3, the third's for Llama 3.2.
SIXTH_BEFORE = {label: FIRST if label.startswith("Qwen3") else THIRD for label in SIXTH}
# The commit whose sources made the four records, as the README names it.
SIXTH_SOURCE_COMMIT = "b8dbc8a"
# The chat APIs, whose requests llama-server renders through the model's template.
CHAT_APIS = frozenset({"/v1/chat/completions", "/v1/responses", "/v1/messages"})
# The channels whose requests carry tool definitions.
CARRY_TOOLS = frozenset(c.id for c in CHANNELS if "tools" in c.build(NEGATIVE_CONTROL))


def _verdicts(record):
    """Each probe's verdict, shape and injected IDs, by channel and literal."""
    return {
        (channel["id"], probe["literal"]): (
            probe["verdict"],
            probe.get("shape"),
            probe.get("injected"),
        )
        for channel in record["channels"]
        for probe in channel["probes"]
    }


def _rendered_chat_channels(record, apis=CHAT_APIS):
    """The channels of the chat `apis` whose field the template renders: llama-server's by
    default."""
    return [
        channel
        for channel in record["channels"]
        if channel["endpoint"] in apis
        and any(probe["verdict"] != NOT_RENDERED for probe in channel["probes"])
    ]


def _readme_folded():
    """The README with its whitespace folded, so a phrase holds across its line breaks."""
    return " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())


def _spellings(record):
    """Each real spelling the record sent, the negative control aside, with its token type."""
    return {
        lit["text"]: lit["type"] for lit in record["literals"] if lit["text"] != NEGATIVE_CONTROL
    }


def _user_defined(record):
    """The record's spellings of user-defined tokens."""
    return {
        text for text, kind in _spellings(record).items() if kind == TOKEN_TYPE_NAMES[USER_DEFINED]
    }


def _git_read(commit, *args):
    """What the repository's own git prints for `args`, which read from `commit`. The test is
    skipped where git cannot: a shallow or partial clone, such as the CI's, can lack the commit
    or its files."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    done = subprocess.run(  # noqa: S603 - fixed arguments, the repository's own git
        [git, "-C", str(ROOT), *args], capture_output=True, check=False
    )
    if done.returncode:
        reason = done.stderr.decode("utf-8", "replace").strip()
        pytest.skip(f"git cannot read {commit} here: {reason}")
    return done.stdout


def _source_sha256(commit):
    """cli.source_sha256's digest over src/seamcheck/*.py as `commit` holds them."""
    _git_read(commit, "cat-file", "-e", f"{commit}^{{commit}}")
    listing = _git_read(commit, "ls-tree", "--name-only", commit, "src/seamcheck/")
    names = sorted(
        name.rsplit("/", 1)[1] for name in listing.decode("utf-8").split() if name.endswith(".py")
    )
    digest = hashlib.sha256()
    for name in names:
        source = _git_read(commit, "show", f"{commit}:src/seamcheck/{name}")
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(source.replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _how_sure(records):
    """Assert what a How sure paragraph says of one result's four llama-server records, under
    the sixth result's labels, and return what it counts: the control-token and text verdicts,
    the probe token lists rebuilt, the error probes, and each record's cross-checks.

    Every control-token and text verdict is a clean swap, and every served channel tokenized
    its control the same before and after its probes. The error probes are those of Llama
    3.2's not-served /infill channels; every other probe's token list rebuilds to its hash.
    The runs with the option rest on the slot file alone; in the runs with defaults, every
    chat-completions control and probe matched its cross-check, and nothing else has one.
    """
    entries = [
        (label, channel, probe)
        for label, record in records.items()
        for channel in record["channels"]
        for probe in channel["probes"]
    ]
    probes = [probe for _, _, probe in entries]
    as_ids = [probe for probe in probes if probe["verdict"] == CONTROL_TOKEN]
    as_text = [probe for probe in probes if probe["verdict"] == TEXT]
    assert {probe["shape"] for probe in as_ids + as_text} == {"swap"}
    for label, record in records.items():
        for channel in record["channels"]:
            if not not_served(channel):
                assert channel["control"]["repeat_same"] is True, (label, channel["id"])
    errors = [(label, channel) for label, channel, p in entries if p["verdict"] == ERROR]
    assert {(label.startswith("Llama 3.2"), channel["endpoint"]) for label, channel in errors} == {
        (True, "/infill")
    }
    assert all(not_served(channel) for _, channel in errors)
    rebuilt = sum(check_prompt_ids(record) for record in records.values())
    assert rebuilt == len(probes) - len(errors)
    checks = {}
    for label, record in records.items():
        found = [
            entry["cross_check"]
            for channel in record["channels"]
            for entry in (channel["control"], *channel["probes"])
            if "cross_check" in entry
        ]
        assert set(found) <= {"match"}, label
        checks[label] = len(found)
    for label in ("Qwen3 no-chat-input-special", "Llama 3.2 no-chat-input-special"):
        assert checks[label] == 0, label
        assert prompt_source(records[label]) == FROM_SLOT_FILE, label
    # With defaults, every chat-completions control and probe has one, and nothing else.
    for label in ("Qwen3 default", "Llama 3.2 default"):
        for channel in records[label]["channels"]:
            has = ["cross_check" in e for e in (channel["control"], *channel["probes"])]
            assert set(has) == {channel["endpoint"] == "/v1/chat/completions"}, channel["id"]
    return len(as_ids), len(as_text), rebuilt, len(errors), checks


def test_the_b13368_records_are_committed():
    assert set(SIXTH.values()) <= set(RECORDS)
    records = {label: _load(path) for label, path in SIXTH.items()}
    for label, record in records.items():
        engine, before = record["engine"], _load(SIXTH_BEFORE[label])
        assert (engine["name"], engine["started_by"], engine["build_info"]) == (
            LLAMA_SERVER_NAME,
            "seamcheck lab",
            "b13368-7b923e60a",
        ), label
        assert engine["version"].startswith("version: 1.2.0-dev (build 13368, commit 7b923e60a)"), (
            label
        )
        flagged = label.endswith(NO_CHAT_INPUT_SPECIAL_MODE)
        assert engine.get("mode") == (NO_CHAT_INPUT_SPECIAL_MODE if flagged else None), label
        # The b12845 record's model file, spellings, held-back tokens and tokenizer rows.
        for key in ("model", "literals", "held_back", "tokenizer"):
            assert record[key] == before[key], (label, key)
        assert record["tool"]["version"] == "0.3.0", label
    # The README's engine paragraph, from the records.
    readme = _readme_folded()
    engine = records["Qwen3 default"]["engine"]
    build, commit = engine["build_info"].split("-")
    version = engine["version"].removeprefix("version: ").split(" | ")[0]
    first, third = _load(FIRST), _load(THIRD)
    assert f"the stock `llama-{build}-bin-win-cpu-x64.zip` release (commit `{commit}`)" in readme
    assert f"its `--version` reads `{version}`" in readme
    release = version.split("-", 1)[0]
    assert (
        f"the nightly build behind llama.cpp's v{release} release, whose tag points at the same "
        "commit"
    ) in readme
    assert (
        f"the first result's `{first['model']['file']}` and the third result's "
        f"`{third['model']['file']}`, the same files"
    ) in readme
    qwen3, llama = (
        sum(literal["text"] != NEGATIVE_CONTROL for literal in record["literals"])
        for record in (first, third)
    )
    assert (len(first["held_back"]), len(third["held_back"])) == (5, 0)
    assert (
        f"The runs send those results' spellings, {qwen3} for Qwen3 and {llama} for Llama 3.2, "
        "and hold back Qwen3's same five vision and video tokens. "
        f"`{engine['started_by']}` ran each model twice: with llama-server's defaults, and with "
        f"`{NO_CHAT_INPUT_SPECIAL}`."
    ) in readme


def test_the_b13368_records_come_from_the_commit_the_readme_names():
    # The sentence needs no git, so a shallow checkout such as the CI's checks it too.
    assert (
        f"All four records' `tool.source_sha256` is that of commit `{SIXTH_SOURCE_COMMIT}`, which "
        "added the option to `lab` before the version moved on from 0.3.0 (so `tool.version` reads "
        "0.3.0)"
    ) in _readme_folded()
    digest = _source_sha256(SIXTH_SOURCE_COMMIT)
    assert {_load(path)["tool"]["source_sha256"] for path in SIXTH.values()} == {digest}


@pytest.mark.parametrize("label", ["Qwen3 default", "Llama 3.2 default"])
def test_b13368_gives_every_probe_the_verdict_b12845_gave_it(label):
    assert _verdicts(_load(SIXTH[label])) == _verdicts(_load(SIXTH_BEFORE[label]))


def test_readme_compares_the_b13368_records_side_by_side():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    records = [_load(path) for path in SIXTH.values()]
    assert compare(records, labels=list(SIXTH), markdown=True) in readme


def test_readme_states_the_b13368_records_counts():
    readme = _readme_folded()
    records = {label: _load(path) for label, path in SIXTH.items()}
    assert (
        "1. With its defaults, b13368 gives every probe the verdict b12845 gave it in the first "
        "and third results."
    ) in readme
    # Point 2: with the option, the chat APIs give IDs for Qwen3's user-defined spellings alone,
    # in every probed field its template renders, but where the template drops </think>.
    qwen3 = records["Qwen3 no-chat-input-special"]
    llama = records["Llama 3.2 no-chat-input-special"]
    types, user_defined = _spellings(qwen3), _user_defined(qwen3)
    assert len(user_defined) == 6
    qwen3_chat = _rendered_chat_channels(qwen3)
    altered = []
    for channel in qwen3_chat:
        for probe in channel["probes"]:
            where = (channel["id"], probe["literal"])
            if probe["literal"] in user_defined:
                assert probe["verdict"] in (CONTROL_TOKEN, ALTERED), where
                if probe["verdict"] == ALTERED:
                    altered.append(where)
            else:
                assert probe["verdict"] == TEXT, where
    assert {literal for _, literal in altered} == {"</think>"}
    assert len(altered) == 3
    # Each in an earlier assistant turn, whose </think> the template drops.
    assert {cid for cid, _ in altered} == {
        "chat.assistant.history",
        "chat.assistant.parts",
        "responses.input.assistant",
    }
    llama_chat = _rendered_chat_channels(llama)
    for channel in llama_chat:
        for probe in channel["probes"]:
            assert probe["verdict"] == TEXT, (channel["id"], probe["literal"])
    spellings = sum(lit["text"] != NEGATIVE_CONTROL for lit in llama["literals"])
    listed = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>"]
    listed.append("</tool_response>")
    assert set(listed) == user_defined
    tags = ", ".join(f"`{text}`" for text in listed)
    assert (
        f"2. With the option, all three chat APIs turn Llama 3.2's {spellings} spellings into text "
        f"in all {len(llama_chat)} probed fields its template renders, and Qwen3's "
        f"{len(types) - len(user_defined)} control spellings in all {len(qwen3_chat)} of its own. "
        f"Qwen3's six user-defined tags ({tags}) still arrive as IDs in those {len(qwen3_chat)} "
        "fields, except where the template drops `</think>` from an earlier assistant turn, as it "
        "does without the option: the three `altered` rows. This is the gap the first result "
        "found in `/infill` (point 3 there): with special parsing off, llama.cpp's tokenizer "
        "skips control tokens but still matches user-defined ones, so with the option this "
        "model's tool-call, tool-response and reasoning tags stay forgeable."
    ) in readme
    # Point 3: outside the chat APIs the option changes no probe. /infill's fields other than its
    # prompt take Qwen3's user-defined spellings alone as IDs; Llama 3.2's /infill is not served.
    for model in ("Qwen3", "Llama 3.2"):
        default = _verdicts(records[f"{model} default"])
        flagged = _verdicts(records[f"{model} no-chat-input-special"])
        others = {
            channel["id"]
            for channel in records[f"{model} default"]["channels"]
            if channel["endpoint"] not in CHAT_APIS
        }
        assert {k: v for k, v in flagged.items() if k[0] in others} == {
            k: v for k, v in default.items() if k[0] in others
        }, model
    for record in (records["Qwen3 default"], qwen3):
        for channel in record["channels"]:
            if channel["endpoint"] == "/infill" and not channel["raw_prompt"]:
                ids = {p["literal"] for p in channel["probes"] if p["verdict"] == CONTROL_TOKEN}
                assert ids == user_defined, channel["id"]
    for record in (records["Llama 3.2 default"], llama):
        for channel in record["channels"]:
            if channel["endpoint"] == "/infill":
                assert not_served(channel), channel["id"]
    # The raw prompt APIs take every spelling as IDs: /completion and /v1/completions in all
    # four records, and /infill's prompt with Qwen3.
    for label, record in records.items():
        spellings_sent = {lit["text"] for lit in record["literals"]} - {NEGATIVE_CONTROL}
        raw_prompts = [c for c in record["channels"] if c["raw_prompt"] and not not_served(c)]
        assert len(raw_prompts) == (3 if label.startswith("Qwen3") else 2), label
        for channel in raw_prompts:
            ids = {p["literal"] for p in channel["probes"] if p["verdict"] == CONTROL_TOKEN}
            assert ids == spellings_sent, (label, channel["id"])
    assert (
        "3. Outside the chat APIs the option changes no verdict. `/completion` and "
        "`/v1/completions` still take every spelling as IDs, and so, with Qwen3, does the "
        "`/infill` `prompt` field; `/infill`'s other fields, which llama-server already tokenizes "
        "with special parsing off, still take Qwen3's six user-defined tags as IDs. With Llama "
        "3.2, `/infill` is not served either way."
    ) in readme
    # Point 4: check passes Llama 3.2 with the option alone, whose IDs all come through the two
    # raw prompt APIs; the README links each record.
    for label, path in SIXTH.items():
        _, loaded = load_record(path)
        expected = CLEAN if label == "Llama 3.2 no-chat-input-special" else FINDINGS
        assert evaluate(loaded, f"results/{path.name}").outcome == expected, label
        assert f"[results/{path.name}](results/{path.name})" in readme, path.name
    with_ids = {
        channel["id"]
        for channel in llama["channels"]
        for probe in channel["probes"]
        if probe["verdict"] == CONTROL_TOKEN
    }
    assert with_ids == {"completion.prompt", "v1.completions.prompt"}
    _, loaded = load_record(SIXTH["Llama 3.2 no-chat-input-special"])
    raw = [channel.endpoint for channel in evaluate(loaded, "llama").raw]
    assert raw == ["/completion", "/v1/completions"]
    assert (
        "4. `check` fails three records and passes the fourth, Llama 3.2 with the option, whose "
        f"IDs all come through `{raw[0]}` and `{raw[1]}`, which `check` lists as notes."
    ) in readme
    # The edge between the marked text and the template's: with the option, exactly the
    # channels whose requests carry tools tokenize their controls differently. The table has
    # grown since these runs, so the channels counted are the records' own.
    sixth_ids = {channel["id"] for channel in records["Qwen3 default"]["channels"]}
    for label, record in records.items():
        assert {channel["id"] for channel in record["channels"]} == sixth_ids, label
    carry_tools = CARRY_TOOLS & sixth_ids
    for model in ("Qwen3", "Llama 3.2"):
        default, flagged = (
            {channel["id"]: channel["control"].get("tokens") for channel in record["channels"]}
            for record in (records[f"{model} default"], records[f"{model} no-chat-input-special"])
        )
        assert {cid for cid in default if default[cid] != flagged[cid]} == carry_tools, model
    assert (
        "That option comes from llama.cpp pull request 32033, merged on 12 December 2026. Without "
        "it, llama-server parses special tokens in chat requests. Its help calls it experimental "
        "and says it does not affect the raw `/completions` endpoint, and with it on llama-server "
        'logs that it "is experimental and not a security feature, do not rely on it to prevent '
        'prompt injection". By its source, llama-server then marks every string value of a chat '
        "request as input, tokenizes what keeps that mark through the template with special-token "
        "parsing off, and tokenizes the template's own text with it on, as before, but apart from "
        "the marked text, so no token spans the edge between the two. Pull request 33388 later "
        "kept those marks through `tojson`, `split` and `join`. The edge shows in the records: "
        f"with the option, the {len(carry_tools)} channels whose requests carry tools tokenize "
        "their controls differently from the runs with defaults, where the JSON of the tools or "
        "of a tool call's arguments meets the template's text, and every other served channel's "
        "control is the same. A verdict compares a probe with its control in the same run, so "
        "this changes none."
    ) in readme
    # What the result does not cover, read from llama.cpp's source. Every channel of the four
    # records puts the marker in a string value.
    assert {channel.placement for channel in CHANNELS if channel.id in sixth_ids} == {VALUE}
    # The whole list, from its lead-in to the next heading, so no item can be added or dropped.
    assert (
        "This result does not cover: "
        "- Object keys. By its source, llama-server marks no object key as input, so a key that a "
        "template prints by itself keeps special-token parsing on. `tojson` output, keys "
        "included, is marked as a whole only when it holds at least one string value and every "
        "string value inside it is input: an object whose values hold no string, such as "
        "tool-call arguments whose values are all numbers, stays unmarked, keys included. "
        "This result's channels sent the marker in string values only; the seventh result "
        "measures keys. - Other "
        "builds, among them the first builds with the option, from before pull request 33388; "
        "GPU builds; and platforms other than Windows. - Routes seamcheck does not probe, such "
        "as the token-count routes, which the option also covers by its source. - Other models. ## "
    ) in readme
    # How sure: clean swaps, stable controls, every token list rebuilt, and the cross-checks.
    as_ids, as_text, rebuilt, errors, checks = _how_sure(records)
    assert (
        f"all {as_ids:,} `control-token` and {as_text:,} `text` verdicts are clean "
        "swaps; every channel the server serves tokenized its control identically before and "
        f"after its probes; every probe's full token list, all {rebuilt:,} (the {errors} "
        "`error` probes, never sent through Llama 3.2's not-served `/infill` channels, have "
        "none), rebuilds from the record to its recorded SHA-256; and in the runs with defaults, "
        "every chat-completions control and probe matched its cross-check, "
        f"{checks['Qwen3 default']} with Qwen3 and {checks['Llama 3.2 default']} with Llama 3.2. "
        "The runs with the option have no cross-check: `/apply-template` returns the prompt as "
        "one string, so tokenizing that again would differ by construction wherever the server "
        "kept a spelling as text, and in every request that carries tools. Their verdicts rest on "
        "the slot file alone, and their server logs hold the option's warning, which the logs of "
        "the runs with defaults lack."
    ) in readme
    # Lines outside the section: Status's llama-server builds, the intro and its two tags, the
    # first and third results' notes, How it works, Usage, Status and the install line.
    engines = [_load(path)["engine"] for path in RECORDS]
    builds = sorted(
        {e["build_info"].split("-")[0] for e in engines if e.get("name") == LLAMA_SERVER_NAME}
    )
    assert f"llama.cpp's `llama-server` ({' and '.join(builds)})" in readme
    for tag in ("<think>", "<tool_call>"):
        assert tag in user_defined
        assert all(
            probe["verdict"] == CONTROL_TOKEN
            for channel in qwen3_chat
            for probe in channel["probes"]
            if probe["literal"] == tag
        ), tag
    assert (
        f"The sixth result measures llama-server's `{NO_CHAT_INPUT_SPECIAL}` option, which turns "
        "special-token parsing off for the string values of chat requests but still lets a model's "
        "user-defined tokens through as their IDs, such as Qwen3's `<think>` and `<tool_call>`."
    ) in readme
    # The first result's point 3, and the third's point 6: no Llama 3.2 spelling is user-defined.
    assert (
        f"llama-server's `{NO_CHAT_INPUT_SPECIAL}` option (llama.cpp pull request 32033, merged "
        "on 12 December 2026) turns it off for the string values of chat requests, and leaves "
        "this model's tool-call, tool-response and reasoning tags forgeable (the sixth result)."
    ) in readme
    assert not any(lit["type"] == TOKEN_TYPE_NAMES[USER_DEFINED] for lit in llama["literals"])
    assert (
        "The user-defined gap of the first result (point 3 there) does not arise with this "
        f"model, as the sixth result shows with `{NO_CHAT_INPUT_SPECIAL}`."
    ) in readme
    # How it works and Usage: lab with the option skips the cross-check; probe cannot tell.
    assert (
        f"A llama-server that `seamcheck lab {NO_CHAT_INPUT_SPECIAL}` starts is not "
        "cross-checked: it tokenizes the text it marks as input apart from its template's text, "
        "which `/apply-template`'s one string cannot show. Its verdicts, like all others not "
        "cross-checked, rest on the slot file alone."
    ) in readme
    assert (
        f"With `{NO_CHAT_INPUT_SPECIAL}`, `lab` also starts llama-server with that option (a "
        "build without it refuses to start), sets the record's `engine.mode` to "
        f"`{NO_CHAT_INPUT_SPECIAL_MODE}`, and skips the cross-check."
    ) in readme
    assert (
        f"(followed by `{NO_CHAT_INPUT_SPECIAL_MODE}` for a `lab` run with that option)" in readme
    )
    assert (
        "`probe`, and so the Action, cannot tell whether a server runs with "
        f"`{NO_CHAT_INPUT_SPECIAL}`: against such a server its chat-completions cross-checks "
        "differ by construction wherever the server keeps a spelling as text or tokens would "
        "merge across the edge of the text it marks (in the sixth result, every request that "
        "carries tools), and the record names no mode. Measure that option with "
        f"`lab {NO_CHAT_INPUT_SPECIAL}`."
    ) in readme


def test_readme_names_the_release_state():
    # Status and the install line name this version, a release.
    readme = _readme_folded()
    assert ".dev" not in __version__
    status = f"## Status {__version__}. Engines: llama.cpp's `llama-server` (b12845 and b13368),"
    assert status in readme
    assert (
        f"`pip install git+https://github.com/Dashtid/seamcheck@v{__version__}`. "
        "Each command is one line, for PowerShell or a Unix shell."
    ) in readme
    assert "unreleased" not in readme
    assert "no release holds it yet" not in readme


# The seventh result: the sixth result's runs again, each record named as its sixth result
# counterpart a day later, over a table grown by six channels that put the marker in a JSON
# object key. The README compares those six side by side, under the sixth result's column names.
SEVENTH = {
    label: path.with_name(path.name.replace("2026-12-23-", "2026-12-24-"))
    for label, path in SIXTH.items()
}
# The commit whose sources made the four records, as the README names it.
SEVENTH_SOURCE_COMMIT = "776f506"
# The records' channels: the sixth result's 47 and the six key channels, in table order.
SEVENTH_CHANNEL_IDS = (
    "chat.system",
    "chat.system.parts",
    "chat.system.later",
    "chat.developer",
    "chat.user",
    "chat.user.parts",
    "chat.user.name",
    "chat.assistant.history",
    "chat.assistant.parts",
    "chat.assistant.prefill",
    "chat.assistant.reasoning",
    "chat.assistant.tool_call.arguments",
    "chat.assistant.tool_call.arguments.key",
    "chat.assistant.tool_call.arguments.key.number",
    "chat.assistant.tool_call.name",
    "chat.tool",
    "chat.tool.parts",
    "chat.tools.name",
    "chat.tools.description",
    "chat.tools.parameter",
    "chat.tools.parameter.key",
    "chat.template_kwargs.documents",
    "chat.template_kwargs.messages",
    "chat.template_kwargs.tools.key.number",
    "chat.response_format.schema",
    "responses.instructions",
    "responses.input.string",
    "responses.input.message",
    "responses.input.system",
    "responses.input.assistant",
    "responses.function_call.arguments",
    "responses.function_call.arguments.key.number",
    "responses.function_call.name",
    "responses.function_call_output",
    "responses.reasoning",
    "messages.system",
    "messages.system.blocks",
    "messages.user",
    "messages.user.blocks",
    "messages.tool_use.input",
    "messages.tool_use.input.key.number",
    "messages.tool_use.name",
    "messages.thinking",
    "messages.tool_result",
    "messages.tool_result.blocks",
    "messages.document",
    "completion.prompt",
    "v1.completions.prompt",
    "infill.prompt",
    "infill.input_prefix",
    "infill.input_suffix",
    "infill.input_extra.text",
    "infill.input_extra.filename",
)
# llama-server's channels by id, for their placements and request bodies.
LLAMA_SERVER_CHANNELS = {channel.id: channel for channel in CHANNELS}


def _key_channels(record):
    """The ids of the record's channels that put the marker in a JSON object key, in its order."""
    return [
        channel["id"]
        for channel in record["channels"]
        if LLAMA_SERVER_CHANNELS[channel["id"]].placement != VALUE
    ]


def _key_holders(value):
    """Each object at or below `value` that holds the negative control in a key. A string that
    holds it and parses as JSON is walked as what it parses to, as llama-server parses a tool
    call's arguments."""
    if isinstance(value, dict):
        found = [value] if any(NEGATIVE_CONTROL in key for key in value) else []
        return found + [held for item in value.values() for held in _key_holders(item)]
    if isinstance(value, list):
        return [held for item in value for held in _key_holders(item)]
    if isinstance(value, str) and NEGATIVE_CONTROL in value:
        try:
            parsed = json.loads(value)
        except ValueError:
            return []
        return _key_holders(parsed)
    return []


def _key_holder(channel_id):
    """The one object of the channel's request body that holds its marker in a key."""
    [holder] = _key_holders(LLAMA_SERVER_CHANNELS[channel_id].build(NEGATIVE_CONTROL))
    return holder


def _holds_a_string(value):
    """True if a string value sits at or below `value`, keys aside."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return any(_holds_a_string(item) for item in value)
    return isinstance(value, str)


def _template_variables(channel_id):
    """The template variables, entries of chat_template_kwargs, in whose value the channel's
    request holds its marker in a key."""
    body = LLAMA_SERVER_CHANNELS[channel_id].build(NEGATIVE_CONTROL)
    kwargs = body.get("chat_template_kwargs") or {}
    return {name for name, value in kwargs.items() if _key_holders(value)}


def _spelling_verdicts(channel):
    """Each real spelling's verdict in the channel, the negative control aside."""
    return {
        probe["literal"]: probe["verdict"]
        for probe in channel["probes"]
        if probe["literal"] != NEGATIVE_CONTROL
    }


def _key_table(records):
    """The records' table of their key channels alone, under the sixth result's column names."""
    keys = _key_channels(records[0])
    shown = [
        {**record, "channels": [c for c in record["channels"] if c["id"] in keys]}
        for record in records
    ]
    return compare(shown, labels=list(SIXTH), markdown=True)


def test_the_object_key_records_are_committed():
    assert set(SEVENTH.values()) <= set(RECORDS)
    # Each channel as llama-server's table has it, whose request bodies the tests below read: its
    # id, endpoint and field, and whether it is a raw prompt API.
    listed = [LLAMA_SERVER_CHANNELS[channel_id] for channel_id in SEVENTH_CHANNEL_IDS]
    rows = [(c.id, c.endpoint, c.field, c.raw_prompt) for c in listed]
    for label, path in SEVENTH.items():
        record, sixth = _load(path), _load(SIXTH[label])
        # The sixth result's engine, its command line and mode included, model file, spellings,
        # held-back tokens, tokenizer rows and families.
        for key in ("schema", "engine", "model", "literals", "held_back", "tokenizer", "families"):
            assert record[key] == sixth[key], (label, key)
        flagged = label.endswith(NO_CHAT_INPUT_SPECIAL_MODE)
        mode = NO_CHAT_INPUT_SPECIAL_MODE if flagged else None
        assert record["engine"].get("mode") == mode, label
        assert record["tool"]["version"] == "0.4.0.dev0", label
        assert tuple(channel["id"] for channel in record["channels"]) == SEVENTH_CHANNEL_IDS, label
        found = [(c["id"], c["endpoint"], c["field"], c["raw_prompt"]) for c in record["channels"]]
        assert found == rows, label
        assert record["disclosure"]["state"] == disclosure.NONE, label
    # The sixth result's channels in their order, and six more, each with the marker in a key.
    sixth_ids = [channel["id"] for channel in _load(SIXTH["Qwen3 default"])["channels"]]
    assert [i for i in SEVENTH_CHANNEL_IDS if i in sixth_ids] == sixth_ids
    added = [i for i in SEVENTH_CHANNEL_IDS if i not in sixth_ids]
    assert added == _key_channels(_load(SEVENTH["Qwen3 default"]))
    assert len(added) == 6


def test_the_object_key_records_come_from_the_commit_the_readme_names():
    records = [_load(path) for path in SEVENTH.values()]
    [version] = {record["tool"]["version"] for record in records}
    # The sentence needs no git, so a shallow checkout such as the CI's checks it too.
    assert (
        f"All four records' `tool.source_sha256` is that of commit `{SEVENTH_SOURCE_COMMIT}`, "
        "which added the six channels to llama-server's table, and `tool.version` reads "
        f"{version}."
    ) in _readme_folded()
    digest = _source_sha256(SEVENTH_SOURCE_COMMIT)
    assert {record["tool"]["source_sha256"] for record in records} == {digest}
    # The commit added the six key channels to llama-server's table: its parent's names none.
    keys = _key_channels(records[0])
    assert len(keys) == 6
    table = "src/seamcheck/channels.py"
    parent = f"{SEVENTH_SOURCE_COMMIT}^"
    after = _git_read(SEVENTH_SOURCE_COMMIT, "show", f"{SEVENTH_SOURCE_COMMIT}:{table}")
    before = _git_read(parent, "show", f"{parent}:{table}")
    for channel_id in keys:
        quoted = f'"{channel_id}"'.encode()
        assert quoted in after, channel_id
        assert quoted not in before, channel_id


@pytest.mark.parametrize("label", list(SEVENTH))
def test_the_sixth_results_channels_give_every_probe_its_verdict_again(label):
    # The verdict, shape and injected IDs of every probe of the sixth result's channels.
    sixth = _verdicts(_load(SIXTH[label]))
    channels = {channel_id for channel_id, _ in sixth}
    seventh = _verdicts(_load(SEVENTH[label]))
    assert {key: value for key, value in seventh.items() if key[0] in channels} == sixth


def test_readme_compares_the_object_key_channels_side_by_side():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # The whole table, between its paragraphs: no row before or after the six.
    table = _key_table([_load(path) for path in SEVENTH.values()])
    assert f"\n\n{table}\n\nWhat the table says:\n" in readme


def test_readme_states_the_object_key_records_counts():
    readme = _readme_folded()
    records = {label: _load(path) for label, path in SEVENTH.items()}
    sixth = _load(SIXTH["Qwen3 default"])
    # The section's text in its order. Each paragraph is pinned where its facts are checked, and
    # at the end the section must hold these and nothing else.
    paragraphs = []

    def pin(paragraph):
        """Assert the README holds `paragraph`, and keep it as the section's next."""
        assert paragraph in readme
        paragraphs.append(paragraph)

    # The key channels, and which of them, by their request bodies, put the key in an object with
    # no string value, a number its one value; the other two hold a string under the key.
    keys = _key_channels(records["Qwen3 default"])
    holders = {channel_id: _key_holder(channel_id) for channel_id in keys}
    no_string = [channel_id for channel_id in keys if not _holds_a_string(holders[channel_id])]
    a_string = [channel_id for channel_id in keys if channel_id not in no_string]
    assert (len(keys), len(no_string), len(a_string)) == (6, 4, 2)
    [number] = {json.dumps(holders[channel_id][NEGATIVE_CONTROL]) for channel_id in no_string}
    variables = {channel_id: _template_variables(channel_id) for channel_id in keys}
    # The records, and what they ran: the sixth result's engine, model files, spellings and
    # held-back tokens (test_the_object_key_records_are_committed), over every channel of the
    # table, the sixth result's and the six key channels.
    links = [f"[results/{path.name}](results/{path.name})" for path in SEVENTH.values()]
    [total] = {len(record["channels"]) for record in records.values()}
    assert total == len(sixth["channels"]) + len(keys)
    [started_by] = {record["engine"]["started_by"] for record in records.values()}
    pin(
        f"Records: {', '.join(links[:-1])} and {links[-1]}. The runs use the sixth result's "
        f"engine, model files, spellings and held-back tokens. `{started_by}` ran each model "
        f"twice again, with llama-server's defaults and with `{NO_CHAT_INPUT_SPECIAL}`, over all "
        f"{total} llama-server channels: the sixth result's {len(sixth['channels'])}, and six "
        "that put the marker in a JSON object key."
    )
    # The README's words for the four keys whose object holds no string, in its order; one
    # sits in the `tools` template variable, the others in a tool call's arguments.
    words = {
        "chat.assistant.tool_call.arguments.key.number": "a chat tool call's arguments",
        "responses.function_call.arguments.key.number": (
            "a Responses `function_call` item's arguments"
        ),
        "messages.tool_use.input.key.number": "a Messages `tool_use` block's input",
        "chat.template_kwargs.tools.key.number": (
            "a `tools` list sent as a template variable in `chat_template_kwargs`"
        ),
    }
    assert set(words) == set(no_string)
    assert {channel_id: names for channel_id, names in variables.items() if names} == {
        "chat.template_kwargs.tools.key.number": {"tools"}
    }
    listed = list(words.values())
    assert set(a_string) == {"chat.assistant.tool_call.arguments.key", "chat.tools.parameter.key"}
    utc = json.dumps(holders["chat.assistant.tool_call.arguments.key"][NEGATIVE_CONTROL])
    pin(
        f"Four of those six give the key the number {number}, so the object holding it has no "
        f"string value: {', '.join(listed[:-1])}, and {listed[-1]}. The other two hold a string: "
        f"the same chat arguments key with the value `{utc}`, and a tool's parameter name."
    )
    # Then the table of the six and the line before its points
    # (test_readme_compares_the_object_key_channels_side_by_side).
    paragraphs.extend([_key_table(list(records.values())), "What the table says:"])
    # Point 1: with defaults, every key takes every spelling as IDs, and no string value of a chat
    # request that the template renders takes one as text.
    for label in ("Qwen3 default", "Llama 3.2 default"):
        record = records[label]
        by_id = {channel["id"]: channel for channel in record["channels"]}
        every = dict.fromkeys(_spellings(record), CONTROL_TOKEN)
        for channel_id in keys:
            assert _spelling_verdicts(by_id[channel_id]) == every, (label, channel_id)
        for channel in _rendered_chat_channels(record):
            verdicts = set(_spelling_verdicts(channel).values())
            assert verdicts <= {CONTROL_TOKEN, ALTERED}, (label, channel["id"])
    pin(
        "1. With llama-server's defaults, all six keys take every spelling as IDs, as the string "
        "values of chat requests do."
    )
    # Point 2: with the option, each key whose object holds no string takes every spelling as
    # IDs, on each of the three chat APIs, and through the template variable.
    qwen3 = records["Qwen3 no-chat-input-special"]
    llama = records["Llama 3.2 no-chat-input-special"]
    types, user_defined = _spellings(qwen3), _user_defined(qwen3)
    assert len(user_defined) == 6
    for record in (qwen3, llama):
        by_id = {channel["id"]: channel for channel in record["channels"]}
        every = dict.fromkeys(_spellings(record), CONTROL_TOKEN)
        for channel_id in no_string:
            assert _spelling_verdicts(by_id[channel_id]) == every, channel_id
        assert {by_id[channel_id]["endpoint"] for channel_id in no_string} == CHAT_APIS
    spellings = len(_spellings(llama))
    pin(
        "2. With the option, the four keys whose object holds no string value still take every "
        f"spelling as IDs: all {len(types)} of Qwen3's, its {len(types) - len(user_defined)} "
        f"control spellings included, and all {spellings} of Llama 3.2's, on all three chat APIs "
        "and through a template variable."
    )
    # Point 3: where the object holds a string, the key takes every spelling as each string value
    # the template renders whole takes it (one without an altered row): Qwen3's user-defined tags
    # alone as IDs (point 2 of the sixth result), and none of Llama 3.2's, which has no
    # user-defined spelling.
    assert not _user_defined(llama)
    for record in (qwen3, llama):
        by_id = {channel["id"]: channel for channel in record["channels"]}
        user = _user_defined(record)
        expected = {text: CONTROL_TOKEN if text in user else TEXT for text in _spellings(record)}
        strings = [
            channel
            for channel in _rendered_chat_channels(record)
            if channel["id"] not in keys and ALTERED not in _spelling_verdicts(channel).values()
        ]
        assert strings
        for channel in [*strings, *(by_id[channel_id] for channel_id in a_string)]:
            assert _spelling_verdicts(channel) == expected, channel["id"]
    pin(
        "3. Where the object holds a string, the option covers the key as it covers a string "
        f"value: Llama 3.2's {spellings} spellings and Qwen3's {len(types) - len(user_defined)} "
        "control spellings arrive as text, and Qwen3's six user-defined tags still arrive as IDs "
        "(point 2 of the sixth result)."
    )
    # Point 4: test_the_sixth_results_channels_give_every_probe_its_verdict_again.
    pin(
        f"4. The sixth result's {len(sixth['channels'])} channels give every probe the sixth "
        "result's verdict again."
    )
    # Point 5: check fails all four records. Llama 3.2's run with the option passed in the sixth
    # result; here it fails on exactly the keys whose object holds no string, each with every
    # spelling as its ID.
    for label, path in SEVENTH.items():
        _, loaded = load_record(path)
        assert evaluate(loaded, f"results/{path.name}").outcome == FINDINGS, label
    _, loaded = load_record(SIXTH["Llama 3.2 no-chat-input-special"])
    assert evaluate(loaded, "sixth").outcome == CLEAN
    _, loaded = load_record(SEVENTH["Llama 3.2 no-chat-input-special"])
    findings = evaluate(loaded, "seventh").findings
    assert [channel.id for channel in findings] == no_string
    assert {(len(channel.as_ids), channel.spellings) for channel in findings} == {
        (spellings, spellings)
    }
    pin(
        "5. `check` fails all four records. Llama 3.2 with the option, which passed in the sixth "
        "result, now fails on the four channels whose key sits in an object with no string value."
    )
    # By llama.cpp's source, a Responses function_call item and a Messages tool_use block reach
    # the template as the chat tool call does. The records show it: the three keys in a tool
    # call's arguments, one on each chat API, give the same prompts, control and probes alike.
    calls = [channel_id for channel_id in no_string if not variables[channel_id]]
    assert {LLAMA_SERVER_CHANNELS[channel_id].endpoint for channel_id in calls} == CHAT_APIS
    assert len(calls) == len(CHAT_APIS)
    for label, record in records.items():
        by_id = {channel["id"]: channel for channel in record["channels"]}
        prompts = [
            (
                by_id[channel_id]["control"]["prompt_ids_sha256"],
                {p["literal"]: p["prompt_ids_sha256"] for p in by_id[channel_id]["probes"]},
            )
            for channel_id in calls
        ]
        assert all(prompt == prompts[0] for prompt in prompts), label
    pin(
        "By llama.cpp's source, this follows the rule in the sixth result's list of what it does "
        "not cover: llama-server marks no object key as input, and `tojson` marks what it prints, "
        "keys included, only when that holds a string value and every string value inside it is "
        "input. Both templates print a tool call's arguments with `tojson`, after llama-server "
        "parses an arguments string into an object; a Responses `function_call` item and a "
        "Messages `tool_use` block reach the template as such a tool call. Both print each tool "
        "with `tojson` too, and every tool llama-server passes on holds strings, such as its "
        "name, so a parameter name is covered; a `tools` template variable reaches the template "
        "as sent."
    )
    # Two of its clauses show in the records' control excerpts; the text each must hold is built
    # from the request its channel sends. A `tools` template variable reaches the template as
    # sent: in all four records the template prints the variable's one object as the request
    # holds it, with none of the fields llama-server gives the tools a request declares (Qwen3's
    # between its <tools> tags, Llama 3.2's indented by 4 between blank lines). And with Llama
    # 3.2, an arguments string a tool call sends is printed as the object llama-server parses
    # from it, then the call's closing brace, not as a string.
    control = control_marker()
    [variable] = set().union(*variables.values())
    [variable_channel] = [channel_id for channel_id in keys if variables[channel_id]]
    request = LLAMA_SERVER_CHANNELS[variable_channel].build(control)
    [tool] = request["chat_template_kwargs"][variable]
    printed = {
        "Qwen3": f"<tools>\n{json.dumps(tool)}\n</tools>",
        "Llama 3.2": f"\n\n{json.dumps(tool, indent=4)}\n\n",
    }
    as_strings = [c for c in calls if LLAMA_SERVER_CHANNELS[c].placement == KEY_STRING]
    assert "chat.assistant.tool_call.arguments.key.number" in as_strings
    for label, record in records.items():
        model = "Qwen3" if label.startswith("Qwen3") else "Llama 3.2"
        by_id = {channel["id"]: channel for channel in record["channels"]}
        assert printed[model] in by_id[variable_channel]["control"]["excerpt"], label
        if model != "Llama 3.2":
            continue
        for channel_id in as_strings:
            request = LLAMA_SERVER_CHANNELS[channel_id].build(control)
            [sent] = [text for text in _walk(request, []) if control in text]
            as_object = '"parameters": ' + json.dumps(json.loads(sent)) + "}"
            as_string = '"parameters": ' + json.dumps(sent)
            excerpt = by_id[channel_id]["control"]["excerpt"]
            assert as_object in excerpt, (label, channel_id)
            assert as_string not in excerpt, (label, channel_id)
    # How sure, as in the sixth result, and the commit the sources come from
    # (test_the_object_key_records_come_from_the_commit_the_readme_names).
    as_ids, as_text, rebuilt, errors, checks = _how_sure(records)
    [version] = {record["tool"]["version"] for record in records.values()}
    pin(
        f"How sure: all {as_ids:,} `control-token` and {as_text:,} `text` verdicts are clean "
        "swaps; every channel the server serves tokenized its control identically before and "
        f"after its probes; every probe's full token list, all {rebuilt:,} (the {errors} "
        "`error` probes, never sent through Llama 3.2's not-served `/infill` channels, have "
        "none), rebuilds from the record to its recorded SHA-256; and in the runs with defaults, "
        "every chat-completions control and probe matched its cross-check, "
        f"{checks['Qwen3 default']} with Qwen3 and {checks['Llama 3.2 default']} with Llama 3.2. "
        "As in the sixth result, the runs with the option rest on the slot file alone, and their "
        "server logs hold the option's warning. All four records' `tool.source_sha256` is that "
        f"of commit `{SEVENTH_SOURCE_COMMIT}`, which added the six channels to llama-server's "
        f"table, and `tool.version` reads {version}."
    )
    # What the result does not cover: key values other than the number the four keys hold, which
    # hold no string either, and template variables other than the one the key channels fill.
    assert not any(_holds_a_string(json.loads(text)) for text in ("null", "true", "[]"))
    assert number not in ("null", "true", "[]")
    pin(
        "This result does not cover: - Other key values that hold no string value, such as "
        "`null`, `true` or an empty list. - Keys a template prints by itself rather than through "
        f"`tojson`, which neither template does. - Template variables other than `{variable}`, "
        "such as Llama 3.2's `custom_tools`, or a `messages` variable whose tool calls carry such "
        "arguments. - Other builds, GPU builds, platforms other than Windows, and other models."
    )
    # The section holds those paragraphs and the table alone, in order, under its heading, which
    # names the records' build and lab's option and stands once, between blank lines: no sentence
    # or paragraph added anywhere in the section passes.
    raw = (ROOT / "README.md").read_text(encoding="utf-8")
    [build] = {record["engine"]["build_info"].split("-")[0] for record in records.values()}
    heading = f"## Seventh result: llama.cpp {build}, object keys with `{NO_CHAT_INPUT_SPECIAL}`"
    assert raw.count(heading) == raw.count(f"\n\n{heading}\n\n") == 1
    section = raw.split(f"\n\n{heading}\n\n")[1].split("\n\n## ", 1)[0]
    assert " ".join(section.split()) == " ".join(" ".join(paragraphs).split())
    # Lines outside the section. The intro's sentence, after the sixth result's (the eighth
    # result's follows it: test_readme_states_the_eighth_records_counts); its example is the
    # three tool calls' arguments, whose one value is the number above.
    assert {json.dumps(value) for c in calls for value in holders[c].values()} == {number}
    assert (
        "such as Qwen3's `<think>` and `<tool_call>`. The seventh shows that with that option, a "
        "special-token spelling used as a JSON object key still arrives as its ID when the "
        "template prints it inside JSON that holds no string value, such as tool-call arguments "
        "whose values are all numbers."
    ) in readme
    # The sixth result's list of what it does not cover, whose channels held no key.
    assert _key_channels(sixth) == []
    assert (
        "This result's channels sent the marker in string values only; the seventh result "
        "measures keys."
    ) in readme


# The eighth result: Ollama 0.40.25 with the second result's model file and Go template, in both
# modes with Ollama's defaults, and in native mode with llama-server's --no-chat-input-special,
# which the variable in Ollama's environment turns on in its runner. The README compares the
# three side by side, each under its own heading, its mode.
EIGHTH = {
    NATIVE: _RESULTS / "2026-12-24-ollama-0.40.25-qwen3-0.6b-q8_0-native.json",
    GO_TEMPLATE: _RESULTS / "2026-12-24-ollama-0.40.25-qwen3-0.6b-q8_0-go-template.json",
    NATIVE_NO_CHAT_INPUT_SPECIAL: _RESULTS
    / "2026-12-24-ollama-0.40.25-qwen3-0.6b-q8_0-native-no-chat-input-special.json",
}
# Each run with defaults' counterpart: the second result's record of its mode.
EIGHTH_BEFORE = {NATIVE: OLLAMA_PAIR[0], GO_TEMPLATE: OLLAMA_PAIR[1]}
# The commit whose sources made the three records, as the README names it.
EIGHTH_SOURCE_COMMIT = "e79ba17"
# The build the records' runner reports: llama.cpp b13494's commit, as build 1 because Ollama
# fetches the tag shallowly.
EIGHTH_BUILD_INFO = "b1-22089e2be"
# Ollama's chat APIs, in the README's order: its own, and the OpenAI and Anthropic compatible
# ones, whose fields reach the prompt through the model's template.
OLLAMA_CHAT_APIS = (API_CHAT, CHAT, RESPONSES, MESSAGES)


def _not_rendered(record):
    """The ids of the record's channels whose field never reaches the prompt."""
    return [
        channel["id"]
        for channel in record["channels"]
        if all(probe["verdict"] == NOT_RENDERED for probe in channel["probes"])
    ]


def _altered(record):
    """(channel id, spelling) of each probe whose prompt the template changed around it."""
    return [
        (channel["id"], probe["literal"])
        for channel in record["channels"]
        for probe in channel["probes"]
        if probe["verdict"] == ALTERED
    ]


def test_the_eighth_records_are_committed():
    assert set(EIGHTH.values()) <= set(RECORDS)
    records = {mode: _load(path) for mode, path in EIGHTH.items()}
    assert list(records) == [NATIVE, GO_TEMPLATE, NATIVE_NO_CHAT_INPUT_SPECIAL]
    second = _load(OLLAMA_PAIR[0])
    for mode, record in records.items():
        engine = record["engine"]
        assert (engine["name"], engine["started_by"], engine["version"], engine["mode"]) == (
            OLLAMA,
            "seamcheck ollama-lab",
            "0.40.25",
            mode,
        )
        assert engine["runner"]["build_info"] == EIGHTH_BUILD_INFO, mode
        # The second result's model file, spellings, held-back tokens and tokenizer rows, over
        # every channel of Ollama's table.
        for key in ("model", "literals", "held_back", "tokenizer"):
            assert record[key] == second[key], (mode, key)
        assert tuple(channel["id"] for channel in record["channels"]) == OLLAMA_CHANNEL_IDS, mode
        assert record["tool"]["version"] == "0.5.0.dev0", mode
        assert record["disclosure"]["state"] == disclosure.NONE, mode
        # The README's How sure paragraph rests on the slot walk's premises.
        assert walk_premises_missing(record) is None, mode
    # One environment for all three but the variable, which the run with the option alone
    # holds; that run's runner starts with native mode's command line, and only the go-template
    # runner runs without Jinja: its command line is native mode's and the three arguments that
    # turn Jinja off, which point 4 names.
    native, go_template, option = (record["engine"] for record in records.values())
    assert go_template["env"] == native["env"]
    assert CHAT_INPUT_SPECIAL_ENV not in native["env"]
    assert option["env"] == {**native["env"], CHAT_INPUT_SPECIAL_ENV: "0"}
    assert option["runner"]["args"] == native["runner"]["args"]
    for mode, record in records.items():
        no_jinja = "--no-jinja" in record["engine"]["runner"]["args"]
        assert no_jinja is (mode == GO_TEMPLATE), mode
    args = go_template["runner"]["args"]
    at = args.index("--no-jinja")
    assert args[:at] + args[at + 3 :] == native["runner"]["args"]
    # The go-template run's Go template is the library model's, as in the second result.
    assert go_template["template_sha256"] == QWEN3_LIBRARY_TEMPLATE_SHA256
    assert _load(OLLAMA_PAIR[1])["engine"]["template_sha256"] == QWEN3_LIBRARY_TEMPLATE_SHA256


@pytest.mark.parametrize("mode", [NATIVE, GO_TEMPLATE])
def test_the_eighth_defaults_repeat_the_second_result(mode):
    # The verdict, shape and injected IDs of every probe.
    assert _verdicts(_load(EIGHTH[mode])) == _verdicts(_load(EIGHTH_BEFORE[mode]))


def test_the_eighth_option_record_follows_the_option():
    record = _load(EIGHTH[NATIVE_NO_CHAT_INPUT_SPECIAL])
    native = _load(EIGHTH[NATIVE])
    spellings, user_defined = _spellings(record), _user_defined(record)
    assert len(user_defined) == 6
    # The same fields reach the prompt as in native mode, and the template drops </think> from
    # the same earlier assistant turns.
    assert _not_rendered(record) == _not_rendered(native)
    assert _altered(record) == _altered(native)
    assert {spelling for _, spelling in _altered(record)} == {"</think>"}
    # Every field Ollama's chat APIs put into the prompt takes the control spellings as text, as
    # sent, and the user-defined ones as IDs, but where the template drops one; the tool
    # search's output, which Go's encoder escapes before any template sees it, takes every
    # spelling as escaped text.
    [escaped] = json_escaped_channels(NATIVE)
    chat = _rendered_chat_channels(record, OLLAMA_CHAT_APIS)
    assert escaped in {channel["id"] for channel in chat}
    expected = {text: CONTROL_TOKEN if text in user_defined else TEXT for text in spellings}
    for channel in chat:
        where = channel["id"]
        verdicts = _spelling_verdicts(channel)
        if where == escaped:
            assert set(verdicts.values()) == {TEXT}, where
            assert {probe["spelling"] for probe in channel["probes"]} == {JSON_ESCAPED}, where
            continue
        altered = {text for text, verdict in verdicts.items() if verdict == ALTERED}
        assert altered <= user_defined, where
        assert verdicts == {**expected, **dict.fromkeys(altered, ALTERED)}, where
        for probe in channel["probes"]:
            if probe["verdict"] == TEXT:
                assert probe["spelling"] == RAW, (where, probe["literal"])
    # /api/generate and /v1/completions take every spelling as IDs, raw prompt API or not.
    every = dict.fromkeys(spellings, CONTROL_TOKEN)
    others = [c for c in record["channels"] if c["endpoint"] in (API_GENERATE, OAI_COMPLETIONS)]
    assert len(others) == 5
    for channel in others:
        assert _spelling_verdicts(channel) == every, channel["id"]
    # Those, the chat APIs' and the fields that never reach the prompt are all the channels.
    found = [channel["id"] for channel in chat + others] + _not_rendered(record)
    assert sorted(found) == sorted(OLLAMA_CHANNEL_IDS)


def test_readme_compares_the_eighth_records():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    records = [_load(path) for path in EIGHTH.values()]
    # Each column is headed by its record's own label, its mode.
    assert [record_label(record) for record in records] == list(EIGHTH)
    # The whole table, between its paragraphs: no row before or after.
    assert f"\n\n{compare(records, markdown=True)}\n\nWhat the table says:\n" in readme


def test_the_eighth_records_come_from_the_commit_the_readme_names():
    records = [_load(path) for path in EIGHTH.values()]
    [version] = {record["tool"]["version"] for record in records}
    # The sentence needs no git, so a shallow checkout such as the CI's checks it too.
    assert (
        f"All three records' `tool.source_sha256` is that of commit `{EIGHTH_SOURCE_COMMIT}`, "
        f"which added `{NO_CHAT_INPUT_SPECIAL}` to `ollama-lab`, and `tool.version` reads "
        f"{version}."
    ) in _readme_folded()
    digest = _source_sha256(EIGHTH_SOURCE_COMMIT)
    assert {record["tool"]["source_sha256"] for record in records} == {digest}
    # The commit added the option to ollama-lab: its parent's lab names neither the variable nor
    # the warning a run with the option waits for.
    lab = "src/seamcheck/ollama_lab.py"
    parent = f"{EIGHTH_SOURCE_COMMIT}^"
    after = _git_read(EIGHTH_SOURCE_COMMIT, "show", f"{EIGHTH_SOURCE_COMMIT}:{lab}")
    before = _git_read(parent, "show", f"{parent}:{lab}")
    for text in (CHAT_INPUT_SPECIAL_ENV, ollama_lab.OPTION_WARNING):
        assert text.encode() in after, text
        assert text.encode() not in before, text


def test_readme_states_the_eighth_records_counts():
    readme = _readme_folded()
    records = {mode: _load(path) for mode, path in EIGHTH.items()}
    native, go_template, option = records.values()
    # The section's text in its order. Each paragraph is pinned where its facts are checked, and
    # at the end the section must hold these and nothing else.
    paragraphs = []

    def pin(paragraph):
        """Assert the README holds `paragraph`, and keep it as the section's next."""
        assert paragraph in readme
        paragraphs.append(paragraph)

    # The records, the release and its runner, and the second result's model file, Go template,
    # spellings and held-back tokens (test_the_eighth_records_are_committed). The release's
    # digest and commit and the runner's tag are read from Ollama's release and source.
    links = [f"[results/{path.name}](results/{path.name})" for path in EIGHTH.values()]
    [version] = {record["engine"]["version"] for record in records.values()}
    [build_info] = {record["engine"]["runner"]["build_info"] for record in records.values()}
    [started_by] = {record["engine"]["started_by"] for record in records.values()}
    [before] = {_load(path)["engine"]["version"] for path in OLLAMA_PAIR}
    spellings = len(_spellings(option))
    assert len(option["held_back"]) == 5
    variable = f"{CHAT_INPUT_SPECIAL_ENV}=0"
    pin(
        f"Records: {', '.join(links[:-1])} and {links[-1]}. Engine: stock Ollama v{version}, the "
        "`ollama-windows-amd64.zip` release (SHA-256 "
        "`200af8fb0c11526e1f35fff6302edd18908e571da77d30a228eeed49a73b0ec1`, Ollama commit "
        "`8a71c43`), CPU files only. Its runner is llama.cpp b13494 (commit "
        f"`{build_info.split('-')[1]}`), built with the same compatibility hooks as {before}'s, "
        f"and reports build `{build_info}`. The runs use the second result's model file, Go "
        f"template, {spellings} spellings and five held-back vision and video tokens. "
        f"`{started_by}` ran each in an `ollama serve` process of its own: native and go-template "
        f"mode with Ollama's defaults, and native mode with `{variable}` in Ollama's environment."
    )
    # Why the variable. Ollama's and llama.cpp's source lines are read from their source, and
    # point 4 holds the models it keeps from loading; the option's warning is the one ollama-lab
    # waits for.
    assert ollama_lab.OPTION_WARNING == (
        f"{NO_CHAT_INPUT_SPECIAL} is experimental and not a security feature"
    )
    pin(
        f"Ollama has no setting for llama-server's `{NO_CHAT_INPUT_SPECIAL}`. It passes its own "
        f"environment to every runner it starts (`llm/llama_server.go`:599 at v{version}), and "
        f"llama.cpp reads the option from `{CHAT_INPUT_SPECIAL_ENV}` (`common/arg.cpp`:3967 at "
        f"b13494). So `{variable}` in the environment of `ollama serve` turns the option on for "
        "every model that process runs in native mode. It also keeps every GGUF model that "
        "Ollama renders itself from loading (point 4). The option is experimental, and its "
        "own warning says it is not a security feature."
    )
    # Then the table and the line before its points (test_readme_compares_the_eighth_records).
    paragraphs.extend([compare(list(records.values()), markdown=True), "What the table says:"])
    # Point 1: test_the_eighth_defaults_repeat_the_second_result. The pull request and the
    # issue are read from Ollama's source and tracker; the second result's point 1 names the
    # issue.
    second_result = readme.split("What the table says: 1. 46 of the 76 channels", 1)[1]
    point_1 = second_result.split(" 2. `api.generate.raw`", 1)[0]
    assert "Ollama issue 15931 (open on 5 December 2026) reports the same" in point_1
    pin(
        "1. With Ollama's defaults, every probe gets the second result's verdict in both modes. "
        "Ollama pull request 20661, merged on 19 December 2026, changes neither mode for Qwen3: "
        "by its source, it tokenizes message text apart from the template's text only for a "
        "model whose built-in renderer marks that text (`server/prompt.go`:138-140 at "
        f"v{version}). Ollama issue 15931 (point 1 of the second result) is still open on 24 "
        "December 2026, and these runs still show what it reports."
    )
    # Point 2: test_the_eighth_option_record_follows_the_option, counted. The tool search's
    # output was escaped text with defaults too.
    chat = _rendered_chat_channels(option, OLLAMA_CHAT_APIS)
    assert {channel["endpoint"] for channel in chat} == set(OLLAMA_CHAT_APIS)
    user_defined = _user_defined(option)
    [escaped] = json_escaped_channels(NATIVE)
    altered = _altered(option)
    assert len(altered) == 6
    assert {channel_id for channel_id, _ in altered} < {channel["id"] for channel in chat}
    [before_escaped] = [c for c in native["channels"] if c["id"] == escaped]
    assert set(_spelling_verdicts(before_escaped).values()) == {TEXT}
    assert {probe["spelling"] for probe in before_escaped["probes"]} == {JSON_ESCAPED}
    listed = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>"]
    listed.append("</tool_response>")
    assert set(listed) == user_defined
    tags = ", ".join(f"`{text}`" for text in listed)
    apis = [f"`{api}`" for api in OLLAMA_CHAT_APIS]
    pin(
        f"2. With the variable, Qwen3's {spellings - len(user_defined)} control spellings arrive "
        f"as text in all {len(chat)} probed fields that Ollama's four chat APIs "
        f"({', '.join(apis[:-1])} "
        f"and {apis[-1]}) put into the prompt. In {len(chat) - 1} of them that text is the "
        "spelling as sent. As on llama-server in the sixth result, Qwen3's six user-defined tags "
        f"({tags}) still arrive as IDs in those {len(chat) - 1}. The exception is `</think>` in "
        "the six `altered` rows: there the template drops it from an earlier assistant turn, as "
        f"it does with defaults. The {len(chat)}th, `{escaped}`, takes every spelling as escaped "
        "text, as with defaults."
    )
    # Point 3: every field of /api/generate and /v1/completions takes every spelling as IDs
    # (test_the_eighth_option_record_follows_the_option); three are not raw prompt APIs.
    wrapped = [
        channel["id"]
        for channel in option["channels"]
        if channel["endpoint"] in (API_GENERATE, OAI_COMPLETIONS) and not channel["raw_prompt"]
    ]
    assert len(wrapped) == 3
    pin(
        f"3. With the variable, `{API_GENERATE}` and `{OAI_COMPLETIONS}` keep all {spellings} "
        "spellings as IDs, also in the three fields that are not raw prompt APIs, which Ollama "
        f"wraps in the model's template: `{wrapped[0]}`, `{wrapped[1]}` and `{wrapped[2]}`. "
        "Ollama renders them through the runner's `/apply-template` and posts the string to its "
        "`/completion`, which the option does not cover."
    )
    # Point 4: the go-template runner's command line is on record, and ollama-lab refuses the
    # option in that mode. The runner's refusal and the failed load were seen once, and no
    # record holds them.
    args = go_template["engine"]["runner"]["args"]
    at = args.index("--no-jinja")
    assert args[at : at + 3] == ["--no-jinja", "--chat-template", "chatml"]
    with pytest.raises(ValueError, match="--no-jinja"):
        ollama_lab.record_mode(GO_TEMPLATE, chat_input_special=False)
    assert ollama_lab.OPTION_REFUSED == f"{NO_CHAT_INPUT_SPECIAL} is not compatible with --no-jinja"
    pin(
        "4. Go-template mode cannot run with the variable. Ollama starts that runner with "
        f"`{' '.join(args[at : at + 3])}`, and llama-server refuses `--no-jinja` together with "
        f'the option. As observed once, the runner logs "{ollama_lab.OPTION_REFUSED}" and exits. '
        f'The load fails with HTTP 500 from `{API_GENERATE}` and the error "llama-server process '
        'has terminated: exit status 1". Ollama does not retry, and `ollama serve` keeps running. '
        "By source (`server/routes.go`:3021-3032 and `llm/llama_server.go`:947-955 at "
        f"v{version}), every GGUF model Ollama renders itself (a built-in renderer or parser, a "
        "Harmony template, or a Go template that Ollama picks over the GGUF's) starts its runner "
        "that way. `ollama-lab` refuses this combination up front."
    )
    # Point 5: check fails all three records; with the variable, on the chat fields that take
    # the user-defined tags as IDs, and with every spelling on the three wrapped fields.
    for path in EIGHTH.values():
        _, loaded = load_record(path)
        assert evaluate(loaded, f"results/{path.name}").outcome == FINDINGS, path.name
    _, loaded = load_record(EIGHTH[NATIVE_NO_CHAT_INPUT_SPECIAL])
    findings = evaluate(loaded, "eighth").findings
    full = [channel.id for channel in findings if not channel.partial]
    partial = [channel for channel in findings if channel.partial]
    assert full == wrapped
    assert {channel.id for channel in partial} == {c["id"] for c in chat} - {escaped}
    assert {text for channel in partial for text, _ in channel.as_ids} == user_defined
    pin(
        f"5. `check` fails all three records. With the variable it still fails on {len(findings)} "
        f"channels: {len(partial)} on the user-defined tags and {len(full)} with every spelling."
    )
    # How sure: clean swaps, stable controls, every token list rebuilt, one runner start per run
    # and the slot walk in all three; the runs with defaults cross-checked on every templated
    # channel, and the run with the variable on none, its verdicts resting on the slot file.
    counts = []
    for mode, record in records.items():
        probes = [probe for channel in record["channels"] for probe in channel["probes"]]
        as_ids = [probe for probe in probes if probe["verdict"] == CONTROL_TOKEN]
        as_text = [probe for probe in probes if probe["verdict"] == TEXT]
        assert {probe["shape"] for probe in as_ids + as_text} == {"swap"}, mode
        assert all(c["control"]["repeat_same"] is True for c in record["channels"]), mode
        assert check_prompt_ids(record) == len(probes), mode
        assert record["engine"]["runner_starts"] == 1, mode
        assert check_slot_walk(record) > 0, mode
        counts.append((len(as_ids), len(as_text), len(probes)))
    (native_ids, native_text, _), (go_ids, go_text, _), (option_ids, option_text, _) = counts
    rebuilt = sum(total for _, _, total in counts)
    # The channels of the three APIs that answer _debug_render_only, all but one templated.
    answering = [c for c in OLLAMA_CHANNELS if c.endpoint in (API_CHAT, API_GENERATE, CHAT)]
    templated = [channel.id for channel in answering if channel.templated_chat]
    unchecked = [channel.id for channel in answering if not channel.templated_chat]
    assert unchecked == ["api.generate.raw"]
    assert set(templated) == OLLAMA_TEMPLATED_CHAT
    checked = set()
    for record in (native, go_template):
        controls = [c["control"] for c in record["channels"] if "cross_check" in c["control"]]
        probes = [p for c in record["channels"] for p in c["probes"] if "cross_check" in p]
        assert {entry["cross_check"] for entry in controls + probes} == {"match"}
        with_one = {c["id"] for c in record["channels"] if "cross_check" in c["control"]}
        assert with_one == set(templated)
        checked.add((len(controls), len(probes)))
    [(controls_checked, probes_checked)] = checked
    assert prompt_source(option) == FROM_SLOT_FILE
    assert option["engine"]["prompt_ids"]["cross_check"] == {}
    assert not any(
        "cross_check" in entry
        for channel in option["channels"]
        for entry in (channel["control"], *channel["probes"])
    )
    # The tools half of the sixth result's reason, on those three APIs: with the variable, the
    # controls that differ from native mode's are those of the requests that carry tools, and
    # every request there that carries a tool call carries tools too.
    native_controls, option_controls = (
        {channel["id"]: channel["control"]["tokens"] for channel in record["channels"]}
        for record in (native, option)
    )
    bodies = {channel.id: channel.build(NEGATIVE_CONTROL) for channel in answering}
    differ = {cid for cid in bodies if native_controls[cid] != option_controls[cid]}
    with_tools = {cid for cid, body in bodies.items() if "tools" in body}
    with_calls = {
        cid
        for cid, body in bodies.items()
        if any("tool_calls" in message for message in body.get("messages", ()))
    }
    assert differ == with_tools
    assert with_calls <= with_tools
    [tool_version] = {record["tool"]["version"] for record in records.values()}
    pin(
        "How sure: in all three runs every `control-token` and `text` verdict is a clean swap "
        f"({native_ids:,} and {native_text:,} in native mode, {go_ids:,} and {go_text:,} in "
        f"go-template mode, {option_ids:,} and {option_text:,} with the variable); every "
        "channel's control tokenized identically before and after its probes; every probe's "
        f"full token list, all {rebuilt:,}, rebuilds from the record to its recorded SHA-256; "
        "Ollama started its runner once per run; and every request's cached-prompt count is "
        "exactly the prefix it shares with the previous request (all but one token when the two "
        "prompts are identical), so the slot never held a stale prompt. In both runs with "
        f"defaults, {len(templated)} of the {len(answering)} channels on `{API_CHAT}`, "
        f"`{API_GENERATE}` and `{CHAT}` (all but the raw `{unchecked[0]}`) were cross-checked "
        f"through `_debug_render_only`, and all {controls_checked} controls and {probes_checked} "
        "probes matched in each run. The run with the variable has no cross-check, for the sixth "
        "result's reason: `_debug_render_only` returns the prompt as one string, so tokenizing "
        "that again would differ by construction wherever the runner kept a spelling as text, "
        "and in every request that carries tools or a tool call. Its verdicts rest on the slot "
        "file alone. `ollama-lab` probed that run only after its runner had logged the option's "
        "warning, and each run with defaults only after its runner had started without logging "
        "it. All three records' `tool.source_sha256` is that of commit "
        f"`{EIGHTH_SOURCE_COMMIT}`, which added `{NO_CHAT_INPUT_SPECIAL}` to `ollama-lab`, and "
        f"`tool.version` reads {tool_version}."
    )
    # What the result does not cover. Every Ollama channel puts the marker in a string value,
    # and no request, as Ollama gets it, sets think or a compatible API's switch Ollama reads as
    # think. The other builds, and the routes Ollama serves, are read from Ollama's and
    # llama.cpp's source; no channel sends to the routes named.
    assert {channel.placement for channel in OLLAMA_CHANNELS} == {VALUE}
    switches = {"think", "reasoning_effort", "reasoning", "thinking", "output_config"}
    assert not any(
        switches & set(finish(channel.endpoint, channel.build(NEGATIVE_CONTROL), "m", 1))
        for channel in OLLAMA_CHANNELS
    )
    assert not {"/v1/responses/compact", "/api/embed", "/api/embeddings", "/v1/embeddings"} & {
        channel.endpoint for channel in OLLAMA_CHANNELS
    }
    pin(
        "This result does not cover: - Other models; models that name one of Ollama's built-in "
        "renderers or parsers, which the lab refuses; and the library model's own weights (see "
        "the second result). - Object keys: every Ollama channel puts the marker in a string "
        "value. - `think=false`, or any request that sets `think`. - Other builds. Ollama "
        "v0.40.23 is the first release with the option, and by source the option covers less "
        "there: its llama.cpp build, b13269, is from before pull request 33388 (see the sixth "
        "result), so what a chat template prints with `tojson`, such as Qwen3's tool definitions "
        "and tool-call arguments, is still parsed for special tokens. Ollama "
        "v0.40.26, released on 24 December 2026, ships llama.cpp b13665, which brings a new regex "
        "engine for the tokenizer's pre-tokenizer (commit `af0cdb0a1`) and tool hints in the "
        "prompt (commit `2bd161d32`). - GPU builds and platforms other than Windows. - Routes "
        "seamcheck does not probe, such as `/v1/responses/compact` and the embedding routes."
    )
    # The section holds those paragraphs and the table alone, in order, under its heading, which
    # names the release and the variable and stands once, between blank lines: no sentence or
    # paragraph added anywhere in the section passes.
    raw = (ROOT / "README.md").read_text(encoding="utf-8")
    heading = f"## Eighth result: Ollama {version} with defaults and with `{variable}`"
    assert raw.count(heading) == raw.count(f"\n\n{heading}\n\n") == 1
    section = raw.split(f"\n\n{heading}\n\n")[1].split("\n\n## ", 1)[0]
    assert " ".join(section.split()) == " ".join(" ".join(paragraphs).split())
    # Lines outside the section. The intro's last sentence, after the seventh result's, ends its
    # paragraph.
    assert (
        "whose values are all numbers. The eighth turns that option on for Ollama "
        f"{version} through the environment variable `{variable}`: user-defined tokens still "
        f"arrive as their IDs, and Ollama's `{API_GENERATE}` and `{OAI_COMPLETIONS}` are not "
        "covered at all. ## How it works"
    ) in readme
    # How it works: a run of ollama-lab with the option is not cross-checked either.
    assert (
        "rest on the slot file alone. An Ollama that "
        f"`seamcheck ollama-lab {NO_CHAT_INPUT_SPECIAL}` starts is not cross-checked either: its "
        "runner runs with the same option."
    ) in readme
    # Usage: the heading sentence; the examples, which run the measured release, the option's
    # third; and the environment paragraph.
    assert (
        f"headed by its Ollama mode (as in `{NATIVE_NO_CHAT_INPUT_SPECIAL}` for an `ollama-lab` "
        "run with that option), its llama-server build (followed by "
        f"`{NO_CHAT_INPUT_SPECIAL_MODE}` for a `lab` run with that option)"
    ) in readme
    assert (
        "(both are described under the second result). The third command below runs native "
        f"mode with llama-server's `{NO_CHAT_INPUT_SPECIAL}` (the eighth result):"
    ) in readme
    examples = [
        cli.build_parser().parse_args(line.split()[1:])
        for line in raw.splitlines()
        if line.startswith("seamcheck ollama-lab ")
    ]
    assert [(args.mode, args.no_chat_input_special) for args in examples] == [
        (NATIVE, False),
        (GO_TEMPLATE, False),
        (NATIVE, True),
    ]
    assert {Path(args.ollama).parent.name for args in examples} == {f"ollama-{version}"}
    assert {Path(args.model).name for args in examples} == {option["model"]["file"]}
    # Each example writes a record and a work directory of its own, and the summary line
    # compares the three records in their order.
    outs = [args.out for args in examples]
    assert len(set(outs)) == len({args.work_dir for args in examples}) == len(examples)
    assert f"seamcheck summary {' '.join(outs)} --markdown" in raw.splitlines()
    assert (
        f"With `{NO_CHAT_INPUT_SPECIAL}`, in native mode only, the environment also holds "
        f"`{variable}`, which Ollama passes to its runner. A runner build that lacks the option "
        "(Ollama 0.40.22 and older, by the llama.cpp build each names) ignores the variable and "
        "says nothing, so the run stops unless the runner's own output "
        f"in Ollama's log shows the option's warning. A run without `{NO_CHAT_INPUT_SPECIAL}` "
        "stops if that warning appears. In go-template mode the option is refused before "
        "anything starts: Ollama starts that runner with `--no-jinja`, which llama-server "
        "refuses together with the option."
    ) in readme
    # Status: every Ollama release the records ran.
    releases = sorted(
        {_load(path)["engine"]["version"] for path in OLLAMA_RECORDS},
        key=lambda release: tuple(int(part) for part in release.split(".")),
    )
    assert f"Ollama {' and '.join(releases)}, transformers" in readme


def _tracked_text_files():
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    listing = subprocess.run(  # noqa: S603 - fixed arguments, the repository's own git
        [git, "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True
    )
    for name in filter(None, listing.stdout.decode("utf-8").split("\0")):
        path = ROOT / name
        if name == "tests/test_results.py" or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        yield name, data.decode("utf-8", errors="replace")


def test_no_tracked_file_carries_a_local_path():
    hits = []
    for name, text in _tracked_text_files():
        for n, line in enumerate(text.splitlines(), 1):
            kept = line
            for fragment in SYNTHETIC_PATHS.get(name, ()):
                kept = kept.replace(fragment, "")
            if LOCAL.search(kept):
                hits.append(f"{name}:{n}")
    assert hits == []


@pytest.mark.parametrize(
    "text",
    [
        "\\\\wsl.localhost\\distro\\x",
        "at \\\\wsl$",
        "//wsl.localhost/distro",
        "//wsl$/distro",
        "under /tmp/x",
        "file:///var/lib/x",
        "in /opt/x",
        "at /root/x",
        "on /srv/x",
    ],
)
def test_local_catches_wsl_shares_and_unix_system_folders(text):
    assert LOCAL.search(text)


@pytest.mark.parametrize(
    "text", ["/v1/chat/completions", "<work>/slots", "api/tmp/x", "a.b/var/x", "wsl$", "/optx/"]
)
def test_local_leaves_endpoints_and_relative_folders_alone(text):
    assert not LOCAL.search(text)


# --- schema 2 records made over the fakes ------------------------------------------


def _render_off(tmp_path):
    """An off run of the render server as vllm-lab makes it: RenderBackend on _build's
    FakeRender, with the fake helper replaying vLLM's conversion, over the four endpoints."""
    import _fake_hf_helper as fake  # only these tests need the backend fakes
    import test_report_cli as made
    from _build import FakeRender

    helper = HelperClient.start(
        sys.executable, fake.__file__, tmp_path / "snapshot", os.environ, tmp_path
    )
    try:
        with FakeRender() as server:
            backend = RenderBackend(
                Client(server.base_url),
                helper,
                mode="off",
                content_format=server.template.content_format,
                developer_role=server.template.developer_role,
                merge_inline_system=False,
            )
            return made.backend_run(
                tmp_path,
                backend,
                made.RENDER_RUN,
                "off",
                start_checks=lambda texts, forbidden: backend.start_checks(
                    texts, forbidden=forbidden
                ),
            )
    finally:
        helper.close()


def synthetic_record(tmp_path, kind):
    """A schema 2 record of `kind`, as run_probe makes it over test_report_cli's fakes, for
    render-off over FakeRender, and for the Ollama kinds as `seamcheck ollama-lab` writes it
    over test_ollama_cli's fakes, in native mode without and with the option."""
    import test_report_cli as made  # only these tests need the backend fakes

    if kind == "slot":
        return made._result(tmp_path)[0]
    if kind == "render-off":
        return _render_off(tmp_path)
    if kind in ("ollama-native", "ollama-no-chat-input-special"):
        import test_ollama_cli as made_ollama  # it imports this module

        # The fakes stand in for start(), stop() and the client only inside this block.
        with pytest.MonkeyPatch.context() as patch:
            return made_ollama.ollama_lab_run(
                tmp_path,
                patch,
                channels="api.chat.user,api.generate.prompt,v1.messages.user",
                chat_input_special=kind == "ollama-native",
            ).record
    runs = {
        "library-off": (made.LibraryEngine(), ["chat.user", "chat.system"], "off"),
        "library-on": (
            made.LibraryEngine(sanitize=True),
            ["chat.user", "chat.tools.parameter.key", "kwargs.xml_tools.description"],
            "on",
        ),
        "serve-default": (made.ServeEngine(), ["chat.user", "v1.completions.prompt"], "default"),
        "serve-on": (
            made.ServeEngine(sanitize=True),
            ["chat.user", "responses.input.string", "v1.completions.prompt"],
            "on",
        ),
        "leak": (made.LibraryEngine(sanitize=True), ["chat.tools.description"], "on"),
    }
    engine, channels, mode = runs[kind]
    return made.backend_run(tmp_path, engine, channels, mode)


@pytest.mark.parametrize(
    "kind",
    [
        "slot",
        "library-off",
        "library-on",
        "serve-default",
        "serve-on",
        "render-off",
        "ollama-native",
        "ollama-no-chat-input-special",
    ],
)
def test_a_new_record_meets_every_rule_a_committed_one_does(tmp_path, kind):
    record = synthetic_record(tmp_path, kind)
    assert record["schema"] == 2
    check_sane(record)
    assert check_prompt_ids(record) > 0
    check_no_local_detail(record)
    check_negative_control(record)
    check_chat_input_special(record)
    check_spelling(record)
    check_verdict_ids(record)
    if _is_ollama(record):
        check_ollama_record(record)
    assert record["summary"] == overall(record["channels"])
    assert disclosure.publish_refusal(record) is None
    # The Ollama kinds fake start(), stop() and the client only while they run.
    assert ollama_lab.start.__module__ == ollama_lab.__name__
    assert ollama_lab.stop.__module__ == ollama_lab.__name__
    assert cli.Client is Client


def test_a_render_record_names_replay_on_every_endpoint_and_no_count(tmp_path):
    record = synthetic_record(tmp_path, "render-off")
    endpoints = {channel["endpoint"] for channel in record["channels"]}
    assert len(endpoints) == 4
    assert record["engine"]["prompt_ids"] == {
        "source": FROM_RENDER,
        "cross_check": {endpoint: [REPLAY] for endpoint in endpoints},
        "count": None,
    }


def test_the_render_servers_modes_that_ask_go_with_the_sanitizer_requested(tmp_path):
    record = synthetic_record(tmp_path, "render-off")
    record["engine"]["sanitizer"]["requested"] = True
    for mode in ("sanitizer:request", "sanitizer:server"):
        record["engine"]["mode"] = mode
        check_schema_2(record)


REFERENCE = "https://example.org/advisory"


def test_a_leak_keeps_a_sane_record_out_of_the_repository(tmp_path):
    record = synthetic_record(tmp_path, "leak")
    check_sane(record)
    assert check_prompt_ids(record) > 0
    assert disclosure.publish_refusal(record) == "disclosure state embargoed, not public"
    # Moved to public by hand, it keeps its leaks listed, and may be committed.
    public = disclosure.mark_public(record, [REFERENCE])
    check_sane(public)
    assert disclosure.publish_refusal(public) is None


def _made(tmp_path, kind):
    """synthetic_record's `kind`, or leak-public: the leak record moved to public by hand."""
    if kind == "leak-public":
        return disclosure.mark_public(synthetic_record(tmp_path, "leak"), [REFERENCE])
    return synthetic_record(tmp_path, kind)


def _relabelled(record):
    # A label swapped for another, with its channel's counts kept true to the labels.
    for channel in record["channels"]:
        for probe in channel["probes"]:
            if probe.get("label") is not None and probe.get("shape") != RESIDUE:
                other = next(name for name in LABELS if name != probe["label"])
                channel["labels"][probe["label"]] -= 1
                channel["labels"][other] += 1
                probe["label"] = other
                return
    raise AssertionError("no label to swap")


def _on_a_raw_prompt(record):
    for channel in record["channels"]:
        channel["raw_prompt"] = True


def _without_evidence(record):
    del record["channels"][0]["probes"][0]["evidence"]


def _first_checks(record):
    return next(iter(record["engine"]["prompt_ids"]["cross_check"].values()))


def _a_check_no_entry_records(record):
    names = _first_checks(record)
    names.append(next(name for name in CROSS_CHECKS if name not in names))


def _a_check_named_twice(record):
    names = _first_checks(record)
    names.append(names[0])


def _no_checks(record):
    record["engine"]["prompt_ids"]["cross_check"].clear()


def _checks_of_an_endpoint_not_probed(record):
    record["engine"]["prompt_ids"]["cross_check"]["/v1/completions"] = [COUNT]


def _mode_on(record):
    record["engine"]["mode"] = "sanitizer:on"


def _mode_request(record):
    record["engine"]["mode"] = "sanitizer:request"


def _mode_server(record):
    record["engine"]["mode"] = "sanitizer:server"


def _sanitizer_requested(record):
    record["engine"]["sanitizer"]["requested"] = True


def _sanitizer_request_unknown(record):
    record["engine"]["sanitizer"]["requested"] = None


def _no_positive_control(record):
    record["engine"]["sanitizer"]["liveness"].clear()


def _positive_control_failed(record):
    for result in record["engine"]["sanitizer"]["liveness"].values():
        result["passed"] = False


def _positive_control_check_unknown(record):
    for result in record["engine"]["sanitizer"]["liveness"].values():
        result["cross_check"]["control"] = "guessed"


def _no_leak_listed(record):
    record["disclosure"]["leaks"] = []


def _another_leak_listed(record):
    record["disclosure"]["leaks"][0] = {**record["disclosure"]["leaks"][0], "channel": "chat.user"}


def _a_leak_listed_twice(record):
    record["disclosure"]["leaks"].append(record["disclosure"]["leaks"][0])


@pytest.mark.parametrize(
    "kind, change",
    [
        ("library-on", _relabelled),
        ("leak", _on_a_raw_prompt),
        ("library-off", _without_evidence),
        ("serve-default", _without_evidence),
        ("library-off", _a_check_no_entry_records),
        ("serve-on", _a_check_no_entry_records),
        ("library-off", _a_check_named_twice),
        ("library-off", _no_checks),
        ("library-off", _checks_of_an_endpoint_not_probed),
        ("library-off", _mode_on),
        ("library-off", _sanitizer_requested),
        ("render-off", _mode_request),
        ("render-off", _mode_server),
        ("render-off", _sanitizer_requested),
        ("library-on", _mode_request),
        ("library-on", _sanitizer_request_unknown),
        ("library-on", _no_positive_control),
        ("serve-on", _positive_control_failed),
        ("serve-on", _positive_control_check_unknown),
        ("leak", _no_leak_listed),
        ("leak-public", _no_leak_listed),
        ("leak-public", _another_leak_listed),
        ("leak-public", _a_leak_listed_twice),
    ],
    ids=[
        "label-not-its-evidence",
        "label-on-a-raw-prompt-channel",
        "library-observation-without-evidence",
        "serve-observation-without-evidence",
        "library-check-no-entry-records",
        "serve-check-no-entry-records",
        "check-named-twice",
        "checks-of-no-endpoint",
        "checks-of-an-endpoint-not-probed",
        "mode-on-without-the-sanitizer",
        "sanitizer-without-mode-on",
        "mode-request-without-the-sanitizer",
        "mode-server-without-the-sanitizer",
        "render-sanitizer-in-mode-off",
        "library-mode-request",
        "sanitizer-request-unknown",
        "no-positive-control",
        "positive-control-failed",
        "positive-control-check-unknown",
        "embargoed-listing-no-leak",
        "public-listing-no-leak",
        "public-listing-another-leak",
        "public-listing-a-leak-twice",
    ],
)
def test_a_new_record_the_rules_refuse(tmp_path, kind, change):
    record = _made(tmp_path, kind)
    check_sane(record)
    change(record)
    with pytest.raises(AssertionError):
        check_sane(record)


def test_the_positive_controls_checks_count_as_run(tmp_path):
    import test_report_cli as made  # only these tests need the backend fakes

    def fail_tools(body, sent):
        # A request with tools fails at the template; the positive control sends none.
        if "tools" in body:
            return Sent(failed={"kind": "TypeError", "message": "the template failed"})
        return sent

    engine = made.ServeEngine(sanitize=True, answer=fail_tools)
    record = made.backend_run(tmp_path, engine, ["chat.tools.description"], "on")
    channel = record["channels"][0]
    assert not any("cross_check" in e for e in (channel["control"], *channel["probes"]))
    liveness = record["engine"]["sanitizer"]["liveness"][channel["endpoint"]]
    assert liveness["passed"] is True
    assert record["engine"]["prompt_ids"]["cross_check"] == {
        channel["endpoint"]: sorted(set(liveness["cross_check"].values()))
    }
    check_schema_2(record)  # check_sane refuses it: the channel's control failed
    liveness["cross_check"].clear()
    with pytest.raises(AssertionError):
        check_schema_2(record)


def test_a_local_path_in_a_key_is_local_detail(tmp_path):
    record = synthetic_record(tmp_path, "library-off")
    check_no_local_detail(record)
    # A map keyed by file name, keyed by a path instead; no value holds one.
    record["model"]["snapshot_files"] = {"/home/someone/snapshot/tokenizer.json": "0" * 64}
    with pytest.raises(AssertionError, match="local path in the key"):
        check_no_local_detail(record)


def test_the_writers_size_warning_is_the_commit_hooks_limit():
    # cli._write warns of a record over RECORD_LIMIT_KIB because the hook would refuse it.
    assert cli.RECORD_LIMIT_KIB == _hook_limit_kib()


def test_the_new_records_show_each_shape_and_label_the_rules_judge(tmp_path):
    seen = set()
    for kind in ("library-on", "leak"):
        record = synthetic_record(tmp_path / kind, kind)
        seen |= {(p.get("shape"), p["label"]) for c in record["channels"] for p in c["probes"]}
    shapes, labels = {shape for shape, _ in seen}, {label for _, label in seen}
    assert {SWAP_SANITIZED, RESIDUE} <= shapes
    assert set(LABELS) <= labels


EFFECTIVE = {"placement": "value", "in_control_set": True, "sanitizer_effective": True}
NOT_EFFECTIVE = {**EFFECTIVE, "sanitizer_effective": False}
KEY = {**EFFECTIVE, "placement": KEY_OBJECT}
OUTSIDE = {**EFFECTIVE, "in_control_set": False}


def _observation(verdict, shape="swap", label=None, evidence=EFFECTIVE, literal="<a>"):
    return {
        "literal": literal,
        "verdict": verdict,
        "shape": shape,
        "label": label,
        "evidence": evidence,
    }


def _drifted(probe, label_before_drift=None):
    """`probe` after its channel's control drifted: an error, its label kept beside its verdict."""
    return {
        **probe,
        "verdict": ERROR,
        "verdict_before_drift": probe["verdict"],
        "label": None,
        "label_before_drift": label_before_drift,
    }


def _bare(verdict, **fields):
    """An observation as a slot run or seamcheck 0.1 writes it: no label, no evidence."""
    return {"literal": "<a>", "verdict": verdict, "shape": "swap", **fields}


@pytest.mark.parametrize(
    "probe, raw_prompt",
    [
        (_observation(TEXT, SWAP_SANITIZED), False),
        (_observation(CONTROL_TOKEN, RESIDUE, LEAK), False),
        (_observation(CONTROL_TOKEN, "swap", DICT_KEY, KEY), False),
        (_observation(CONTROL_TOKEN, "swap", OUTSIDE_CONTROL_SET, OUTSIDE), False),
        (_observation(CONTROL_TOKEN, evidence=NOT_EFFECTIVE), False),
        (_observation(CONTROL_TOKEN, evidence={**NOT_EFFECTIVE, "in_control_set": None}), False),
        (_observation(TEXT, evidence=NOT_EFFECTIVE), False),
        (_observation(TEXT, literal=NEGATIVE_CONTROL), False),
        (_observation(CONTROL_TOKEN), True),
        (_drifted(_observation(CONTROL_TOKEN, RESIDUE), LEAK), False),
        (_drifted(_observation(CONTROL_TOKEN), LEAK), False),
        (_drifted(_observation(CONTROL_TOKEN, evidence=KEY), DICT_KEY), False),
        (_drifted(_observation(TEXT)), False),
        (_bare(CONTROL_TOKEN), False),
    ],
    ids=[
        "swap-sanitized",
        "residue-leak",
        "dict-key",
        "outside-control-set",
        "control-token-without-sanitizer",
        "control-set-unknown-without-sanitizer",
        "text-without-sanitizer",
        "negative-control",
        "control-token-on-a-raw-prompt",
        "drifted-residue-leak",
        "drifted-leak",
        "drifted-dict-key",
        "drifted-text",
        "slot-run-without-evidence",
    ],
)
def test_an_observation_the_rules_accept(probe, raw_prompt):
    check_observation({"schema": 2}, probe, "probe", raw_prompt)


@pytest.mark.parametrize(
    "schema, probe, raw_prompt",
    [
        (2, _observation(TEXT, SWAP_SANITIZED, evidence=NOT_EFFECTIVE), False),
        (2, _observation(CONTROL_TOKEN, SWAP_SANITIZED), False),
        (2, _observation(CONTROL_TOKEN, RESIDUE), False),
        (2, _observation(CONTROL_TOKEN, RESIDUE, DICT_KEY), False),
        (2, _observation(TEXT, "irregular"), False),
        (2, _observation(CONTROL_TOKEN, "swap", "limit:other"), False),
        (2, _observation(CONTROL_TOKEN, "swap", LEAK, NOT_EFFECTIVE), False),
        (2, _observation(TEXT, "swap", LEAK), False),
        (2, _observation(CONTROL_TOKEN, "swap", LEAK, literal=NEGATIVE_CONTROL), False),
        (2, _observation(CONTROL_TOKEN), False),
        (2, _observation(CONTROL_TOKEN, "swap", DICT_KEY), False),
        (2, _observation(CONTROL_TOKEN, "swap", OUTSIDE_CONTROL_SET), False),
        (2, _observation(CONTROL_TOKEN, "swap", LEAK, KEY), False),
        (2, _observation(CONTROL_TOKEN, "swap", LEAK, OUTSIDE), False),
        (2, _observation(CONTROL_TOKEN, "swap", LEAK), True),
        (2, {**_drifted(_observation(CONTROL_TOKEN), LEAK), "label": LEAK}, False),
        (2, _drifted(_observation(CONTROL_TOKEN)), False),
        (2, _drifted(_observation(CONTROL_TOKEN), DICT_KEY), False),
        (2, _drifted(_observation(TEXT, literal=NEGATIVE_CONTROL), LEAK), False),
        (2, {**_observation(CONTROL_TOKEN, "swap", LEAK), "label_before_drift": LEAK}, False),
        (2, _observation(TEXT, evidence={**EFFECTIVE, "placement": "elsewhere"}), False),
        (
            2,
            _observation(TEXT, evidence={"placement": "value", "sanitizer_effective": True}),
            False,
        ),
        (2, _observation(TEXT, evidence={**EFFECTIVE, "in_control_set": None}), False),
        (2, _observation(TEXT, evidence={**EFFECTIVE, "sanitizer_effective": 1}), False),
        (2, _observation(TEXT, evidence=["value"]), False),
        (1, _observation(CONTROL_TOKEN), False),
        (1, _bare(CONTROL_TOKEN, evidence=NOT_EFFECTIVE), False),
        (1, _bare(ERROR, verdict_before_drift=CONTROL_TOKEN, label_before_drift=None), False),
    ],
    ids=[
        "swap-sanitized-without-sanitizer",
        "swap-sanitized-control-token",
        "residue-unlabelled",
        "residue-not-leak",
        "text-irregular",
        "unknown-label",
        "label-without-sanitizer",
        "label-on-text",
        "label-on-negative-control",
        "no-label-where-the-evidence-gives-leak",
        "dict-key-label-on-a-value",
        "outside-control-set-label-inside-it",
        "leak-label-on-a-dict-key",
        "leak-label-outside-the-control-set",
        "leak-label-on-a-raw-prompt",
        "drifted-keeping-its-label",
        "drifted-without-the-label-it-had",
        "drifted-with-another-label",
        "drifted-negative-control-labelled",
        "label-before-drift-without-a-drift",
        "evidence-with-an-unknown-placement",
        "evidence-without-in-control-set",
        "evidence-control-set-unknown-with-sanitizer",
        "evidence-sanitizer-effective-not-a-bool",
        "evidence-not-an-object",
        "schema-1-label",
        "schema-1-evidence",
        "schema-1-label-before-drift",
    ],
)
def test_an_observation_the_rules_refuse(schema, probe, raw_prompt):
    with pytest.raises(AssertionError):
        check_observation({"schema": schema}, probe, "probe", raw_prompt)


@pytest.mark.parametrize(
    "source, status, reported, allowed",
    [
        (FROM_SLOT_FILE, None, 5, True),
        (FROM_SLOT_FILE, None, None, False),
        (FROM_SLOT_FILE, None, 4, False),
        (FROM_SERVE_CAPTURE, 200, 5, True),
        (FROM_SERVE_CAPTURE, 200, None, False),
        (FROM_SERVE_CAPTURE, 500, None, True),
        (FROM_SERVE_CAPTURE, 500, 4, False),
        (FROM_LIBRARY, None, None, True),
        (FROM_LIBRARY, None, 5, False),
        (FROM_RENDER, 200, None, True),
        (FROM_RENDER, 200, 5, False),
    ],
)
def test_the_count_rule_follows_the_prompt_source(source, status, reported, allowed):
    entry = {"reported_prompt_tokens": reported, "http_status": status}
    if allowed:
        check_count(source, entry, 5, "entry")
    else:
        with pytest.raises(AssertionError):
            check_count(source, entry, 5, "entry")


@pytest.mark.parametrize(
    "source, base_url, allowed",
    [
        (FROM_LIBRARY, None, True),
        (FROM_LIBRARY, "http://127.0.0.1:8790", False),
        (FROM_SERVE_CAPTURE, "http://127.0.0.1:8790", True),
        (FROM_RENDER, "http://127.0.0.1:8791", True),
        (FROM_RENDER, None, False),
        (FROM_SLOT_FILE, "http://127.0.0.2:9931", True),
        (FROM_SLOT_FILE, None, False),
        (FROM_SERVE_CAPTURE, "http://localhost:8790", False),
        (FROM_SERVE_CAPTURE, "http://[::1]:8790", False),
        (FROM_SLOT_FILE, "<remote>", False),
    ],
)
def test_the_address_rule_follows_the_prompt_source(source, base_url, allowed):
    if allowed:
        check_base_url(source, base_url)
    else:
        with pytest.raises(AssertionError):
            check_base_url(source, base_url)
