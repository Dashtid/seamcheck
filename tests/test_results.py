"""The committed run records and tracked files: well formed, sane, and free of local detail."""

import json
import math
import re
import shutil
import subprocess
import urllib.parse
from pathlib import Path

import pytest

from seamcheck.client import is_loopback_host
from seamcheck.markers import NEGATIVE_CONTROL
from seamcheck.ollama_channels import json_escaped_channels
from seamcheck.ollama_lab import GO_TEMPLATE, NATIVE, PORT_PLACEHOLDER, lab_env
from seamcheck.probe import (
    ALTERED,
    CONTROL_TOKEN,
    JSON_ESCAPED,
    NOT_RENDERED,
    NOT_SUPPORTED_STATUS,
    RAW,
    TEXT,
    VERDICTS,
    not_served,
    rebuild_probe_tokens,
    tokens_sha256,
)
from seamcheck.report import compare, overall, table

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

# Local paths, on decoded strings (one backslash is one backslash): a drive
# path, a user home in either slash style, a UNC share, WSL's share and mounts,
# and anything under a home's .ssh.
LOCAL = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?![\\/])"
    r"|[\\/]Users[\\/]"
    r"|/home/(?!runner/)[^/\s]"
    r"|(?<![\\])\\\\[A-Za-z0-9][\w$.-]*\\"
    r"|//wsl(?:\$|\.localhost)/"
    r"|(?<![\w.])/mnt/[a-z]/"
    r"|~[\\/]\.ssh",
    re.IGNORECASE,
)
# /props fields that can carry a local path or a secret.
BANNED_KEYS = {"model_path", "model_alias", "connect_code", "ui_settings", "media_marker"}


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


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_record_has_no_local_detail(path):
    keys: list[str] = []
    record = _load(path)
    for text in _walk(record, keys):
        assert not LOCAL.search(text), f"{path.name}: local path in {text[:80]!r}"
    assert not BANNED_KEYS & set(keys)
    host = urllib.parse.urlsplit(record["run"]["base_url"]).hostname or ""
    assert is_loopback_host(host)


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_record_is_sane(path):
    record = _load(path)
    assert record["schema"] == 1
    assert "aborted" not in record["run"]
    summary = overall(record["channels"])
    assert summary["negative_control_clean"] is True
    assert summary["controls_stable"] is True
    held = [h["text"] for h in record["held_back"]]
    for channel in record["channels"]:
        if not_served(channel):
            # The endpoint refused the control as not supported for the model,
            # so nothing more went through it, and each probe says why.
            assert channel["control"]["status"] == NOT_SUPPORTED_STATUS, channel["id"]
            assert {p["error"] for p in channel["probes"]} == {"control request failed"}
            continue
        assert channel["control"]["ok"] is True, channel["id"]
        assert channel["control"]["repeat_same"] is True, channel["id"]
        if "cross_check" in channel["control"]:
            assert channel["control"]["cross_check"] == "match", channel["id"]
        for probe in channel["probes"]:
            where = (channel["id"], probe["literal"])
            assert probe["verdict"] in VERDICTS
            assert probe["literal"] not in held
            assert not any(h in (probe.get("excerpt") or "") for h in held)
            if "cross_check" in probe:
                assert probe["cross_check"] == "match", where
            if probe["verdict"] in (CONTROL_TOKEN, TEXT):
                # Nothing around the marker changed: the window is its own tokens.
                assert probe["shape"] == "swap", where


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_every_probe_token_list_rebuilds_to_its_hash(path):
    record = _load(path)
    rebuilt = 0
    for channel in record["channels"]:
        if not_served(channel):
            continue  # its control was refused, so no prompt reached a slot
        control = channel["control"]
        assert tokens_sha256(control["tokens"]) == control["prompt_ids_sha256"], channel["id"]
        assert len(control["tokens"]) == control["reported_prompt_tokens"], channel["id"]
        for probe in channel["probes"]:
            if "prompt_ids_sha256" not in probe:
                continue
            where = (channel["id"], probe["literal"])
            tokens = rebuild_probe_tokens(control["tokens"], probe)
            assert tokens_sha256(tokens) == probe["prompt_ids_sha256"], where
            assert len(tokens) == probe["reported_prompt_tokens"], where
            rebuilt += 1
    assert rebuilt > 0


def _hook_limit_kib():
    """The size limit the commit hook puts on an added file, from the pre-commit config."""
    config = ROOT / ".pre-commit-config.yaml"
    if not config.is_file():
        pytest.skip("no pre-commit config")
    match = re.search(r"--maxkb=(\d+)", config.read_text(encoding="utf-8"))
    if match is None:
        pytest.skip("the pre-commit config sets no size limit")
    return int(match.group(1))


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
    return json_escaped_channels(engine["mode"], engine.get("template_sha256"))


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_json_escaped_text_only_where_go_marshals_the_field(path):
    record = _load(path)
    allowed = escaped_channels(record)
    for channel in record["channels"]:
        for probe in channel["probes"]:
            where = (channel["id"], probe["literal"])
            if path in PREDATES_CACHED_AND_SPELLING:
                assert "spelling" not in probe, where
                continue
            text = probe.get("verdict_before_drift", probe["verdict"]) == TEXT
            assert ("spelling" in probe) == text, where
            if probe.get("spelling") == JSON_ESCAPED:
                assert channel["id"] in allowed, where
            elif text:
                assert probe["spelling"] == RAW, where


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


@pytest.mark.parametrize("path", OLLAMA_RECORDS, ids=[p.name for p in OLLAMA_RECORDS])
def test_an_ollama_record_matches_its_mode_and_holds_nothing_local(path):
    record = _load(path)
    engine = record["engine"]
    mode = engine["mode"]
    assert engine["template_source"] == TEMPLATE_SOURCES[mode]
    if mode == NATIVE:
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
    assert set(engine["env"]) <= set(lab_env(Path("work")))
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


def test_readme_table_is_generated_from_the_first_record():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert table(_load(FIRST), markdown=True) in readme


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
    hits = [
        f"{name}:{n}"
        for name, text in _tracked_text_files()
        for n, line in enumerate(text.splitlines(), 1)
        if LOCAL.search(line)
    ]
    assert hits == []
