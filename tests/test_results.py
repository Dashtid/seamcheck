"""The committed run records and tracked files: well formed, sane, and free of local detail."""

import json
import re
import shutil
import subprocess
import urllib.parse
from pathlib import Path

import pytest

from seamcheck.client import is_loopback_host
from seamcheck.probe import (
    CONTROL_TOKEN,
    TEXT,
    VERDICTS,
    rebuild_probe_tokens,
    tokens_sha256,
)
from seamcheck.report import overall, table

ROOT = Path(__file__).resolve().parent.parent
RECORDS = sorted((ROOT / "results").glob("*.json"))
FIRST = ROOT / "results" / "2026-12-03-llama.cpp-b12845-qwen3-0.6b-q8_0.json"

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


def test_the_first_record_is_committed():
    assert FIRST in RECORDS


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
                # The template passed the marker through untouched.
                assert probe["shape"] == "swap", where


@pytest.mark.parametrize("path", RECORDS, ids=[p.name for p in RECORDS])
def test_every_probe_token_list_rebuilds_to_its_hash(path):
    record = _load(path)
    rebuilt = 0
    for channel in record["channels"]:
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


def test_readme_table_is_generated_from_the_first_record():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert table(_load(FIRST), markdown=True) in readme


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
