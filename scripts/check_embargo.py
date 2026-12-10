"""Refuse a seamcheck record under results/ that may not be committed yet.

seamcheck writes a record that holds a leak as embargoed, and only its owner
moves it on: to reported, then to public. Given the files a commit adds, this
reads each .json file under results/ and refuses it, naming the file and the
reason, unless the record is publishable: a schema 1 record is, unless an
observation carries a label or evidence; a schema 2 record only when each
observation's label is the one its evidence gives (after a drift, label is
null and label_before_drift is that one), in state none, when no evidence
gives leak, or in state public, citing https references only, at least one,
and listing the leaks the evidence gives. It exits 1 when it refused any file.

A commit hook runs it with a plain interpreter (python -I), so it uses the
standard library alone and does not import seamcheck: _label_for and
_implied_label copy seamcheck.labels' rules. The rule is the one
seamcheck.disclosure.publishable applies; a test runs both over the same
records and requires the same answers.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
from pathlib import Path
from typing import Any

# The values of seamcheck.labels.LABELS and LEAK, and of the disclosure states.
LABELS = ("leak", "limit:dict-key", "limit:outside-control-set")
LEAK, DICT_KEY, OUTSIDE_CONTROL_SET = LABELS
NONE, EMBARGOED, REPORTED, PUBLIC = "none", "embargoed", "reported", "public"
# The values of seamcheck.probe.VERDICTS and CONTROL_TOKEN, of seamcheck.labels.PLACEMENTS
# and KEY_OBJECT, and the type seamcheck gives its negative control.
VERDICTS = ("control-token", "text", "altered", "not-rendered", "rejected", "error")
CONTROL_TOKEN = "control-token"  # noqa: S105 - a verdict name, not a credential
PLACEMENTS = ("value", "key-object", "key-string", "kwarg")
KEY_OBJECT = "key-object"
NEGATIVE_CONTROL_TYPE = "NEGATIVE_CONTROL"
# The fields that hold an observation's label: a drift moves it to the second.
LABEL_FIELDS = ("label", "label_before_drift")
# The fields seamcheck 0.1 never wrote, which a schema 1 record therefore lacks.
SCHEMA_2_FIELDS = (*LABEL_FIELDS, "evidence")


def refusal(record: Any) -> str | None:
    """Why the record may not be committed, or None when it may."""
    if not isinstance(record, dict):
        return "not a JSON object"
    schema = record.get("schema")
    observations = _observations(record.get("channels"))
    if type(schema) is int and schema == 1:
        if "disclosure" in record:
            return "a schema 1 record with a disclosure block"
        if observations is None:
            return "channels or observations not shaped as seamcheck writes them"
        if any(name in p for _, p in observations for name in SCHEMA_2_FIELDS):
            return "a schema 1 record with labels or evidence"
        return None
    if type(schema) is not int or schema != 2:
        return "not a schema 1 or 2 record"
    if observations is None:
        return "channels or observations not shaped as seamcheck writes them"
    if any(
        p.get(name) is not None and p.get(name) not in LABELS
        for _, p in observations
        for name in LABEL_FIELDS
    ):
        return "an observation carries a label seamcheck does not write"
    leaks: list[dict[str, Any]] = []
    for channel, probe in observations:
        try:
            implied = _implied_label(probe, channel.get("raw_prompt"))
        except ValueError:
            return "an observation's verdict or evidence is not as seamcheck writes it"
        stored = (probe.get("label"), probe.get("label_before_drift"))
        if stored != ((None, implied) if "verdict_before_drift" in probe else (implied, None)):
            return "an observation's label is not the one its evidence gives"
        if implied == LEAK:
            leaks.append({"channel": channel.get("id"), "literal_id": probe.get("id")})
    disclosure = record.get("disclosure")
    if not isinstance(disclosure, dict):
        return "no disclosure block"
    state = disclosure.get("state")
    if state == NONE:
        if leaks or disclosure.get("leaks") != []:
            return "disclosure state none needs no leak and an empty leaks list"
        return None
    if state == PUBLIC:
        references = disclosure.get("references")
        if not (isinstance(references, list) and references and all(map(_is_https, references))):
            return "disclosure state public needs https references only, at least one"
        if disclosure.get("leaks") != leaks:
            return "disclosure state public lists other leaks than its evidence gives"
        return None
    if state in (EMBARGOED, REPORTED):
        return f"disclosure state {state}, not public"
    return "an unknown disclosure state"


def _observations(channels: Any) -> list[tuple[dict[str, Any], dict[str, Any]]] | None:
    # Every observation with its channel, in record order; None for channels
    # that are not shaped as seamcheck writes them.
    if not isinstance(channels, list):
        return None
    observations: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for channel in channels:
        if not isinstance(channel, dict):
            return None
        probes = channel.get("probes")
        if not isinstance(probes, list) or not all(isinstance(p, dict) for p in probes):
            return None
        observations.extend((channel, p) for p in probes)
    return observations


def _implied_label(observation: dict[str, Any], raw_prompt: Any) -> str | None:
    # seamcheck.labels.implied_label: the label the observation's evidence
    # gives, over its verdict before any drift. ValueError where it cannot.
    if observation.get("type") == NEGATIVE_CONTROL_TYPE or "evidence" not in observation:
        return None
    evidence = observation["evidence"]
    if not isinstance(evidence, dict):
        raise ValueError("an observation's evidence is not an object")
    verdict = observation.get("verdict_before_drift", observation.get("verdict"))
    placement = evidence.get("placement")
    in_control_set = evidence.get("in_control_set")
    effective = evidence.get("sanitizer_effective")
    if not isinstance(verdict, str) or not isinstance(placement, str):
        raise ValueError("an observation needs a verdict and a placement")
    if type(effective) is not bool or type(raw_prompt) is not bool:
        raise ValueError("sanitizer_effective and raw_prompt are true or false")
    if in_control_set is not None and type(in_control_set) is not bool:
        raise ValueError("in_control_set is true, false or unknown")
    return _label_for(verdict, effective, raw_prompt, placement, in_control_set)


def _label_for(
    verdict: str,
    sanitizer_effective: bool,
    raw_prompt: bool,
    placement: str,
    in_control_set: bool | None,
) -> str | None:
    # seamcheck.labels.label_for: the first rule that matches wins.
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict {verdict!r}")
    if placement not in PLACEMENTS:
        raise ValueError(f"unknown placement {placement!r}")
    if sanitizer_effective and in_control_set is None:
        raise ValueError("in_control_set must be known while the sanitizer is in effect")
    if verdict != CONTROL_TOKEN or not sanitizer_effective or raw_prompt:
        return None
    if placement == KEY_OBJECT:
        return DICT_KEY
    if not in_control_set:
        return OUTSIDE_CONTROL_SET
    return LEAK


def _is_https(url: Any) -> bool:
    if not isinstance(url, str) or not url.startswith("https://"):
        return False
    if not url.isascii() or not url.isprintable() or " " in url:
        return False
    try:
        return bool(urllib.parse.urlsplit(url).hostname)
    except ValueError:
        return False


def _in_results(arg: str) -> bool:
    # A .json file under the results/ folder of the current directory, which
    # is the repository's root when a commit hook runs this.
    path = Path(os.path.normpath(arg))
    if path.is_absolute():
        try:
            path = path.relative_to(Path.cwd())
        except ValueError:
            return False
    return len(path.parts) > 1 and path.parts[0] == "results" and path.name.endswith(".json")


def _read(path: Path) -> tuple[Any, str | None]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, "no such file"
    except UnicodeDecodeError:
        return None, "not UTF-8 text"
    except OSError as err:
        return None, f"cannot read it: {err.strerror or type(err).__name__}"
    try:
        return json.loads(text), None
    except (ValueError, RecursionError):
        return None, "not JSON"


def _shown(arg: str) -> str:
    # A file name is printed as given only when it is printable ASCII.
    return arg if arg.isascii() and arg.isprintable() else ascii(arg)


def main(argv: list[str]) -> int:
    refused = False
    for arg in argv:
        if not _in_results(arg):
            continue
        record, reason = _read(Path(arg))
        if reason is None:
            reason = refusal(record)
        if reason is not None:
            print(f"{_shown(arg)}: {reason}")
            refused = True
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
