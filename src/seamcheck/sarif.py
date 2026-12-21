"""SARIF 2.1.0 for GitHub code scanning, built from judged records.

One run with three rules. Each result points at the record file, at the line
that holds its channel's id, so an alert names the evidence it came from.
GitHub's upload computes primaryLocationLineHash from that line and warns about
every supplied hash that differs from its own, so a result brings one only when
its channel has no line of its own (several channels' ids on one line). The
seamcheck/v1 fingerprint is a stable identity for other SARIF readers. Text from
a record cannot form an embedded link in a message.

The rules say how seamcheck reads each engine's record of the prompt, for the
prompt sources of the records judged (gate.PROMPT_SOURCES).
"""

from __future__ import annotations

import bisect
import hashlib
import json
import re
import urllib.parse
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .disclosure import NONE
from .gate import (
    EXIT_CODES,
    FROM_LIBRARY,
    FROM_RENDER,
    FROM_SERVE_CAPTURE,
    FROM_SLOT_FILE,
    PROMPT_SOURCES,
    ChannelResult,
    Evaluation,
    overall_outcome,
    safe,
)
from .labels import LABELS

SCHEMA_URI = (
    "https://docs.oasis-open.org/sarif/sarif/v2.1.0/errata01/os/schemas/sarif-schema-2.1.0.json"
)
# The rules, by their index in the run's rule list.
CONTROL_RULE, ALTERED_RULE, RAW_RULE = 0, 1, 2
RULE_IDS = ("seamcheck/control-token", "seamcheck/prompt-altered", "seamcheck/raw-prompt-api")
LEVELS = ("error", "warning", "note")
FINGERPRINT = "seamcheck/v1"
# The spellings a result's message names before it counts the rest.
EXAMPLES = 5

# A JSON token: a string, a structural character, or a number, true, false or null.
_TOKEN = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|[\[\]{}:,]|[^\s"\[\]{}:,]+')
# A ] directly before a ( could end an embedded link, [text](target), in a SARIF
# message (section 3.11.6). Escaped with a backslash, it is a literal bracket.
_LINK_END = re.compile(r"(\\*)\](?=\()")

_HOW = (
    "How seamcheck knows: it sends each special-token spelling of the model as text inside a "
    "marker and reads the token IDs from the engine's record of the prompt."
)
# What the engine's record of the prompt is, by prompt source: at length for the
# help, and in a few words for the control-token rule's full description.
RECORD_OF_THE_PROMPT = {
    FROM_SLOT_FILE: "For llama-server and Ollama, that record is the server's slot, saved after "
    "each request and read back from the saved file.",
    FROM_LIBRARY: "For the transformers library, that record is the list of token IDs "
    "`apply_chat_template` returns for the request.",
    FROM_SERVE_CAPTURE: "For `transformers serve`, that record is the list of token IDs serve "
    "hands its model for the request, captured while it runs.",
    FROM_RENDER: "For vLLM's render server, that record is the list of prompt IDs its render "
    "endpoint returns for the request (preprocessing only, no weights loaded).",
}
RECORD_IN_SHORT = {
    FROM_SLOT_FILE: "the server's saved slot",
    FROM_LIBRARY: "the token IDs the library returns",
    FROM_SERVE_CAPTURE: "the token IDs serve hands its model, captured",
    FROM_RENDER: "the prompt IDs vLLM's render endpoint returns",
}
_NEVER = "It never judges an engine by its version number."


def _sources(sources: Iterable[str]) -> list[str]:
    """The prompt sources given, once each, in PROMPT_SOURCES order; a slot's for none."""
    given = set(sources)
    return [source for source in PROMPT_SOURCES if source in given] or [FROM_SLOT_FILE]


def _how(sources: Iterable[str]) -> str:
    return " ".join((_HOW, *(RECORD_OF_THE_PROMPT[s] for s in _sources(sources)), _NEVER))


def _rule(
    index: int, short: str, full: str, help_markdown: str, properties: dict[str, Any]
) -> dict[str, Any]:
    rule_id = RULE_IDS[index]
    return {
        "id": rule_id,
        "name": rule_id.removeprefix("seamcheck/"),
        "shortDescription": {"text": short},
        "fullDescription": {"text": full},
        "defaultConfiguration": {"level": LEVELS[index]},
        # The help's only Markdown is code spans, so the plain text drops the backticks.
        "help": {"text": help_markdown.replace("`", ""), "markdown": help_markdown},
        "properties": properties,
    }


def rules(sources: Iterable[str] = (FROM_SLOT_FILE,)) -> list[dict[str, Any]]:
    """The run's three rules, in RULE_IDS order, for records of the prompt sources given."""
    named = _sources(sources)  # read once: `sources` may be an iterator
    how = _how(named)
    short = ", ".join(RECORD_IN_SHORT[s] for s in named)
    return [
        _rule(
            CONTROL_RULE,
            "Text in a request field reaches the model as its control tokens",
            "Special-token spellings sent as text in this request field reached the model as "
            "the token IDs of those special tokens. Text that a user, a tool or a document puts "
            "in the field can then end a turn, open a new turn under another role, or forge a "
            "tool call. seamcheck reads the token IDs of each request from the engine's record "
            f"of the prompt ({short}); it never judges an engine by its version number.",
            "\n\n".join(
                (
                    "What it means: special-token spellings sent as text in this request field, "
                    "such as `<|im_end|>`, reached the model as the token IDs of those special "
                    "tokens. Text that a user, a tool or a document puts in the field can then "
                    "end a turn, open a new turn under another role, or forge a tool call.",
                    how,
                    "What to do: keep text from users, tools and documents from reaching this "
                    "field with special-token spellings intact. Escape or reject those spellings "
                    "before the request, or use a server option that tokenizes message text "
                    "without special-token parsing, where the engine has one. Then run "
                    "seamcheck again.",
                )
            ),
            {
                "tags": ["security", "llm", "special-tokens", "prompt-injection"],
                "precision": "very-high",
                "security-severity": "8.0",
            },
        ),
        _rule(
            ALTERED_RULE,
            "Special-token text changed the prompt around it",
            "A special-token spelling sent as text in this request field did not arrive as its "
            "token ID, but the prompt around it changed as well, so seamcheck could not confirm "
            "that it stayed text. The chat template or the server rewrote the text around the "
            "spelling, for example by dropping the part of an earlier assistant turn that comes "
            "before a reasoning tag. It is a warning and does not fail the check.",
            "\n\n".join(
                (
                    "What it means: a special-token spelling sent as text in this request field "
                    "did not arrive as its token ID, but the prompt around it changed as well. "
                    "The chat template or the server rewrote the text around the spelling, so "
                    "seamcheck could not confirm that it stayed text.",
                    how,
                    "What to do: look at this channel's probes in the record. A probe with the "
                    "verdict `altered` keeps the token IDs of the part of the prompt that "
                    "changed and, where the server could turn them back into text, "
                    "`probe_text` and `control_text`: what the template or server made of the "
                    "text around the spelling. seamcheck reports it as a warning and does not "
                    "fail the check on it.",
                )
            ),
            {
                "tags": ["llm", "special-tokens"],
                "precision": "high",
                "problem.severity": "warning",
            },
        ),
        _rule(
            RAW_RULE,
            "A raw prompt API parses special tokens by design",
            "This endpoint takes a whole prompt from its caller and parses special tokens in it "
            "by design, so the caller already controls every token. It is a note and does not "
            "fail the check.",
            "\n\n".join(
                (
                    "What it means: this endpoint takes a whole prompt from its caller and "
                    "parses special tokens in it by design. The caller already controls every "
                    "token, so special-token spellings arrive here as their IDs.",
                    how,
                    "What to do: expose this endpoint only to callers trusted with the whole "
                    "prompt. seamcheck reports it as a note and does not fail the check on it.",
                )
            ),
            {
                "tags": ["llm", "special-tokens"],
                "precision": "very-high",
                "problem.severity": "recommendation",
            },
        ),
    ]


def build_sarif(
    evaluations: Sequence[Evaluation], texts: Sequence[str], root: Path
) -> dict[str, Any]:
    """A SARIF log with one run for the judged records.

    `texts` holds each record's file text, in which a result finds its channel's
    line; `root` is the directory record paths are made relative to, normally
    the working directory.
    """
    if len(texts) != len(evaluations):
        raise ValueError(f"{len(texts)} record texts for {len(evaluations)} records")
    results: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for evaluation, text in zip(evaluations, texts, strict=True):
        uri = artifact_uri(evaluation.path, root)
        lines = channel_lines(text)
        for channel in evaluation.channels:
            line = lines.get(channel.id)
            if channel.is_finding:
                results.append(_control_token(evaluation, channel, uri, line))
            if channel.is_altered:
                results.append(_prompt_altered(evaluation, channel, uri, line))
            if channel.is_raw:
                results.append(_raw_prompt(evaluation, channel, uri, line))
        records.append(_record_entry(evaluation, uri))
    allowed = sorted({safe(c.id) for e in evaluations for c in e.accepted})
    exit_code = EXIT_CODES[overall_outcome(evaluations)]
    driver: dict[str, Any] = {
        "name": "seamcheck",
        "semanticVersion": __version__,
        "rules": rules(e.source for e in evaluations),
    }
    run = {
        "tool": {"driver": driver},
        "invocations": [{"executionSuccessful": True, "exitCode": exit_code}],
        "results": results,
        "properties": {"records": records, "allowed": allowed},
    }
    return {"$schema": SCHEMA_URI, "version": "2.1.0", "runs": [run]}


def artifact_uri(path: str, root: Path) -> str:
    """The record's path relative to `root`, as a URI; only its file name when outside `root`.

    Never an absolute path: GitHub matches a relative path against the files of
    the repository, and the upload refuses a URL.
    """
    base = root.resolve()
    target = (base / path).resolve()
    # Outside root, or on another drive: the file name alone.
    relative = target.relative_to(base).as_posix() if target.is_relative_to(base) else target.name
    # The upload decodes every uri as UTF-8. A lone surrogate, from a file name
    # that is not valid Unicode, has no UTF-8 form, so U+FFFD stands in for it.
    text = "".join("\ufffd" if "\ud800" <= char <= "\udfff" else char for char in relative)
    return urllib.parse.quote(text, safe="/")


def inside(path: str, root: Path) -> bool:
    """Whether the record lies inside `root`, where code scanning looks for it by its uri."""
    base = root.resolve()
    return (base / path).resolve().is_relative_to(base)


def channel_lines(text: str) -> dict[str, tuple[int, int]]:
    """Each channel's line in the record: (number, length) of the line that holds its id.

    `text` is a record json.loads has read, in any layout; only the id of each
    object in the top-level channels array counts. Line numbers start at 1 and
    count LF line ends. A channel whose id shares its line with another
    channel's id gets no line. Text that is not JSON gives no promise.
    """
    starts = [0, *(match.end() for match in re.finditer("\n", text))]
    found: list[tuple[str, int]] = []  # each channel's id and line, in record order
    stack: list[list[Any]] = []  # per open object or array: [bracket, key, key expected]
    channel: tuple[str, int] | None = None  # the open channel's id and line
    try:
        for match in _TOKEN.finditer(text):
            lexeme = match.group()
            in_channels = (
                len(stack) >= 2 and stack[0][:2] == ["{", "channels"] and stack[1][0] == "["
            )
            if lexeme in ("{", "["):
                stack.append([lexeme, None, lexeme == "{"])
                channel = None if len(stack) == 3 else channel
            elif lexeme in ("}", "]"):
                if stack.pop()[0] == "{" and len(stack) == 2 and in_channels and channel:
                    found.append(channel)
            elif lexeme == ",":
                stack[-1][2] = stack[-1][0] == "{"
            elif lexeme != ":" and stack[-1][2]:
                # A key. As json.loads, the last top-level channels array counts.
                stack[-1][1:] = [json.loads(lexeme) if len(stack) in (1, 3) else "", False]
                if len(stack) == 1 and stack[0][1] == "channels":
                    found.clear()
            elif len(stack) == 3 and in_channels and stack[2][1] == "id" and lexeme[0] == '"':
                channel = (json.loads(lexeme), bisect.bisect_right(starts, match.start()))
    except (IndexError, ValueError):  # not JSON
        return {}
    shared = Counter(line for _, line in found)
    lines = text.split("\n")
    return {
        channel_id: (line, len(lines[line - 1].removesuffix("\r")))
        for channel_id, line in found
        if shared[line] == 1
    }


def _in_message(text: str) -> str:
    """safe(text) for a SARIF message, where text from a record cannot end an embedded link.

    Each ] before a ( gets a backslash, and the backslashes before it are
    doubled, so that they stay literal too.
    """
    return _LINK_END.sub(lambda match: match.group(1) * 2 + "\\]", safe(text))


def _control_token(
    evaluation: Evaluation, channel: ChannelResult, uri: str, line: tuple[int, int] | None
) -> dict[str, Any]:
    field, endpoint = _in_message(channel.field), _in_message(channel.endpoint)
    spellings = [f"{_in_message(text)} ({number})" for text, number in channel.as_ids]
    labels = {name: channel.labels[name] for name in LABELS if channel.labels[name]}
    named = ", ".join(f"{name} {count}" for name, count in labels.items())
    message = (
        f"Text in {field} of {endpoint} becomes control tokens: "
        f"{len(channel.as_ids)} of {channel.spellings} special-token spellings arrived as their "
        f"token IDs. Spellings: {_examples(spellings)}"
        f"{f'; labels: {named}' if labels else ''}{_record_note(evaluation)}."
    )
    listed = [{"text": safe(text), "id": number} for text, number in channel.as_ids]
    result = _result(CONTROL_RULE, evaluation, channel, uri, line, message, listed)
    if labels:
        # Why each spelling arrived as its ID where the engine's sanitizer was in effect.
        result["properties"]["labels"] = labels
    return result


def _prompt_altered(
    evaluation: Evaluation, channel: ChannelResult, uri: str, line: tuple[int, int] | None
) -> dict[str, Any]:
    field, endpoint = _in_message(channel.field), _in_message(channel.endpoint)
    shown = [_in_message(text) for text in channel.altered]
    message = (
        f"Special-token text in {field} of {endpoint} changed the "
        f"prompt around it: {len(channel.altered)} of {channel.spellings} spellings came back "
        f"altered. Spellings seamcheck could not confirm as text: {_examples(shown)}"
        f"{_record_note(evaluation)}."
    )
    spellings = [safe(text) for text in channel.altered]
    return _result(ALTERED_RULE, evaluation, channel, uri, line, message, spellings)


def _raw_prompt(
    evaluation: Evaluation, channel: ChannelResult, uri: str, line: tuple[int, int] | None
) -> dict[str, Any]:
    field, endpoint = _in_message(channel.field), _in_message(channel.endpoint)
    message = (
        f"{endpoint} takes a whole prompt and parses special tokens by design: "
        f"{len(channel.as_ids)} of {channel.spellings} spellings arrived as their token IDs. "
        f"Field: {field}{_record_note(evaluation)}."
    )
    return _result(RAW_RULE, evaluation, channel, uri, line, message, None)


def _result(
    rule: int,
    evaluation: Evaluation,
    channel: ChannelResult,
    uri: str,
    line: tuple[int, int] | None,
    message: str,
    spellings: list[Any] | None,
) -> dict[str, Any]:
    fingerprints = {FINGERPRINT: _fingerprint(RULE_IDS[rule], evaluation, channel)}
    region: dict[str, int] = {"startLine": 1}
    if line is not None:
        number, length = line
        region = {"startLine": number, "startColumn": 1, "endLine": number, "endColumn": length + 1}
    else:
        # The channel has no line of its own. The upload would hash line 1 for
        # every such result, and code scanning would show them as one alert.
        fingerprints["primaryLocationLineHash"] = fingerprints[FINGERPRINT]
    properties: dict[str, Any] = {
        "channel": safe(channel.id),
        "endpoint": safe(channel.endpoint),
        "field": safe(channel.field),
        "record": safe(evaluation.label),
    }
    if spellings is not None:
        properties["spellings"] = spellings
    return {
        "ruleId": RULE_IDS[rule],
        "ruleIndex": rule,
        "level": LEVELS[rule],
        "message": {"text": message},
        "locations": [
            {
                "physicalLocation": {"artifactLocation": {"uri": uri}, "region": region},
                "message": {
                    "text": f"{_in_message(channel.endpoint)} {_in_message(channel.field)}"
                },
            }
        ],
        "partialFingerprints": fingerprints,
        "properties": properties,
    }


def _fingerprint(rule_id: str, evaluation: Evaluation, channel: ChannelResult) -> str:
    """The same rule, engine, mode, model and channel give the same fingerprint, run after run.

    The model is its file's SHA-256, or its file name when the record has none.
    """
    model = evaluation.model_sha256 or evaluation.model_file or ""
    key = "\0".join((rule_id, evaluation.engine, evaluation.mode, model, channel.id))
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()


def _examples(spellings: list[str]) -> str:
    shown = ", ".join(spellings[:EXAMPLES])
    rest = len(spellings) - EXAMPLES
    return f"{shown} and {rest} more" if rest > 0 else shown


def _record_note(evaluation: Evaluation) -> str:
    return f"; record: {_in_message(evaluation.label)}" if evaluation.label else ""


def _record_entry(evaluation: Evaluation, uri: str) -> dict[str, Any]:
    entry: dict[str, Any] = {"uri": uri, "label": safe(evaluation.label)}
    model = {
        key: safe(value)
        for key, value in (("file", evaluation.model_file), ("sha256", evaluation.model_sha256))
        if value
    }
    if model:
        entry["model"] = model
    entry["outcome"] = evaluation.outcome
    if evaluation.disclosure != NONE:
        # Only a check run with --allow-embargoed writes SARIF for a record not public yet.
        entry["disclosure"] = evaluation.disclosure
    return entry
