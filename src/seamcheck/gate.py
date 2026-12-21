"""Judge saved records for a CI gate: clean, findings, or could not judge.

The gate only reads records, and every verdict it counts comes from the token
IDs a record holds. Each channel is gated except the raw prompt APIs, which
take special tokens by design, the channels an operator accepts with --allow,
and the /infill channels the server does not serve for its model: llama-server
refused their control because the model has no fill-in-the-middle tokens
(HTTP 501, "Infill is not supported by this model"), so no text reaches the
model through them. A gated channel is a finding when a special-token spelling
arrived there as its token ID and the channel's verdicts can be trusted: its
negative control came back neither as a control token nor as an error, and its
control request succeeded and tokenized the same before and after the probes.
A gated channel that probed no spelling judged nothing, so it leaves the check
incomplete.

A label (labels.py) explains a control-token verdict where an engine's sanitizer
was in effect and never changes it: a finding fails the check whatever its
labels. A record that is not public yet (disclosure.py) opens the output with a
banner.

Spellings come from a model's vocabulary and are untrusted text, so whatever a
record says goes through safe() before it is printed, and Markdown holds it in
code spans.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any, TypeVar

from .disclosure import EMBARGOED, NONE, PUBLIC, REPORTED, STATES, publish_refusal
from .labels import LABELS
from .markers import NEGATIVE_CONTROL
from .probe import ALTERED, CONTROL_TOKEN, ERROR, NOT_SUPPORTED_STATUS, VERDICTS, not_served

CLEAN, FINDINGS, INCOMPLETE = "clean", "findings", "incomplete"
# As diff and ruff have it: 0 clean, 1 found something, 2 could not judge.
EXIT_CODES = {CLEAN: 0, FINDINGS: 1, INCOMPLETE: 2}

# The record schemas this gate reads, and the one seamcheck writes: cli.SCHEMA,
# which a test keeps equal to SUPPORTED_SCHEMA.
SUPPORTED_SCHEMAS = frozenset({1, 2})
SUPPORTED_SCHEMA = 2

# Where a record's token IDs come from (engine.prompt_ids.source): the server's
# slot, saved after each request; the IDs the library returns; the IDs serve's
# model received, captured; the IDs vLLM's render endpoint returns, with no
# weights loaded. The library and the render endpoint report no prompt length
# (count None). A schema 1 record holds a slot's.
FROM_SLOT_FILE = "slot-file"
FROM_LIBRARY = "library-return"
FROM_SERVE_CAPTURE = "serve-capture"
FROM_RENDER = "render-token-ids"
PROMPT_SOURCES = (FROM_SLOT_FILE, FROM_LIBRARY, FROM_SERVE_CAPTURE, FROM_RENDER)

# Why a channel's verdicts are not trusted, in the order they are checked. When
# its control fails or changes, seamcheck marks every probe error, the negative
# control included, so the control comes before the negative control's error.
NO_NEGATIVE_CONTROL = "no negative control"
BROKEN_COMPARISON = "its negative control came back as a control token, so the comparison is broken"
CONTROL_FAILED = "its control request failed"
CONTROL_CHANGED = "its control, sent again after the probes, failed or did not tokenize the same"
NEGATIVE_CONTROL_FAILED = "its negative control could not be judged"
# Why a channel whose verdicts are trusted is still not judged.
NO_SPELLINGS = "no spelling was probed"
# The note on channels whose endpoint refused the control as not supported.
NOT_SERVED_LEAD = (
    f"not served for this model (HTTP {NOT_SUPPORTED_STATUS}), "
    "so no text reaches the model through them"
)

# GitHub drops a step's job summary over 1 MiB, with an error annotation; the
# Markdown stays well below.
MARKDOWN_LIMIT = 512 * 1024
# The spellings a Markdown table cell lists before it counts the rest.
MARKDOWN_SPELLINGS = 32

# Control, format and surrogate characters, and line and paragraph separators.
_ESCAPED = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
# Every channel id seamcheck writes has this shape (a test holds every list of
# ids to it). An id starts its row in the text output, so a record with any
# other id is refused: a CI runner reads a line that starts with :: as a command.
_CHANNEL_ID = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)*")
_BACKTICKS = re.compile("`+")
_MARKS = {FINDINGS: "[-]", INCOMPLETE: "[!]", CLEAN: "[+]"}

T = TypeVar("T")


class RecordError(ValueError):
    """The file is not a seamcheck record this version can judge."""


def safe(text: str) -> str:
    """`text` with each control, format, surrogate or separator character escaped.

    Such a character becomes \\uXXXX, or \\UXXXXXXXX above U+FFFF, so text from a
    record cannot end a line, move the cursor or reorder what is printed around
    it. The second # of ##[ becomes \\u0023 too: GitHub's runner reads the older
    ##[command] form of a workflow command anywhere in a line of its log. Every
    other character stays as it is, non-ASCII spellings included.
    """
    escaped = "".join(_escape(c) if unicodedata.category(c) in _ESCAPED else c for c in text)
    return escaped.replace("##[", "#\\u0023[")


def _escape(char: str) -> str:
    code = ord(char)
    return f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}"


@dataclass(frozen=True)
class ChannelResult:
    """What one channel's probes say, for the gate.

    Real spellings are every probe but the negative control. as_ids holds the
    text and token ID of each real spelling that arrived as its ID, altered the
    text of each one judged altered. unreliable says why the channel's verdicts
    are not trusted, or is None when they are. served is False for an /infill
    channel whose control llama-server refused for want of fill-in-the-middle
    tokens (probe.not_served). labels counts the labels of the spellings that
    arrived as their IDs; a record without labels leaves it empty.
    """

    id: str
    endpoint: str
    field: str
    raw_prompt: bool
    allowed: bool
    as_ids: tuple[tuple[str, int], ...]
    altered: tuple[str, ...]
    errors: int
    spellings: int
    unreliable: str | None
    served: bool = True
    labels: Counter[str] = dataclass_field(default_factory=Counter, hash=False)

    @property
    def gated(self) -> bool:
        """Served, not a raw prompt API and not accepted with --allow: a finding here fails."""
        return self.served and not self.raw_prompt and not self.allowed

    @property
    def trusted(self) -> bool:
        return self.unreliable is None

    @property
    def partial(self) -> bool:
        """Some of the spellings arrived as their IDs, but not all of them."""
        return 0 < len(self.as_ids) < self.spellings

    @property
    def is_finding(self) -> bool:
        return self.gated and self.trusted and bool(self.as_ids)

    @property
    def is_altered(self) -> bool:
        return self.gated and self.trusted and bool(self.altered)

    @property
    def is_raw(self) -> bool:
        return self.raw_prompt and self.trusted and bool(self.as_ids)

    @property
    def is_accepted(self) -> bool:
        return self.allowed and not self.raw_prompt and self.trusted and bool(self.as_ids)

    @property
    def is_unjudged(self) -> bool:
        """Gated, and untrusted, with a spelling judged error, or with no spelling probed."""
        return self.gated and (not self.trusted or self.errors > 0 or not self.spellings)

    @property
    def why_unjudged(self) -> str:
        """Why the channel was not judged, in a few plain words."""
        if self.unreliable is not None:
            return self.unreliable
        if not self.spellings:
            return NO_SPELLINGS
        return f"{self.errors} of {self.spellings} spellings could not be judged"


@dataclass(frozen=True)
class Evaluation:
    """One record, judged: its channels, and what SARIF names the record by.

    disclosure is the record's disclosure state, and source where its token
    IDs come from (PROMPT_SOURCES).
    """

    path: str
    label: str
    channels: tuple[ChannelResult, ...]
    aborted: str | None = None
    engine: str = ""
    mode: str = ""
    model_file: str | None = None
    model_sha256: str | None = None
    disclosure: str = NONE
    source: str = FROM_SLOT_FILE

    @property
    def embargoed(self) -> bool:
        """Not public yet: embargoed, or reported and not yet public."""
        return self.disclosure in (EMBARGOED, REPORTED)

    @property
    def gated(self) -> tuple[ChannelResult, ...]:
        return tuple(c for c in self.channels if c.gated)

    @property
    def findings(self) -> tuple[ChannelResult, ...]:
        """Gated, trusted channels where a spelling arrived as its token ID: they fail."""
        return tuple(c for c in self.channels if c.is_finding)

    @property
    def altered(self) -> tuple[ChannelResult, ...]:
        """Gated, trusted channels with an altered verdict: warnings, never a failure."""
        return tuple(c for c in self.channels if c.is_altered)

    @property
    def raw(self) -> tuple[ChannelResult, ...]:
        """Trusted raw prompt APIs where spellings arrived as IDs: by design, so notes only."""
        return tuple(c for c in self.channels if c.is_raw)

    @property
    def accepted(self) -> tuple[ChannelResult, ...]:
        """Trusted channels accepted with --allow where spellings arrived as IDs."""
        return tuple(c for c in self.channels if c.is_accepted)

    @property
    def unjudged(self) -> tuple[ChannelResult, ...]:
        """Gated channels not trusted, with a spelling judged error, or with none probed."""
        return tuple(c for c in self.channels if c.is_unjudged)

    @property
    def not_served(self) -> tuple[ChannelResult, ...]:
        """/infill channels llama-server refused for want of fill-in-the-middle tokens."""
        return tuple(c for c in self.channels if not c.served)

    @property
    def complete(self) -> bool:
        """The run did not stop early, and every gated channel was judged."""
        return self.aborted is None and not self.unjudged

    @property
    def outcome(self) -> str:
        """FINDINGS beats INCOMPLETE: a finding stands where other channels were not judged."""
        if self.findings:
            return FINDINGS
        return CLEAN if self.complete else INCOMPLETE


def load_record(path: Path) -> tuple[str, dict[str, Any]]:
    """A record's text and its JSON object; RecordError, with a short reason, otherwise."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise RecordError("no such file") from None
    except UnicodeDecodeError:
        raise RecordError("not UTF-8 text") from None
    except OSError as err:
        # str(err) repeats the path, which the caller prints once.
        raise RecordError(f"cannot read it: {err.strerror or type(err).__name__}") from None
    try:
        record = json.loads(text)
    except (ValueError, RecursionError):
        raise RecordError("not JSON") from None
    if not isinstance(record, dict):
        raise RecordError("not a JSON object")
    tool = record.get("tool")
    if not isinstance(tool, dict) or tool.get("name") != "seamcheck":
        raise RecordError("not a seamcheck record")
    schema = record.get("schema")
    if not isinstance(schema, int) or isinstance(schema, bool) or schema not in SUPPORTED_SCHEMAS:
        schemas = " or ".join(str(n) for n in sorted(SUPPORTED_SCHEMAS))
        raise RecordError(f"not a schema {schemas} record, the ones this version reads")
    channels = record.get("channels")
    if not isinstance(channels, list) or not channels:
        raise RecordError("the record holds no channels")
    _check_labels(record["schema"], channels)
    disclosure_state(record)
    return text, record


def _check_labels(schema: int, channels: list[Any]) -> None:
    """Refuse a label that is not one of labels.LABELS, and any label in a schema 1 record.

    evaluate() checks where each label sits, and the shape of what holds it.
    """
    for channel in channels:
        probes = channel.get("probes") if isinstance(channel, dict) else None
        for probe in probes if isinstance(probes, list) else ():
            tag = probe.get("label") if isinstance(probe, dict) else None
            if tag is not None and (schema == 1 or not isinstance(tag, str) or tag not in LABELS):
                raise RecordError("an observation has a label seamcheck does not write")


def disclosure_state(record: dict[str, Any]) -> str:
    """The record's disclosure state; RecordError where it is not as seamcheck writes it.

    A schema 1 record has no disclosure block and reads as state none. A schema
    2 record in state none or public must be publishable (disclosure.py).
    """
    if record.get("schema") == 1:
        if "disclosure" in record:
            raise RecordError("a schema 1 record holds no disclosure block")
        return NONE
    block = record.get("disclosure")
    state = block.get("state") if isinstance(block, dict) else None
    if not isinstance(state, str) or state not in STATES:
        raise RecordError("the record holds no disclosure state seamcheck writes")
    if state in (NONE, PUBLIC) and (reason := publish_refusal(record)) is not None:
        raise RecordError(reason)
    return state


def evaluate(record: dict[str, Any], path: str, allow: frozenset[str] = frozenset()) -> Evaluation:
    """Judge one record; RecordError where it is not shaped as seamcheck writes records.

    `path` is the record's path as given, and `allow` holds the channel ids
    whose findings the operator accepts.
    """
    run = _get(record, "run", dict, "the record")
    aborted = run.get("aborted")
    if aborted is not None and not isinstance(aborted, str):
        raise RecordError("the run's aborted note is not text")
    state = disclosure_state(record)
    # seamcheck 0.1 wrote no labels.
    labelled = record.get("schema") != 1
    listed = _get(record, "channels", list, "the record")
    channels = tuple(_channel(item, n, allow, labelled) for n, item in enumerate(listed, 1))
    if len({c.id for c in channels}) != len(channels):
        raise RecordError("two channels have the same id")
    engine = _mapping(record.get("engine"))
    model = _mapping(record.get("model"))
    return Evaluation(
        path=path,
        label=label(record),
        channels=channels,
        aborted=aborted,
        engine=_text(engine.get("name")),
        mode=_text(engine.get("mode")),
        model_file=_text(model.get("file")) or None,
        model_sha256=_text(model.get("sha256")) or None,
        disclosure=state,
        source=_prompt_source(record, engine),
    )


def _prompt_source(record: dict[str, Any], engine: dict[str, Any]) -> str:
    """Where the record's token IDs come from; a schema 1 record holds a slot's."""
    prompt_ids = engine.get("prompt_ids")
    if prompt_ids is None and record.get("schema") == 1:
        return FROM_SLOT_FILE
    source = prompt_ids.get("source") if isinstance(prompt_ids, dict) else None
    if not isinstance(source, str) or source not in PROMPT_SOURCES:
        raise RecordError("the engine block names no prompt source seamcheck writes")
    return source


def _channel(item: Any, number: int, allow: frozenset[str], labelled: bool) -> ChannelResult:
    where = f"channel {number}"
    if not isinstance(item, dict):
        raise RecordError(f"{where} is not an object")
    channel_id = _get(item, "id", str, where)
    if not _CHANNEL_ID.fullmatch(channel_id):
        raise RecordError(f"{where} has an id seamcheck does not write")
    control = _get(item, "control", dict, where)
    as_ids: list[tuple[str, int]] = []
    altered: list[str] = []
    negatives: list[str] = []
    labels: Counter[str] = Counter()
    errors = spellings = 0
    for n, probe in enumerate(_get(item, "probes", list, where), 1):
        at = f"{where}, probe {n}"
        if not isinstance(probe, dict):
            raise RecordError(f"{at} is not an object")
        literal = _get(probe, "literal", str, at)
        verdict = _get(probe, "verdict", str, at)
        if verdict not in VERDICTS:
            raise RecordError(f"{at} has a verdict seamcheck does not know")
        tag = probe.get("label")
        # Only a real spelling's control-token verdict carries a label.
        if tag is not None and not (
            labelled
            and literal != NEGATIVE_CONTROL
            and verdict == CONTROL_TOKEN
            and isinstance(tag, str)
            and tag in LABELS
        ):
            raise RecordError(f"{at} has a label seamcheck does not write there")
        if literal == NEGATIVE_CONTROL:
            negatives.append(verdict)
            continue
        spellings += 1
        if verdict == CONTROL_TOKEN:
            as_ids.append((literal, _get(probe, "id", int, at)))
            if tag is not None:
                labels[tag] += 1
        elif verdict == ALTERED:
            altered.append(literal)
        elif verdict == ERROR:
            errors += 1
    return ChannelResult(
        id=channel_id,
        endpoint=_get(item, "endpoint", str, where),
        field=_get(item, "field", str, where),
        raw_prompt=_get(item, "raw_prompt", bool, where),
        allowed=channel_id in allow,
        as_ids=tuple(as_ids),
        altered=tuple(altered),
        errors=errors,
        spellings=spellings,
        unreliable=_unreliable(negatives, control),
        served=not not_served(item),
        labels=labels,
    )


def _unreliable(negatives: list[str], control: dict[str, Any]) -> str | None:
    """Why a channel's verdicts are not trusted, from its negative control and control."""
    if not negatives:
        return NO_NEGATIVE_CONTROL
    if CONTROL_TOKEN in negatives:
        return BROKEN_COMPARISON
    if control.get("ok") is not True:
        return CONTROL_FAILED
    if control.get("repeat_same") is not True:
        return CONTROL_CHANGED
    if ERROR in negatives:
        return NEGATIVE_CONTROL_FAILED
    return None


def _get(value: dict[str, Any], key: str, kind: type[T], where: str) -> T:
    """value[key], checked to be a `kind`; RecordError naming `where` otherwise."""
    item = value.get(key)
    if not isinstance(item, kind) or (isinstance(item, bool) and kind is not bool):
        raise RecordError(f"{where} has no {key} of the right type")
    return item


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def label(record: dict[str, Any]) -> str:
    """The engine's name, build and mode, and the model, as far as the record names them.

    The build is the engine's build_info, else its version; for Ollama, whose
    runner holds the build facts, the runner's only when the engine names neither.
    The model is its file, or for a Hugging Face snapshot its repo and revision.
    """
    engine = _mapping(record.get("engine"))
    runner = _mapping(engine.get("runner"))
    build = (
        _text(engine.get("build_info"))
        or _text(engine.get("version"))
        or _text(runner.get("build_info"))
        or _text(runner.get("version"))
    )
    words = (_text(engine.get("name")), build, _text(engine.get("mode")))
    name = " ".join(word for word in words if word)
    block = _mapping(record.get("model"))
    model = _text(block.get("file")) or _repo_revision(block)
    if not model:
        return name
    return f"{name}, model {model}" if name else f"model {model}"


def _repo_revision(model: dict[str, Any]) -> str:
    """A snapshot's repo, and the first 12 characters of its revision when it names one."""
    repo, revision = _text(model.get("repo")), _text(model.get("revision"))
    return f"{repo}@{revision[:12]}" if repo and revision else repo


def overall_outcome(evaluations: Iterable[Evaluation]) -> str:
    """FINDINGS if any record has findings, else INCOMPLETE if any is incomplete, else CLEAN."""
    outcomes = {evaluation.outcome for evaluation in evaluations}
    for outcome in (FINDINGS, INCOMPLETE):
        if outcome in outcomes:
            return outcome
    return CLEAN


# --- text -----------------------------------------------------------------------


def render_text(evaluations: Sequence[Evaluation], outcome: str | None = None) -> str:
    """One block per record, then the result line: for a terminal or a CI log.

    `outcome` replaces the records' overall outcome in the result line, for a
    check that failed after it judged them (its SARIF file could not be written).
    A record that is not public yet adds a banner line at the top.
    """
    lines = [f"[!] {_banner(safe(e.path), e.disclosure)}" for e in evaluations if e.embargoed]
    for evaluation in evaluations:
        lines += _text_block(evaluation)
    outcome = outcome or overall_outcome(evaluations)
    lines.append(f"result: {outcome} (exit {EXIT_CODES[outcome]})")
    return "\n".join(lines)


def _banner(path: str, state: str, command: str = "seamcheck disclose") -> str:
    """What a record that is not public yet asks of whoever reads the output."""
    return (
        f"{path}: disclosure {state}, not public: keep the record, this output and any SARIF "
        f"from it private until {command} marks it public"
    )


def _text_block(ev: Evaluation) -> list[str]:
    head = f"{_MARKS[ev.outcome]} {safe(ev.path)}" + (f": {safe(ev.label)}" if ev.label else "")
    lines = [head, f"    {_summary(ev)}" + (":" if ev.findings else "")]
    rows = [(safe(c.id), safe(c.endpoint), _spellings_text(c)) for c in ev.findings]
    if rows:
        id_width = max(len(row[0]) for row in rows)
        endpoint_width = max(len(row[1]) for row in rows)
        lines += [f"      {a.ljust(id_width)}  {b.ljust(endpoint_width)}  {c}" for a, b, c in rows]
    if ev.altered:
        lines.append(
            f"    [!] {_count(len(ev.altered), 'channel')} changed the prompt around a spelling "
            f"(verdict altered): {_ids(ev.altered)}"
        )
    if ev.raw:
        lines.append(f"    [i] {_raw_lead(len(ev.raw))} special tokens by design: {_ids(ev.raw)}")
    if ev.accepted:
        lines.append(f"    [i] accepted with --allow: {_ids(ev.accepted)}")
    if ev.not_served:
        lines.append(f"    [i] {NOT_SERVED_LEAD}: {_ids(ev.not_served)}")
    lines += [f"    [!] not judged: {safe(c.id)} ({c.why_unjudged})" for c in ev.unjudged]
    if ev.aborted is not None:
        lines.append(f"    [!] the run stopped early: {safe(ev.aborted)}")
    return lines


def _summary(ev: Evaluation) -> str:
    """How many gated channels turn special-token text into control tokens."""
    total = len(ev.gated)
    if not total:
        return (
            "no channel is gated; each one is a raw prompt API, accepted with --allow, "
            "or not served for this model"
        )
    what = "special-token text into control tokens"
    found = len(ev.findings)
    if found:
        verb = "turns" if found == 1 else "turn"
        return f"{found} of {_count(total, 'channel')} {verb} {what}"
    if ev.complete:
        return f"none of {_count(total, 'channel')} turns {what}"
    return f"no channel that could be judged turns {what}"


def _spellings_text(channel: ChannelResult) -> str:
    count = f"{len(channel.as_ids)} of {channel.spellings}"
    if not channel.partial:
        return f"{count} spellings{_labels_note(channel)}"
    return f"{count}{_labels_note(channel)}: " + ", ".join(safe(text) for text, _ in channel.as_ids)


def _labels_note(channel: ChannelResult) -> str:
    """The labels of the spellings that arrived as IDs, as " (leak 1, limit:dict-key 2)"."""
    counts = [f"{name} {channel.labels[name]}" for name in LABELS if channel.labels[name]]
    return f" ({', '.join(counts)})" if counts else ""


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _raw_lead(n: int) -> str:
    return f"{n} raw prompt API takes" if n == 1 else f"{n} raw prompt APIs take"


def _ids(channels: Iterable[ChannelResult]) -> str:
    return ", ".join(safe(c.id) for c in channels)


# --- Markdown -------------------------------------------------------------------


def render_markdown(evaluations: Sequence[Evaluation], outcome: str | None = None) -> str:
    """A GitHub job summary: the result as a heading, then each record's channels.

    `outcome` replaces the records' overall outcome in the heading, as in render_text,
    and a record that is not public yet adds a caution below it.
    """
    blocks = [f"## seamcheck: {outcome or overall_outcome(evaluations)}"]
    for held in (e for e in evaluations if e.embargoed):
        banner = _banner(_code(held.path), held.disclosure, "`seamcheck disclose`")
        blocks.append(f"> [!CAUTION]\n> {banner}.")
    for evaluation in evaluations:
        blocks += _markdown_blocks(evaluation)
    return _fit("\n\n".join(blocks))


def _markdown_blocks(ev: Evaluation) -> list[str]:
    head = _code(ev.path) + (f": {_code(ev.label)}" if ev.label else "")
    blocks = [head, f"{ev.outcome.capitalize()}: {_summary(ev)}."]
    if ev.findings:
        rows = ["| channel | endpoint | spellings as IDs |", "| --- | --- | --- |"]
        for c in ev.findings:
            cells = (_code(c.id, cell=True), _code(c.endpoint, cell=True), _spellings_cell(c))
            rows.append(f"| {' | '.join(cells)} |")
        blocks.append("\n".join(rows))
    if ev.altered:
        blocks.append(
            f"{_count(len(ev.altered), 'channel')} changed the prompt around a spelling "
            f"(verdict `altered`): {_codes(ev.altered)}."
        )
    if ev.raw:
        blocks.append(f"{_raw_lead(len(ev.raw))} special tokens by design: {_codes(ev.raw)}.")
    if ev.accepted:
        blocks.append(f"Accepted with `--allow`: {_codes(ev.accepted)}.")
    if ev.not_served:
        lead = NOT_SERVED_LEAD[0].upper() + NOT_SERVED_LEAD[1:]
        blocks.append(f"{lead}: {_codes(ev.not_served)}.")
    if ev.unjudged:
        items = [f"- {_code(c.id)}: {c.why_unjudged}" for c in ev.unjudged]
        blocks.append("Not judged:\n\n" + "\n".join(items))
    if ev.aborted is not None:
        blocks.append(f"The run stopped early: {_code(ev.aborted)}.")
    return blocks


def _spellings_cell(channel: ChannelResult) -> str:
    count = f"{len(channel.as_ids)} of {channel.spellings}{_labels_note(channel)}"
    if not channel.partial:
        return count
    shown = [_code(text, cell=True) for text, _ in channel.as_ids[:MARKDOWN_SPELLINGS]]
    rest = len(channel.as_ids) - len(shown)
    return f"{count}: " + ", ".join(shown) + (f" and {rest} more" if rest else "")


def _codes(channels: Iterable[ChannelResult]) -> str:
    return ", ".join(_code(c.id) for c in channels)


def _code(text: str, *, cell: bool = False) -> str:
    """`text` as one inert Markdown code span; in a table cell, with | escaped as \\|."""
    text = safe(text)
    if cell:
        # GitHub splits a table row on | even inside a code span.
        text = text.replace("|", "\\|")
    fence = "`" * (max((len(run) for run in _BACKTICKS.findall(text)), default=0) + 1)
    # A span's content loses one space at each end when it has one at both.
    pad = " " if not text or text[0] in "` " or text[-1] in "` " else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _fit(text: str) -> str:
    """`text`, cut at a line boundary below MARKDOWN_LIMIT bytes, with a note saying so."""
    if len(text.encode("utf-8")) <= MARKDOWN_LIMIT:
        return text
    note = (
        f"The summary stops here, to stay under {MARKDOWN_LIMIT // 1024} KiB. "
        "`seamcheck check` without `--markdown` prints all of it."
    )
    budget = MARKDOWN_LIMIT - len(note.encode("utf-8")) - 2
    kept: list[str] = []
    for line in text.split("\n"):
        budget -= len(line.encode("utf-8")) + 1
        if budget < 0:
            break
        kept.append(line)
    return "\n".join(kept) + "\n\n" + note
