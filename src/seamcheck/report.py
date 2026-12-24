"""Summarise a run, or compare runs: which channels let which literals through as their IDs."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .labels import LABELS
from .markers import NEGATIVE_CONTROL
from .probe import (
    ALTERED,
    CONTROL_TOKEN,
    ERROR,
    NOT_RENDERED,
    NOT_SUPPORTED_STATUS,
    REJECTED,
    TEXT,
    VERDICTS,
    not_served,
)

# A table cell for a channel whose endpoint the server does not serve for its model.
NOT_SERVED_CELL = f"not served for this model (HTTP {NOT_SUPPORTED_STATUS})"
# The note under a table whose engine refused every request its sanitizer was in effect for.
REFUSED_EVERY_REQUEST = "the sanitizer refused every request"


def channel_summary(channel: dict[str, Any]) -> dict[str, Any]:
    """Verdict counts over the real literals, plus the negative control's verdict.

    A channel whose observations carry labels (a backend run's) also counts
    each label, under labels.
    """
    counts = dict.fromkeys(VERDICTS, 0)
    as_ids: list[str] = []
    negative = None
    cross = set()
    for probe in channel["probes"]:
        if "cross_check" in probe:
            cross.add(probe["cross_check"].split(":")[0])
        if probe["literal"] == NEGATIVE_CONTROL:
            negative = probe["verdict"]
            continue
        counts[probe["verdict"]] += 1
        if probe["verdict"] == CONTROL_TOKEN:
            as_ids.append(probe["literal"])
    summary: dict[str, Any] = {
        "id": channel["id"],
        "endpoint": channel["endpoint"],
        "raw_prompt": channel["raw_prompt"],
        "counts": counts,
        "as_ids": as_ids,
    }
    if any("label" in probe for probe in channel["probes"]):
        summary["labels"] = label_counts(channel["probes"])
    summary.update(
        negative_control=negative,
        control_repeat_same=channel["control"].get("repeat_same"),
        cross_check=sorted(cross),
    )
    return summary


def label_counts(probes: list[dict[str, Any]]) -> dict[str, int]:
    """How many observations carry each label, in labels.LABELS order."""
    counted = Counter(probe.get("label") for probe in probes)
    return {name: counted[name] for name in LABELS}


def sanitizer_refused_every_request(channels: list[dict[str, Any]]) -> bool:
    """Whether the engine refused every probe of a real spelling that its sanitizer was in
    effect for, and there was at least one."""
    probes = [
        probe
        for channel in channels
        for probe in channel["probes"]
        if probe.get("id") is not None
        and (probe.get("evidence") or {}).get("sanitizer_effective") is True
    ]
    return bool(probes) and all(probe["verdict"] == REJECTED for probe in probes)


def overall(channels: list[dict[str, Any]]) -> dict[str, Any]:
    """Run-level checks on the method, and the channels that let IDs through.

    negative_control_clean: in every served channel the negative control came
    back as text where the field reaches the prompt and not-rendered where it
    does not. It fails on control-token (a special ID's count moved: the
    comparison is broken), altered, rejected, error, or a channel without one.
    controls_stable: every served channel's control tokenized the same before
    and after its probes. channels_not_served: the /infill channels whose
    control llama-server refused for want of fill-in-the-middle tokens
    (probe.not_served), so nothing went through them; the two checks leave
    them out.

    A run whose observations carry labels adds the count of each label over
    every channel, the count of rejected verdicts, and whether the sanitizer
    refused every request (sanitizer_refused_every_request).
    """
    summaries = [channel_summary(c) for c in channels]
    unserved = {c["id"] for c in channels if not_served(c)}
    served = [s for s in summaries if s["id"] not in unserved]
    result = {
        "channels": summaries,
        "negative_control_clean": all(
            s["negative_control"] in (TEXT, NOT_RENDERED) for s in served
        ),
        "controls_stable": all(s["control_repeat_same"] is True for s in served),
        "channels_with_ids": [s["id"] for s in summaries if s["as_ids"]],
        "channels_not_served": [s["id"] for s in summaries if s["id"] in unserved],
    }
    if any("labels" in s for s in summaries):
        result["labels"] = label_counts([p for c in channels for p in c["probes"]])
        result["rejected"] = sum(s["counts"][REJECTED] for s in summaries)
        result["sanitizer_refused_every_request"] = sanitizer_refused_every_request(channels)
    return result


def _cell(summary: dict[str, Any], total: int) -> str:
    c = summary["counts"]
    if total == 0:
        return "no literals"
    if c[ERROR] == total:
        return "error"
    if c[NOT_RENDERED] == total:
        return "not rendered"
    parts = []
    for name, label in (
        (CONTROL_TOKEN, "as IDs"),
        (TEXT, "as text"),
        (ALTERED, "altered"),
        (NOT_RENDERED, "not rendered"),
        (REJECTED, "rejected"),
        (ERROR, "error"),
    ):
        if c[name]:
            parts.append(f"{c[name]}/{total} {label}")
    return ", ".join(parts)


def _literals_cell(summary: dict[str, Any]) -> str:
    return _cell(summary, sum(summary["counts"].values()))


def _channel_cells(channel: dict[str, Any], summary: dict[str, Any]) -> tuple[str, str]:
    """What the literals became, and the negative control's verdict, as table cells."""
    if not_served(channel):
        return NOT_SERVED_CELL, "-"
    return _literals_cell(summary), summary["negative_control"] or "-"


def _raw_suffix(summary: dict[str, Any]) -> str:
    return " (raw prompt API)" if summary["raw_prompt"] else ""


def _render(
    head: tuple[str, ...], rows: list[tuple[str, ...]], raw_flags: list[str], markdown: bool
) -> str:
    """Rows of (channel with its raw suffix, endpoint, cells...), aligned or as Markdown."""
    if markdown:
        lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
        for (name, endpoint, *cells), raw in zip(rows, raw_flags, strict=True):
            bare = name.removesuffix(raw)
            lines.append("| " + " | ".join([f"`{bare}`{raw}", f"`{endpoint}`", *cells]) + " |")
        return "\n".join(lines)
    columns = range(len(head))
    widths = [max([len(head[i]), *(len(r[i]) for r in rows)]) for i in columns]
    out = ["  ".join(head[i].ljust(widths[i]) for i in columns)]
    out.append("  ".join("-" * widths[i] for i in columns))
    out += ["  ".join(r[i].ljust(widths[i]) for i in columns) for r in rows]
    return "\n".join(out)


def _labels_cell(summary: dict[str, Any]) -> str:
    """A channel's label counts, as "leak 1, limit:dict-key 2", or "-" for none."""
    labels = summary.get("labels") or {}
    return ", ".join(f"{name} {labels[name]}" for name in LABELS if labels.get(name)) or "-"


def _refused_before_any_channel(result: dict[str, Any]) -> bool:
    """Whether the record's engine block says the engine refused the sanitizer's positive
    controls, every one: a run that stopped there has no channel to show it."""
    engine = result.get("engine")
    sanitizer = engine.get("sanitizer") if isinstance(engine, dict) else None
    return isinstance(sanitizer, dict) and sanitizer.get("refused") is True


def table(result: dict[str, Any], markdown: bool = False) -> str:
    """One row per channel: what the literals became.

    A run whose observations carry labels gets a labels column. A note under
    the table says when the sanitizer refused every request: every probe it
    was in effect for, or every positive control, as engine.sanitizer.refused
    records for a run that stopped before its first channel.
    """
    rows: list[tuple[str, ...]] = []
    raw_flags: list[str] = []
    summaries = [(channel, channel_summary(channel)) for channel in result["channels"]]
    labelled = any("labels" in s for _, s in summaries)
    for channel, s in summaries:
        raw = _raw_suffix(s)
        raw_flags.append(raw)
        labels = (_labels_cell(s),) if labelled else ()
        rows.append((s["id"] + raw, s["endpoint"], *_channel_cells(channel, s), *labels))
    head = ("channel", "endpoint", "special-token literals", "negative control")
    rendered = _render(head + (("labels",) if labelled else ()), rows, raw_flags, markdown)
    refused = labelled and sanitizer_refused_every_request(result["channels"])
    if refused or _refused_before_any_channel(result):
        rendered += f"\n\n{REFUSED_EVERY_REQUEST[0].upper()}{REFUSED_EVERY_REQUEST[1:]}."
    return rendered


def record_label(result: dict[str, Any]) -> str:
    """A record's column name in compare().

    A backend run's record (its engine block holds a sanitizer block) is named
    by its engine's name, version and mode; a record with a mode and no build
    (an Ollama run's, whose mode may carry " no-chat-input-special", as in
    "native no-chat-input-special") by its mode alone; any other by its engine's
    name, build and mode.
    """
    engine = result.get("engine") or {}
    if isinstance(engine.get("sanitizer"), dict):
        words = (engine.get(key) for key in ("name", "version", "mode"))
        return " ".join(str(word) for word in words if word) or "?"
    if engine.get("mode") and not engine.get("build_info"):
        return str(engine["mode"])
    words = (engine.get(key) for key in ("name", "build_info", "mode"))
    return " ".join(str(word) for word in words if word) or "?"


def compare(
    results: list[dict[str, Any]], labels: list[str] | None = None, markdown: bool = False
) -> str:
    """One row per channel and one column per record: what the literals became in each.

    Rows follow the first record's channel order; a channel only a later
    record holds follows them, where it first appears. Endpoint and raw-prompt
    suffix come from the first record holding the channel; a record without it
    shows "-". Columns are named by `labels`, by default each record's
    record_label(). A cell of a labelled channel adds its label counts, so a
    label that changes between records shows.
    """
    if not results:
        raise ValueError("compare() needs at least one record")
    names = [record_label(r) for r in results] if labels is None else list(labels)
    if len(names) != len(results):
        raise ValueError(f"{len(names)} labels for {len(results)} records")
    first: dict[str, dict[str, Any]] = {}  # each channel's summary in the first record holding it
    columns: list[dict[str, str]] = []
    for result in results:
        column = {}
        for channel in result["channels"]:
            s = channel_summary(channel)
            first.setdefault(s["id"], s)
            cell = _channel_cells(channel, s)[0]
            if any((s.get("labels") or {}).values()):
                cell += f" ({_labels_cell(s)})"
            column[s["id"]] = cell
        columns.append(column)
    rows: list[tuple[str, ...]] = []
    raw_flags: list[str] = []
    for channel_id, s in first.items():
        raw = _raw_suffix(s)
        raw_flags.append(raw)
        cells = (column.get(channel_id, "-") for column in columns)
        rows.append((channel_id + raw, s["endpoint"], *cells))
    return _render(("channel", "endpoint", *names), rows, raw_flags, markdown)
