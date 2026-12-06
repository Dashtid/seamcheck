"""Summarise a run, or compare runs: which channels let which literals through as their IDs."""

from __future__ import annotations

from typing import Any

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


def channel_summary(channel: dict[str, Any]) -> dict[str, Any]:
    """Verdict counts over the real literals, plus the negative control's verdict."""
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
    return {
        "id": channel["id"],
        "endpoint": channel["endpoint"],
        "raw_prompt": channel["raw_prompt"],
        "counts": counts,
        "as_ids": as_ids,
        "negative_control": negative,
        "control_repeat_same": channel["control"].get("repeat_same"),
        "cross_check": sorted(cross),
    }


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
    """
    summaries = [channel_summary(c) for c in channels]
    unserved = {c["id"] for c in channels if not_served(c)}
    served = [s for s in summaries if s["id"] not in unserved]
    return {
        "channels": summaries,
        "negative_control_clean": all(
            s["negative_control"] in (TEXT, NOT_RENDERED) for s in served
        ),
        "controls_stable": all(s["control_repeat_same"] is True for s in served),
        "channels_with_ids": [s["id"] for s in summaries if s["as_ids"]],
        "channels_not_served": [s["id"] for s in summaries if s["id"] in unserved],
    }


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


def table(result: dict[str, Any], markdown: bool = False) -> str:
    """One row per channel: what the literals became."""
    rows: list[tuple[str, ...]] = []
    raw_flags: list[str] = []
    for channel in result["channels"]:
        s = channel_summary(channel)
        raw = _raw_suffix(s)
        raw_flags.append(raw)
        rows.append((s["id"] + raw, s["endpoint"], *_channel_cells(channel, s)))
    head = ("channel", "endpoint", "special-token literals", "negative control")
    return _render(head, rows, raw_flags, markdown)


def record_label(result: dict[str, Any]) -> str:
    """A record's column name in compare(): its engine's mode, else its engine's name and build."""
    engine = result.get("engine") or {}
    if engine.get("mode"):
        return str(engine["mode"])
    return " ".join(str(engine[key]) for key in ("name", "build_info") if engine.get(key)) or "?"


def compare(
    results: list[dict[str, Any]], labels: list[str] | None = None, markdown: bool = False
) -> str:
    """One row per channel and one column per record: what the literals became in each.

    Rows follow the first record's channel order; a channel only a later
    record holds follows them, where it first appears. Endpoint and raw-prompt
    suffix come from the first record holding the channel; a record without it
    shows "-". Columns are named by `labels`, by default each record's
    record_label().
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
            column[s["id"]] = _channel_cells(channel, s)[0]
        columns.append(column)
    rows: list[tuple[str, ...]] = []
    raw_flags: list[str] = []
    for channel_id, s in first.items():
        raw = _raw_suffix(s)
        raw_flags.append(raw)
        cells = (column.get(channel_id, "-") for column in columns)
        rows.append((channel_id + raw, s["endpoint"], *cells))
    return _render(("channel", "endpoint", *names), rows, raw_flags, markdown)
