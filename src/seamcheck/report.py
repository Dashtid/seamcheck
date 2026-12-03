"""Summarise a run: which channels let which literals through as their token IDs."""

from __future__ import annotations

from typing import Any

from .markers import NEGATIVE_CONTROL
from .probe import (
    ALTERED,
    CONTROL_TOKEN,
    ERROR,
    NOT_RENDERED,
    REJECTED,
    TEXT,
    VERDICTS,
)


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

    negative_control_clean: in every channel the negative control came back as
    text where the field reaches the prompt and not-rendered where it does not.
    It fails on control-token (a special ID's count moved: the comparison is
    broken), altered, rejected, error, or a channel without one.
    controls_stable: every channel's control tokenized the same before and
    after its probes.
    """
    summaries = [channel_summary(c) for c in channels]
    return {
        "channels": summaries,
        "negative_control_clean": all(
            s["negative_control"] in (TEXT, NOT_RENDERED) for s in summaries
        ),
        "controls_stable": all(s["control_repeat_same"] is True for s in summaries),
        "channels_with_ids": [s["id"] for s in summaries if s["as_ids"]],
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


def table(result: dict[str, Any], markdown: bool = False) -> str:
    """One row per channel: what the literals became."""
    rows = []
    raw_flags = []
    for channel in result["channels"]:
        s = channel_summary(channel)
        total = sum(s["counts"].values())
        raw = " (raw prompt API)" if s["raw_prompt"] else ""
        raw_flags.append(raw)
        rows.append((s["id"] + raw, s["endpoint"], _cell(s, total), s["negative_control"] or "-"))
    head = ("channel", "endpoint", "special-token literals", "negative control")
    if markdown:
        lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
        for (name, endpoint, cell, negative), raw in zip(rows, raw_flags, strict=True):
            bare = name.removesuffix(raw)
            lines.append(f"| `{bare}`{raw} | `{endpoint}` | {cell} | {negative} |")
        return "\n".join(lines)
    widths = [max([len(head[i]), *(len(r[i]) for r in rows)]) for i in range(4)]
    out = ["  ".join(head[i].ljust(widths[i]) for i in range(4))]
    out.append("  ".join("-" * widths[i] for i in range(4)))
    out += ["  ".join(r[i].ljust(widths[i]) for i in range(4)) for r in rows]
    return "\n".join(out)
