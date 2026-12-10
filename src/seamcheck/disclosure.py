"""A record's disclosure state, and the rules that keep a held record out of git.

A record is embargoed when the evidence of any of its observations gives the
label leak (labels.implied_label), a drifted one's included, and no option
turns that off. Only its owner moves it on, by hand with `seamcheck disclose`:
to reported (a date), then to public (https references: an issue, an advisory
or documentation that covers the behaviour). seamcheck never clears a state on
its own.

A record may be committed only when it is publishable: a schema 1 record
without labels, or a schema 2 record whose labels are the ones their evidence
gives, in state none or public. The writer refuses any other record inside a
git work tree, and scripts/check_embargo.py applies the same rule, with the
standard library alone, to the records a commit adds under results/.
"""

from __future__ import annotations

import os
import re
import urllib.parse
from collections.abc import Iterable, Mapping
from datetime import date as calendar_date
from pathlib import Path
from typing import Any

from .labels import LABELS, LEAK, implied_label

NONE = "none"
EMBARGOED = "embargoed"
REPORTED = "reported"
PUBLIC = "public"
STATES = (NONE, EMBARGOED, REPORTED, PUBLIC)

# The fields that hold an observation's label: a drift moves it to the second.
_LABEL_FIELDS = ("label", "label_before_drift")
# The fields seamcheck 0.1 never wrote, which a schema 1 record therefore lacks.
_SCHEMA_2_FIELDS = (*_LABEL_FIELDS, "evidence")

_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class DisclosureError(ValueError):
    """A step the record's disclosure state does not allow, or a write it does not allow."""


def initial(channels: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The disclosure block of a new record, from its channel entries.

    Each entry is a channel as the record holds it, with its observations under
    "probes". The record is embargoed if and only if an observation's evidence
    gives the label leak, whatever its label field says and whether or not its
    channel's control drifted; each such observation is listed by channel and
    literal ID.
    """
    leaks: list[dict[str, Any]] = []
    for channel in channels:
        if not isinstance(channel, Mapping):
            raise ValueError("a channel entry is not an object")
        channel_id = channel.get("id")
        probes = channel.get("probes")
        if not isinstance(channel_id, str) or not isinstance(probes, list):
            raise ValueError("a channel entry needs a string id and a list of probes")
        for probe in probes:
            if not isinstance(probe, Mapping):
                raise ValueError(f"channel {channel_id}: an observation is not an object")
            for name in _LABEL_FIELDS:
                label = probe.get(name)
                if label is not None and label not in LABELS:
                    raise ValueError(f"channel {channel_id}: unknown label {label!r}")
            try:
                implied = implied_label(probe, channel.get("raw_prompt"))
            except ValueError as err:
                raise ValueError(f"channel {channel_id}: {err}") from None
            if implied == LEAK:
                leaks.append({"channel": channel_id, "literal_id": probe.get("id")})
    return {
        "state": EMBARGOED if leaks else NONE,
        "leaks": leaks,
        "reported": None,
        "references": [],
    }


def inside_git_worktree(path: str | os.PathLike[str]) -> bool:
    """True when the folder of `path`, or a folder above it, holds a .git entry.

    The entry is a folder in a clone and a file in a linked work tree or a
    submodule. The path counts as given and with links resolved, so a link
    cannot carry a record into a work tree.
    """
    given = Path(path)
    for folder in (given.absolute().parent, given.resolve().parent):
        if any(os.path.lexists(above / ".git") for above in (folder, *folder.parents)):
            return True
    return False


def guard_write(record: dict[str, Any], out_path: str | os.PathLike[str]) -> None:
    """Refuse to write a record that may not be committed into a git work tree.

    That is every embargoed or reported record, and any record whose
    disclosure, or a label beside its evidence, is not as seamcheck writes it.
    """
    reason = publish_refusal(record)
    if reason is not None and inside_git_worktree(out_path):
        raise DisclosureError(f"{reason}: it is not written inside a git work tree")


def mark_reported(record: Mapping[str, Any], date: str) -> dict[str, Any]:
    """The record, moved from embargoed to reported on `date` (YYYY-MM-DD)."""
    if not isinstance(date, str) or not _DATE.fullmatch(date) or not _real_date(date):
        raise DisclosureError(f"not a YYYY-MM-DD date: {date!r}")
    disclosure = _moving(record, (EMBARGOED,), REPORTED)
    return {**record, "disclosure": {**disclosure, "state": REPORTED, "reported": date}}


def mark_public(record: Mapping[str, Any], urls: Iterable[str]) -> dict[str, Any]:
    """The record, moved from embargoed or reported to public, citing `urls`.

    At least one URL, each https: the public issue, advisory or documentation
    that covers the behaviour. A reported date stays.
    """
    if isinstance(urls, str):
        raise TypeError("urls is a list of URLs, not one URL")
    references = list(dict.fromkeys(urls))
    if not references:
        raise DisclosureError("public needs at least one https reference")
    for url in references:
        if not _is_https(url):
            raise DisclosureError(f"not an https URL: {url!r}")
    disclosure = _moving(record, (EMBARGOED, REPORTED), PUBLIC)
    return {**record, "disclosure": {**disclosure, "state": PUBLIC, "references": references}}


def publish_refusal(record: object) -> str | None:
    """Why the record may not be committed to a public repository, or None when it may.

    A schema 1 record may, unless an observation carries a label or evidence:
    seamcheck 0.1 wrote neither, nor a disclosure. A schema 2 record may when
    each observation's label is the one its evidence gives (labels.implied_label;
    after a drift, label is None and label_before_drift is that one), in state
    none, when no evidence gives leak, or in state public, when it cites https
    references only, at least one, and lists the leaks the evidence gives.
    scripts/check_embargo.py holds the same rule, and a test keeps the two equal.
    """
    if not isinstance(record, dict):
        return "not a JSON object"
    schema = record.get("schema")
    observations = _observations(record.get("channels"))
    if type(schema) is int and schema == 1:
        if "disclosure" in record:
            return "a schema 1 record with a disclosure block"
        if observations is None:
            return "channels or observations not shaped as seamcheck writes them"
        if any(name in p for _, p in observations for name in _SCHEMA_2_FIELDS):
            return "a schema 1 record with labels or evidence"
        return None
    if type(schema) is not int or schema != 2:
        return "not a schema 1 or 2 record"
    if observations is None:
        return "channels or observations not shaped as seamcheck writes them"
    if any(
        p.get(name) is not None and p.get(name) not in LABELS
        for _, p in observations
        for name in _LABEL_FIELDS
    ):
        return "an observation carries a label seamcheck does not write"
    leaks: list[dict[str, Any]] = []
    for channel, probe in observations:
        try:
            implied = implied_label(probe, channel.get("raw_prompt"))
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


def publishable(record: object) -> bool:
    """True when the record may be committed to a public repository (see publish_refusal)."""
    return publish_refusal(record) is None


def _observations(channels: object) -> list[tuple[dict[str, Any], dict[str, Any]]] | None:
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


def _is_https(url: object) -> bool:
    if not isinstance(url, str) or not url.startswith("https://"):
        return False
    if not url.isascii() or not url.isprintable() or " " in url:
        return False
    try:
        return bool(urllib.parse.urlsplit(url).hostname)
    except ValueError:
        return False


def _real_date(text: str) -> bool:
    try:
        calendar_date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _moving(record: Mapping[str, Any], allowed: tuple[str, ...], to: str) -> dict[str, Any]:
    # The record's disclosure block, when its state may move to `to`.
    disclosure = record.get("disclosure")
    state = disclosure.get("state") if isinstance(disclosure, Mapping) else None
    if not isinstance(disclosure, Mapping) or state not in allowed:
        now = state if isinstance(state, str) and state in STATES else "in no known state"
        raise DisclosureError(
            f"a record becomes {to} only from {' or '.join(allowed)}; this is {now}"
        )
    return dict(disclosure)
