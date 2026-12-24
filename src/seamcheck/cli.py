"""Command line: list special tokens, probe a server, run a lab, summarise records, or gate CI."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
import traceback
import urllib.parse
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__, disclosure, gate, hf_lab, lab, ollama_lab
from .backend import APPLY_TEMPLATE, Backend
from .channels import CHANNEL_IDS, CHANNELS, Channel, select
from .client import Client, is_loopback_host
from .gguf import SpecialToken, Vocab, read_vocab
from .hf_channels import HF_CHANNEL_IDS, LIBRARY_CHANNEL_IDS, SERVE_CHANNEL_IDS
from .hf_vocab import HfVocab, HfVocabError, read_hf_vocab
from .labels import LABELS
from .markers import (
    CONTROL_AT_LOAD,
    SPECIAL,
    forbidden_strings,
    group_families,
    hold_back_reason,
    is_media_placeholder,
    select_literals,
)
from .ollama_channels import OLLAMA_CHANNEL_IDS, OLLAMA_CHANNELS, OLLAMA_NEVER_SEND
from .probe import (
    OLLAMA,
    REJECTED,
    TRANSFORMERS,
    TRANSFORMERS_SERVE,
    VLLM_RENDER,
    ControlDriftError,
    ModelMismatchError,
    Prober,
    check_families,
    check_same_model,
    family_record,
    find_load_time_specials,
    tokenizer_table,
)
from .report import compare, overall, record_label, table
from .sarif import build_sarif, inside
from .vllm_channels import OFF, RENDER_CHANNEL_IDS, RENDER_MODES, REQUEST, SERVER
from .vllm_convert import STRING

SCHEMA = 2

# The sanitizer modes of a backend run, by engine: the library runs with
# sanitize_control_tokens off and on; serve with its tokenizer's default and on;
# vLLM's render server off, or on as each request asks or as the server sets it.
SANITIZER_ON = "on"
SANITIZER_DEFAULT = "default"
SANITIZER_MODES = {
    TRANSFORMERS: ("off", SANITIZER_ON),
    TRANSFORMERS_SERVE: (SANITIZER_DEFAULT, SANITIZER_ON),
    VLLM_RENDER: RENDER_MODES,
}
# The modes that ask the engine for the sanitizer.
ON_MODES = (SANITIZER_ON, REQUEST, SERVER)
# How a render server run asks for the sanitizer, as its record's sanitizer.switch says: in
# each chat-shaped request's chat_template_kwargs, or in the server's
# --default-chat-template-kwargs. The server applies the latter at warm-up, which tokenizes,
# and refuses it on every request, which it renders with tokenize=False (vLLM 0.35.0
# renderers/online_renderer.py:228-235, 332, 874-883).
RENDER_SWITCH: dict[str, str | None] = {
    OFF: None,
    REQUEST: "request-kwarg",
    SERVER: "server-default-kwarg",
}
# Where a backend engine's token IDs come from, and its generation limit: the
# library and the render server generate nothing, and finish_serve asks serve for
# one token.
PROMPT_SOURCE = {
    TRANSFORMERS: gate.FROM_LIBRARY,
    TRANSFORMERS_SERVE: gate.FROM_SERVE_CAPTURE,
    VLLM_RENDER: gate.FROM_RENDER,
}
GENERATION_LIMIT: dict[str, int | None] = {
    TRANSFORMERS: None,
    TRANSFORMERS_SERVE: 1,
    VLLM_RENDER: None,
}
# The observation field a run compares with the count of a prompt's IDs, where
# the engine reports a count: a slot's server and serve do; the library and the
# render server, which answers no usage, do not (UNCOUNTED_SOURCES).
REPORTED_COUNT = "reported_prompt_tokens"
UNCOUNTED_SOURCES = (gate.FROM_LIBRARY, gate.FROM_RENDER)
# What to pass instead when a snapshot does not hold the backend engine's model.
SNAPSHOT_HINT = "pass the snapshot folder the engine loaded"
# The key hf_vocab gives a snapshot's tool_use chat template.
TOOL_USE_TEMPLATE = "tokenizer.chat_template.tool_use"
# Why a backend run is refused where the control set seamcheck reads, the default chat
# template's as the tokenizer holds it, is not the one the engine marks by.
TOOL_USE_REFUSAL = (
    "the snapshot holds a tool_use chat template, which transformers renders every request "
    "with tools through; seamcheck reads the default template's control set only: probe a "
    "snapshot without one"
)
PROCESSOR_REFUSAL = (
    "the snapshot names a processor or holds a processor file, so serve renders with the "
    "processor's chat template; seamcheck reads the tokenizer's control set only: probe the "
    "snapshot with transformers-lab"
)
DEFAULT_ON_REFUSAL = (
    "the tokenizer turns sanitize_control_tokens on by default, which mode default leaves "
    "unmeasured: run --sanitizer on, whose positive control measures it"
)
# vLLM renders a request without tools with the chat template of the processor AutoProcessor
# loads, where it loads one (vLLM 0.35.0 renderers/hf.py:273-321, 345-358).
RENDER_PROCESSOR_REFUSAL = (
    "the snapshot names a processor or holds a processor file, so vLLM's render server renders "
    "a request without tools with the processor's chat template; seamcheck reads the "
    "tokenizer's control set only: probe the snapshot with transformers-lab"
)
# The engines that render with a processor's chat template where the snapshot gives them one.
PROCESSOR_REFUSALS = {TRANSFORMERS_SERVE: PROCESSOR_REFUSAL, VLLM_RENDER: RENDER_PROCESSOR_REFUSAL}
# transformers applies a tokenizer's own default only where it tokenizes
# (tokenization_utils_base.py:3177-3183 at v5.25.1), and vLLM renders every request with
# tokenize=False (vLLM 0.35.0 renderers/online_renderer.py:874-883).
RENDER_DEFAULT_ON_REFUSAL = (
    "the tokenizer turns sanitize_control_tokens on by default, which vLLM's render server "
    "silently leaves off: it renders with tokenize=False, and transformers applies that "
    "default only where it tokenizes; probe the snapshot with transformers-lab"
)
# vLLM picks a chat template's content format at start-up and logs it (vLLM 0.35.0
# renderers/hf.py:746-766): the string format joins a message's text parts, the openai format
# passes them to the template as a list.
RENDER_FORMAT_REFUSAL = (
    "an off run of the render server is made with the string content format only, which joins "
    "a message's text parts into one string"
)
# check-added-large-files refuses an added file over this many KiB (.pre-commit-config.yaml).
RECORD_LIMIT_KIB = 1000
# The channel ids --allow takes: every table's, once.
ALLOWED_IDS = tuple(
    dict.fromkeys(CHANNEL_IDS + OLLAMA_CHANNEL_IDS + HF_CHANNEL_IDS + RENDER_CHANNEL_IDS)
)


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _sha256_text(text: str | None) -> str | None:
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text is not None else None


# Recorded when the server reports the model's template as llama.cpp's lexer
# loads it, which is not the file's text.
LOADED_TEMPLATE_NOTE = (
    "the server reports the model's chat template as llama.cpp's Jinja lexer loads it: each "
    "line end as LF, and without one trailing newline, as Jinja drops it by default; the two "
    "hashes differ by that only"
)


def _loaded_template(template: str | None) -> str | None:
    """A model's chat template as llama.cpp's Jinja lexer loads it.

    The lexer writes each CRLF and lone CR as LF, then drops one trailing
    newline if the file's text ends with LF, as Jinja does by default
    (common/jinja/lexer.cpp:39-60 at b12845); /props reports the result.
    Other load-time rewrites (llama.cpp patches some gpt-oss templates) are
    not modelled, so such a template still reads as another one.
    """
    if template is None:
        return None
    loaded = template.replace("\r\n", "\n").replace("\r", "\n")
    return loaded[:-1] if template.endswith("\n") else loaded


def source_sha256() -> str:
    """SHA-256 over this package's Python sources, naming the exact code a record came from.

    Line endings are normalised to LF, so a Windows checkout hashes the same.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


# The sources as this process loaded them, which is the code a record comes
# from; run_probe marks a run aborted if the files change before it ends.
LOADED_SOURCE_SHA256 = source_sha256()


# The small objects a backend run adds to an observation, kept on its line.
_INLINE = frozenset({"evidence", "rejected", "failed"})


def _scalar(value: Any) -> bool:
    return not isinstance(value, (dict, list))


def _plain(value: Any, key: str | None = None) -> bool:
    """A number, string, bool or null, or a list holding only those; under one of
    _INLINE's keys, an object holding only those as well.
    """
    if isinstance(value, list):
        return all(_scalar(v) for v in value)
    if isinstance(value, dict):
        return key in _INLINE and all(_scalar(v) for v in value.values())
    return True


def _dump(value: Any, indent: int = 0) -> str:
    """JSON with one key per line, except that a list of plain values, and an
    object holding only plain values and such lists (a probe), stay on one line.
    """
    pad = "  " * indent
    inner = "  " * (indent + 1)
    if isinstance(value, dict):
        if all(_plain(v, k) for k, v in value.items()):
            return json.dumps(value, ensure_ascii=False)
        items = [f"{inner}{json.dumps(k)}: {_dump(v, indent + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list):
        if _plain(value):
            return json.dumps(value, ensure_ascii=False)
        items = [f"{inner}{_dump(v, indent + 1)}" for v in value]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(value, ensure_ascii=False)


def _model_info(vocab: Vocab, model_path: Path) -> dict[str, Any]:
    meta = vocab.metadata
    return {
        "file": model_path.name,
        "sha256": lab.sha256_file(model_path),
        "general.name": meta.get("general.name"),
        "general.architecture": meta.get("general.architecture"),
        "tokenizer.ggml.model": meta.get("tokenizer.ggml.model"),
        "tokenizer.ggml.pre": meta.get("tokenizer.ggml.pre"),
        "chat_template_sha256": _sha256_text(vocab.chat_template),
        "vocab_size": len(vocab.tokens),
    }


def hf_model_info(
    vocab: HfVocab,
    repo: str,
    revision: str,
    *,
    weights: bool,
    processor_class: str | None = None,
) -> dict[str, Any]:
    """The model block of a record made from a Hugging Face snapshot.

    The model is named by its repo and revision, and identified by the SHA-256
    of each tokenizer and template file read, by path in the snapshot, and by
    sha256 over those in path order ("path NUL hash LF" each). weights says
    whether the engine loaded the model's weights or only its tokenizer files.
    """
    files = vocab.files_sha256()
    digest = hashlib.sha256()
    for name, sha in files.items():
        digest.update(f"{name}\0{sha}\n".encode())
    return {
        "repo": repo,
        "revision": revision,
        "files": files,
        "sha256": digest.hexdigest(),
        "template_sha256": _sha256_text(vocab.chat_template),
        "chat_template_files": vocab.metadata.get("chat_template_files"),
        "weights": "loaded" if weights else "absent",
        "processor_class": processor_class,
        "vocab_size": len(vocab.tokens),
    }


@dataclass(frozen=True)
class ServerFacts:
    """What GET /props says: facts for the record, and what a run uses but never records."""

    info: dict[str, Any]
    media_marker: str | None = None
    # The chat templates the server renders, its default and its tool-use one.
    templates: tuple[str, ...] = ()


def _server_info(client: Client) -> ServerFacts:
    """Build facts from GET /props, the server's media marker and its chat templates.

    /props also reports model_path and model_alias, which can carry a local
    path; only the fields named here are kept in the record.
    """
    props = client.get("/props")
    if not isinstance(props, dict):
        return ServerFacts({})
    keep = ("build_info", "total_slots", "modalities")
    info = {k: props[k] for k in keep if k in props}
    info["chat_template_sha256"] = _sha256_text(props.get("chat_template"))
    marker = props.get("media_marker")
    texts = (props.get("chat_template"), props.get("chat_template_tool_use"))
    return ServerFacts(
        info,
        marker if isinstance(marker, str) and marker.strip() else None,
        tuple(text for text in texts if isinstance(text, str) and text),
    )


def _model_templates(vocab: Vocab | HfVocab) -> tuple[str, ...]:
    """Every chat template the model file holds: its default and any named one (tool_use).

    hf_vocab names a snapshot's templates with the same keys.
    """
    return tuple(
        value
        for key, value in vocab.metadata.items()
        if key.startswith("tokenizer.chat_template") and isinstance(value, str) and value
    )


def record_url(base_url: str) -> str:
    """The server URL as a record may show it: no credentials, and no remote host name."""
    parts = urllib.parse.urlsplit(base_url)
    host = parts.hostname or ""
    if not is_loopback_host(host):
        return "<remote>"
    netloc = f"[{host}]" if ":" in host else host
    if parts.port is not None:
        netloc += f":{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def run_probe(
    prober: Prober,
    vocab: Vocab | HfVocab,
    model_info: dict[str, Any],
    engine: dict[str, Any],
    channel_ids: list[str] | None,
    *,
    require_model_template: bool = False,
    channel_table: tuple[Channel, ...] = CHANNELS,
    runner_key: str | None = None,
    never_send: tuple[str, ...] = (),
    other_template: str | None = None,
    sanitizer_mode: str | None = None,
    base_url: str | None = None,
    start_checks: Callable[[list[str], tuple[str, ...]], object] | None = None,
) -> dict[str, Any]:
    """Probe the channels of `channel_table` named in `channel_ids`; build the run record.

    The build facts come from /props of the llama-server that holds the
    slot. With `runner_key` they go under that key of the engine block (for
    Ollama, whose runner is a child of the engine); otherwise at its top.
    `never_send` adds the engine's own media spellings to what no request
    may carry. `other_template` is a template the engine renders instead of
    the model's (Ollama's Go template): a numbered spelling it writes out
    joins no family, as one the model's or the server's templates write does.

    A prober with a backend (a transformers engine, or vLLM's render server)
    has no server to ask. Its engine's facts come from the backend, whose chat
    template and added tokens must be those of `vocab`, the snapshot's HfVocab;
    `sanitizer_mode` is one of the engine's SANITIZER_MODES, and `base_url` the
    server's address, None for the library. Where the run asks for the
    sanitizer, each covered endpoint's positive control runs before the first
    channel (Prober.check_liveness): a sanitizer not at work, or refused, stops
    the run there, before channel 1. Such a run also stops at a channel whose
    control drifts, and keeps that channel's record.

    `start_checks`, given the texts of the literals the run sends and the
    strings no request may carry, makes the engine's own checks before the
    positive controls and the first channel (vllm-lab's
    RenderBackend.start_checks); a failure refuses the run, with no record.
    """
    channels = select(channel_ids, channel_table)
    started = _now()
    backend = prober.backend
    media_marker: str | None = None
    served_templates: tuple[str, ...] = ()
    engine_facts: dict[str, Any] = {}
    if backend is None:
        facts = _server_info(prober.runner_client())
        server_info = facts.info
        media_marker, served_templates = facts.media_marker, facts.templates
        if server_info.get("total_slots") != 1:
            raise RuntimeError(
                f"the server has {server_info.get('total_slots')} slots; start it with -np 1, so "
                "that the slot seamcheck saves is the one that served its request"
            )
        if runner_key is None:
            engine = {**engine, **server_info}
            served = engine
        else:
            served = {**engine.get(runner_key, {}), **server_info}
            engine = {**engine, runner_key: served}
        # A server can run a template other than the model's (--chat-template, or
        # the same option set through the environment). The record says which. It
        # compares template text: a server started with --no-jinja reports the
        # model's template but renders with llama.cpp's built-in chat formats.
        served_sha = served.get("chat_template_sha256")
        engine["chat_template_is_models"] = served_sha == model_info.get("chat_template_sha256")
        loaded = _loaded_template(vocab.chat_template)
        if not engine["chat_template_is_models"] and loaded != vocab.chat_template:
            if served_sha is not None and served_sha == _sha256_text(loaded):
                engine["chat_template_is_models"] = True
                engine["chat_template_note"] = LOADED_TEMPLATE_NOTE
        if require_model_template and not engine["chat_template_is_models"]:
            raise RuntimeError("the server is not using the model's own chat template")
    else:
        if not isinstance(vocab, HfVocab):
            raise TypeError(f"a {backend.name} run reads a Hugging Face snapshot's vocabulary")
        engine_facts = dict(backend.facts())
        mode = _checked_mode(backend, sanitizer_mode, engine_facts)
        engine = _backend_engine(engine, backend, vocab, engine_facts, mode, model_info)

    typed = vocab.special_tokens()
    forbidden = forbidden_strings(select_literals(typed, never_send)[1])
    forbidden += tuple(s for s in never_send if s not in forbidden)
    if media_marker and media_marker not in forbidden:
        forbidden += (media_marker,)
    prober.forbidden = forbidden
    # Spellings the file types as ordinary but the server treats as control
    # tokens. Media-like names are never sent, not even to /tokenize.
    candidates = [
        (i, text)
        for i, text in vocab.special_looking()
        if not is_media_placeholder(text) and not any(bad in text for bad in forbidden)
    ]
    at_load = [
        SpecialToken(i, vocab.tokens[i], CONTROL_AT_LOAD)
        for i in find_load_time_specials(prober, candidates)
    ]
    literals, held_back = select_literals(typed + at_load, never_send)
    prober.special_ids = frozenset(t.id for t in typed + at_load)
    # A large family of numbered spellings goes through the channels as two of
    # its members; every other member is tokenized on the server first. A
    # member any template the server may render writes out goes on its own.
    templates = (*_model_templates(vocab), *served_templates, other_template)
    families, _ = check_families(prober, group_families(literals, templates=templates)[1])
    represented = {m.id for fam in families for m in fam.represented}
    literals = [lit for lit in literals if lit.id is None or lit.id not in represented]

    tokens = tokenizer_table(prober, literals)
    if backend is None:
        check_same_model(tokens)
    else:
        check_same_model(tokens, hint=SNAPSHOT_HINT)
    if start_checks is not None:
        start_checks([lit.text for lit in literals], forbidden)
    results: list[dict[str, Any]] = []
    aborted = None
    live = False
    try:
        # The positive controls first: a sanitizer not at work, or refused, stops the run
        # before any channel.
        prober.check_liveness(channel.endpoint for channel in channels)
        live = True
        for n, channel in enumerate(channels, 1):
            print(f"[i] {n}/{len(channels)} {channel.id}", file=sys.stderr, flush=True)
            results.append(prober.run_channel(channel, literals))
    except Exception as err:
        # Keep what was measured and say why the run stopped.
        where = f"in channel {len(results) + 1}" if live else "before channel 1"
        aborted = f"{type(err).__name__} {where} of {len(channels)}"
        print(f"[-] run stopped: {aborted}: {err}", file=sys.stderr)
        if isinstance(err, ControlDriftError):
            results.append(err.record)  # its probes marked error, as a slot run marks them
    if source_sha256() != LOADED_SOURCE_SHA256:
        # The record could not name the code that made it.
        changed = "seamcheck's source files changed during the run"
        print(f"[-] {changed}: the record is marked aborted", file=sys.stderr)
        aborted = "; ".join(filter(None, (aborted, changed)))
    if backend is None:
        run: dict[str, Any] = {
            "started": started,
            "finished": _now(),
            "base_url": record_url(prober.client.base_url),
            "slot_id": prober.slot_id,
            "generation_limit": prober.generation_limit,
            "load_time_candidates": len(candidates),
        }
        engine["prompt_ids"] = {
            "source": gate.FROM_SLOT_FILE,
            "cross_check": _slot_cross_checks(results),
            "count": REPORTED_COUNT,
        }
    else:
        run = {
            "started": started,
            "finished": _now(),
            "base_url": None if base_url is None else record_url(base_url),
            "slot_id": None,
            "generation_limit": GENERATION_LIMIT[backend.name],
            "load_time_candidates": len(candidates),
        }
        results = [_with_labels(channel) for channel in results]
        _measured_engine(engine, prober, vocab, engine_facts, mode)
    if aborted:
        run["aborted"] = aborted
    return {
        "tool": {
            "name": "seamcheck",
            "version": __version__,
            "source_sha256": LOADED_SOURCE_SHA256,
        },
        "schema": SCHEMA,
        "run": run,
        "engine": engine,
        "model": model_info,
        "literals": [{"text": x.text, "id": x.id, "type": x.type} for x in literals],
        "held_back": [
            {"text": t.text, "id": t.id, "type": t.type, "reason": hold_back_reason(t, never_send)}
            for t in held_back
        ],
        "families": [family_record(fam) for fam in families],
        "tokenizer": tokens,
        "channels": results,
        "summary": overall(results),
        "disclosure": disclosure.initial(results),
    }


def _checked_mode(backend: Backend, mode: str | None, facts: dict[str, Any]) -> str:
    """A backend run's sanitizer mode, refused unless it is one of the engine's
    SANITIZER_MODES, asks for the sanitizer exactly when the backend does (ON_MODES), and is
    the backend's own where its facts name one."""
    modes = SANITIZER_MODES.get(backend.name, ())
    if mode is None or mode not in modes:
        raise ValueError(
            f"a {backend.name} run's sanitizer mode is one of {', '.join(modes)}, not {mode!r}"
        )
    if (mode in ON_MODES) != backend.sanitizer_requested:
        asks = "asks" if backend.sanitizer_requested else "does not ask"
        raise ValueError(f"sanitizer mode {mode}, but the backend {asks} for the sanitizer")
    own = facts.get("sanitizer_mode", mode)
    if own != mode:
        raise ValueError(f"sanitizer mode {mode}, but the backend runs in mode {own}")
    return mode


def _backend_engine(
    engine: dict[str, Any],
    backend: Backend,
    vocab: HfVocab,
    facts: dict[str, Any],
    mode: str,
    model_info: dict[str, Any],
) -> dict[str, Any]:
    """A backend run's engine block before the run; refuse a run set up wrong.

    Serve's mode default is refused for a tokenizer that turns the sanitizer on
    by default, and so is every render server run, which would leave it off. A
    snapshot with a tool_use template is refused, and so is serve or the render
    server on one that gives it a processor, as its model block names them; the
    render server runs off only with the string content format. The engine must
    hold the snapshot's chat template and added tokens, as its facts name them.
    """
    if mode == SANITIZER_DEFAULT and facts.get("sanitize_default") is True:
        raise ValueError(DEFAULT_ON_REFUSAL)
    if backend.name == VLLM_RENDER and facts.get("sanitize_default") is True:
        raise ValueError(RENDER_DEFAULT_ON_REFUSAL)
    if TOOL_USE_TEMPLATE in vocab.metadata:
        raise RuntimeError(TOOL_USE_REFUSAL)
    files = model_info.get("snapshot_files") or {}
    processor = model_info.get("processor_class") is not None or any(
        name in files for name in hf_lab.PROCESSOR_FILES
    )
    if processor and backend.name in PROCESSOR_REFUSALS:
        raise RuntimeError(PROCESSOR_REFUSALS[backend.name])
    content_format = facts.get("content_format")
    if backend.name == VLLM_RENDER and mode == OFF and content_format != STRING:
        raise RuntimeError(
            f"the render server detected the chat template's content format as "
            f"{content_format!r}: {RENDER_FORMAT_REFUSAL}"
        )
    if facts.get("template_sha256") != _sha256_text(vocab.chat_template):
        raise RuntimeError(f"the engine's chat template is not the snapshot's: {SNAPSHOT_HINT}")
    _check_added_tokens(vocab, facts.get("added_tokens"))
    return {
        **engine,
        "libraries": engine.get("libraries"),
        "mode": f"sanitizer:{mode}",
        "tokenizer_class": facts.get("tokenizer_class"),
        "chat_template_sha256": facts.get("template_sha256"),
        "chat_template_is_models": True,
    }


def _check_added_tokens(vocab: HfVocab, reported: object) -> None:
    """The engine's added tokens must be the snapshot's: the same IDs, spellings and special
    flags. A token the engine adds at load, which the snapshot's files do not list, stops the
    run too: its ID would be judged as any other."""
    ours = {(t.id, t.text, t.type == SPECIAL) for t in vocab.special_tokens()}
    theirs: set[tuple[int, str, bool]] = set()
    malformed = not isinstance(reported, list)
    for token in reported if isinstance(reported, list) else []:
        token_id = token.get("id") if isinstance(token, dict) else None
        text = token.get("content") if isinstance(token, dict) else None
        if not isinstance(token_id, int) or isinstance(token_id, bool) or not isinstance(text, str):
            malformed = True
            continue
        theirs.add((token_id, text, token.get("special") is True))
    differ = sorted(ours ^ theirs)
    if malformed or differ:
        where = f", first at {differ[0][1]} (ID {differ[0][0]})" if differ else ""
        raise ModelMismatchError(
            f"the engine's added tokens are not the snapshot's{where}: {SNAPSHOT_HINT}"
        )


def _measured_engine(
    engine: dict[str, Any],
    prober: Prober,
    vocab: Vocab | HfVocab,
    facts: dict[str, Any],
    mode: str,
) -> None:
    """Add what a backend run measured to its engine block: prompt_ids and sanitizer.

    The sanitizer's default is the tokenizer's, from its tokenizer_config.json
    or, where that does not set it, from transformers itself. A render server
    run's sanitizer block also names how the run asked for the sanitizer
    (switch, RENDER_SWITCH) and whether the engine refused it: refused is true
    where there were positive controls and every one came back rejected.
    """
    backend = prober.backend
    if backend is None:
        raise RuntimeError("a slot run measures no sanitizer")
    measured = prober.facts()
    source = PROMPT_SOURCE[backend.name]
    engine["prompt_ids"] = {
        "source": source,
        "cross_check": measured["cross_check"],
        "count": None if source in UNCOUNTED_SOURCES else REPORTED_COUNT,
    }
    config_sets = vocab.metadata.get("sanitize_control_tokens") is not None
    liveness = measured["sanitizer"]["liveness"]
    render = backend.name == VLLM_RENDER
    sanitizer: dict[str, Any] = {"requested": measured["sanitizer"]["requested"]}
    if render:
        sanitizer["switch"] = RENDER_SWITCH[mode]
    sanitizer.update(
        tokenizer_default=facts.get("sanitize_default"),
        default_source="tokenizer_config.json" if config_sets else "transformers",
        chat_control_tokens=facts.get("chat_control_tokens"),
        control_set=facts.get("control_set"),
        marks_kwargs=facts.get("marks_kwargs"),
        liveness=liveness,
    )
    if render:
        sanitizer["refused"] = bool(liveness) and all(
            result["verdict"] == REJECTED for result in liveness.values()
        )
    engine["sanitizer"] = sanitizer


def _with_labels(channel: dict[str, Any]) -> dict[str, Any]:
    """A backend run's channel record with its label counts, after its raw_prompt flag."""
    counted = Counter(probe.get("label") for probe in channel["probes"])
    out: dict[str, Any] = {}
    for key, value in channel.items():
        out[key] = value
        if key == "raw_prompt":
            out["labels"] = {name: counted[name] for name in LABELS}
    return out


def _slot_cross_checks(channels: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Per endpoint, the cross-check of a slot run: the request rendered and tokenized again.

    Only templated chat channels have it, and each observation keeps its result.
    """
    out: dict[str, list[str]] = {}
    for channel in channels:
        if any("cross_check" in entry for entry in (channel["control"], *channel["probes"])):
            out.setdefault(channel["endpoint"], [APPLY_TEMPLATE])
    return out


def _write(result: dict[str, Any], out: Path | None) -> None:
    """Write a record to `out`, or to stdout without one.

    A record that may not be committed is not written into a git work tree
    (disclosure.guard_write raises DisclosureError), and one too large for the
    commit hook is written with a warning.
    """
    text = _dump(result) + "\n"
    size = len(text.encode("utf-8"))
    if size > RECORD_LIMIT_KIB * 1024:
        print(
            f"[!] the record is {math.ceil(size / 1024)} KiB, over the {RECORD_LIMIT_KIB} KiB "
            "a commit takes: split the run into several records with --channels",
            file=sys.stderr,
        )
    if out is None:
        sys.stdout.write(text)
        return
    disclosure.guard_write(result, out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    held = _held_state(result)
    note = f" (disclosure {held}, not public)" if held else ""
    print(f"[+] wrote {out}{note}", file=sys.stderr)


def _held_state(record: object) -> str | None:
    """The record's disclosure state when it is embargoed or reported: not public yet."""
    block = record.get("disclosure") if isinstance(record, dict) else None
    state = block.get("state") if isinstance(block, dict) else None
    return state if state in (disclosure.EMBARGOED, disclosure.REPORTED) else None


def _held_banner(path: str, record: object) -> None:
    """gate's banner on stderr for a record not public yet; nothing for any other."""
    state = _held_state(record)
    if state is not None:
        print(f"[!] {gate._banner(gate.safe(path), state)}", file=sys.stderr)


def cmd_vocab(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.is_dir():
        return _hf_vocab(path)
    vocab = read_vocab(path)
    literals, held_back = select_literals(vocab.special_tokens())
    probed, families = group_families(literals, templates=_model_templates(vocab))
    represented = sum(len(fam.represented) for fam in families)
    print(
        f"{len(vocab.tokens)} tokens; {len(probed) - 1} special literals sent, "
        f"{len(held_back)} held back"
        + (
            f"; {represented} more are judged through two members of their family"
            if represented
            else ""
        )
    )
    for lit in probed:
        tag = "" if lit.id is not None else "  (negative control, in no vocabulary)"
        print(f"  send  {lit.id if lit.id is not None else '-':>7}  {lit.type:<16} {lit.text}{tag}")
    for fam in families:
        first, last = fam.probed
        print(
            f"  family  {fam.type:<16} {fam.pattern}: {len(fam.members)} members, sent as "
            f"{first.text} ({first.id}) and {last.text} ({last.id})"
        )
    for tok in held_back:
        print(f"  hold  {tok.id:>7}  {tok.type:<16} {tok.text}  ({hold_back_reason(tok)})")
    print(
        f"{len(vocab.special_looking())} more tokens are spelled like special tokens; a probe "
        "run asks the server which of them it treats as control tokens."
    )
    return 0


def _hf_flags(vocab: HfVocab, text: str | None) -> str:
    """Whether the default chat template's text holds the spelling, and tokenizer.json's base
    vocabulary has it as a key, as two columns."""
    in_template = text is not None and vocab.in_template(text)
    in_base = text is not None and vocab.in_base_vocab(text)
    return f"{'in-template' if in_template else '-':<11}  {'in-base-vocab' if in_base else '-':<13}"


def _hf_vocab(folder: Path) -> int:
    """cmd_vocab for a Hugging Face snapshot folder: its added tokens, with two more columns."""
    try:
        vocab = read_hf_vocab(folder)
    except HfVocabError as err:
        print(f"[-] {gate.safe(str(folder))}: {err}", file=sys.stderr)
        return 2
    literals, held_back = select_literals(vocab.special_tokens())
    probed, families = group_families(literals, templates=_model_templates(vocab))
    represented = sum(len(fam.represented) for fam in families)
    print(
        f"{len(vocab.tokens)} tokens, {len(vocab.added)} of them added; {len(probed) - 1} "
        f"special literals sent, {len(held_back)} held back"
        + (
            f"; {represented} more are judged through two members of their family"
            if represented
            else ""
        )
    )
    for lit in probed:
        tag = "" if lit.id is not None else "  (negative control, in no vocabulary)"
        number = lit.id if lit.id is not None else "-"
        flags = _hf_flags(vocab, lit.text if lit.id is not None else None)
        print(f"  send  {number:>7}  {lit.type:<16} {flags}  {lit.text}{tag}")
    for fam in families:
        first, last = fam.probed
        print(
            f"  family  {fam.type:<16} {fam.pattern}: {len(fam.members)} members, sent as "
            f"{first.text} ({first.id}) and {last.text} ({last.id})"
        )
    for tok in held_back:
        flags = _hf_flags(vocab, tok.text)
        print(f"  hold  {tok.id:>7}  {tok.type:<16} {flags}  {tok.text}  ({hold_back_reason(tok)})")
    sanitize = vocab.metadata.get("sanitize_control_tokens")
    control = vocab.metadata.get("chat_control_tokens")
    default = "not set, so off" if sanitize is None else ("true" if sanitize else "false")
    listed = "not set" if not isinstance(control, list) else f"{len(control)} listed"
    print(
        f"tokenizer_config.json: sanitize_control_tokens {default}; chat_control_tokens "
        f"{listed}. A run asks the engine for its control set."
    )
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    client = Client(args.url, allow_remote=args.allow_remote, api_key=api_key)
    vocab = read_vocab(args.gguf)
    prober = Prober(
        client,
        Path(args.slot_dir),
        prompts_dir=Path(args.prompts_dir) if args.prompts_dir else None,
        slot_id=args.slot_id,
        generation_limit=args.generation_limit,
    )
    engine = {"name": "llama.cpp llama-server", "started_by": "user"}
    result = run_probe(prober, vocab, _model_info(vocab, Path(args.gguf)), engine, args.channels)
    _write(result, Path(args.out) if args.out else None)
    # Without --out the record itself goes to stdout, so the table goes beside it.
    print(table(result), file=sys.stdout if args.out else sys.stderr)
    return 0


def cmd_lab(args: argparse.Namespace) -> int:
    # Absolute paths: the server runs with the work directory as its cwd.
    exe, model, work = (Path(p).resolve() for p in (args.server, args.model, args.work_dir))
    vocab = read_vocab(model)
    chat_input_special = not args.no_chat_input_special
    engine: dict[str, Any] = {
        "name": "llama.cpp llama-server",
        "started_by": "seamcheck lab",
        "version": lab.engine_version(exe),
    }
    if not chat_input_special:
        engine["mode"] = lab.NO_CHAT_INPUT_SPECIAL_MODE
    server = lab.start(
        exe,
        model,
        work,
        port=args.port,
        ctx=args.ctx,
        threads=args.threads,
        chat_input_special=chat_input_special,
    )
    try:
        engine["args"] = server.args_redacted
        prober = Prober(
            Client(server.base_url),
            server.slot_dir,
            prompts_dir=server.prompts_dir,
            generation_limit=args.generation_limit,
            # The server tokenizes the text it marks as input apart from its template's
            # text; /apply-template cannot show that, so the render check would differ by
            # construction wherever the server keeps a spelling as text or tokens would
            # merge across that edge.
            render_check=chat_input_special,
        )
        result = run_probe(
            prober,
            vocab,
            _model_info(vocab, model),
            engine,
            args.channels,
            require_model_template=True,
        )
    finally:
        lab.stop(server)
    _write(result, Path(args.out) if args.out else None)
    # Without --out the record itself goes to stdout, so the table goes beside it.
    print(table(result), file=sys.stdout if args.out else sys.stderr)
    return 0


# Recorded for a go-template run, where the GGUF's template renders nothing.
GO_TEMPLATE_NOTE = (
    "go-template mode: Ollama renders every chat-style prompt with the model's Go template "
    "(raw and caller-template /api/generate requests excepted) and posts it to the runner, "
    "which runs without Jinja (a chatml placeholder); the GGUF's own chat template is not "
    "used, by design"
)


def cmd_ollama_lab(args: argparse.Namespace) -> int:
    if (args.mode == ollama_lab.GO_TEMPLATE) != (args.template is not None):
        print("[-] --template goes with --mode go-template, and only there", file=sys.stderr)
        return 2
    if args.no_chat_input_special and args.mode != ollama_lab.NATIVE:
        print(f"[-] {ollama_lab.NATIVE_ONLY_REFUSAL}", file=sys.stderr)
        return 2
    chat_input_special = not args.no_chat_input_special
    # Absolute paths: the server runs with a folder of the work directory as its cwd.
    exe, model, work = (Path(p).resolve() for p in (args.ollama, args.model, args.work_dir))
    template = Path(args.template).resolve() if args.template else None
    vocab = read_vocab(model)
    # Ollama renders the template file into every prompt it sends the runner, so
    # the file may not hold the model's media spellings either.
    held = forbidden_strings(select_literals(vocab.special_tokens(), OLLAMA_NEVER_SEND)[1])
    server = ollama_lab.start(
        exe,
        model,
        work,
        args.mode,
        template_file=template,
        port=args.port,
        ctx=args.ctx,
        forbidden=held,
        chat_input_special=chat_input_special,
    )
    try:
        starts = server.watch.starts  # runner starts before the first probe
        prober = Prober(
            Client(server.base_url),
            server.slot_dir,
            generation_limit=1,
            engine=OLLAMA,
            model=server.model_name,
            runner=server.watch.client,
            # The runner tokenizes the text it marks as input apart from its template's
            # text; _debug_render_only returns the prompt as one flat string, so the
            # render check would differ by construction wherever the runner keeps a
            # spelling as text or tokens would merge across that edge.
            render_check=chat_input_special,
        )
        result = run_probe(
            prober,
            vocab,
            _model_info(vocab, model),
            ollama_lab.engine_record(server),
            args.channels,
            require_model_template=args.mode == ollama_lab.NATIVE,
            channel_table=OLLAMA_CHANNELS,
            runner_key="runner",
            never_send=OLLAMA_NEVER_SEND,
            # The Go template's text as start() checked it and gave it to Ollama.
            other_template=server.model.template_text if server.model is not None else None,
        )
        engine = result["engine"]
        ollama_lab.update_runner_record(engine, server)
        if server.watch.starts != starts:
            # A runner that crashed or ran out of memory makes Ollama answer HTTP
            # 500, which reads as the endpoint refusing the probe, and start a new
            # runner on the next request, after which the run goes on unharmed.
            restarted = (
                f"Ollama started {server.watch.starts - starts} new runner(s) during the run"
            )
            print(f"[-] {restarted}: the record is marked aborted", file=sys.stderr)
            run = result["run"]
            run["aborted"] = "; ".join(filter(None, (run.get("aborted"), restarted)))
        if args.mode == ollama_lab.GO_TEMPLATE:
            engine["chat_template_is_models"] = False
            engine["chat_template_note"] = GO_TEMPLATE_NOTE
        # Ollama's error messages can name files in the work directory.
        result = ollama_lab.scrub(result, ollama_lab.path_roots(server))
    finally:
        ollama_lab.stop(server)
    _write(result, Path(args.out) if args.out else None)
    # Without --out the record itself goes to stdout, so the table goes beside it.
    print(table(result), file=sys.stdout if args.out else sys.stderr)
    return 0


def cmd_transformers_lab(args: argparse.Namespace) -> int:
    return _hf_lab(args, serve=False)


def cmd_serve_lab(args: argparse.Namespace) -> int:
    return _hf_lab(args, serve=True)


def _hf_lab(args: argparse.Namespace, *, serve: bool) -> int:
    """Run a transformers lab; hf_lab writes the record to --out, the table goes to stdout,
    and the banner of a record not public yet to stderr after it."""
    python, snapshot, out = Path(args.python), Path(args.snapshot), Path(args.out)
    lock = Path(args.lock) if args.lock else None
    work = Path(args.work)
    try:
        if serve:
            result = hf_lab.run_serve(
                python,
                snapshot,
                args.repo,
                args.revision,
                args.sanitizer,
                out,
                channels=args.channels,
                lock=lock,
                work=work,
                port=args.port,
            )
        else:
            result = hf_lab.run_library(
                python,
                snapshot,
                args.repo,
                args.revision,
                args.sanitizer,
                out,
                channels=args.channels,
                lock=lock,
                work=work,
            )
    except hf_lab.ERRORS as err:
        print(f"[-] {err}", file=sys.stderr)
        return 2
    print(table(result))
    _held_banner(str(out), result)
    return 0


def cmd_vllm_lab(args: argparse.Namespace) -> int:
    """Run vLLM's render server lab; the record goes to --out, the table to stdout, and the
    banner of a record not public yet to stderr after it.

    The lab is the module vllm_lab's, loaded when the command runs: its run(snapshot, venv,
    lab, repo, revision, mode, out, *, channels, lock, work) makes the record, writes it to
    `out` and returns it, and its ERRORS are the failures said in one line, as hf_lab's are.
    """
    vllm_lab = importlib.import_module("seamcheck.vllm_lab")
    out = Path(args.out)
    # --channels takes ids space- or comma-separated, each value a list.
    channels = [i for ids in args.channels for i in ids] if args.channels else None
    try:
        result = vllm_lab.run(
            Path(args.snapshot),
            Path(args.venv),
            Path(args.lab),
            args.repo,
            args.revision,
            args.sanitizer,
            out,
            channels=channels,
            lock=Path(args.lock) if args.lock else None,
            work=Path(args.work),
        )
    except vllm_lab.ERRORS as err:
        print(f"[-] {err}", file=sys.stderr)
        return 2
    print(table(result))
    _held_banner(str(out), result)
    return 0


def summary_labels(results: list[dict[str, Any]], paths: list[str]) -> list[str]:
    """Column names for compare(): each record's own label, unless two are the same.

    Then every column is named by its file, without the extension where that
    keeps the names apart.
    """
    labels = [record_label(r) for r in results]
    if len(set(labels)) == len(labels):
        return labels
    stems = [Path(p).stem for p in paths]
    return stems if len(set(stems)) == len(stems) else list(paths)


def cmd_summary(args: argparse.Namespace) -> int:
    results = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.results]
    if len(results) == 1:
        print(table(results[0], markdown=args.markdown))
    else:
        labels = summary_labels(results, args.results)
        print(compare(results, labels=labels, markdown=args.markdown))
    for path, result in zip(args.results, results, strict=True):
        _held_banner(path, result)
    return 0


def cmd_disclose(args: argparse.Namespace) -> int:
    """Move a record's disclosure on, by hand: to reported on a date, or to public.

    The record is rewritten in place, as seamcheck writes records. Inside a git
    work tree only a record that may then be committed is rewritten.
    """
    path = Path(args.record)
    try:
        _, record = gate.load_record(path)
        if args.reported is not None:
            moved = disclosure.mark_reported(record, args.reported)
        else:
            moved = disclosure.mark_public(record, args.public)
        disclosure.guard_write(moved, path)
    except (gate.RecordError, disclosure.DisclosureError) as err:
        print(f"[-] {gate.safe(args.record)}: {err}", file=sys.stderr)
        return 2
    try:
        _replace(path, _dump(moved) + "\n")
    except OSError as err:
        reason = err.strerror or type(err).__name__
        print(f"[-] could not rewrite {gate.safe(args.record)}: {reason}", file=sys.stderr)
        return 2
    state = moved["disclosure"]["state"]
    print(f"[+] {gate.safe(args.record)}: disclosure {state}", file=sys.stderr)
    return 0


def _replace(path: Path, text: str) -> None:
    """Write `text` over the file at `path` in one step: a reader sees the old file or the new."""
    part = path.with_name(path.name + ".part")
    try:
        part.write_text(text, encoding="utf-8", newline="\n")
        os.replace(part, path)
    finally:
        if os.path.lexists(part):
            part.unlink()


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:  # one of them does not exist
        return False


def _clear(path: Path) -> str | None:
    """Remove a file at `path`, if there is one; why that failed, or None."""
    try:
        # os.path.isfile is False on any stat error; Path.is_file raises some
        # before Python 3.14. A path that cannot be written fails at the write.
        if os.path.isfile(path):
            path.unlink()
    except OSError as err:
        return err.strerror or type(err).__name__
    return None


def cmd_check(args: argparse.Namespace) -> int:
    """Exit 0 clean, 1 findings, 2 could not judge; a crash is 2 as well.

    Python exits 1 on an uncaught exception, which a CI job would read as a finding.
    """
    try:
        return _check(args)
    except Exception:
        print("[-] check stopped on an unexpected error; the check is incomplete", file=sys.stderr)
        traceback.print_exc()
        return gate.EXIT_CODES[gate.INCOMPLETE]


def _check(args: argparse.Namespace) -> int:
    allow = frozenset(args.allow or ())
    if args.sarif and any(_same_file(Path(args.sarif), Path(path)) for path in args.records):
        print(
            f"[-] the --sarif file is one of the records: {gate.safe(args.sarif)}", file=sys.stderr
        )
        return gate.EXIT_CODES[gate.INCOMPLETE]
    # A SARIF file an earlier check left there must not pass for this one's.
    if args.sarif and (reason := _clear(Path(args.sarif))) is not None:
        print(f"[-] could not remove the old {gate.safe(args.sarif)}: {reason}", file=sys.stderr)
        return gate.EXIT_CODES[gate.INCOMPLETE]
    evaluations: list[gate.Evaluation] = []
    texts: list[str] = []
    for path in args.records:
        try:
            text, record = gate.load_record(Path(path))
            evaluation = gate.evaluate(record, path, allow)
        except gate.RecordError as err:
            print(f"[-] {gate.safe(path)}: {err}", file=sys.stderr)
            continue
        evaluations.append(evaluation)
        texts.append(text)
    if len(evaluations) < len(args.records):
        return gate.EXIT_CODES[gate.INCOMPLETE]
    outcome = gate.overall_outcome(evaluations)
    held = [evaluation for evaluation in evaluations if evaluation.embargoed]
    if args.sarif:
        if held and not args.allow_embargoed:
            # An upload can make its alerts public; the record says it is not yet.
            names = ", ".join(gate.safe(evaluation.path) for evaluation in held)
            print(
                f"[!] no SARIF written: {names} not public yet (disclosure embargoed or "
                "reported), and a SARIF upload can be public; --allow-embargoed writes it anyway",
                file=sys.stderr,
            )
            if outcome == gate.CLEAN:
                outcome = gate.INCOMPLETE
        elif not all(evaluation.complete for evaluation in evaluations):
            # Code scanning closes every alert an upload does not repeat.
            print(
                "[!] no SARIF written: the check is incomplete, and a partial upload would close "
                "the code scanning alerts of every channel it did not judge",
                file=sys.stderr,
            )
        elif not _write_sarif(args.sarif, evaluations, texts) and outcome == gate.CLEAN:
            # Without its SARIF file a clean check is incomplete; a finding still stands.
            outcome = gate.INCOMPLETE
    # Printed last, so that the result line says the exit code the check returns.
    render = gate.render_markdown if args.markdown else gate.render_text
    print(render(evaluations, outcome))
    return gate.EXIT_CODES[outcome]


def _write_sarif(path: str, evaluations: list[gate.Evaluation], texts: list[str]) -> bool:
    """Write the SARIF file of a complete check; False, said on stderr, when that fails."""
    root = Path.cwd()
    for evaluation in evaluations:
        if not inside(evaluation.path, root):
            print(
                f"[!] {gate.safe(evaluation.path)} is outside the working directory: the SARIF "
                "file names it by its file name alone, and code scanning looks for that in the "
                "checkout",
                file=sys.stderr,
            )
    out = Path(path)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(build_sarif(evaluations, texts, root), indent=2, ensure_ascii=False)
        out.write_text(text + "\n", encoding="utf-8", newline="\n")
    except OSError as err:
        reason = err.strerror or type(err).__name__
        print(f"[-] could not write {gate.safe(path)}: {reason}", file=sys.stderr)
        _clear(out)  # what a failed write left there is not a SARIF file
        return False
    print(f"[+] wrote {gate.safe(path)}", file=sys.stderr)
    return True


def _channel_ids(value: str, known: tuple[str, ...]) -> list[str]:
    ids = [v.strip() for v in value.split(",") if v.strip()]
    if not ids:
        raise argparse.ArgumentTypeError("no channel ids given")
    unknown = sorted(set(ids) - set(known))
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown channel(s): {', '.join(unknown)}")
    return ids


def _channels_arg(value: str) -> list[str]:
    return _channel_ids(value, CHANNEL_IDS)


def _ollama_channels_arg(value: str) -> list[str]:
    return _channel_ids(value, OLLAMA_CHANNEL_IDS)


def _library_channels_arg(value: str) -> list[str]:
    return _channel_ids(value, LIBRARY_CHANNEL_IDS)


def _serve_channels_arg(value: str) -> list[str]:
    return _channel_ids(value, SERVE_CHANNEL_IDS)


def _render_channels_arg(value: str) -> list[str]:
    return _channel_ids(value, RENDER_CHANNEL_IDS)


def _repo_arg(value: str) -> str:
    try:
        return hf_lab.check_repo(value)
    except hf_lab.LabError as err:
        raise argparse.ArgumentTypeError(str(err)) from None


def _revision_arg(value: str) -> str:
    try:
        return hf_lab.check_revision(value)
    except hf_lab.LabError as err:
        raise argparse.ArgumentTypeError(str(err)) from None


def _port_arg(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a port number: {value!r}") from None
    if not 0 < port < 65536:
        raise argparse.ArgumentTypeError(f"port {port} is out of range")
    return port


def _allow_arg(value: str) -> list[str]:
    return _channel_ids(value, ALLOWED_IDS)


def _hf_lab_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    name: str,
    engine: str,
    help_text: str,
) -> argparse.ArgumentParser:
    """A transformers lab command with the arguments both share."""
    p = sub.add_parser(name, help=help_text)
    p.add_argument(
        "--python",
        required=True,
        help="the lab venv's python.exe, with transformers and a CPU-only torch",
    )
    p.add_argument("--snapshot", required=True, help="the model's Hugging Face snapshot folder")
    p.add_argument(
        "--repo", required=True, type=_repo_arg, help="the snapshot's repo id, owner/name"
    )
    p.add_argument(
        "--revision",
        required=True,
        type=_revision_arg,
        help="the snapshot's commit, 40 hex digits",
    )
    p.add_argument(
        "--sanitizer",
        required=True,
        choices=SANITIZER_MODES[engine],
        help="sanitize_control_tokens for the run",
    )
    p.add_argument(
        "--out",
        required=True,
        help="write the JSON record here; one that may not be committed is not written into "
        "a git work tree, and stays in the run folder",
    )
    p.add_argument("--lock", help="the lab venv's hash lock file; its SHA-256 goes into the record")
    p.add_argument(
        "--work",
        required=True,
        help="run folder, new or empty, in the lab's work folder outside any git work tree: "
        "it keeps the capture, the logs and a record that may not be committed",
    )
    return p


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="seamcheck",
        description="Check, by token ID, whether text in a chat request reaches your own LLM "
        "server as its control tokens.",
    )
    parser.add_argument("--version", action="version", version=f"seamcheck {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "vocab",
        help="list a model's special tokens and which are sent: a GGUF file, or the folder of "
        "a Hugging Face snapshot",
    )
    p.add_argument("path", help="the model's .gguf file, or a Hugging Face snapshot folder")
    p.set_defaults(func=cmd_vocab)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--channels", type=_channels_arg, help="comma-separated channel ids")
    common.add_argument("--out", help="write the JSON record here (default: stdout)")
    common.add_argument(
        "--generation-limit",
        type=int,
        choices=(0, 1),
        default=0,
        help="max tokens per request: 0 or 1. llama-server samples one token either way and "
        "never writes it to the slot; more would mix generated tokens into the prompt list",
    )

    p = sub.add_parser("probe", parents=[common], help="probe a llama-server you started")
    p.add_argument(
        "--url",
        default="http://127.0.0.1:9931",
        help="server base URL (default: llama-server's own default address)",
    )
    p.add_argument("--gguf", required=True, help="the .gguf file the server loaded")
    p.add_argument("--slot-dir", required=True, help="the server's --slot-save-path")
    p.add_argument("--prompts-dir", help="the server's --log-prompts-dir, if set")
    p.add_argument("--slot-id", type=int, default=0)
    p.add_argument("--api-key-env", help="environment variable holding the server's API key")
    p.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow a non-loopback server URL (only for a server you own)",
    )
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser(
        "lab", parents=[common], help="start a llama-server on 127.0.0.1, probe it, stop it"
    )
    p.add_argument("--server", required=True, help="path to llama-server(.exe)")
    p.add_argument("--model", required=True, help="path to the .gguf model")
    p.add_argument("--work-dir", required=True, help="scratch directory for slots, logs")
    p.add_argument("--port", type=int, default=9931)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--threads", type=int)
    p.add_argument(
        "--no-chat-input-special",
        action="store_true",
        help="start llama-server with --no-chat-input-special, which marks the string values "
        "of chat requests as input and tokenizes what keeps that mark through the template "
        "with special-token parsing off (experimental upstream; object keys are not marked, "
        "and user-defined tokens still match; a build without the option refuses to start); "
        "the record's engine mode says so, and the render cross-check is skipped",
    )
    p.set_defaults(func=cmd_lab)

    p = sub.add_parser(
        "ollama-lab",
        help="start Ollama on 127.0.0.1 with a CPU-only runner, probe it, stop it (Windows only)",
    )
    p.add_argument(
        "--ollama",
        required=True,
        help="path to ollama.exe of Ollama's Windows release, with lib/ollama beside it",
    )
    p.add_argument("--model", required=True, help="path to the .gguf model")
    p.add_argument(
        "--work-dir",
        required=True,
        help="scratch directory: Ollama's home, models, slots and logs",
    )
    p.add_argument(
        "--mode",
        choices=ollama_lab.MODES,
        default=ollama_lab.NATIVE,
        help="native: llama.cpp renders the GGUF's template; go-template: Ollama renders "
        "--template (default: native)",
    )
    p.add_argument("--template", help="the Go template file, for --mode go-template")
    p.add_argument(
        "--no-chat-input-special",
        action="store_true",
        help="native mode only: add LLAMA_ARG_CHAT_INPUT_SPECIAL=0 to Ollama's environment, "
        "which Ollama passes on to its runner, a llama-server that reads it as "
        "--no-chat-input-special: it marks the string values of chat requests as input and "
        "tokenizes what keeps that mark through the template with special-token parsing off "
        "(experimental upstream; object keys are not marked, user-defined tokens still match, "
        "and /api/generate and /v1/completions are not covered: Ollama posts their prompts to "
        "the runner's /completion); the run stops unless the runner logs the option's warning; "
        "the record's engine mode is 'native no-chat-input-special', and the render cross-check "
        "is skipped",
    )
    p.add_argument("--port", type=int, default=ollama_lab.DEFAULT_PORT)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument(
        "--channels", type=_ollama_channels_arg, help="comma-separated Ollama channel ids"
    )
    p.add_argument("--out", help="write the JSON record here (default: stdout)")
    p.set_defaults(func=cmd_ollama_lab)

    p = _hf_lab_parser(
        sub,
        "transformers-lab",
        TRANSFORMERS,
        "probe transformers' apply_chat_template through the lab venv's Python on a Hugging "
        "Face snapshot, CPU only and offline (Windows only)",
    )
    p.add_argument(
        "--channels", type=_library_channels_arg, help="comma-separated library channel ids"
    )
    p.set_defaults(func=cmd_transformers_lab)

    p = _hf_lab_parser(
        sub,
        "serve-lab",
        TRANSFORMERS_SERVE,
        "start `transformers serve` from the lab venv on 127.0.0.1, CPU only and offline, "
        "probe it, stop it (Windows only)",
    )
    p.add_argument("--channels", type=_serve_channels_arg, help="comma-separated serve channel ids")
    p.add_argument("--port", type=_port_arg, default=hf_lab.DEFAULT_PORT)
    p.set_defaults(func=cmd_serve_lab)

    p = sub.add_parser(
        "vllm-lab",
        help="start vLLM's render server in the lab's WSL distro on 127.0.0.1, CPU only and "
        "offline, with the transformers lab venv's helper beside it on Windows, probe it, stop "
        "it (Windows only)",
    )
    p.add_argument("--snapshot", required=True, help="the model's Hugging Face snapshot folder")
    p.add_argument(
        "--venv",
        required=True,
        help="the transformers lab venv, whose Python runs the helper: the replay check's "
        "renders, the tokenizer and the snapshot's facts",
    )
    p.add_argument(
        "--lab",
        required=True,
        help="the lab's lab.json: its WSL distro, the paths inside it and the hashes it was "
        "built with",
    )
    p.add_argument(
        "--repo", required=True, type=_repo_arg, help="the snapshot's repo id, owner/name"
    )
    p.add_argument(
        "--revision",
        required=True,
        type=_revision_arg,
        help="the snapshot's commit, 40 hex digits",
    )
    p.add_argument(
        "--sanitizer",
        required=True,
        choices=SANITIZER_MODES[VLLM_RENDER],
        help="sanitize_control_tokens for the run: off; request, asked for by each chat request "
        "(chat completions, Responses and Messages); server, set by the server's "
        "--default-chat-template-kwargs",
    )
    p.add_argument(
        "--channels",
        nargs="+",
        type=_render_channels_arg,
        help="render channel ids, space- or comma-separated",
    )
    p.add_argument(
        "--out",
        required=True,
        help="write the JSON record here; one that may not be committed is not written into "
        "a git work tree, and stays in the run folder",
    )
    p.add_argument(
        "--lock",
        help="the transformers lab venv's hash lock file; its SHA-256 goes into the record",
    )
    p.add_argument(
        "--work",
        required=True,
        help="run folder on Windows, new or empty, in the lab's work folder outside any git "
        "work tree: it keeps the helper's folders, the logs and a record that may not be "
        "committed",
    )
    p.set_defaults(func=cmd_vllm_lab)

    p = sub.add_parser(
        "summary",
        help="print the table for a saved JSON record, or compare several side by side",
    )
    p.add_argument("results", nargs="+", help="one or more JSON records")
    p.add_argument("--markdown", action="store_true")
    p.set_defaults(func=cmd_summary)

    p = sub.add_parser(
        "check", help="judge saved records for CI: exit 0 clean, 1 findings, 2 could not judge"
    )
    p.add_argument("records", nargs="+", help="one or more JSON records")
    p.add_argument(
        "--allow",
        type=_allow_arg,
        help="comma-separated channel ids whose findings do not fail the check",
    )
    p.add_argument("--sarif", help="write SARIF 2.1.0 for GitHub code scanning to this file")
    p.add_argument(
        "--allow-embargoed",
        action="store_true",
        help="write the SARIF file even for records not public yet (disclosure embargoed or "
        "reported); an upload can make their alerts public",
    )
    p.add_argument("--markdown", action="store_true", help="print Markdown for a job summary")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser(
        "disclose",
        help="move a record's disclosure on by hand: to reported on a date, or to public",
    )
    p.add_argument("record", help="the JSON record, rewritten in place")
    step = p.add_mutually_exclusive_group(required=True)
    step.add_argument(
        "--reported",
        metavar="YYYY-MM-DD",
        help="the date the behaviour was reported to the engine's maintainers",
    )
    step.add_argument(
        "--public",
        metavar="URL",
        action="append",
        help="an https URL of the public issue, advisory or documentation that covers the "
        "behaviour; repeat it for several",
    )
    p.set_defaults(func=cmd_disclose)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Special-token spellings are often outside the console's code page
    # (DeepSeek's use U+FF5C); a record written to stdout must not fail on them.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        result: int = args.func(args)
    except disclosure.DisclosureError as err:
        # The writer refused a record that may not be committed into a git work tree.
        print(f"[-] {err}", file=sys.stderr)
        return 2
    return result
