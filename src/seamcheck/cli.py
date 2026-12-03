"""Command line: list a model's special tokens, probe a server, or run the lab."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__, lab
from .channels import CHANNEL_IDS, select
from .client import Client, is_loopback_host
from .gguf import SpecialToken, Vocab, read_vocab
from .markers import (
    CONTROL_AT_LOAD,
    forbidden_strings,
    hold_back_reason,
    is_media_placeholder,
    select_literals,
)
from .probe import Prober, check_same_model, find_load_time_specials, tokenizer_table
from .report import overall, table

SCHEMA = 1


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _sha256_text(text: str | None) -> str | None:
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text is not None else None


def source_sha256() -> str:
    """SHA-256 over this package's Python sources, naming the exact code a record came from.

    Line endings are normalised to LF, so a Windows checkout hashes the same.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _dump(value: Any, indent: int = 0) -> str:
    """JSON with one key per line and lists of numbers or strings kept on one line."""
    pad = "  " * indent
    inner = "  " * (indent + 1)
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [f"{inner}{json.dumps(k)}: {_dump(v, indent + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list):
        if all(not isinstance(v, (dict, list)) for v in value):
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


def _server_info(client: Client) -> tuple[dict[str, Any], str | None]:
    """Build facts from GET /props, and the server's media marker.

    /props also reports model_path and model_alias, which can carry a local
    path; only the fields named here are kept.
    """
    props = client.get("/props")
    if not isinstance(props, dict):
        return {}, None
    keep = ("build_info", "total_slots", "modalities")
    info = {k: props[k] for k in keep if k in props}
    info["chat_template_sha256"] = _sha256_text(props.get("chat_template"))
    marker = props.get("media_marker")
    return info, marker if isinstance(marker, str) and marker.strip() else None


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
    vocab: Vocab,
    model_info: dict[str, Any],
    engine: dict[str, Any],
    channel_ids: list[str] | None,
    *,
    require_model_template: bool = False,
) -> dict[str, Any]:
    channels = select(channel_ids)
    started = _now()
    server_info, media_marker = _server_info(prober.client)
    if server_info.get("total_slots") != 1:
        raise RuntimeError(
            f"the server has {server_info.get('total_slots')} slots; start it with -np 1, so "
            "that the slot seamcheck saves is the one that served its request"
        )
    engine = {**engine, **server_info}
    # A server can run a template other than the model's (--chat-template, or
    # the same option set through the environment). The record says which.
    engine["chat_template_is_models"] = engine.get("chat_template_sha256") == model_info.get(
        "chat_template_sha256"
    )
    if require_model_template and not engine["chat_template_is_models"]:
        raise RuntimeError("the server is not using the model's own chat template")

    typed = vocab.special_tokens()
    forbidden = forbidden_strings(select_literals(typed)[1])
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
    literals, held_back = select_literals(typed + at_load)
    prober.special_ids = frozenset(t.id for t in typed + at_load)

    tokens = tokenizer_table(prober, literals)
    check_same_model(tokens)
    results = []
    aborted = None
    try:
        for n, channel in enumerate(channels, 1):
            print(f"[i] {n}/{len(channels)} {channel.id}", file=sys.stderr, flush=True)
            results.append(prober.run_channel(channel, literals))
    except Exception as err:
        # Keep what was measured and say why the run stopped.
        aborted = f"{type(err).__name__} in channel {len(results) + 1} of {len(channels)}"
        print(f"[-] run stopped: {aborted}: {err}", file=sys.stderr)
    run: dict[str, Any] = {
        "started": started,
        "finished": _now(),
        "base_url": record_url(prober.client.base_url),
        "slot_id": prober.slot_id,
        "generation_limit": prober.generation_limit,
        "load_time_candidates": len(candidates),
    }
    if aborted:
        run["aborted"] = aborted
    return {
        "tool": {"name": "seamcheck", "version": __version__, "source_sha256": source_sha256()},
        "schema": SCHEMA,
        "run": run,
        "engine": engine,
        "model": model_info,
        "literals": [{"text": x.text, "id": x.id, "type": x.type} for x in literals],
        "held_back": [
            {"text": t.text, "id": t.id, "type": t.type, "reason": hold_back_reason(t)}
            for t in held_back
        ],
        "tokenizer": tokens,
        "channels": results,
        "summary": overall(results),
    }


def _write(result: dict[str, Any], out: Path | None) -> None:
    text = _dump(result) + "\n"
    if out is None:
        sys.stdout.write(text)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"[+] wrote {out}", file=sys.stderr)


def cmd_vocab(args: argparse.Namespace) -> int:
    vocab = read_vocab(args.gguf)
    literals, held_back = select_literals(vocab.special_tokens())
    print(
        f"{len(vocab.tokens)} tokens; {len(literals) - 1} special literals sent, "
        f"{len(held_back)} held back"
    )
    for lit in literals:
        tag = "" if lit.id is not None else "  (negative control, in no vocabulary)"
        print(f"  send  {lit.id if lit.id is not None else '-':>7}  {lit.type:<16} {lit.text}{tag}")
    for tok in held_back:
        print(f"  hold  {tok.id:>7}  {tok.type:<16} {tok.text}  ({hold_back_reason(tok)})")
    print(
        f"{len(vocab.special_looking())} more tokens are spelled like special tokens; a probe "
        "run asks the server which of them it treats as control tokens."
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
    print(table(result))
    return 0


def cmd_lab(args: argparse.Namespace) -> int:
    # Absolute paths: the server runs with the work directory as its cwd.
    exe, model, work = (Path(p).resolve() for p in (args.server, args.model, args.work_dir))
    vocab = read_vocab(model)
    engine: dict[str, Any] = {
        "name": "llama.cpp llama-server",
        "started_by": "seamcheck lab",
        "version": lab.engine_version(exe),
    }
    server = lab.start(exe, model, work, port=args.port, ctx=args.ctx, threads=args.threads)
    try:
        engine["args"] = server.args_redacted
        prober = Prober(
            Client(server.base_url),
            server.slot_dir,
            prompts_dir=server.prompts_dir,
            generation_limit=args.generation_limit,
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
    print(table(result))
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    result = json.loads(Path(args.results).read_text(encoding="utf-8"))
    print(table(result, markdown=args.markdown))
    return 0


def _channels_arg(value: str) -> list[str]:
    ids = [v.strip() for v in value.split(",") if v.strip()]
    if not ids:
        raise argparse.ArgumentTypeError("no channel ids given")
    unknown = sorted(set(ids) - set(CHANNEL_IDS))
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown channel(s): {', '.join(unknown)}")
    return ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="seamcheck",
        description="Check, by token ID, whether text in a chat request reaches your own LLM "
        "server as its control tokens.",
    )
    parser.add_argument("--version", action="version", version=f"seamcheck {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("vocab", help="list a GGUF model's special tokens and which are sent")
    p.add_argument("gguf", help="path to the model's .gguf file")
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
    p.set_defaults(func=cmd_lab)

    p = sub.add_parser("summary", help="print the table for a saved JSON record")
    p.add_argument("results")
    p.add_argument("--markdown", action="store_true")
    p.set_defaults(func=cmd_summary)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Special-token spellings are often outside the console's code page
    # (DeepSeek's use U+FF5C); a record written to stdout must not fail on them.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    result: int = args.func(args)
    return result
