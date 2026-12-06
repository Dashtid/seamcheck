"""Command line: list special tokens, probe a server, run a lab, summarise records, or gate CI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
import urllib.parse
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__, gate, lab, ollama_lab
from .channels import CHANNEL_IDS, CHANNELS, Channel, select
from .client import Client, is_loopback_host
from .gguf import SpecialToken, Vocab, read_vocab
from .markers import (
    CONTROL_AT_LOAD,
    forbidden_strings,
    group_families,
    hold_back_reason,
    is_media_placeholder,
    select_literals,
)
from .ollama_channels import OLLAMA_CHANNEL_IDS, OLLAMA_CHANNELS, OLLAMA_NEVER_SEND
from .probe import (
    OLLAMA,
    Prober,
    check_families,
    check_same_model,
    family_record,
    find_load_time_specials,
    tokenizer_table,
)
from .report import compare, overall, record_label, table
from .sarif import build_sarif, inside

SCHEMA = 1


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


def _plain(value: Any) -> bool:
    """A number, string, bool or null, or a list holding only those."""
    if isinstance(value, list):
        return all(not isinstance(v, (dict, list)) for v in value)
    return not isinstance(value, dict)


def _dump(value: Any, indent: int = 0) -> str:
    """JSON with one key per line, except that a list of plain values, and an
    object holding only plain values and such lists (a probe), stay on one line.
    """
    pad = "  " * indent
    inner = "  " * (indent + 1)
    if isinstance(value, dict):
        if all(_plain(v) for v in value.values()):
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


def _model_templates(vocab: Vocab) -> tuple[str, ...]:
    """Every chat template the model file holds: its default and any named one (tool_use)."""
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
    vocab: Vocab,
    model_info: dict[str, Any],
    engine: dict[str, Any],
    channel_ids: list[str] | None,
    *,
    require_model_template: bool = False,
    channel_table: tuple[Channel, ...] = CHANNELS,
    runner_key: str | None = None,
    never_send: tuple[str, ...] = (),
    other_template: str | None = None,
) -> dict[str, Any]:
    """Probe the channels of `channel_table` named in `channel_ids`; build the run record.

    The build facts come from /props of the llama-server that holds the
    slot. With `runner_key` they go under that key of the engine block (for
    Ollama, whose runner is a child of the engine); otherwise at its top.
    `never_send` adds the engine's own media spellings to what no request
    may carry. `other_template` is a template the engine renders instead of
    the model's (Ollama's Go template): a numbered spelling it writes out
    joins no family, as one the model's or the server's templates write does.
    """
    channels = select(channel_ids, channel_table)
    started = _now()
    facts = _server_info(prober.runner_client())
    server_info, media_marker = facts.info, facts.media_marker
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
    templates = (*_model_templates(vocab), *facts.templates, other_template)
    families, _ = check_families(prober, group_families(literals, templates=templates)[1])
    represented = {m.id for fam in families for m in fam.represented}
    literals = [lit for lit in literals if lit.id is None or lit.id not in represented]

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
    if source_sha256() != LOADED_SOURCE_SHA256:
        # The record could not name the code that made it.
        changed = "seamcheck's source files changed during the run"
        print(f"[-] {changed}: the record is marked aborted", file=sys.stderr)
        aborted = "; ".join(filter(None, (aborted, changed)))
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
    return 0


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
    if args.sarif:
        if not all(evaluation.complete for evaluation in evaluations):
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


def _allow_arg(value: str) -> list[str]:
    return _channel_ids(value, CHANNEL_IDS + OLLAMA_CHANNEL_IDS)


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
    p.add_argument("--port", type=int, default=ollama_lab.DEFAULT_PORT)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument(
        "--channels", type=_ollama_channels_arg, help="comma-separated Ollama channel ids"
    )
    p.add_argument("--out", help="write the JSON record here (default: stdout)")
    p.set_defaults(func=cmd_ollama_lab)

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
    p.add_argument("--markdown", action="store_true", help="print Markdown for a job summary")
    p.set_defaults(func=cmd_check)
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
