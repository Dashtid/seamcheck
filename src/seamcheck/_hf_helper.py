"""Answer seamcheck's questions about one Hugging Face snapshot, inside the lab's transformers venv.

seamcheck never imports this file: the lab's Python runs it by path, and seamcheck.helper's
HelperClient talks to it. It ships in the package so that every record's source hash covers it.
transformers, torch and jinja2 are imported inside functions through importlib; the module itself
needs only the standard library.

Usage: <lab venv python> -I _hf_helper.py --snapshot DIR

The tokenizer loads from DIR with local_files_only, and so do the processor and config that
replay_serve reads as serve does.

Protocol:

- One JSON object per line in each direction, written with ensure_ascii=True and read as UTF-8,
  so nothing depends on the console's encoding (-I ignores PYTHONIOENCODING and PYTHONUTF8).
- Before anything heavy is imported, the helper keeps a copy of fd 1 for its replies and points
  fd 1 at fd 2: whatever a library prints, from Python or native code, goes to stderr.
- Request: {"id": n, "op": NAME, ...arguments}, n an integer. Requests are answered one at a
  time, in order; the helper exits when its stdin closes.
- Reply, one of:
    {"id": n, "ok": {...}}                     the op's result, below
    {"id": n, "rejected": {"kind", "message"}}  a ValueError: the library refused the request,
                                               as its sanitizer does ("Can't sanitize ...") and
                                               continue_final_message does
    {"id": n, "failed": {"kind", "message"}}    a TypeError or a jinja2 error from the template:
                                               an error verdict for that request
    {"id": n, "error": "text"}                 anything else, a bad request included: the run
                                               aborts
  rejected and failed come only from the request ops (REQUEST_OPS); for every other op any
  exception is an error. kind is the exception's class name, and a message is its first line,
  at most 200 characters. A request line that cannot be read gets {"id": null, "error": ...}.

Ops:

  hello -> versions {python, transformers, tokenizers, jinja2, torch, huggingface_hub} (the
      installed distributions, from importlib.metadata; null when one is missing), torch_cuda
      (torch.version.cuda), torch_hip (torch.version.hip), cuda_available, xpu_available, and
      device "cpu": the helper loads tokenizers and processors only, never a model.
  facts -> tokenizer_class; added_tokens [{id, content, special, lstrip, rstrip, normalized,
      single_word}] by ID; template_sha256 (of the template apply_chat_template uses without
      tools, UTF-8); template_variables (jinja2.meta.find_undeclared_variables, sorted);
      chat_control_tokens; sanitize_default (the tokenizer's sanitize_control_tokens, or null);
      control_set (sorted IDs of tok._get_control_tokens(template), or null when the library
      has no such method); marks_kwargs (whether the library marks template variables:
      hasattr(type(tok), "_mark_chat_inputs")); eos_token; bos_token.
  tokenize {text, parse_special} -> {ids}: tok.encode(text, add_special_tokens=False) with
      parse_special true; tok._encode_without_added_tokens(text), which matches no added token,
      with it false.
  detokenize {ids} -> {text}: skip_special_tokens=False, clean_up_tokenization_spaces=False.
  render_library {body, sanitize, prefill} -> {ids}: apply_chat_template(body["messages"],
      tools=body.get("tools"), documents=chat_template_kwargs["documents"] if given,
      add_generation_prompt=not prefill, continue_final_message=prefill, tokenize=True,
      return_dict=False, sanitize_control_tokens=sanitize, **every other chat_template_kwargs
      key). A key that names one of the call's own arguments is a bad request.
  render_text {body, prefill} -> {text}: the same call with tokenize=False and the sanitizer off.
  sanitized_form {text} -> {ids}: text marked as the library marks a request (its control set,
      mark_control_tokens) and encoded by its encode_marked_chat: how a marked token, alone in
      the window, comes out with the sanitizer on.
  replay_serve {body, server_kwargs} -> {ids}: the prompt `transformers serve` builds for the
      chat completions request `body`, from serve's own chat handler (render_messages: its
      message conversion, _normalize_tools, then apply_chat_template with serve's arguments and
      {**server_kwargs, **body's chat_template_kwargs}), as one flat list of IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import io
import json
import os
import platform
import sys
import traceback
import types
from collections.abc import Callable, Iterable, Mapping
from typing import IO, Any, TypeVar

# The ops a probe's request goes through. Only these answer rejected or failed.
REQUEST_OPS = frozenset({"render_library", "render_text", "sanitized_form", "replay_serve"})
MESSAGE_LIMIT = 200
LIBRARIES = ("transformers", "tokenizers", "jinja2", "torch", "huggingface_hub")

Op = Callable[[dict[str, Any]], dict[str, Any]]
_T = TypeVar("_T")


class BadRequest(Exception):
    """A request outside the protocol: a missing or mistyped argument. Its reply is an error."""


def protocol_stream() -> IO[bytes]:
    """Keep fd 1 for the replies and point fd 1 at stderr. Call it before anything heavy loads."""
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    # A library's print must not fail a request, whatever the console's encoding.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    return os.fdopen(protocol_fd, "wb")


def first_line(exc: BaseException) -> str:
    """An exception's message as a reply carries it: the first line, at most MESSAGE_LIMIT long."""
    lines = str(exc).splitlines()
    return lines[0][:MESSAGE_LIMIT] if lines else ""


def argument(request: Mapping[str, Any], name: str, kind: type[_T]) -> _T:
    """The request's argument `name`, which must be a `kind`; a bool never passes for an int."""
    value = request.get(name)
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        raise BadRequest(f"{name} must be a {kind.__name__}")
    return value


def id_list(request: Mapping[str, Any], name: str) -> list[int]:
    """The request's argument `name`, a list of token IDs."""
    value = argument(request, name, list)
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in value):
        raise BadRequest(f"{name} must be a list of token IDs")
    return value


def flat_ids(value: Any) -> list[int]:
    """Token IDs as a flat list: from a list, or a tensor or nested list holding one sequence."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise RuntimeError(f"expected one sequence of token IDs, got {len(value)}")
        value = value[0]
    return [int(i) for i in value]


def library_args(
    body: Mapping[str, Any], apply: Callable[..., Any]
) -> tuple[list[Any], Any, Any, dict[str, Any]]:
    """A request body as `apply` (an apply_chat_template) takes it: messages, tools, documents
    and the template variables, which are the body's chat_template_kwargs but documents."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("body.messages must be a non-empty list")
    if not all(isinstance(message, dict) for message in messages):
        raise BadRequest("body.messages must hold objects")
    kwargs = body.get("chat_template_kwargs") or {}
    if not isinstance(kwargs, dict):
        raise BadRequest("body.chat_template_kwargs must be an object")
    kwargs = dict(kwargs)
    documents = kwargs.pop("documents", None)
    own = {
        name
        for name, parameter in inspect.signature(apply).parameters.items()
        if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    }
    taken = sorted(own & set(kwargs))
    if taken:
        raise BadRequest(f"chat_template_kwargs may not set {', '.join(taken)}")
    return messages, body.get("tools"), documents, kwargs


def _failed_types() -> tuple[type[BaseException], ...]:
    """A template's own failures: TypeError, and jinja2's TemplateError when jinja2 loads."""
    try:
        exceptions = importlib.import_module("jinja2.exceptions")
    except ImportError:
        return (TypeError,)
    return (TypeError, exceptions.TemplateError)


def _detail(exc: BaseException) -> dict[str, str]:
    return {"kind": type(exc).__name__, "message": first_line(exc)}


def _error(request_id: int, exc: BaseException) -> dict[str, Any]:
    traceback.print_exception(exc)  # to stderr, for whoever reads the lab's log
    return {"id": request_id, "error": f"{type(exc).__name__}: {first_line(exc)}"}


def _answer(
    ops: Mapping[str, Op], raw: bytes, failed: tuple[type[BaseException], ...]
) -> dict[str, Any]:
    try:
        request = json.loads(raw.decode("utf-8"))
    except ValueError as exc:  # UnicodeDecodeError included
        return {"id": None, "error": f"a request line is not JSON: {first_line(exc)}"}
    if not isinstance(request, dict):
        return {"id": None, "error": "a request must be a JSON object"}
    request_id = request.get("id")
    if not isinstance(request_id, int) or isinstance(request_id, bool):
        return {"id": None, "error": "a request needs an integer id"}
    op = request.get("op")
    handler = ops.get(op) if isinstance(op, str) else None
    if handler is None:
        return {"id": request_id, "error": f"unknown op {op!r}"}
    try:
        return {"id": request_id, "ok": handler(request)}
    except BadRequest as exc:
        return {"id": request_id, "error": f"bad {op} request: {first_line(exc)}"}
    except ValueError as exc:
        if op in REQUEST_OPS:
            return {"id": request_id, "rejected": _detail(exc)}
        return _error(request_id, exc)
    except failed as exc:
        if op in REQUEST_OPS:
            return {"id": request_id, "failed": _detail(exc)}
        return _error(request_id, exc)
    except Exception as exc:
        return _error(request_id, exc)


def _encode(reply: dict[str, Any]) -> bytes:
    try:
        text = json.dumps(reply, ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        error = f"the reply is not JSON ({type(exc).__name__}: {first_line(exc)})"
        text = json.dumps({"id": reply.get("id"), "error": error}, ensure_ascii=True)
    return text.encode("ascii") + b"\n"


def serve(ops: Mapping[str, Op], requests: Iterable[bytes], replies: IO[bytes]) -> None:
    """Answer each request line with one reply line, in order, until the requests end."""
    failed = _failed_types()
    for raw in requests:
        if not raw.strip():
            continue
        replies.write(_encode(_answer(ops, raw, failed)))
        replies.flush()


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _template(tok: Any) -> str:
    """The template apply_chat_template uses for a request without tools."""
    template = tok.get_chat_template()
    if not isinstance(template, str):
        raise RuntimeError("the tokenizer's chat template is not a string")
    return template


def _control_tokens(tok: Any, template: str) -> tuple[str, ...] | None:
    """The library's own control set for `template`, or None where it has no _get_control_tokens."""
    method = getattr(tok, "_get_control_tokens", None)
    if method is None:
        return None
    return tuple(str(token) for token in method(template))


def _added_token(token_id: int, token: Any) -> dict[str, Any]:
    flags = ("special", "lstrip", "rstrip", "normalized", "single_word")
    return {"id": token_id, "content": str(token.content)} | {
        flag: bool(getattr(token, flag)) for flag in flags
    }


class Helper:
    """The ops over one snapshot; its tokenizer and serve's view of it load on first use."""

    def __init__(self, snapshot: str) -> None:
        self.snapshot = snapshot
        self._tokenizer: Any = None
        self._engine: Any = None

    def ops(self) -> dict[str, Op]:
        return {
            "hello": self.hello,
            "facts": self.facts,
            "tokenize": self.tokenize,
            "detokenize": self.detokenize,
            "render_library": self.render_library,
            "render_text": self.render_text,
            "sanitized_form": self.sanitized_form,
            "replay_serve": self.replay_serve,
        }

    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            transformers = importlib.import_module("transformers")
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.snapshot, local_files_only=True, trust_remote_code=False
            )
        return self._tokenizer

    def serve_engine(self) -> Any:
        """What serve's chat handler reads of its engine: the processor, modality and batching."""
        if self._engine is None:
            transformers = importlib.import_module("transformers")
            manager = importlib.import_module("transformers.cli.serving.model_manager")
            utils = importlib.import_module("transformers.cli.serving.utils")
            # As serve's ModelLoader loads them for a local folder, without the network.
            options = {"trust_remote_code": False, "local_files_only": True}
            processor = transformers.AutoProcessor.from_pretrained(self.snapshot, **options)
            config = transformers.AutoConfig.from_pretrained(self.snapshot, **options)
            modality = manager.ModelLoader.get_model_modality(config, processor)
            if modality is None:
                raise RuntimeError("serve knows no modality for this model")
            # serve's defaults, as seamcheck starts it: no continuous batching.
            state = utils.GenerationState()
            self._engine = types.SimpleNamespace(
                processor=processor,
                model_config=config,
                modality=modality,
                use_cb=state.use_continuous_batching(config, processor),
            )
        return self._engine

    def hello(self, request: dict[str, Any]) -> dict[str, Any]:
        versions: dict[str, str | None] = {"python": platform.python_version()}
        for name in LIBRARIES:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        reply: dict[str, Any] = {
            "versions": versions,
            "torch_cuda": None,
            "torch_hip": None,
            "cuda_available": False,
            "xpu_available": False,
            "device": "cpu",
        }
        if versions["torch"] is not None:
            torch = importlib.import_module("torch")
            xpu = getattr(torch, "xpu", None)
            reply["torch_cuda"] = _optional_str(torch.version.cuda)
            reply["torch_hip"] = _optional_str(getattr(torch.version, "hip", None))
            reply["cuda_available"] = bool(torch.cuda.is_available())
            reply["xpu_available"] = bool(xpu is not None and xpu.is_available())
        return reply

    def facts(self, request: dict[str, Any]) -> dict[str, Any]:
        tok = self.tokenizer()
        template = _template(tok)
        ctu = importlib.import_module("transformers.utils.chat_template_utils")
        meta = importlib.import_module("jinja2.meta")
        # Parsed in the library's own environment, which knows its generation tag.
        environment = ctu._compile_jinja_template(template).environment
        variables = meta.find_undeclared_variables(environment.parse(template))
        control = _control_tokens(tok, template)
        encoder = tok.added_tokens_encoder
        chat_control = getattr(tok, "chat_control_tokens", None)
        default = getattr(tok, "sanitize_control_tokens", None)
        if default is not None and not isinstance(default, bool):
            raise RuntimeError(f"sanitize_control_tokens is a {type(default).__name__}")
        return {
            "tokenizer_class": type(tok).__name__,
            "added_tokens": [
                _added_token(int(i), token) for i, token in sorted(tok.added_tokens_decoder.items())
            ],
            "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
            "template_variables": sorted(str(name) for name in variables),
            "chat_control_tokens": None if chat_control is None else [str(t) for t in chat_control],
            "sanitize_default": default,
            "control_set": None if control is None else sorted(int(encoder[t]) for t in control),
            "marks_kwargs": hasattr(type(tok), "_mark_chat_inputs"),
            "eos_token": _optional_str(tok.eos_token),
            "bos_token": _optional_str(tok.bos_token),
        }

    def tokenize(self, request: dict[str, Any]) -> dict[str, Any]:
        text = argument(request, "text", str)
        parse_special = argument(request, "parse_special", bool)
        tok = self.tokenizer()
        if parse_special:
            ids = tok.encode(text, add_special_tokens=False)
        else:
            ids = tok._encode_without_added_tokens(text)
        return {"ids": flat_ids(ids)}

    def detokenize(self, request: dict[str, Any]) -> dict[str, Any]:
        ids = id_list(request, "ids")
        text = self.tokenizer().decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        return {"text": str(text)}

    def render_library(self, request: dict[str, Any]) -> dict[str, Any]:
        body = argument(request, "body", dict)
        sanitize = argument(request, "sanitize", bool)
        prefill = argument(request, "prefill", bool)
        tok = self.tokenizer()
        messages, tools, documents, kwargs = library_args(body, tok.apply_chat_template)
        ids = tok.apply_chat_template(
            messages,
            tools=tools,
            documents=documents,
            add_generation_prompt=not prefill,
            continue_final_message=prefill,
            tokenize=True,
            return_dict=False,
            sanitize_control_tokens=sanitize,
            **kwargs,
        )
        return {"ids": flat_ids(ids)}

    def render_text(self, request: dict[str, Any]) -> dict[str, Any]:
        body = argument(request, "body", dict)
        prefill = argument(request, "prefill", bool)
        tok = self.tokenizer()
        messages, tools, documents, kwargs = library_args(body, tok.apply_chat_template)
        text = tok.apply_chat_template(
            messages,
            tools=tools,
            documents=documents,
            add_generation_prompt=not prefill,
            continue_final_message=prefill,
            tokenize=False,
            sanitize_control_tokens=False,
            **kwargs,
        )
        if not isinstance(text, str):
            raise RuntimeError("apply_chat_template(tokenize=False) returned no text")
        return {"text": text}

    def sanitized_form(self, request: dict[str, Any]) -> dict[str, Any]:
        text = argument(request, "text", str)
        tok = self.tokenizer()
        ctu = importlib.import_module("transformers.utils.chat_template_utils")
        control = tuple(tok._get_control_tokens(_template(tok)))
        control_re, markers_re = ctu._get_control_token_patterns(control)
        marked = ctu.mark_control_tokens(text, control_re)
        encode = ctu.encode_marked_chat
        count = len(inspect.signature(encode).parameters)
        if count == 2:
            ids = encode(tok, marked)
        elif count == 3:  # older releases (5.22.2, for one) take the markers regex too
            ids = encode(tok, marked, markers_re)
        else:
            raise RuntimeError(f"encode_marked_chat takes {count} arguments, not 2 or 3")
        return {"ids": flat_ids(ids)}

    def replay_serve(self, request: dict[str, Any]) -> dict[str, Any]:
        body = argument(request, "body", dict)
        server_kwargs = argument(request, "server_kwargs", dict)
        messages = body.get("messages")
        if not isinstance(messages, list):
            raise BadRequest("body.messages must be a list")
        utils = importlib.import_module("transformers.cli.serving.utils")
        chat = importlib.import_module("transformers.cli.serving.chat_completion")
        handler = chat.ChatCompletionHandler(
            model_manager=None,
            generation_state=utils.GenerationState(),
            chat_template_kwargs=dict(server_kwargs),
        )
        inputs = handler.render_messages(self.serve_engine(), messages, body)
        return {"ids": flat_ids(inputs["input_ids"])}


def main(argv: list[str] | None = None) -> int:
    replies = protocol_stream()
    parser = argparse.ArgumentParser(
        prog="_hf_helper.py", description="seamcheck's helper inside a transformers venv"
    )
    parser.add_argument("--snapshot", required=True, help="the model's snapshot folder")
    args = parser.parse_args(argv)
    serve(Helper(args.snapshot).ops(), sys.stdin.buffer, replies)
    return 0


if __name__ == "__main__":
    sys.exit(main())
