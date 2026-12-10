"""A stand-in for seamcheck's transformers helper: the real protocol code over a toy model.

Run it as seamcheck runs the real helper: `python -I _fake_hf_helper.py --snapshot DIR [flags]`.
-I keeps seamcheck off sys.path, so the protocol code, src/seamcheck/_hf_helper.py, is loaded
from the source tree by path; only the ops are fake. The snapshot folder is never read.

The model has the character tokenizer and the special spellings of tests/_build.py's FakeServer:
one ID per character (its code point), one per added token, <|im_start|> and <|im_end|> special
and <think> a plain added token. Its chat template is ChatML-like and printed in Python; TEMPLATE
stands for it. A turn prints its role and content, parts joined; an assistant turn prints only
what follows the last <|im_start|> in its content (a split some templates make), its
reasoning in parentheses, and each tool call as name(key=value, ...). Tools print their name,
their description through repr() (as a `| string` filter prints a dict), and each parameter's
name and description; documents print title and text; the variable xml_tools prints each tool's
name and description.

The sanitizer works as transformers 5.25's: the string values of messages, tools, documents and
template variables (not with --no-marks-kwargs) get their control tokens wrapped in U+F0000 and
U+F0001, dict keys stay as they are, and the rendered chat is split on the markers: a marked
token is encoded as plain text, a lone marker is dropped. The control set is the special tokens
plus the added tokens the template text holds, or plus the --control-token spellings when given
(chat_control_tokens). Through repr() the markers come out escaped, so the token between them
stays a token.

Flags make trouble: --cant-sanitize SPELLING (encoding it marked raises "Can't sanitize"),
--fail-on TEXT (a TypeError from the template on any input holding TEXT), --error-on TEXT (any
other exception), --hang-on OP, --die-on OP, --garbage-on OP (a line that is not JSON before the
reply), --wrong-id-on OP (a reply to another request first), --noise (library prints, to stdout
and to fd 1), --no-control-set (no _get_control_tokens), and --torch-cuda, --torch-hip,
--cuda-available, --xpu-available for hello.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import platform
import re
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import IO, Any

PROTOCOL = Path(__file__).resolve().parents[1] / "src" / "seamcheck" / "_hf_helper.py"
# The spellings of tests/_build.py's FakeServer; test_helper checks that they agree.
SPECIAL = {"<|im_start|>": 1000, "<|im_end|>": 1001, "<think>": 1002}
NOT_SPECIAL = frozenset({"<think>"})
START, END = "\U000f0000", "\U000f0001"
TEMPLATE = (
    "{%- for message in messages %}<|im_start|>{{ message.role }}\n"
    "{{ message.content }}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}"
)
TEMPLATE_VARIABLES = ("add_generation_prompt", "documents", "messages", "tools", "xml_tools")
LIBRARIES = ("transformers", "tokenizers", "jinja2", "torch", "huggingface_hub")
FAIL_MESSAGE = "the template cannot render this input: " + "." * 250 + "\nand a second line"
HANG_SECONDS = 600
_LONGEST_FIRST = sorted(SPECIAL, key=len, reverse=True)
# As transformers splits a marked chat: a marked added token, or a lone marker.
_MARKERS = re.compile(f"{START}({'|'.join(map(re.escape, _LONGEST_FIRST))}){END}|[{START}{END}]")
_REASONING = ("reasoning_content", "thinking", "reasoning")


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return "" if content is None else str(content)


class FakeTokenizer:
    """The toy model's tokenizer and chat template, with transformers' sanitizer modelled."""

    def __init__(
        self,
        *,
        chat_control_tokens: Sequence[str] | None = None,
        sanitize_default: bool = False,
        marks_kwargs: bool = True,
        cant_sanitize: Collection[str] = (),
        fail_on: str | None = None,
        error_on: str | None = None,
    ) -> None:
        self.chat_control_tokens = chat_control_tokens
        self.sanitize_default = sanitize_default
        self.marks_kwargs = marks_kwargs
        self.cant_sanitize = frozenset(cant_sanitize)
        self.fail_on = fail_on
        self.error_on = error_on
        control = sorted(self.control_tokens(), key=len, reverse=True)
        self._control_re = re.compile("|".join(map(re.escape, control)) or "(?!)")

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        """With parse_special, every added token is one ID; without, none is."""
        out, i = [], 0
        while i < len(text):
            for spelling in _LONGEST_FIRST:
                if parse_special and text.startswith(spelling, i):
                    out.append(SPECIAL[spelling])
                    i += len(spelling)
                    break
            else:
                out.append(ord(text[i]))
                i += 1
        return out

    def decode(self, ids: Sequence[int]) -> str:
        names = {v: k for k, v in SPECIAL.items()}
        return "".join(names.get(i, chr(i)) for i in ids)

    def control_tokens(self) -> tuple[str, ...]:
        listed = self.chat_control_tokens
        return tuple(
            spelling
            for spelling in SPECIAL
            if spelling not in NOT_SPECIAL
            or (spelling in listed if listed is not None else spelling in TEMPLATE)
        )

    def mark(self, value: Any) -> Any:
        """mark_control_tokens: string values marked, dict keys left as they are."""
        if isinstance(value, str):
            value = value.replace(START, "").replace(END, "")
            return self._control_re.sub(lambda m: START + m.group(0) + END, value)
        if isinstance(value, dict):
            return {key: self.mark(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.mark(item) for item in value]
        return value

    def encode_marked(self, chat: str) -> list[int]:
        """encode_marked_chat: a marked token as plain text, the rest as usual."""
        pieces = _MARKERS.split(chat)
        ids = self.encode(pieces[0])
        for index, piece in enumerate(pieces[1:], start=1):
            if not piece:
                continue  # a lone marker: dropped, and the text on either side stays apart
            if index % 2 == 0:
                ids += self.encode(piece)
            elif piece in self.cant_sanitize:
                raise ValueError(
                    f"Can't sanitize {piece!r}: the tokenizer produces it from plain text"
                )
            else:
                ids += self.encode(piece, parse_special=False)
        return ids

    def _check_trouble(self, *inputs: Any) -> None:
        if self.fail_on is None and self.error_on is None:
            return
        dumped = json.dumps(inputs, ensure_ascii=False, default=str)
        if self.fail_on is not None and self.fail_on in dumped:
            raise TypeError(FAIL_MESSAGE)
        if self.error_on is not None and self.error_on in dumped:
            raise RuntimeError("the fake engine broke on this input")

    def render(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        documents: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = False,
        continue_final_message: bool = False,
        **kwargs: Any,
    ) -> str:
        self._check_trouble(messages, tools, documents, kwargs)
        out: list[str] = []
        if tools:
            out.append("<|im_start|>tools\n")
            for tool in tools:
                function = tool.get("function", tool)
                # repr(), as `| string` prints a dict: the sanitizer's markers come out escaped.
                out.append(f"{function.get('name', '')}: {function.get('description', '')!r}\n")
                properties = (function.get("parameters") or {}).get("properties") or {}
                for key, spec in properties.items():
                    description = spec.get("description", "") if isinstance(spec, dict) else ""
                    out.append(f"- {key}: {description}\n")
            out.append("<|im_end|>\n")
        for tool in kwargs.get("xml_tools") or []:
            function = tool.get("function", tool)
            line = f"{function.get('name', '')}: {function.get('description', '')}"
            out.append(f"<|im_start|>xml\n{line}<|im_end|>\n")
        if documents:
            out.append("<|im_start|>documents\n")
            for document in documents:
                out.append(f"{document.get('title', '')}: {document.get('text', '')}\n")
            out.append("<|im_end|>\n")
        for index, message in enumerate(messages):
            content = _text(message.get("content"))
            out.append(f"<|im_start|>{message['role']}\n")
            if message["role"] == "assistant":
                reasoning = next((message[k] for k in _REASONING if message.get(k)), None)
                if reasoning is not None:
                    out.append(f"({reasoning})\n")
                content = content.split("<|im_start|>")[-1]
            out.append(content)
            for call in message.get("tool_calls") or []:
                function = call.get("function", call)
                arguments = function.get("arguments")
                if isinstance(arguments, dict):
                    arguments = ", ".join(f"{key}={value}" for key, value in arguments.items())
                out.append(f"\n{function.get('name', '')}({arguments})")
            if continue_final_message and index == len(messages) - 1:
                if message.get("content") is None:
                    raise ValueError(
                        'continue_final_message is set but the final message has no "content" '
                        "to continue!"
                    )
                rendered = "".join(out)
                if _text(message.get("content")).strip() not in rendered:
                    raise ValueError(
                        "continue_final_message is set but the final message does not appear in "
                        "the chat after applying the chat template!"
                    )
                return rendered
            out.append("<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "".join(out)

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        documents: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = False,
        continue_final_message: bool = False,
        tokenize: bool = True,
        sanitize_control_tokens: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """transformers' order: the sanitizer's default, the marks, the template, the encoding."""
        if not conversation:
            raise ValueError("Cannot apply chat template to an empty conversation.")
        if continue_final_message and add_generation_prompt:
            raise ValueError("continue_final_message and add_generation_prompt are not compatible.")
        if sanitize_control_tokens is None:
            sanitize_control_tokens = self.sanitize_default and tokenize
        if sanitize_control_tokens:
            if not tokenize:
                raise ValueError("`sanitize_control_tokens=True` requires `tokenize=True`.")
            conversation = self.mark(conversation)
            tools = self.mark(tools)
            documents = self.mark(documents)
            if self.marks_kwargs:
                kwargs = self.mark(kwargs)
        chat = self.render(
            conversation, tools, documents, add_generation_prompt, continue_final_message, **kwargs
        )
        if not tokenize:
            return chat
        return self.encode_marked(chat) if sanitize_control_tokens else self.encode(chat)


def serve_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What `transformers serve` makes of chat messages for a text model: the role, the text parts
    joined with spaces, tool calls with JSON arguments parsed, tool_call_id; no content beside
    tool calls, and nothing else (get_processor_inputs_from_messages)."""
    out = []
    for message in messages:
        parsed: dict[str, Any] = {"role": message["role"], "content": []}
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                copied = copy.deepcopy(call)
                function = copied.get("function") or copied
                if isinstance(function["arguments"], str):
                    function["arguments"] = json.loads(function["arguments"])
                calls.append(copied)
            parsed["tool_calls"] = calls
        if "tool_call_id" in message:
            parsed["tool_call_id"] = message["tool_call_id"]
        parts = [] if message.get("tool_calls") else (message.get("content") or [])
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        texts = [p["text"] for p in parts if p["type"] in ("text", "input_text", "output_text")]
        parsed["content"] = " ".join(texts)
        out.append(parsed)
    return out


def normalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """serve's _normalize_tools: a flat Responses tool nested as chat completions send it."""
    if not tools:
        return tools
    return [
        tool
        if "function" in tool
        else {"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}}
        for tool in tools
    ]


def replay_serve(
    tokenizer: FakeTokenizer, body: Mapping[str, Any], server_kwargs: Mapping[str, Any]
) -> list[int]:
    """The prompt serve builds for a chat request: the server's chat_template_kwargs under the
    request's, which can set sanitize_control_tokens and documents as well as variables."""
    kwargs = {**server_kwargs, **(body.get("chat_template_kwargs") or {})}
    ids: list[int] = tokenizer.apply_chat_template(
        serve_messages(body["messages"]),
        add_generation_prompt=True,
        tools=normalize_tools(body.get("tools")),
        tokenize=True,
        **kwargs,
    )
    return ids


def _noise(where: str) -> None:
    """What a chatty library does: print, even what the console cannot encode, and write to fd 1
    from below Python."""
    print(f"fake library: print in {where} \U0001f600", flush=True)
    os.write(1, f"fake library: fd 1 in {where}\n".encode())


class FakeHelper:
    """The helper's ops over the toy model, with the trouble the flags ask for."""

    def __init__(self, args: argparse.Namespace, protocol: ModuleType, replies: IO[bytes]) -> None:
        self.args = args
        self.protocol = protocol
        self.replies = replies
        self.tokenizer = FakeTokenizer(
            chat_control_tokens=args.control_token,
            sanitize_default=args.sanitize_default,
            marks_kwargs=not args.no_marks_kwargs,
            cant_sanitize=args.cant_sanitize,
            fail_on=args.fail_on,
            error_on=args.error_on,
        )

    def ops(self) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
        table = {
            "hello": self.hello,
            "facts": self.facts,
            "tokenize": self.tokenize,
            "detokenize": self.detokenize,
            "render_library": self.render_library,
            "render_text": self.render_text,
            "sanitized_form": self.sanitized_form,
            "replay_serve": self.replay_serve,
        }
        return {name: self._with_trouble(name, op) for name, op in table.items()}

    def _send(self, line: bytes) -> None:
        self.replies.write(line)
        self.replies.flush()

    def _with_trouble(
        self, name: str, op: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        args = self.args

        def run(request: dict[str, Any]) -> dict[str, Any]:
            if args.noise:
                _noise(name)
            if name == args.die_on:
                os._exit(3)
            if name == args.hang_on:
                time.sleep(HANG_SECONDS)
            if name == args.garbage_on:
                self._send(b"this line is not JSON\n")
            if name == args.wrong_id_on:
                self._send(b'{"id": -1, "ok": {}}\n')
            return op(request)

        return run

    def hello(self, request: dict[str, Any]) -> dict[str, Any]:
        versions = {"python": platform.python_version(), **dict.fromkeys(LIBRARIES, "0.0.0")}
        return {
            "versions": versions,
            "torch_cuda": self.args.torch_cuda,
            "torch_hip": self.args.torch_hip,
            "cuda_available": self.args.cuda_available,
            "xpu_available": self.args.xpu_available,
            "device": "cpu",
        }

    def facts(self, request: dict[str, Any]) -> dict[str, Any]:
        tok = self.tokenizer
        listed = tok.chat_control_tokens
        added = [
            {"id": token_id, "content": spelling, "special": spelling not in NOT_SPECIAL}
            | dict.fromkeys(("lstrip", "rstrip", "normalized", "single_word"), False)
            for spelling, token_id in SPECIAL.items()
        ]
        control = sorted(SPECIAL[spelling] for spelling in tok.control_tokens())
        return {
            "tokenizer_class": "FakeTokenizer",
            "added_tokens": added,
            "template_sha256": hashlib.sha256(TEMPLATE.encode("utf-8")).hexdigest(),
            "template_variables": sorted(TEMPLATE_VARIABLES),
            "chat_control_tokens": None if listed is None else list(listed),
            "sanitize_default": tok.sanitize_default,
            "control_set": None if self.args.no_control_set else control,
            "marks_kwargs": tok.marks_kwargs,
            "eos_token": "<|im_end|>",
            "bos_token": None,
        }

    def tokenize(self, request: dict[str, Any]) -> dict[str, Any]:
        text = self.protocol.argument(request, "text", str)
        parse_special = self.protocol.argument(request, "parse_special", bool)
        return {"ids": self.tokenizer.encode(text, parse_special)}

    def detokenize(self, request: dict[str, Any]) -> dict[str, Any]:
        return {"text": self.tokenizer.decode(self.protocol.id_list(request, "ids"))}

    def render_library(self, request: dict[str, Any]) -> dict[str, Any]:
        body = self.protocol.argument(request, "body", dict)
        sanitize = self.protocol.argument(request, "sanitize", bool)
        prefill = self.protocol.argument(request, "prefill", bool)
        apply = self.tokenizer.apply_chat_template
        messages, tools, documents, kwargs = self.protocol.library_args(body, apply)
        ids = apply(
            messages,
            tools=tools,
            documents=documents,
            add_generation_prompt=not prefill,
            continue_final_message=prefill,
            tokenize=True,
            sanitize_control_tokens=sanitize,
            **kwargs,
        )
        return {"ids": ids}

    def render_text(self, request: dict[str, Any]) -> dict[str, Any]:
        body = self.protocol.argument(request, "body", dict)
        prefill = self.protocol.argument(request, "prefill", bool)
        apply = self.tokenizer.apply_chat_template
        messages, tools, documents, kwargs = self.protocol.library_args(body, apply)
        text = apply(
            messages,
            tools=tools,
            documents=documents,
            add_generation_prompt=not prefill,
            continue_final_message=prefill,
            tokenize=False,
            sanitize_control_tokens=False,
            **kwargs,
        )
        return {"text": text}

    def sanitized_form(self, request: dict[str, Any]) -> dict[str, Any]:
        text = self.protocol.argument(request, "text", str)
        if self.args.no_control_set:
            raise AttributeError("'FakeTokenizer' object has no attribute '_get_control_tokens'")
        return {"ids": self.tokenizer.encode_marked(self.tokenizer.mark(text))}

    def replay_serve(self, request: dict[str, Any]) -> dict[str, Any]:
        body = self.protocol.argument(request, "body", dict)
        server_kwargs = self.protocol.argument(request, "server_kwargs", dict)
        if not isinstance(body.get("messages"), list):
            raise self.protocol.BadRequest("body.messages must be a list")
        return {"ids": replay_serve(self.tokenizer, body, server_kwargs)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="_fake_hf_helper.py")
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--control-token", action="append", default=None)
    parser.add_argument("--no-control-set", action="store_true")
    parser.add_argument("--sanitize-default", action="store_true")
    parser.add_argument("--no-marks-kwargs", action="store_true")
    parser.add_argument("--cant-sanitize", action="append", default=[])
    parser.add_argument("--fail-on")
    parser.add_argument("--error-on")
    parser.add_argument("--torch-cuda")
    parser.add_argument("--torch-hip")
    parser.add_argument("--cuda-available", action="store_true")
    parser.add_argument("--xpu-available", action="store_true")
    parser.add_argument("--hang-on")
    parser.add_argument("--die-on")
    parser.add_argument("--garbage-on")
    parser.add_argument("--wrong-id-on")
    parser.add_argument("--noise", action="store_true")
    return parser


def _load_protocol() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_hf_helper", PROTOCOL)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {PROTOCOL.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    protocol = _load_protocol()
    replies = protocol.protocol_stream()
    args = _parser().parse_args(argv)
    if args.noise:
        _noise("start-up")
    protocol.serve(FakeHelper(args, protocol, replies).ops(), sys.stdin.buffer, replies)
    return 0


if __name__ == "__main__":
    sys.exit(main())
