"""Run stock `transformers serve` with one read-only wrapper that records each prompt's token IDs.

seamcheck never imports this file: the lab's Python runs it by path. It ships in the package so
that every record's source hash covers it. transformers is imported inside functions through
importlib; the module itself needs only the standard library.

Usage: <lab venv python> -I _hf_serve.py CAPTURE_JSONL -- <serve arguments>

CAPTURE_JSONL must be new or empty. The wrapper appends one JSON object per line to it, written
with ensure_ascii=True, each line whole before anything goes on:

    {"hello": {"transformers": VERSION, "pid": PID}}  first: the version this process imported,
                                                      and the PID of this process, which serves
                                                      HTTP
    {"model_pid": PID}                                once for each model process that
                                                      EngineClient.start starts
    {"seq": N, "input_ids": [...]}                    for each request that reaches the model,
                                                      N = 1, 2, ... in order

The capture point is EngineClient.generate_non_streaming, the call that hands a request's prompt
to the model's process; chat completions, completions and the Responses API all go through it.
The prompt is recorded, then the call goes on unchanged. A batch is refused, and so is a
streaming request: seamcheck never streams, and its prompt would go unrecorded.

serve starts through transformers.cli.transformers.app, not main(), so main()'s update check
never runs, and only under the __main__ guard: serve spawns its model's process, which imports
this file again.
"""

from __future__ import annotations

import importlib
import itertools
import json
import os
import sys
import threading
from typing import Any

USAGE = "usage: _hf_serve.py CAPTURE_JSONL -- <serve arguments>"
# One writer at a time: the event loop records prompts, a thread may start the model.
_LOCK = threading.Lock()


def _append(capture: str, line: dict[str, Any]) -> None:
    """Append one line, closing the file before the caller goes on. Hold _LOCK."""
    with open(capture, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, ensure_ascii=True) + "\n")


def flat_ids(value: Any) -> list[int]:
    """A prompt's token IDs: from a 1-row tensor (serve's default) or a flat list."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise RuntimeError(f"seamcheck capture: expected one sequence, got {len(value)}")
        value = value[0]
    return [int(i) for i in value]


def install(capture: str) -> None:
    """Wrap EngineClient: record each prompt and the model's PID, and refuse to stream."""
    manager = importlib.import_module("transformers.cli.serving.model_manager")
    client = manager.EngineClient
    start, generate = client.start, client.generate_non_streaming
    numbers = itertools.count(1)
    recorded: set[int] = set()

    def start_and_record(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = start(self, *args, **kwargs)
        pid = getattr(getattr(self, "managed_process", None), "pid", None)
        if isinstance(pid, int):
            with _LOCK:
                if pid not in recorded:
                    recorded.add(pid)
                    _append(capture, {"model_pid": pid})
        return result

    async def generate_and_record(self: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
        ids = flat_ids(inputs["input_ids"])
        with _LOCK:
            _append(capture, {"seq": next(numbers), "input_ids": ids})
        return await generate(self, inputs, *args, **kwargs)

    def refuse_streaming(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "seamcheck capture: a streamed prompt is not recorded; send stream false"
        )

    client.start = start_and_record
    client.generate_non_streaming = generate_and_record
    client.generate_streaming = refuse_streaming


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2 or args[1] != "--":
        print(USAGE, file=sys.stderr)
        return 2
    capture, serve_args = args[0], args[2:]
    if os.path.exists(capture) and os.path.getsize(capture) > 0:
        print(f"{USAGE}\nthe capture file must be new or empty", file=sys.stderr)
        return 2
    transformers = importlib.import_module("transformers")
    with _LOCK:
        hello = {"transformers": str(transformers.__version__), "pid": os.getpid()}
        _append(capture, {"hello": hello})
    install(capture)
    cli = importlib.import_module("transformers.cli.transformers")
    cli.app(["serve", *serve_args])
    return 0


if __name__ == "__main__":
    sys.exit(main())
