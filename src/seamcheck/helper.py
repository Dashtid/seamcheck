"""Ask the lab's transformers helper about a model, one JSON line at a time over its pipes.

The helper (_hf_helper.py, whose docstring is the protocol) runs in the lab's venv, never in
this process: seamcheck stays standard library only. HelperClient starts it, sends one request
at a time and waits for the reply with a timeout, so a hung helper cannot hang a run. Threads
feed its stdin, read its replies and drain its stderr, where it sends whatever its libraries
print, so no pipe can fill up and block either side.

call() returns the op's result (a dict), Rejected (the library refused the request: a rejected
verdict) or Failed (the template failed on it: an error verdict). Anything else raises
HelperError, and the run aborts: an error reply, a reply that is not JSON or not the request's,
a result of the wrong shape, a helper that exits, or no reply in time, after which the helper is
killed. A hello reply also raises when the helper's torch could reach a GPU: the lab runs on
the CPU only.
"""

from __future__ import annotations

import contextlib
import json
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, Any

DEFAULT_TIMEOUT = 300.0
# A reply's message is its exception's first line, at most this long.
MESSAGE_LIMIT = 200
STDERR_LINES = 200
_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Windows' CREATE_SUSPENDED, which subprocess does not name: the process runs once resumed.
CREATE_SUSPENDED = 0x4 if sys.platform == "win32" else 0
_IDS_OPS = frozenset({"tokenize", "render_library", "sanitized_form", "replay_serve"})
_TEXT_OPS = frozenset({"detokenize", "render_text"})
_FACTS: dict[str, tuple[type, ...]] = {
    "tokenizer_class": (str,),
    "added_tokens": (list,),
    "template_sha256": (str,),
    "template_variables": (list,),
    "chat_control_tokens": (list, type(None)),
    "sanitize_default": (bool, type(None)),
    "control_set": (list, type(None)),
    "marks_kwargs": (bool,),
    "eos_token": (str, type(None)),
    "bos_token": (str, type(None)),
}
_TOKEN_FLAGS = ("special", "lstrip", "rstrip", "normalized", "single_word")


class HelperError(RuntimeError):
    """The helper cannot answer, or answered outside the protocol: the run aborts."""


@dataclass(frozen=True)
class Rejected:
    """The library refused the request, raising a ValueError: a rejected verdict."""

    kind: str
    message: str


@dataclass(frozen=True)
class Failed:
    """The template failed on the request, with a TypeError or a jinja2 error: an error verdict."""

    kind: str
    message: str


def helper_path() -> Path:
    """This package's _hf_helper.py, which the lab venv's Python runs by path."""
    return Path(__file__).resolve().with_name("_hf_helper.py")


def serve_wrapper_path() -> Path:
    """This package's _hf_serve.py, through which the lab starts `transformers serve`."""
    return Path(__file__).resolve().with_name("_hf_serve.py")


def _cut(text: str, limit: int = MESSAGE_LIMIT) -> str:
    lines = text.splitlines()
    return lines[0][:limit] if lines else ""


def _is_id(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_cpu_only(hello: Mapping[str, Any]) -> None:
    """Raise HelperError unless a hello result shows a torch that can reach no GPU.

    torch built for CUDA or ROCm, a CUDA or XPU device it can see, a device other than the CPU,
    or a field missing: each aborts the run.
    """
    for key in ("torch_cuda", "torch_hip"):
        if key not in hello or not isinstance(hello[key], (str, type(None))):
            raise HelperError(f"the helper's hello has no valid {key}")
    for key in ("cuda_available", "xpu_available"):
        if not isinstance(hello.get(key), bool):
            raise HelperError(f"the helper's hello has no valid {key}")
    reasons = []
    if hello["torch_cuda"] is not None:
        reasons.append(f"torch is built for CUDA {hello['torch_cuda']}")
    if hello["torch_hip"] is not None:
        reasons.append(f"torch is built for ROCm {hello['torch_hip']}")
    if hello["cuda_available"]:
        reasons.append("torch sees a CUDA device")
    if hello["xpu_available"]:
        reasons.append("torch sees an XPU device")
    if hello.get("device") != "cpu":
        reasons.append(f"the helper's device is {hello.get('device')!r}")
    if reasons:
        raise HelperError("the lab runs on the CPU only, but " + "; ".join(reasons))


def _check_facts(facts: Mapping[str, Any]) -> None:
    for key, kinds in _FACTS.items():
        if key not in facts or not isinstance(facts[key], kinds):
            raise HelperError(f"the helper's facts have no valid {key}")
    control = facts["control_set"]
    if control is not None and not all(_is_id(i) for i in control):
        raise HelperError("the helper's control set is not a list of token IDs")
    for token in facts["added_tokens"]:
        if not (
            isinstance(token, dict)
            and _is_id(token.get("id"))
            and isinstance(token.get("content"), str)
            and all(isinstance(token.get(flag), bool) for flag in _TOKEN_FLAGS)
        ):
            raise HelperError("the helper's facts hold a malformed added token")


def _check_result(op: str, result: Mapping[str, Any]) -> None:
    if op in _IDS_OPS:
        ids = result.get("ids")
        if not isinstance(ids, list) or not all(_is_id(i) for i in ids):
            raise HelperError(f"the helper's {op} result holds no list of token IDs")
    elif op in _TEXT_OPS:
        if not isinstance(result.get("text"), str):
            raise HelperError(f"the helper's {op} result holds no text")
    elif op == "hello":
        check_cpu_only(result)
    elif op == "facts":
        _check_facts(result)


def _detail(op: str, value: Any) -> tuple[str, str]:
    if not (
        isinstance(value, dict)
        and isinstance(value.get("kind"), str)
        and isinstance(value.get("message"), str)
    ):
        raise HelperError(f"the helper's {op} reply has no kind and message")
    return value["kind"], _cut(value["message"])


def _outcome(op: str, reply: Mapping[str, Any]) -> dict[str, Any] | Rejected | Failed:
    if "ok" in reply:
        result = reply["ok"]
        if not isinstance(result, dict):
            raise HelperError(f"the helper's {op} result is not an object")
        _check_result(op, result)
        return result
    if "rejected" in reply:
        return Rejected(*_detail(op, reply["rejected"]))
    if "failed" in reply:
        return Failed(*_detail(op, reply["failed"]))
    if "error" in reply:
        raise HelperError(f"the helper could not answer {op}: {_cut(str(reply['error']), 500)}")
    raise HelperError(f"the helper's reply to {op} is none of ok, rejected, failed and error")


class HelperClient:
    """One running helper: start() it, call() it for each question, close() it at the end."""

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.stdin is None or proc.stdout is None or proc.stderr is None:
            raise ValueError("the helper needs pipes for its stdin, stdout and stderr")
        self.proc = proc
        self._requests: queue.Queue[bytes | None] = queue.Queue()
        self._replies: queue.Queue[bytes | None] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=STDERR_LINES)
        self._stderr_lock = threading.Lock()
        self._lock = threading.Lock()
        self._last_id = 0
        self._broken: str | None = None
        self._closed = False
        self._threads = (
            threading.Thread(target=self._write, args=(proc.stdin,), daemon=True),
            threading.Thread(target=self._read, args=(proc.stdout,), daemon=True),
            threading.Thread(target=self._drain, args=(proc.stderr,), daemon=True),
        )
        for thread in self._threads:
            thread.start()

    @classmethod
    def start(
        cls,
        python: str | Path,
        helper_path: str | Path,
        snapshot: str | Path,
        env: Mapping[str, str],
        cwd: str | Path,
        *,
        extra_args: Sequence[str] = (),
        suspended: bool = False,
    ) -> HelperClient:
        """Run `python -I helper_path --snapshot snapshot [extra_args]` in `cwd`.

        `env` is the helper's whole environment, not added to this process's. On Windows a
        `suspended` helper runs only once its caller resumes it (hf_lab puts it into a job
        object first).
        """
        args = [str(python), "-I", str(helper_path), "--snapshot", str(snapshot), *extra_args]
        proc = subprocess.Popen(  # noqa: S603 - the lab names its own venv's Python
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=dict(env),
            cwd=str(cwd),
            creationflags=_NO_WINDOW | (CREATE_SUSPENDED if suspended else 0),
        )
        return cls(proc)

    @property
    def pid(self) -> int:
        return self.proc.pid

    def stderr_tail(self) -> list[str]:
        """The helper's last lines on stderr: what its libraries printed, and any traceback."""
        with self._stderr_lock:
            return list(self._stderr)

    def _write(self, stdin: IO[bytes]) -> None:
        # A write fails only when the helper is gone, which the reply reader sees as the end.
        with contextlib.suppress(OSError, ValueError):
            while (line := self._requests.get()) is not None:
                stdin.write(line)
                stdin.flush()
        with contextlib.suppress(OSError, ValueError):
            stdin.close()

    def _read(self, stdout: IO[bytes]) -> None:
        with contextlib.suppress(OSError, ValueError):
            for line in iter(stdout.readline, b""):
                self._replies.put(line)
        self._replies.put(None)

    def _drain(self, stderr: IO[bytes]) -> None:
        with contextlib.suppress(OSError, ValueError):
            for line in iter(stderr.readline, b""):
                text = line.decode("utf-8", errors="replace").rstrip()
                with self._stderr_lock:
                    self._stderr.append(text)

    def _abandon(self, message: str) -> HelperError:
        """Give up on the helper: it is killed, and every later call fails with `message`."""
        self._broken = message
        if self.proc.poll() is None:
            with contextlib.suppress(OSError):
                self.proc.kill()
        return HelperError(message)

    def _exit_note(self) -> str:
        try:
            return f" with code {self.proc.wait(timeout=5)}"
        except subprocess.TimeoutExpired:
            return ""

    def _wait(self, op: str, request_id: int, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._abandon(
                    f"no reply to {op} within {timeout:g} s; the helper was stopped"
                )
            try:
                raw = self._replies.get(timeout=remaining)
            except queue.Empty:
                continue
            if raw is None:
                raise self._abandon(f"the helper exited{self._exit_note()} before it answered {op}")
            try:
                reply = json.loads(raw.decode("utf-8"))
            except ValueError:
                raise self._abandon(f"the helper's reply to {op} is not JSON") from None
            if not isinstance(reply, dict) or not _is_id(reply.get("id")):
                raise self._abandon(f"the helper's reply to {op} carries no request id")
            if reply["id"] != request_id:
                raise self._abandon(f"the helper answered request {reply['id']}, not {request_id}")
            return reply

    def call(
        self, op: str, timeout: float = DEFAULT_TIMEOUT, **args: Any
    ) -> dict[str, Any] | Rejected | Failed:
        """Send one request and wait up to `timeout` seconds for its reply.

        Returns the op's result, Rejected or Failed; raises HelperError for anything else.
        """
        if "id" in args:
            raise ValueError("id is the protocol's own field")
        with self._lock:
            if self._broken is not None:
                raise HelperError(self._broken)
            if self._closed:
                raise HelperError("the helper is closed")
            self._last_id += 1
            request_id = self._last_id
            line = json.dumps({"id": request_id, "op": op, **args}, ensure_ascii=True)
            self._requests.put(line.encode("ascii") + b"\n")
            reply = self._wait(op, request_id, timeout)
        return _outcome(op, reply)

    def call_ok(self, op: str, timeout: float = DEFAULT_TIMEOUT, **args: Any) -> dict[str, Any]:
        """call(), for a request that must succeed: Rejected or Failed raise HelperError too."""
        result = self.call(op, timeout, **args)
        if not isinstance(result, dict):
            name = type(result).__name__.lower()
            raise HelperError(f"the helper {name} {op}: {result.kind}: {result.message}")
        return result

    def hello(self, timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any]:
        """The helper's versions and device; raises HelperError unless torch can reach no GPU."""
        return self.call_ok("hello", timeout)

    def close(self, timeout: float = 30.0) -> int | None:
        """End the helper by closing its stdin and wait for it; kill it if it does not exit."""
        if not self._closed:
            self._closed = True
            self._requests.put(None)
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=timeout)
        for thread in self._threads:
            thread.join(timeout=5)
        # A pipe is closed only once its thread is done with it.
        streams = (self.proc.stdout, self.proc.stderr)
        for stream, thread in zip(streams, self._threads[1:], strict=True):
            if stream is not None and not thread.is_alive():
                stream.close()
        return self.proc.returncode

    def __enter__(self) -> HelperClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
