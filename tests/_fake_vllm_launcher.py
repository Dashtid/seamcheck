"""Stands in for wsl.exe running the lab's boot script and _vllm_render.py, in vllm-lab's tests.

Run as `python -I _fake_vllm_launcher.py --port P [flags] <sha256> <length>`, where vllm-lab
starts wsl.exe. As the boot script does, it reads <length> bytes of launcher source from stdin
and refuses, on stderr with exit code 3, unless their sha256 is <sha256>; it never runs them.
Then it speaks the launcher's protocol on the rest of stdin and on stdout, without a distro:
hello answers the run folder vllm-lab named and makes nothing; files hashes what it was sent;
facts answers FACTS with the date of now; start serves _build.FakeRender on 127.0.0.1:P, asks
it GET /health as the launcher does before ready, and answers with the launcher's own
server_args and server_env, the fake's listener and its start-up log, that request's access line
in it. From then on it looks every --log-interval seconds for the fake's new log lines, which
it streams, and sends a memory event once --memory-interval seconds have passed. Once stdin
ends or stop comes, it stops serving and sends the end line, the last it writes, after every
line the fake logged, as the launcher does. Its stderr says when the fake starts and stops
serving (SERVING, STOPPED), which the tests' netstat reads, and how many pings it read.

Trouble for the tests: --refuse-boot; --copy-differs NAME, a wrong hash for that copy;
--facts JSON, facts changed; --start-error TEXT, start's refusal; --available BYTES, the VM's
MemAvailable, which start compares with min_available as the launcher does;
--no-content-format, a start-up log without its content-format line; --render JSON, keyword
arguments for FakeRender; and --inject KIND with --after N, what happens once N render requests
for the served model came: the end line the launcher would send for net, exit or heartbeat, a
memory event below the floor for memory, and for port EXPOSED on stderr, from which the tests'
netstat shows the port off loopback on Windows. The launcher stops the server before it sends
an end line, so STOPPED goes to stderr first: from then on that netstat shows no port. The
request that brings it is answered half a second later, once vllm-lab has read it; a run that
has not read an event by then asks for more, and that next request waits 5 s. With crash, the
end line is exit's, and the request is not answered.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import http.client
import importlib
import importlib.util
import json
import posixpath
import socket
import socketserver
import sys
import threading
import time
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import IO, Any

TESTS = Path(__file__).resolve().parent
SRC = TESTS.parent / "src"
LAUNCHER = SRC / "seamcheck" / "_vllm_render.py"
SERVED_MODEL = "seamcheck"
GIB = 2**30
PID = 4243
SERVING = "the fake render server listens"
STOPPED = "the fake render server stopped"
EXPOSED = "the fake render server's port shows off loopback"
BOOT_REFUSAL = "boot.py: the launcher's sha256 is not SHA256"
# The hash of the distro's lock that the facts name; the tests' lab.json names it too.
LOCK_SHA256 = "4c" * 32
# The facts script's answer, in its order; facts() fills in the date and the time.
FACTS: dict[str, Any] = {
    "versions": {
        "python": "3.12.0",
        "vllm": "0.35.0+cpu",
        "transformers": "5.25.1",
        "tokenizers": "0.0.0",
        "jinja2": "0.0.0",
        "torch": "0.0.0+cpu",
        "huggingface_hub": "0.0.0",
    },
    "device": "cpu",
    "torch_cuda": None,
    "torch_hip": None,
    "cuda_available": False,
    "xpu_available": False,
    "zentorch": False,
    "entry_points": {},
    "lock_sha256": LOCK_SHA256,
    "date": None,
    "now": None,
    "tz": "UTC",
    "cpu_flags": {"avx2": True, "avx512f": False},
    "kernel": "0.0.0-toy",
    "dxg": False,
    "wsl_interop": None,
    "wsl_lib": None,
}
# What the launcher's watch would find, for --inject net.
NET_PROBLEM = "process 4243 has a connection to 192.0.2.7:443"


def no_host_lookup(name: str = "") -> str:
    """The fake's socket.getfqdn. GitHub's macOS runners take about 35 s in each new process to
    answer one, longer than vllm-lab waits for start, so the fake looks up no host name, and
    one that it did would fail start on every platform."""
    raise AssertionError(f"the fake looked up the name of {name!r}")


def load_launcher() -> ModuleType:
    """_vllm_render.py, loaded by path for its server_args, server_env and SNAPSHOT_FILES."""
    spec = importlib.util.spec_from_file_location("lab_script_vllm_render", LAUNCHER)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {LAUNCHER.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Refused(Exception):
    """An op the fake refuses, as the launcher refuses one."""


class FakeLauncher:
    """The launcher's protocol over the fake's stdin and stdout, with FakeRender as the server."""

    def __init__(
        self, args: argparse.Namespace, stdout: IO[bytes], launcher: ModuleType, build: ModuleType
    ) -> None:
        self.args = args
        self.stdout = stdout
        self.launcher = launcher
        self.build = build
        self.pings = 0
        self.renders = 0
        self.ended = False
        self.started = time.monotonic()
        self.run: str | None = None
        self.venv: str | None = None
        self.server: Any = None
        self.shown = 0
        self._out = threading.Lock()
        self._log = threading.Lock()
        self._state = threading.Lock()
        self._stop = threading.Event()

    def send(self, message: dict[str, Any], *, last: bool = False) -> None:
        """One line on stdout; none after the end line."""
        line = json.dumps(message, ensure_ascii=True).encode("ascii") + b"\n"
        with self._out:
            if self.ended:
                return
            self.ended = last
            self.stdout.write(line)
            self.stdout.flush()

    def pass_on_log(self) -> None:
        """The lines the fake logged since the last look, each once and in order."""
        with self._log:
            lines = self.server.log[self.shown :] if self.server is not None else []
            self.shown += len(lines)
            for line in lines:
                self.send({"event": "log", "line": line})

    def end(self, why: str, code: int | None = None, problems: Sequence[str] = ()) -> None:
        # The launcher reads the server's log to its end before it sends its end line, and
        # vllm-lab judges the log it has by then.
        self.pass_on_log()
        polls = max(1, int((time.monotonic() - self.started) / 0.1))
        end = {"why": why, "code": code, "polls": polls, "problems": list(problems), "left": []}
        self.send({"event": "end", **end}, last=True)

    def serve(self, stdin: IO[bytes]) -> None:
        why = "eof"
        for raw in iter(stdin.readline, b""):
            request = json.loads(raw)
            op = request.get("op")
            if op == "ping":
                self.pings += 1
            elif op == "stop":
                why = "stop"
                break
            else:
                self.handle(request)
        self._stop.set()
        if self.server is not None:
            self.server.close()
            print(STOPPED, file=sys.stderr, flush=True)
        self.end(why)

    def handle(self, request: dict[str, Any]) -> None:
        ops: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "hello": self.hello,
            "files": self.files,
            "facts": self.facts,
            "start": self.start,
        }
        op = request.get("op")
        if op not in ops:
            self.send({"id": request.get("id"), "error": f"unknown op {op!r}"})
            return
        try:
            answer = ops[op](request)
        except Refused as err:
            self.send({"id": request.get("id"), "error": str(err)})
            return
        except Exception as err:
            self.send({"id": request.get("id"), "error": f"{type(err).__name__}: {err}"})
            return
        self.send({"id": request.get("id"), "ok": answer})
        if op == "start":
            threading.Thread(target=self.stream, daemon=True).start()

    def hello(self, request: dict[str, Any]) -> dict[str, Any]:
        self.venv = request["venv"]
        self.run = posixpath.join(request["run_root"], request["run_id"])
        return {"run": self.run, "python": "3.12.0", "pid": PID - 1}

    def files(self, request: dict[str, Any]) -> dict[str, Any]:
        hashes = {}
        for name, text in request["files"].items():
            digest = hashlib.sha256(base64.b64decode(text)).hexdigest()
            hashes[name] = "0" * 64 if name == self.args.copy_differs else digest
        return {"sha256": hashes}

    def facts(self, request: dict[str, Any]) -> dict[str, Any]:
        now = datetime.datetime.now(datetime.UTC)
        date = {"date": now.strftime("%d %B %Y"), "now": now.isoformat(timespec="seconds")}
        facts = {**FACTS, **date}
        for change in self.args.facts:
            facts.update(json.loads(change))
        return {"facts": facts, "log": ["INFO the toy venv's facts"]}

    def start(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.args.start_error:
            raise Refused(self.args.start_error)
        # As the launcher reads it: a min_available that is not an integer is refused.
        floor = self.launcher.argument(request, "min_available", int)
        if self.args.available < floor:
            raise Refused(f"the VM has {self.args.available} bytes available, below {floor}")
        mode = request["mode"]
        self.server = self.render_server(mode)
        print(SERVING, file=sys.stderr, flush=True)
        self.health()
        log = list(self.server.log)
        self.shown = len(log)
        if self.args.no_content_format:
            log = [line for line in log if "content format" not in line]
        return {
            "pid": PID,
            "args": self.launcher.server_args(self.venv, self.run, mode),
            "env": self.launcher.server_env(self.venv, self.run, iomp=False),
            "listeners": [f"127.0.0.1:{self.args.port}"],
            "log": log,
        }

    def render_server(self, mode: str) -> Any:
        """FakeRender on 127.0.0.1:--port, counting the render requests for the served model."""
        fake, port = self, self.args.port

        class OnPort(ThreadingHTTPServer):
            def __init__(
                self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler]
            ) -> None:
                super().__init__((address[0], port), handler)

            def server_bind(self) -> None:
                # TCPServer's bind alone: HTTPServer's also looks up the host's name
                # (socket.getfqdn), which on GitHub's macOS runners takes about 35 s in each new
                # process, longer than vllm-lab waits for start.
                socketserver.TCPServer.server_bind(self)
                self.server_name, self.server_port = "127.0.0.1", port

        class Render(self.build.FakeRender):
            def _render(self, endpoint: str, body: dict[str, Any]) -> tuple[int, Any]:
                if body.get("model", SERVED_MODEL) == SERVED_MODEL:
                    fake.rendered()
                return super()._render(endpoint, body)

        self.build.ThreadingHTTPServer = OnPort
        options = json.loads(self.args.render) if self.args.render else {}
        return Render(mode=mode, **options)

    def health(self) -> None:
        """GET /health, as the launcher waits for it before ready: its access line goes into
        the start-up log."""
        connection = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=60)
        try:
            connection.request("GET", "/health")
            connection.getresponse().read()
        finally:
            connection.close()

    def rendered(self) -> None:
        kind = self.args.inject
        with self._state:
            self.renders += 1
            later = self.renders - self.args.after
        if kind and kind != "port" and later == 1:
            # Only a run that has not read the event yet asks for more: give it time to.
            time.sleep(5)
        if not kind or later != 0:
            return
        if kind == "memory":
            low = {"available": 100 * 2**20, "rss": 2**20, "hwm": 2**21, "processes": 1}
            self.send({"event": "memory", **low})
        elif kind == "port":
            print(EXPOSED, file=sys.stderr, flush=True)
        else:
            print(STOPPED, file=sys.stderr, flush=True)
            died = kind in ("exit", "crash")
            problems = [NET_PROBLEM] if kind == "net" else []
            self.end("exit" if died else kind, 1 if died else None, problems)
            if kind == "crash":
                raise ConnectionAbortedError("the server died before it answered")
        time.sleep(0.5)

    def stream(self) -> None:
        """Every --log-interval seconds, the fake's new log lines, and a memory event once
        --memory-interval seconds have passed."""
        due = time.monotonic() + self.args.memory_interval
        while not self._stop.wait(self.args.log_interval):
            self.pass_on_log()
            if time.monotonic() >= due:
                memory = {"available": self.args.available, "rss": 2**20, "hwm": 2**21}
                self.send({"event": "memory", **memory, "processes": 1})
                due += self.args.memory_interval


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="_fake_vllm_launcher.py")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--refuse-boot", action="store_true")
    parser.add_argument("--copy-differs")
    parser.add_argument("--facts", action="append", default=[])
    parser.add_argument("--start-error")
    parser.add_argument("--available", type=int, default=4 * GIB)
    parser.add_argument("--no-content-format", action="store_true")
    parser.add_argument("--render")
    kinds = ("net", "exit", "crash", "heartbeat", "memory", "port")
    parser.add_argument("--inject", choices=kinds)
    parser.add_argument("--after", type=int, default=1)
    parser.add_argument("--log-interval", type=float, default=0.05)
    parser.add_argument("--memory-interval", type=float, default=0.2)
    parser.add_argument("sha256")
    parser.add_argument("length", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    source = stdin.read(args.length)
    if args.refuse_boot or hashlib.sha256(source).hexdigest() != args.sha256:
        print(BOOT_REFUSAL, file=sys.stderr)
        return 3
    sys.path[:0] = [str(TESTS), str(SRC)]
    socket.getfqdn = no_host_lookup
    fake = FakeLauncher(args, stdout, load_launcher(), importlib.import_module("_build"))
    try:
        fake.serve(stdin)
    finally:
        print(f"pings: {fake.pings}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
