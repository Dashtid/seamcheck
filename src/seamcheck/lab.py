"""Start and stop a stock llama-server for a probe run, bound to this machine only.

The lab server listens on 127.0.0.1, serves one slot, saves slots and logs
rendered prompts into the run's work directory, never downloads anything
(--offline), never loads a multimodal projector (--no-mmproj), keeps no
host-memory prompt cache (--cache-ram 0) and serves no web UI (--no-ui). It
starts without the caller's llama.cpp and Hugging Face environment variables,
which llama-server would otherwise read as options (LLAMA_ARG_CONNECT opens a
peer-to-peer tunnel, LLAMA_ARG_RPC sends work to other machines). It does not
start at all while a llama.cpp config file lies where llama-server looks for
one: the options in it would apply too, and no record would show them.

The server is stopped on normal exit, on errors and on Ctrl+C. If the Python
process itself is killed outright, the server keeps running on 127.0.0.1 until
it is stopped by hand; the next lab run refuses the busy port rather than
probing a server it did not start.

Asked to, the server starts with --no-chat-input-special: llama-server then
marks the string values of a chat request as input, tokenizes what keeps that
mark through the template with special-token parsing off, and tokenizes the
template's own text with it on, as before, but apart from the marked text, so
no token spans the edge between the two. It never marks an object key, and
with parsing off llama.cpp's tokenizer still matches user-defined tokens. A
build without that option refuses to start.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import socket
import struct
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .client import Client, ServerError
from .probe import SLOT_FILE

HOST = "127.0.0.1"
_DROPPED_ENV_PREFIXES = ("LLAMA_", "GGML_", "HF_", "HUGGING_FACE_")
# llama-server's option that marks the string values of chat requests as input
# and tokenizes what keeps that mark through the template with special-token
# parsing off (llama.cpp PR 32033, merged 12 December 2026), and a record's
# engine mode for a run started with it.
NO_CHAT_INPUT_SPECIAL = "--no-chat-input-special"
NO_CHAT_INPUT_SPECIAL_MODE = "no-chat-input-special"
# The folders llama-server looks in for a config.ini, below the system's folder for settings and
# the user's own (llama.cpp common/arg.cpp, common_params_apply_system_config). Older builds know
# the first name only; a newer one reads both, and moves the user's file from the first to the
# second.
_CONFIG_FOLDERS = ("llama.cpp", "llama")
_SYSTEM_CONFIG = "/etc"


def server_env(environ: Mapping[str, str]) -> dict[str, str]:
    """The environment for the lab server: the caller's, minus engine settings."""
    return {k: v for k, v in environ.items() if not k.upper().startswith(_DROPPED_ENV_PREFIXES)}


def config_files(
    environ: Mapping[str, str], *, windows: bool = sys.platform == "win32"
) -> list[str]:
    """The config files llama-server would take options from, before its command line."""
    if windows:
        roots = [environ.get("PROGRAMDATA"), environ.get("APPDATA")]
    else:
        home = environ.get("HOME") or os.path.expanduser("~")
        roots = [_SYSTEM_CONFIG, environ.get("XDG_CONFIG_HOME") or os.path.join(home, ".config")]
    places = [
        os.path.join(root, folder, "config.ini")
        for root in roots
        if root
        for folder in _CONFIG_FOLDERS
    ]
    return [place for place in places if os.path.exists(place)]


def refuse_config_files() -> None:
    """Raise while a config file would set options for the server that no record shows."""
    found = config_files(os.environ)
    if found:
        raise RuntimeError(
            f"llama-server would take options from {', '.join(found)}, and no record would "
            "show them; move the file away for the run"
        )


@dataclass
class LabServer:
    proc: subprocess.Popen[bytes]
    base_url: str
    slot_dir: Path
    prompts_dir: Path
    log_path: Path
    args_redacted: list[str]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def engine_version(exe: Path) -> str:
    """The build lines of `llama-server --version`: version, build, commit, compiler.

    Only those two lines are kept; anything else the binary prints stays out of
    the record. A config file is refused here too: llama-server reads it before
    it prints them.
    """
    refuse_config_files()
    out = subprocess.run(  # noqa: S603 - the user names their own server binary
        [str(exe), "--version"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=server_env(os.environ),
    )
    lines = [line.strip() for line in (out.stdout + out.stderr).splitlines()]
    kept = [line for line in lines if line.startswith(("version:", "built with"))]
    return " | ".join(kept)[:300]


def build_args(
    exe: Path,
    model: Path,
    work_dir: Path,
    *,
    port: int,
    ctx: int,
    threads: int | None,
    chat_input_special: bool = True,
) -> tuple[list[str], list[str]]:
    """The command line, and the same with local paths replaced by placeholders.

    Without `chat_input_special`, both carry NO_CHAT_INPUT_SPECIAL.
    """
    slot_dir = work_dir / "slots"
    prompts_dir = work_dir / "prompts"
    tail = [
        "--host", HOST,
        "--port", str(port),
        "-c", str(ctx),
        "-np", "1",
        "--no-ui",
        "--offline",
        "--no-mmproj",
        "--cache-ram", "0",
    ]  # fmt: skip
    if threads:
        tail += ["-t", str(threads)]
    if not chat_input_special:
        tail.append(NO_CHAT_INPUT_SPECIAL)
    args = [str(exe), "-m", str(model), *tail]
    args += ["--slot-save-path", str(slot_dir), "--log-prompts-dir", str(prompts_dir)]
    redacted = ["llama-server", "-m", "<model.gguf>", *tail]
    redacted += ["--slot-save-path", "<work>/slots", "--log-prompts-dir", "<work>/prompts"]
    return args, redacted


def wait_ready(client: Client, proc: subprocess.Popen[bytes], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last = "no answer yet"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode} during start-up")
        try:
            health = client.get("/health")
            if isinstance(health, dict) and health.get("status") == "ok":
                return
            last = repr(health)
        except ServerError as err:
            last = str(err)
        except (OSError, ValueError, http.client.HTTPException) as err:
            last = repr(err)[:300]
        time.sleep(0.5)
    raise TimeoutError(f"llama-server not ready after {timeout:.0f}s ({last})")


def port_in_use(port: int) -> bool:
    """True if something already accepts connections on HOST:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        if sock.connect_ex((HOST, port)) != 0:
            return False
        # On a free port of the system's own range, the socket may have been given that
        # very port and be connected to itself.
        own: int = sock.getsockname()[1]
        if own == port:
            # Reset, not closed: a socket left in TIME_WAIT would keep the server off the port
            # for a minute on Linux.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        return own != port


def check_identity(client: Client, model: Path) -> None:
    """Confirm the server that answers is the one just started, by its model path.

    The path is compared in memory only; it is never written to a record.
    """
    props = client.get("/props")
    served = props.get("model_path") if isinstance(props, dict) else None
    if not isinstance(served, str) or Path(served).resolve() != model.resolve():
        raise RuntimeError("the server answering on the lab port is not the one seamcheck started")


def start(
    exe: Path,
    model: Path,
    work_dir: Path,
    *,
    port: int = 9931,
    ctx: int = 4096,
    threads: int | None = None,
    ready_timeout: float = 300.0,
    chat_input_special: bool = True,
) -> LabServer:
    if port_in_use(port):
        raise RuntimeError(f"port {port} on {HOST} is already in use; pick another with --port")
    refuse_config_files()
    # The server runs with the work directory as its cwd, so every path it is
    # given must be absolute.
    exe, model, work_dir = exe.resolve(), model.resolve(), work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    args, redacted = build_args(
        exe,
        model,
        work_dir,
        port=port,
        ctx=ctx,
        threads=threads,
        chat_input_special=chat_input_special,
    )
    (work_dir / "slots").mkdir(exist_ok=True)
    (work_dir / "prompts").mkdir(exist_ok=True)
    log_path = work_dir / "llama-server.log"
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(  # noqa: S603 - the user names their own server binary
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=work_dir,
            env=server_env(os.environ),
        )
    server = LabServer(
        proc=proc,
        base_url=f"http://{HOST}:{port}",
        slot_dir=work_dir / "slots",
        prompts_dir=work_dir / "prompts",
        log_path=log_path,
        args_redacted=redacted,
    )
    try:
        client = Client(server.base_url, timeout=10)
        wait_ready(client, proc, ready_timeout)
        check_identity(client, model)
    except BaseException:
        stop(server)
        raise
    return server


def stop(server: LabServer) -> None:
    if server.proc.poll() is None:
        server.proc.terminate()
        try:
            server.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.proc.kill()
            server.proc.wait(timeout=30)
    # The prober's slot file holds KV state and is large; the record keeps
    # what matters. Only seamcheck's own file name is touched.
    try:
        (server.slot_dir / SLOT_FILE).unlink(missing_ok=True)
    except OSError:
        pass
