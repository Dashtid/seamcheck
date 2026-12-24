"""Start and stop a stock Ollama for a probe run: CPU only, on this machine only.

`ollama serve` runs with an environment built from nothing (lab_env): every
profile, temp, config and model path points into the run's work directory,
cloud features are off, one model stays loaded with one slot, and the
llama-server child that Ollama starts for the model (the runner) inherits
LLAMA_ARG_SLOT_SAVE_PATH, which turns the runner's slot saves on.

Before anything starts, the Ollama folder must hold no GPU backend or driver
and lib/ollama no subfolder: Ollama's device discovery loads whatever it
finds there at start-up. The work directory must not change a llama-server
unseen either: run/, the current folder of every one Ollama starts, must be
empty, and no llama.cpp config file may sit in the lab's PROGRAMDATA or
APPDATA. After start-up the serve log must show cloud features off, CPU-only
compute and no VRAM, and the server must listen on 127.0.0.1 only; otherwise
it is stopped and the run refused.

The model is imported over HTTP from the local GGUF file, never pulled. In
native mode llama.cpp renders the GGUF's Jinja template. In go-template mode a
second model on the same blob carries the Go template file, and Ollama renders
every prompt itself. Each mode gets a serve process of its own: Ollama keys
runners by blob path and reuses one without checking its template setting, so
two models must never share a runner.

The server is stopped by its PID only. Its runner sits in Ollama's
kill-on-close job object and exits with it, which is confirmed on the
runner's port afterwards. Nothing is ever stopped by image name.

Without chat_input_special, lab_env adds LLAMA_ARG_CHAT_INPUT_SPECIAL=0, which
Ollama passes to every llama-server it starts and llama.cpp reads as its
--no-chat-input-special option; Ollama has no setting of its own for it. A
runner build without that option ignores the variable and says nothing, so
start() hands the lab over only once the runner's own output in the serve log
shows the option's warning, and refuses that warning in every other run.
Go-template mode is refused with the option: Ollama starts that runner with
--no-jinja, which llama-server refuses together with the option, and posts
every prompt it renders to /completion, which the option does not cover.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import ntpath
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any

from .client import Client, ServerError
from .lab import NO_CHAT_INPUT_SPECIAL, NO_CHAT_INPUT_SPECIAL_MODE, port_in_use, sha256_file
from .markers import NEVER_SEND, check_sendable
from .ollama_channels import OLLAMA_NEVER_SEND
from .probe import SLOT_FILE

HOST = "127.0.0.1"
DEFAULT_PORT = 11500
NATIVE = "native"
GO_TEMPLATE = "go-template"
MODES = (NATIVE, GO_TEMPLATE)
# The variable that turns llama-server's --no-chat-input-special on when it is 0
# (llama.cpp b13494 common/arg.cpp:3959-3967), and the engine mode of a native
# run's record with it. The option is not a mode of its own: Ollama renders the
# prompts as in native mode, and only a native runner can take it.
CHAT_INPUT_SPECIAL_ENV = "LLAMA_ARG_CHAT_INPUT_SPECIAL"
NATIVE_NO_CHAT_INPUT_SPECIAL = f"{NATIVE} {NO_CHAT_INPUT_SPECIAL_MODE}"
# Every engine mode a record can name, and the mode each renders its prompts in.
RECORD_MODES = (NATIVE, GO_TEMPLATE, NATIVE_NO_CHAT_INPUT_SPECIAL)
RENDER_MODE = {NATIVE: NATIVE, GO_TEMPLATE: GO_TEMPLATE, NATIVE_NO_CHAT_INPUT_SPECIAL: NATIVE}
NATIVE_ONLY_REFUSAL = (
    "--no-chat-input-special goes with native mode only: Ollama starts a go-template runner "
    "with --no-jinja, which llama-server refuses with that option, and posts every rendered "
    "prompt to /completion, which the option does not cover"
)
# The release whose request types the Ollama channel table was checked against.
VERIFIED_VERSION = "0.40.25"

# The work directory's layout; every path in lab_env lies below it.
WORK_DIRS = (
    ("home",),
    ("home", "AppData", "Roaming"),
    ("home", "AppData", "Local"),
    ("programdata",),
    ("models",),
    ("tmp",),
    ("slots",),
    ("run",),
    ("logs",),
)

# File names of GPU drivers and runtimes. One next to ollama.exe or under
# lib/ollama stops the lab before anything starts.
GPU_PREFIXES = (
    "cublas",
    "cudart",
    "nvcuda",
    "nvml",
    "rocblas",
    "hipblas",
    "amdhip64",
    "vulkan-1",
)
# The only ggml files allowed there. llama-server loads every ggml-<name>
# backend it finds (cuda, hip, vulkan, opencl, sycl, rpc and more), and Ollama
# treats any ggml library but these as a GPU backend too.
CPU_GGML_PREFIXES = ("ggml-base", "ggml-cpu", "libggml-base", "libggml-cpu")

# llama.cpp applies a config.ini from each of these folders, its PROGRAMDATA
# and APPDATA locations under lab_env, to every llama-server Ollama starts,
# before the environment and the command line.
LLAMA_CONFIG_DIRS = (("programdata", "llama.cpp"), ("home", "AppData", "Roaming", "llama.cpp"))

# Ollama logs this message, with the runner's command line, whenever it starts one.
RUNNER_LINE = 'msg="starting llama-server"'
# What the runner itself writes into the serve log (llama.cpp b13494
# tools/server/server.cpp): with --no-chat-input-special, a warning (294) or,
# with --no-jinja as well, a refusal before it exits (291); and the address it
# listens on (430), which it writes once the model has loaded, after every
# start-up line.
OPTION_WARNING = "--no-chat-input-special is experimental and not a security feature"
OPTION_REFUSED = "--no-chat-input-special is not compatible with --no-jinja"
RUNNER_LISTENING = "listening on http://"
# The runner flags that set the option. On the command line they beat the variable.
CHAT_INPUT_SPECIAL_FLAGS = frozenset({"--chat-input-special", NO_CHAT_INPUT_SPECIAL})

# The fixed Windows locations the lab's environment needs, built from parts.
_SYSTEM_DRIVE = "C:"
_SYSTEM_ROOT = ntpath.join(_SYSTEM_DRIVE + ntpath.sep, "Windows")
_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_PLACEHOLDERS = ("<work>", "<ollama>")
# Whatever still looks like a local path once the roots are replaced: a
# leading slash, a drive, any backslash. It is dropped whole from a record.
_PATHLIKE = re.compile(r"^[/\\]|[A-Za-z]:[/\\]|\\")


class RunnerError(RuntimeError):
    """The runner Ollama started cannot be found, or is not the one this run expects."""


def lab_env(
    work_dir: Path, *, port: int = DEFAULT_PORT, ctx: int = 4096, chat_input_special: bool = True
) -> dict[str, str]:
    """The whole environment of `ollama serve`, built from nothing and never inherited.

    Profile, temp, config and model paths lie under the work directory, so
    Ollama and its runner write nothing outside it. Booleans are written as 0
    or 1: Ollama reads any value Go's ParseBool rejects as true.

    Without `chat_input_special` it also holds CHAT_INPUT_SPECIAL_ENV=0, which
    Ollama passes to every llama-server it starts; nothing else changes. Every
    llama-server would refuse to start on a value llama.cpp cannot read as a
    boolean, so the value is always 0.
    """

    def under(*parts: str) -> str:
        return str(work_dir.joinpath(*parts))

    env = {
        "SystemRoot": _SYSTEM_ROOT,
        "windir": _SYSTEM_ROOT,
        "SystemDrive": _SYSTEM_DRIVE,
        "PATH": ntpath.join(_SYSTEM_ROOT, "System32") + ";" + _SYSTEM_ROOT,
        "USERPROFILE": under("home"),
        "HOME": under("home"),
        "APPDATA": under("home", "AppData", "Roaming"),
        "LOCALAPPDATA": under("home", "AppData", "Local"),
        "PROGRAMDATA": under("programdata"),
        "ALLUSERSPROFILE": under("programdata"),
        "TMP": under("tmp"),
        "TEMP": under("tmp"),
        "OLLAMA_HOST": f"{HOST}:{port}",
        "OLLAMA_MODELS": under("models"),
        "OLLAMA_NO_CLOUD": "1",
        "OLLAMA_NOPRUNE": "1",
        "OLLAMA_DEBUG": "1",
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "OLLAMA_KEEP_ALIVE": "-1",
        "OLLAMA_CONTEXT_LENGTH": str(ctx),
        "OLLAMA_VULKAN": "0",
        "OLLAMA_LLM_LIBRARY": "cpu",
        "LLAMA_ARG_SLOT_SAVE_PATH": under("slots"),
        "LLAMA_ARG_CACHE_RAM": "0",
    }
    if not chat_input_special:
        env[CHAT_INPUT_SPECIAL_ENV] = "0"
    return env


def record_mode(mode: str, chat_input_special: bool) -> str:
    """The engine mode a run's record names: its mode, or for a native run without
    `chat_input_special`, NATIVE_NO_CHAT_INPUT_SPECIAL. Go-template mode cannot take
    the option."""
    if chat_input_special:
        return mode
    if mode != NATIVE:
        raise ValueError(NATIVE_ONLY_REFUSAL)
    return NATIVE_NO_CHAT_INPUT_SPECIAL


def _gpu_file(name: str) -> bool:
    """A GPU driver or runtime, or a ggml backend other than the CPU's."""
    low = name.lower()
    if low.startswith(("ggml-", "libggml-")):
        return not low.startswith(CPU_GGML_PREFIXES)
    return low.startswith(GPU_PREFIXES)


def check_cpu_only(exe: Path) -> None:
    """Refuse an Ollama folder that could load a GPU backend or driver.

    At start-up Ollama's device discovery loads every backend it finds under
    lib/ollama, subfolders included, whatever the device variables say. The
    lab runs only the CPU files, and its runner must be lib/ollama's
    llama-server.exe: without it Ollama looks for one elsewhere, its current
    folder included.
    """
    if not exe.is_file():
        raise RuntimeError(f"{exe.name} is not a file")
    lib = exe.parent / "lib" / "ollama"
    if not lib.is_dir():
        raise RuntimeError(f"there is no lib/ollama folder next to {exe.name}")
    entries = list(lib.iterdir())
    subfolders = sorted(p.name for p in entries if p.is_dir())
    if subfolders:
        raise RuntimeError(
            f"lib/ollama has subfolders ({', '.join(subfolders)}); the lab runs the CPU files only"
        )
    files = [p for p in (*exe.parent.iterdir(), *entries) if p.is_file()]
    gpu = sorted(p.name for p in files if _gpu_file(p.name))
    if gpu:
        raise RuntimeError(f"GPU backend or driver files next to Ollama: {', '.join(gpu)}")
    if not (lib / "llama-server.exe").is_file():
        raise RuntimeError("lib/ollama holds no llama-server.exe, the only runner the lab allows")


def check_work_dir(work_dir: Path) -> None:
    """Refuse a work directory that could change Ollama's llama-servers unseen.

    Every llama-server Ollama starts, the runner and the discovery ones, runs
    in run/ and loads ggml backends from its current folder, so run/ must be
    empty. Nor may a llama.cpp config file wait in the lab's PROGRAMDATA or
    APPDATA: it would set runner options that no record shows.
    """
    if any((work_dir / "run").iterdir()):
        raise RuntimeError(
            "run/ in the work directory is not empty; every llama-server Ollama starts runs "
            "there and loads libraries from it"
        )
    found = ["/".join(parts) for parts in LLAMA_CONFIG_DIRS if work_dir.joinpath(*parts).exists()]
    if found:
        raise RuntimeError(
            f"the work directory holds {', '.join(found)}; llama.cpp would apply a config "
            "file from it to every runner"
        )


# --- start-up checks --------------------------------------------------------

_CPU_LIBRARY = re.compile(r"(?:^|\s)library=cpu(?:\s|$)")


def check_startup_log(text: str) -> None:
    """Fail closed unless the serve log shows cloud features off, CPU-only compute, no VRAM."""
    lines = text.splitlines()
    problems = []
    if not any("Ollama cloud disabled: true" in line for line in lines):
        problems.append("no 'Ollama cloud disabled: true' line")
    compute = [line for line in lines if 'msg="inference compute"' in line]
    if not compute:
        problems.append("no 'inference compute' line")
    elif not all(_CPU_LIBRARY.search(line) for line in compute):
        problems.append("an 'inference compute' line names a library other than cpu")
    vram = [line for line in lines if 'msg="vram-based default context"' in line]
    if not vram:
        problems.append("no 'vram-based default context' line")
    elif not all('total_vram="0 B"' in line for line in vram):
        problems.append("the default context rests on VRAM other than 0 B")
    if problems:
        raise RuntimeError("Ollama start-up checks failed: " + "; ".join(problems))


def runner_output(text: str) -> str:
    """The serve log after its newest 'starting llama-server' line: what the current runner
    wrote, with whatever Ollama logged meanwhile."""
    lines = text.splitlines()
    starts = [n for n, line in enumerate(lines) if RUNNER_LINE in line]
    if not starts:
        raise RunnerError("the serve log names no runner")
    return "\n".join(lines[starts[-1] + 1 :])


def check_option_log(text: str, chat_input_special: bool) -> None:
    """Fail closed unless the current runner's own output shows the option as the run set it.

    Only what follows the newest runner line counts. The runner must not have
    refused the option, and must have logged the address it listens on, which
    comes after every start-up line. Then the option's warning must be there
    exactly when the run asked for the option (`chat_input_special` off): a
    runner build without it ignores the variable, and nothing else would show it.
    """
    output = runner_output(text)
    if OPTION_REFUSED in output:
        raise RunnerError(
            "the runner refused --no-chat-input-special: it is not compatible with --no-jinja"
        )
    if RUNNER_LISTENING not in output:
        raise RunnerError(
            "the runner has not logged the address it listens on, so its start-up lines may "
            "not all be in the serve log yet"
        )
    warned = OPTION_WARNING in output
    if not chat_input_special and not warned:
        raise RunnerError(
            "the runner logged no --no-chat-input-special warning: a runner build without that "
            f"option ignores {CHAT_INPUT_SPECIAL_ENV}, and nothing else would show it"
        )
    if chat_input_special and warned:
        raise RunnerError(
            "the runner logged the --no-chat-input-special warning in a run that did not ask "
            "for the option"
        )


def listening_addresses(netstat_text: str, pid: int) -> list[str]:
    """Local addresses of the TCP sockets process `pid` listens on, from `netstat -ano`."""
    found = []
    for line in netstat_text.splitlines():
        parts = line.split()
        if (
            len(parts) == 5
            and parts[0].upper() in ("TCP", "TCPV6")
            and parts[3] == "LISTENING"
            and parts[4] == str(pid)
        ):
            found.append(parts[1])
    return found


def check_loopback_only(addresses: list[str], port: int) -> None:
    """The serve process must listen on HOST:port, and on nothing outside HOST."""
    if f"{HOST}:{port}" not in addresses:
        raise RuntimeError(f"ollama serve does not listen on {HOST}:{port}")
    beyond = sorted(a for a in addresses if not a.startswith(f"{HOST}:"))
    if beyond:
        raise RuntimeError(f"ollama serve listens beyond {HOST}: {', '.join(beyond)}")


def _netstat() -> str:
    exe = ntpath.join(_SYSTEM_ROOT, "System32", "netstat.exe")
    out = subprocess.run(  # noqa: S603 - a fixed system tool, fixed arguments
        [exe, "-ano"], capture_output=True, timeout=120, check=False
    )
    return out.stdout.decode("ascii", errors="replace")


# --- HTTP with the lab server -------------------------------------------------


def _http(
    port: int,
    method: str,
    path: str,
    body: Any = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 900.0,
) -> tuple[int, bytes]:
    """One plain HTTP exchange with HOST:port. http.client uses no proxy and follows no redirect."""
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout, blocksize=1 << 20)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _error_text(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace")
    try:
        data = json.loads(text)
    except ValueError:
        return text[:300]
    if isinstance(data, dict) and isinstance(data.get("error"), str):
        return str(data["error"])[:300]
    return text[:300]


def wait_ready(client: Client, proc: subprocess.Popen[bytes], timeout: float) -> str:
    """Wait until GET /api/version answers, and return the version it names."""
    deadline = time.monotonic() + timeout
    last = "no answer yet"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ollama serve exited with code {proc.returncode} during start-up")
        try:
            answer = client.get("/api/version")
            if isinstance(answer, dict) and isinstance(answer.get("version"), str):
                return str(answer["version"])
            last = repr(answer)[:200]
        except ServerError as err:
            last = str(err)
        except (OSError, ValueError, http.client.HTTPException) as err:
            last = type(err).__name__
        time.sleep(0.5)
    raise TimeoutError(f"ollama serve not ready after {timeout:.0f}s ({last})")


# --- the model ----------------------------------------------------------------


@dataclass(frozen=True)
class ModelSetup:
    """The Ollama model a run probes, where its prompt template comes from, what it can do."""

    name: str
    model_sha256: str
    template_source: str
    template_sha256: str | None = None
    template_bytes: int | None = None
    capabilities: tuple[str, ...] | None = None  # as /api/show reports them
    # The Go template's text as Ollama got it; read by the run, never recorded.
    template_text: str | None = None


# Recorded with every run. No request sets think, so Ollama picks it: on for a
# model with the thinking capability, unless the model's thinking metadata
# names a default (Ollama v0.40.25: server/routes.go:524-528 for /api/generate,
# 3274-3304 for /api/chat, which the compatible APIs reach;
# model/renderers/thinking.go:34-54).
THINK_NOTE = (
    "seamcheck sends no think field, so Ollama's default applies: thinking on for a model "
    "whose capabilities include thinking, unless the model's own metadata sets a default"
)


def model_name(gguf: Path, mode: str) -> str:
    """The lab's model name: seamcheck-<file stem, lower case>-native or -gotemplate."""
    stem = re.sub(r"[^a-z0-9_.-]+", "-", gguf.stem.lower()).strip("-.")
    name = f"seamcheck-{stem}-{'native' if mode == NATIVE else 'gotemplate'}"
    if not stem or len(name) > 80:
        raise ValueError(f"no usable Ollama model name from {gguf.name}")
    return name


def upload_blob(port: int, gguf: Path, sha256: str) -> None:
    """Hand Ollama the GGUF file as a blob, unless it holds that blob already."""
    path = f"/api/blobs/sha256:{sha256}"
    status, _ = _http(port, "HEAD", path)
    if status == 200:
        return
    if status != 404:
        raise RuntimeError(f"HEAD {path} answered HTTP {status}")
    headers = {
        "Content-Length": str(gguf.stat().st_size),
        "Content-Type": "application/octet-stream",
    }
    with open(gguf, "rb") as fh:
        status, raw = _http(port, "POST", path, fh, headers=headers)
    if status not in (200, 201):
        raise RuntimeError(f"the blob upload answered HTTP {status}: {_error_text(raw)}")


def create_statuses(status: int, raw: bytes) -> list[str]:
    """The status lines of a streamed /api/create answer; an error if it did not succeed."""
    if status != 200:
        raise RuntimeError(f"/api/create answered HTTP {status}: {_error_text(raw)}")
    statuses = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            raise RuntimeError("/api/create answered a line that is not JSON") from None
        if not isinstance(item, dict):
            raise RuntimeError("/api/create answered a line that is not an object")
        if "error" in item:
            raise RuntimeError(f"/api/create failed: {str(item['error'])[:300]}")
        statuses.append(str(item.get("status", "")))
    if not statuses or statuses[-1] != "success":
        raise RuntimeError(f"/api/create did not end in success: {statuses[-3:]}")
    return statuses


def create_model(port: int, request: dict[str, Any]) -> list[str]:
    """POST /api/create, asking for its status lines streamed."""
    data = json.dumps({**request, "stream": True}, ensure_ascii=False).encode("utf-8")
    status, raw = _http(
        port, "POST", "/api/create", data, headers={"Content-Type": "application/json"}
    )
    return create_statuses(status, raw)


def show_capabilities(info: Any) -> tuple[str, ...] | None:
    """The capabilities an /api/show answer lists (completion, tools, thinking, ...), if any."""
    caps = info.get("capabilities") if isinstance(info, dict) else None
    if not isinstance(caps, list) or not all(isinstance(cap, str) for cap in caps):
        return None
    return tuple(caps)


def check_template_source(info: Any, expected: str) -> None:
    """The model must render its prompts the way the mode says, with no built-in renderer."""
    source = info.get("template_source") if isinstance(info, dict) else None
    if source != expected:
        raise RuntimeError(
            f"Ollama reports template_source {source!r}; this mode needs {expected!r}"
        )
    if info.get("renderer") or info.get("parser"):
        raise RuntimeError(
            "the model has a built-in renderer or parser, which neither mode expects"
        )


def read_template(path: Path, forbidden: tuple[str, ...] = ()) -> bytes:
    """The Go template file's bytes, refused if its text holds a spelling no request may carry.

    Ollama renders the template into every prompt it sends the runner, so a
    media spelling in it, Ollama's own or one of the model's held back
    (`forbidden`), would reach the runner as if a request had carried it.
    """
    raw = path.read_bytes()
    check_sendable(raw.decode("utf-8"), NEVER_SEND + OLLAMA_NEVER_SEND + forbidden)
    return raw


def import_model(
    client: Client, port: int, gguf: Path, mode: str, template: bytes | None
) -> ModelSetup:
    """Import the GGUF over HTTP and create the model this mode probes.

    The native model carries no template of Ollama's: llama.cpp renders the
    GGUF's own. The go-template model is the native one with the template
    file's exact text, as read_template checked it, which Ollama then renders.
    The probed model's capabilities come from the same /api/show answer that
    confirms its template source.
    """
    sha = sha256_file(gguf)
    upload_blob(port, gguf, sha)
    native = model_name(gguf, NATIVE)
    statuses = create_model(port, {"model": native, "files": {gguf.name: f"sha256:{sha}"}})
    if any("autodetected" in status for status in statuses):
        raise RuntimeError("Ollama attached an autodetected template to the imported model")
    info = client.post("/api/show", {"model": native})
    check_template_source(info, "gguf_chat_template")
    if mode == NATIVE:
        return ModelSetup(native, sha, "gguf_chat_template", capabilities=show_capabilities(info))
    if template is None:
        raise ValueError("go-template mode needs a template file")
    name = model_name(gguf, GO_TEMPLATE)
    text = template.decode("utf-8")
    create_model(port, {"model": name, "from": native, "template": text})
    info = client.post("/api/show", {"model": name})
    check_template_source(info, "go_template")
    return ModelSetup(
        name,
        sha,
        "go_template",
        hashlib.sha256(template).hexdigest(),
        len(template),
        capabilities=show_capabilities(info),
        template_text=text,
    )


def load_model(client: Client, name: str) -> None:
    """Load the model with an empty prompt: Ollama starts its runner and generates nothing."""
    answer = client.post("/api/generate", {"model": name, "stream": False})
    if not isinstance(answer, dict) or answer.get("done_reason") != "load":
        raise RuntimeError("loading the model did not answer done_reason 'load'")


# --- the runner -----------------------------------------------------------------

_CMD = re.compile(r'\bcmd=("(?:[^"\\]|\\.)*"|\S+)')
_PORT = re.compile(r"(?:^|\s)--port\s+(\d+)(?=\s|$)")
_GO_ESCAPE = re.compile(r"\\(?:x([0-9a-fA-F]{2})|u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|(.))", re.S)
_GO_SIMPLE = {"a": "\a", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v"}


def go_unquote(quoted: str) -> str:
    """Undo Go's strconv.Quote, which slog's text output applies to a value with spaces."""
    if len(quoted) < 2 or not (quoted.startswith('"') and quoted.endswith('"')):
        raise RunnerError("not a quoted Go string")

    def one(match: re.Match[str]) -> str:
        digits = match.group(1) or match.group(2) or match.group(3)
        if digits:
            return chr(int(digits, 16))
        return _GO_SIMPLE.get(match.group(4), match.group(4))

    return _GO_ESCAPE.sub(one, quoted[1:-1])


def runner_command(line: str) -> str:
    """The runner's command line, from a 'starting llama-server' line of the serve log."""
    match = _CMD.search(line)
    if match is None:
        raise RunnerError("the 'starting llama-server' line carries no cmd")
    value = match.group(1)
    return go_unquote(value) if value.startswith('"') else value


def runner_port(cmd: str) -> int:
    """The --port of a runner command line."""
    match = _PORT.search(cmd)
    if match is None:
        raise RunnerError("the runner's command line names no --port")
    port = int(match.group(1))
    if not 0 < port < 65536:
        raise RunnerError(f"the runner's command line names port {port}")
    return port


def _long_flag(arg: str) -> str:
    """A command-line argument as llama.cpp reads it: in a long flag, underscores are dashes
    (b13494 common/arg.cpp:847-849)."""
    return arg.replace("_", "-") if arg.startswith("--") else arg


def check_runner(client: Client, model_sha256: str, cmd: str, mode: str) -> None:
    """Confirm the runner holds this run's model blob and renders the way the mode says.

    The model path is compared in memory only; it is never written to a
    record. No runner may carry a chat-input-special flag, in any mode: on the
    command line it beats CHAT_INPUT_SPECIAL_ENV, so the record's mode would be
    wrong. A go-template runner must run without Jinja (Ollama passes the
    rendered prompt); a native runner must render the GGUF's Jinja itself.
    """
    props = client.get("/props")
    served = props.get("model_path") if isinstance(props, dict) else None
    blob = f"sha256-{model_sha256}".lower()
    if not isinstance(served, str) or PureWindowsPath(served).name.lower() != blob:
        raise RunnerError("the llama-server on the runner port does not hold this run's model")
    flags = sorted(CHAT_INPUT_SPECIAL_FLAGS & {_long_flag(arg) for arg in cmd.split()})
    if flags:
        raise RunnerError(
            f"the runner's command line carries {', '.join(flags)}, which beats "
            f"{CHAT_INPUT_SPECIAL_ENV}, so the record would name the wrong mode"
        )
    no_jinja = "--no-jinja" in cmd.split()
    if mode == GO_TEMPLATE and not no_jinja:
        raise RunnerError("a go-template runner must start with --no-jinja")
    if mode == NATIVE and no_jinja:
        raise RunnerError("a native runner must not start with --no-jinja")


def _connect(url: str) -> Client:
    return Client(url)


class RunnerWatch:
    """Follows the serve log for the runners Ollama starts, and checks each new one.

    The newest 'starting llama-server' line names the current runner. Its
    client is made and checked again whenever a new line has appeared, so a
    runner Ollama restarted on another port is never mistaken for the old one.
    """

    def __init__(
        self,
        log_path: Path,
        *,
        model_sha256: str,
        mode: str,
        connect: Callable[[str], Client] = _connect,
    ) -> None:
        self.log_path = log_path
        self.model_sha256 = model_sha256
        self.mode = mode
        self.connect = connect
        self.starts = 0  # runner starts the log has shown so far
        self.line: str | None = None
        self.cmd: str | None = None
        self.port: int | None = None
        self._offset = 0
        self._partial = b""
        self._client: Client | None = None
        self._checked = 0

    def poll(self) -> None:
        """Read what the log gained since the last poll."""
        with open(self.log_path, "rb") as fh:
            fh.seek(self._offset)
            data = fh.read()
        self._offset += len(data)
        *lines, self._partial = (self._partial + data).split(b"\n")
        for raw in lines:
            text = raw.decode("utf-8", errors="replace").rstrip("\r")
            if RUNNER_LINE in text:
                self.starts += 1
                self.line = text

    def client(self) -> Client:
        """The current runner: the newest one started, checked once per start."""
        self.poll()
        if self.line is None:
            raise RunnerError("the serve log names no runner")
        if self._client is None or self._checked != self.starts:
            cmd = runner_command(self.line)
            port = runner_port(cmd)
            client = self.connect(f"http://{HOST}:{port}")
            check_runner(client, self.model_sha256, cmd, self.mode)
            self._client, self.cmd, self.port, self._checked = client, cmd, port, self.starts
        return self._client

    def newest_port(self) -> int | None:
        """The port of the newest runner the log names, read without contacting it."""
        try:
            self.poll()
        except OSError:
            pass
        if self.line is None:
            return None
        try:
            return runner_port(runner_command(self.line))
        except RunnerError:
            return None


# --- start and stop -------------------------------------------------------------


@dataclass
class OllamaLab:
    """A running lab: the serve process, its log, and what was set up in it."""

    proc: subprocess.Popen[bytes]
    base_url: str
    port: int
    exe: Path
    work_dir: Path
    log_path: Path
    mode: str
    env: dict[str, str]
    watch: RunnerWatch
    version: str = ""
    model: ModelSetup | None = None
    # False: Ollama runs with CHAT_INPUT_SPECIAL_ENV=0, llama-server's --no-chat-input-special.
    chat_input_special: bool = True

    @property
    def slot_dir(self) -> Path:
        return self.work_dir / "slots"

    @property
    def model_name(self) -> str:
        return self.model.name if self.model else ""


def check_startup(lab: OllamaLab, *, settle: float = 10.0) -> None:
    """Enforce the start-up checks, reading the log again until it has settled."""
    deadline = time.monotonic() + settle
    while True:
        try:
            check_startup_log(lab.log_path.read_bytes().decode("utf-8", errors="replace"))
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)
    check_loopback_only(listening_addresses(_netstat(), lab.proc.pid), lab.port)


def check_option(lab: OllamaLab, *, settle: float = 10.0) -> None:
    """Enforce check_option_log for the lab's setting, reading the log again until it has
    settled."""
    deadline = time.monotonic() + settle
    while True:
        try:
            text = lab.log_path.read_bytes().decode("utf-8", errors="replace")
            check_option_log(text, lab.chat_input_special)
            return
        except RunnerError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def start(
    ollama_exe: Path,
    model_gguf: Path,
    work_dir: Path,
    mode: str = NATIVE,
    template_file: Path | None = None,
    port: int = DEFAULT_PORT,
    ctx: int = 4096,
    *,
    forbidden: tuple[str, ...] = (),
    ready_timeout: float = 420.0,
    chat_input_special: bool = True,
) -> OllamaLab:
    """Start `ollama serve`, check it, import the model and load it on its runner.

    `forbidden` names the model's held-back spellings, which the template
    file may not hold any more than Ollama's own media spellings. Without
    `chat_input_special`, a native run only, Ollama runs with
    CHAT_INPUT_SPECIAL_ENV=0, and the lab is handed over only once the runner
    has logged the option's warning (check_option).
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; use one of {', '.join(MODES)}")
    if (mode == GO_TEMPLATE) != (template_file is not None):
        raise ValueError("a template file goes with go-template mode, and only there")
    if not chat_input_special and mode != NATIVE:
        raise ValueError(NATIVE_ONLY_REFUSAL)
    if port_in_use(port):
        raise RuntimeError(f"port {port} on {HOST} is already in use; pick another with --port")
    # The server runs with work_dir/run as its cwd, so every path must be absolute.
    exe, model_gguf, work_dir = ollama_exe.resolve(), model_gguf.resolve(), work_dir.resolve()
    check_cpu_only(exe)
    template = None
    if template_file is not None:
        template = read_template(template_file.resolve(), forbidden)
    for parts in WORK_DIRS:
        # The slots folder must exist before start: a runner aborts without it.
        work_dir.joinpath(*parts).mkdir(parents=True, exist_ok=True)
    check_work_dir(work_dir)
    env = lab_env(work_dir, port=port, ctx=ctx, chat_input_special=chat_input_special)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    log_path = work_dir / "logs" / f"serve-{stamp}.log"
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(  # noqa: S603 - the user names their own Ollama binary
            [str(exe), "serve"],
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=work_dir / "run",
            env=env,
            creationflags=_NO_WINDOW,
        )
    lab = OllamaLab(
        proc=proc,
        base_url=f"http://{HOST}:{port}",
        port=port,
        exe=exe,
        work_dir=work_dir,
        log_path=log_path,
        mode=mode,
        env=env,
        watch=RunnerWatch(log_path, model_sha256="", mode=mode),
        chat_input_special=chat_input_special,
    )
    try:
        lab.version = wait_ready(Client(lab.base_url, timeout=10), proc, ready_timeout)
        if lab.version != VERIFIED_VERSION:
            print(
                f"[!] Ollama {lab.version}: the channel table was checked against "
                f"{VERIFIED_VERSION}",
                file=sys.stderr,
            )
        check_startup(lab)
        api = Client(lab.base_url, timeout=900)
        lab.model = import_model(api, port, model_gguf, mode, template)
        lab.watch.model_sha256 = lab.model.model_sha256
        load_model(api, lab.model.name)
        lab.watch.client()
        check_option(lab)
    except BaseException:
        stop(lab)
        raise
    return lab


def stop(lab: OllamaLab, *, runner_timeout: float = 30.0) -> None:
    """Stop `ollama serve` by its PID, then confirm its runner's port no longer answers."""
    proc = lab.proc
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
    # The slot file holds KV state; only seamcheck's own file name is touched.
    try:
        (lab.slot_dir / SLOT_FILE).unlink(missing_ok=True)
    except OSError:
        pass
    port = lab.watch.newest_port()
    if port is None:
        return
    deadline = time.monotonic() + runner_timeout
    while port_in_use(port):
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"the runner on port {port} still answers after ollama serve stopped"
            )
        time.sleep(0.5)


# --- the record -------------------------------------------------------------------


# One path separator: a slash, a backslash, or the doubled backslash of a
# path that Go quoted with %q.
_SEPARATOR = r"(?:\\\\|[\\/])"


def redact(text: str, roots: Sequence[tuple[str, str]]) -> str:
    """`text` with each root path replaced by its placeholder, in any case and slash style."""
    for root, placeholder in sorted(roots, key=lambda pair: len(pair[0]), reverse=True):
        root = root.rstrip("\\/")
        if not root:
            continue
        body = "".join(_SEPARATOR if ch in "\\/" else re.escape(ch) for ch in root)
        pattern = re.compile(body + r'(?=[\\/\s"]|$)', re.IGNORECASE)
        text = pattern.sub(placeholder, text)
    return text


def record_value(value: str) -> str:
    """A value fit for a record: placeholders in slash style, anything else path-like dropped."""
    if any(p in value for p in _PLACEHOLDERS):
        value = value.replace("\\", "/")
    return "<path>" if _PATHLIKE.search(value) else value


PORT_PLACEHOLDER = "<port>"


def record_args(cmd: str, roots: Sequence[tuple[str, str]]) -> list[str]:
    """A runner command line as a record may show it, one argument per item.

    The value after --port becomes <port>: Ollama gives each runner a free
    port of its own, which would make otherwise identical records differ.
    """
    args = [record_value(arg) for arg in redact(cmd, roots).split()]
    for n in range(1, len(args)):
        if args[n - 1] == "--port":
            args[n] = PORT_PLACEHOLDER
    return args


def record_env(env: dict[str, str], roots: Sequence[tuple[str, str]]) -> dict[str, str]:
    """The OLLAMA_* and LLAMA_ARG_* settings as a record may show them."""
    return {
        key: record_value(redact(value, roots))
        for key, value in env.items()
        if key.startswith(("OLLAMA_", "LLAMA_ARG_"))
    }


# Any other local path inside free text: a drive path, a UNC path or a user's
# home. Its names can hold spaces and nothing marks where it ends, so the path
# and the rest of the string after it go together.
_LOCAL_IN_TEXT = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/](?![\\/])"
    r"|\\\\[^\s\"'<>|]"
    r"|[\\/](?:Users|home)[\\/]).*",
    re.IGNORECASE | re.DOTALL,
)
_UNDER_PLACEHOLDER = re.compile(r"(<work>|<ollama>)([\\/][^\s\"'<>|]*)")


def scrub(value: Any, roots: Sequence[tuple[str, str]]) -> Any:
    """A copy of a record with every local path in its strings replaced.

    Ollama's error messages, kept with a refused or failed request, can name
    files in the work directory. The roots become placeholders in slash
    style; any other local path becomes <path>, with whatever follows it.
    """
    if isinstance(value, dict):
        return {key: scrub(item, roots) for key, item in value.items()}
    if isinstance(value, list):
        return [scrub(item, roots) for item in value]
    if not isinstance(value, str):
        return value
    text = _UNDER_PLACEHOLDER.sub(
        lambda m: m.group(1) + re.sub(r"[\\/]+", "/", m.group(2)), redact(value, roots)
    )
    return _LOCAL_IN_TEXT.sub("<path>", text)


def path_roots(lab: OllamaLab) -> list[tuple[str, str]]:
    return [(str(lab.work_dir), "<work>"), (str(lab.exe.parent), "<ollama>")]


def engine_record(lab: OllamaLab) -> dict[str, Any]:
    """The engine block of a run record: how Ollama ran, and what it says the model can do.

    It holds no local path, machine or user name, and no runner port.
    """
    roots = path_roots(lab)
    engine: dict[str, Any] = {
        "name": "Ollama",
        "started_by": "seamcheck ollama-lab",
        "version": lab.version,
        "mode": record_mode(lab.mode, lab.chat_input_special),
        "model_name": lab.model_name,
        "template_source": lab.model.template_source if lab.model else None,
    }
    if lab.mode == GO_TEMPLATE and lab.model is not None:
        engine["template_sha256"] = lab.model.template_sha256
        engine["template_bytes"] = lab.model.template_bytes
    capabilities = lab.model.capabilities if lab.model is not None else None
    engine["capabilities"] = list(capabilities) if capabilities is not None else None
    engine["think_note"] = THINK_NOTE
    engine["runner"] = {"args": record_args(lab.watch.cmd or "", roots)}
    engine["env"] = record_env(lab.env, roots)
    engine["runner_starts"] = lab.watch.starts
    return engine


def update_runner_record(engine: dict[str, Any], lab: OllamaLab) -> None:
    """After a run: the newest runner's arguments, and how many runners started in all.

    More than one start means Ollama restarted the runner during the run.
    """
    lab.watch.poll()
    if lab.watch.line is not None:
        try:
            cmd = runner_command(lab.watch.line)
        except RunnerError:
            cmd = lab.watch.cmd or ""  # keep the measured run; the count shows the restart
        engine["runner"]["args"] = record_args(cmd, path_roots(lab))
    engine["runner_starts"] = lab.watch.starts
