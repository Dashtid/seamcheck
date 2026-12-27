"""Run vLLM's render server in the lab's WSL2 distro for a probe run: CPU only, offline, on
loopback only.

vllm-lab runs on Windows and drives wsl.exe. lab.json, which stays in the lab, names the distro
(it must be DISTRO), its Linux user, the boot script, the server's venv and run root, and the
hashes the lab was built with (read_lab): no lab path lives in the package. The helper runs on
Windows from the transformers lab venv, started as transformers-lab starts it
(hf_lab.HelperRun), for the replay check's renders, the tokenizer and the snapshot's facts.

Before anything starts, vllm-lab checks the snapshot, that no other engine runs
(check_one_engine) and that memory is free. The distro's marker must answer before vllm-lab
terminates the distro, so that it boots fresh with its wsl.conf; then the distro's isolation is
checked from inside (check_distro). The launcher (_vllm_render.py) reaches the distro over
wsl.exe's stdin, through the boot script (BOOT_SOURCE), which runs it once its hash matches;
wsl.exe runs in the run's job object. The launcher copies the snapshot's tokenizer and config
files into its run folder, reports the venv's facts, starts `vllm launch render` on
127.0.0.1:PORT and watches its sockets in the distro; WSL forwards the port to Windows'
loopback. On Windows the helper's network watch also checks, in every poll, that 127.0.0.1:PORT
listens and that no socket on PORT is off loopback, whatever process holds it (RenderWatch).
Once all stopped, a record is marked aborted if the launcher had ended by itself (early_end),
as it does when the server exits, and unless the server's access log is on, which the
launcher's own GET /health shows, and names no client but 127.0.0.1 (access_problem).

The record names lab.json's paths by placeholders only (distro_roots). What only the lab may
keep, the distro's own facts, the server's whole log and the netstat rows of its port among
them, goes into labfacts.json beside the record, whose hash the record carries.
"""

from __future__ import annotations

import base64
import configparser
import contextlib
import dataclasses
import datetime
import hashlib
import json
import ntpath
import os
import posixpath
import queue
import re
import secrets
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import IO, Any, NamedTuple

from . import disclosure, hf_lab, lab, ollama_lab
from .client import Client
from .helper import CREATE_SUSPENDED, helper_path
from .hf_lab import HOST, LabError, NetworkError
from .hf_vocab import HfVocab, read_hf_vocab
from .probe import VLLM_RENDER, Prober
from .vllm_backend import RenderBackend, RenderError, StartCheckError
from .vllm_channels import OFF, RENDER_CHANNEL_IDS, RENDER_MODES, render_channels
from .vllm_convert import CONTENT_FORMATS, STRING, supports_developer_role

DISTRO = "seamcheck-vllm"
# The file the lab's setup puts into its distro: where it is missing, vllm-lab terminates nothing.
MARKER = "/etc/seamcheck-lab"
PORT = 8791
# The default ports of hf_lab, this lab, the llama.cpp lab (lab.start_server) and the Ollama lab.
ENGINE_PORTS = (hf_lab.DEFAULT_PORT, PORT, 9931, ollama_lab.DEFAULT_PORT)
ENGINE_PROCESSES = ("llama-server.exe", "ollama.exe")
# Docker Desktop's distro, which shares the WSL VM and its loopback.
OTHER_DISTRO = "docker-desktop"
# The release whose render server the channel tables and REPLAY were checked against.
VERIFIED_VLLM = "0.35.0"
# The versions vllm-lab runs: the release, and its CPU wheel, which vLLM's setup.py labels +cpu
# (get_vllm_version) and importlib.metadata reports so. The record keeps the whole string.
VLLM_VERSIONS = (VERIFIED_VLLM, f"{VERIFIED_VLLM}+cpu")
# The libraries that render a template, which the server and the helper must share.
SHARED_LIBRARIES = ("transformers", "tokenizers", "jinja2")
# The VM's MemAvailable the server starts with: the server's measured peak (VmHWM summed over its
# processes, with Qwen3-0.6B's tokenizer and no weights) plus 1 GiB, rounded up to a quarter GiB.
VM_MIN_AVAILABLE = int(2.25 * 2**30)
# The VM's MemAvailable below which a run stops.
VM_FLOOR = 512 * 2**20
STARTED_BY = "seamcheck vllm-lab"
RUNTIME = "linux, WSL2 distro"
TRANSPORT = "wsl-localhost-forwarding"
# The snapshot's non-weight files the render server needs.
REQUIRED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")
# The snapshot's files the launcher accepts (_vllm_render.SNAPSHOT_FILES): never weights.
SNAPSHOT_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
LAUNCHER_NAME = "_vllm_render.py"
FACTS_NAME = "_vllm_facts.py"
LAUNCHER_LOG_NAME = "launcher.log"
LABFACTS_NAME = "labfacts.json"
# The facts script's answers that only labfacts.json keeps.
LAB_ONLY_FACTS = ("cpu_flags", "kernel", "dxg", "wsl_interop", "wsl_lib")
PING_INTERVAL = 1.0
WSL_TIMEOUT = 120.0
CALL_TIMEOUT = 120.0
# The launcher's own limits for the facts script and for ready, with a margin.
FACTS_TIMEOUT = 330.0
READY_TIMEOUT = 330.0
# The launcher's stop: STOP_GRACE and KILL_TIMEOUT, with a margin.
END_TIMEOUT = 30.0
FORWARD_TIMEOUT = 10.0
DATE_MARGIN = datetime.timedelta(minutes=30)
LOOPBACK_HOSTS = ("127.0.0.1", "::1")
WSL_CONF = "/etc/wsl.conf"
# The wsl.conf vllm-lab requires, by section and key as configparser reads them, keys in lower
# case: each value as given, or None for one the lab chooses (the hostname, and user.default,
# which must be lab.json's user).
STAGE_2: dict[str, dict[str, str | None]] = {
    "boot": {"systemd": "false"},
    "automount": {"enabled": "false", "mountfstab": "false"},
    "network": {"hostname": None, "generateresolvconf": "false"},
    "interop": {"enabled": "false", "appendwindowspath": "false"},
    "gpu": {"enabled": "false"},
    "user": {"default": None},
}
# What the server logs (vLLM 0.35.0): the content format it detected, at start-up
# (renderers/hf.py:762-766); that it merges inline system messages into the leading system
# prompt, at start-up (anthropic/serving.py:306-374); that it turns developer messages into
# system ones, per request (renderers/hf.py:921-924); and a request its template rejected
# (renderers/hf.py:953).
CONTENT_FORMAT_LOG = re.compile(r"Detected the chat template content format to be '([^']*)'")
SYSTEM_FIRST_LOG = "The chat template requires system-first ordering"
DEVELOPER_LOG = "Chat template does not support the 'developer' message role"
REJECTED_LOG = "Chat template rejected the request"
# uvicorn's default access line (config.py LOGGING_CONFIG, logging.py AccessFormatter), or its
# WebSocket handshake line (protocols/websockets): INFO: and its padding, the client, the
# request, the status. The client is all the line holds before its request, malformed or not.
ACCESS_LOG = re.compile(
    r'INFO: {5}(?P<client>.*) - "(?:[^ ]+ [^ ]+ HTTP/\d(?:\.\d)?|WebSocket [^ ]+)" '
    r"(?:\d{3}|\[accepted\])(?: .*)?"
)
# A client on 127.0.0.1 as uvicorn writes a TCP peer, whose port is 1 to 65535.
LOOPBACK_CLIENT = re.compile(r"127\.0\.0\.1:([1-9][0-9]{0,4})")
# Printed at start and kept in labfacts.json; vllm-lab does not check them.
PRECONDITIONS = (
    "no seamcheck lab runs on a port other than its default, and no other engine runs: the "
    "one-engine check sees the labs' default ports, llama-server.exe, ollama.exe and Docker "
    "Desktop's distro only",
    "nothing runs in another WSL distro: the distros share the VM's memory and network, "
    f"127.0.0.1:{PORT} included",
    "no other memory-heavy work runs beside the lab run",
)
# How a record whose network watch tripped is marked aborted, as hf_lab marks one.
TRIPPED = "the network watch saw a socket off loopback, or could not look"
# How a record is marked aborted whose server's access log names a client other than 127.0.0.1,
# or is empty. A pass shows the log on, by the launcher's own GET /health at least, and every
# client in it on 127.0.0.1; it does not show that a forwarded request was logged.
ACCESS_TRIPPED = (
    "the render server logged a request from a client other than 127.0.0.1, or logged no request"
)
# What an end line says after vllm-lab ended the launcher, by the end of its stdin or by stop.
# With any other reason the launcher ended by itself, once it had stopped the server.
ENDED_BY_VLLM_LAB = ("eof", "stop")
SHARED_NAMESPACE = (
    "every WSL2 distro shares the VM's network namespace: a process in another distro can reach "
    f"127.0.0.1:{PORT}, and neither watch sees it"
)

# The boot script the lab installs in the distro, root-owned, at lab.json's boot path: the lab's
# setup ships these bytes as boot.py and stops unless their hash is BOOT_SHA256, which lab.json
# carries.
BOOT_SOURCE = '''\
"""Run the launcher that arrives on stdin, once its length and sha256 are the ones given.

vllm-lab starts this as /usr/bin/python3 -I -S boot.py SHA256 LENGTH. It reads exactly LENGTH
bytes with os.read, so nothing past them leaves the pipe, and runs them as __main__ only when
their sha256 is SHA256; the rest of stdin, and stdout, are the launcher's channel.
Exit status 2: the arguments are wrong; 3: the launcher was refused.
"""

import hashlib
import os
import sys
import types
from typing import NoReturn

HEX = frozenset("0123456789abcdef")


def refuse(status: int, message: str) -> NoReturn:
    sys.stderr.write("boot.py: " + message + "\\n")
    sys.exit(status)


def main() -> None:
    args = sys.argv[1:]
    valid = (
        len(args) == 2
        and len(args[0]) == 64
        and HEX.issuperset(args[0])
        and args[1].isascii()
        and args[1].isdigit()
        and len(args[1]) <= 9
        and int(args[1]) > 0
    )
    if not valid:
        refuse(2, "usage: boot.py SHA256 LENGTH")
    want, remaining = args[0], int(args[1])
    chunks: list[bytes] = []
    while remaining:
        chunk = os.read(0, remaining)
        if not chunk:
            refuse(3, "stdin ended before LENGTH bytes")
        chunks.append(chunk)
        remaining -= len(chunk)
    source = b"".join(chunks)
    if hashlib.sha256(source).hexdigest() != want:
        refuse(3, "the launcher's sha256 is not SHA256")
    module = types.ModuleType("__main__")
    sys.modules["__main__"] = module
    code = compile(source, "_vllm_render.py", "exec", dont_inherit=True)
    exec(code, module.__dict__)  # noqa: S102 - only source whose sha256 was checked above


main()
'''
BOOT_SHA256 = hashlib.sha256(BOOT_SOURCE.encode("ascii")).hexdigest()

_USER = re.compile(r"[a-z_][a-z0-9_-]{0,31}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PROTOCOLS = ("TCP", "TCPV6", "UDP", "UDPV6")
_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# What stops a vllm-lab run before it has a record; the command line says each in one line.
ERRORS: tuple[type[Exception], ...] = (*hf_lab.ERRORS, RenderError, StartCheckError)


# --- lab.json ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LabConfig:
    """lab.json: the lab's distro, its user, and the paths and hashes inside it. Lab-only: a
    record names its paths by placeholders, and labfacts.json keeps them. The lab's setup writes
    these keys; the venv's lock lies beside the venv, so it has no key."""

    distro: str
    user: str
    boot: str
    boot_sha256: str
    venv: str
    lock_sha256: str
    # The hashes of the image the lab's distro was built from and of the rootfs it imported.
    image_sha256: str
    rootfs_sha256: str
    run_root: str
    # A copy of cmd.exe in the distro, which the user may run: the interop test runs it.
    interop_test: str


_PATH_KEYS = ("boot", "venv", "run_root", "interop_test")
_HASH_KEYS = ("boot_sha256", "lock_sha256", "image_sha256", "rootfs_sha256")


def read_lab(path: Path) -> LabConfig:
    """lab.json, checked: every key of LabConfig and no other, each a string; the distro DISTRO;
    a user other than root; absolute, normalized paths; SHA-256 hex digests; and the boot
    script's hash BOOT_SHA256."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as err:
        raise LabError("lab.json is not there: pass the lab's lab.json (--lab)") from err
    except (OSError, ValueError) as err:
        raise LabError(f"lab.json cannot be read: {type(err).__name__}") from err
    if not isinstance(data, dict):
        raise LabError("lab.json is not a JSON object")
    keys = [field.name for field in dataclasses.fields(LabConfig)]
    missing = [key for key in keys if key not in data]
    unknown = sorted(set(data) - set(keys))
    if missing or unknown:
        said = [f"{', '.join(missing)} missing"] if missing else []
        said += [f"{', '.join(unknown)} unknown"] if unknown else []
        raise LabError("lab.json's keys are not vllm-lab's: " + "; ".join(said))
    if not all(isinstance(data[key], str) for key in keys):
        raise LabError("every value in lab.json is a string")
    if data["distro"] != DISTRO:
        raise LabError(
            f"lab.json names the distro {data['distro']!r}; vllm-lab runs in {DISTRO} only"
        )
    if not _USER.fullmatch(data["user"]) or data["user"] == "root":
        raise LabError("lab.json's user must be a Linux user name other than root")
    for key in _PATH_KEYS:
        value = data[key]
        if (
            not value.startswith("/")
            or value == "/"
            or posixpath.normpath(value) != value
            or any(ch in value for ch in "\0\r\n")
        ):
            raise LabError(f"lab.json's {key} must be an absolute, normalized path in the distro")
    for key in _HASH_KEYS:
        if not _SHA256.fullmatch(data[key]):
            raise LabError(f"lab.json's {key} must be 64 lower-case hex digits")
    if data["boot_sha256"] != BOOT_SHA256:
        raise LabError(
            "lab.json's boot hash is not BOOT_SOURCE's: install seamcheck.vllm_lab.BOOT_SOURCE "
            "as the distro's boot script"
        )
    return LabConfig(**data)


# --- wsl.exe -----------------------------------------------------------------------------


class WslAnswer(NamedTuple):
    code: int
    out: str


# Runs wsl.exe with the arguments given; vllm-lab's tests pass one that runs nothing.
Wsl = Callable[[Sequence[str]], WslAnswer]


def wsl_exe() -> str:
    return ntpath.join(hf_lab.system_root(), "System32", "wsl.exe")


def wsl_env() -> dict[str, str]:
    """wsl.exe's environment: this process's, with WSL_UTF8 set, so that wsl.exe's own messages
    come as UTF-8, and without WSLENV, so that no variable crosses into the distro."""
    env = {key: value for key, value in os.environ.items() if key.upper() != "WSLENV"}
    env["WSL_UTF8"] = "1"
    return env


def _decode(data: bytes) -> str:
    # wsl.exe writes its own messages in UTF-16 where WSL_UTF8 is not read; a program in the
    # distro writes UTF-8.
    text = data.decode("utf-16-le" if b"\0" in data else "utf-8", errors="replace")
    return text.replace(chr(0xFEFF), "")  # a byte-order mark


def run_wsl(args: Sequence[str]) -> WslAnswer:
    """Run wsl.exe with `args`: its exit code, and what it wrote, stdout then stderr."""
    try:
        out = subprocess.run(  # noqa: S603 - a fixed system tool; lab.json names the rest
            [wsl_exe(), *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env=wsl_env(),
            timeout=WSL_TIMEOUT,
            creationflags=_NO_WINDOW,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as err:
        raise LabError(f"wsl.exe {' '.join(args[:2])} could not run: {type(err).__name__}") from err
    return WslAnswer(out.returncode, _decode(out.stdout) + _decode(out.stderr))


def in_distro(config: LabConfig, *command: str) -> list[str]:
    """wsl.exe's arguments that run `command` in the lab's distro, as its user, from its home."""
    return ["-d", DISTRO, "-u", config.user, "--cd", "~", "--exec", *command]


def check_marker(config: LabConfig, wsl: Wsl) -> None:
    """The distro must hold MARKER: one without it is not the lab's, and vllm-lab leaves it be."""
    if wsl(in_distro(config, "/usr/bin/test", "-f", MARKER)).code != 0:
        raise LabError(
            f"the distro {DISTRO} has no {MARKER}: it is not the lab's, so vllm-lab terminates "
            "nothing and starts no server in it"
        )


def terminate(wsl: Wsl) -> None:
    """Stop the lab's distro; it boots fresh, with its wsl.conf, at the next command."""
    answer = wsl(["--terminate", DISTRO])
    if answer.code != 0:
        raise LabError(f"`wsl.exe --terminate {DISTRO}` exited with code {answer.code}")


def check_wsl_conf(text: str, user: str) -> None:
    """wsl.conf must be the one vllm-lab requires (STAGE_2), with `user` as the default user."""
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read_string(text)
    except configparser.Error as err:
        raise LabError(f"the distro's wsl.conf cannot be read: {type(err).__name__}") from err
    found = {section: dict(parser.items(section)) for section in parser.sections()}
    differ: list[str] = []
    if set(found) != set(STAGE_2):
        differ.append(f"its sections are {', '.join(sorted(found)) or 'none'}")
    for section, keys in STAGE_2.items():
        values = found.get(section, {})
        if section in found and set(values) != set(keys):
            differ.append(f"[{section}] sets {', '.join(sorted(values)) or 'nothing'}")
        for key, want in keys.items():
            if want is not None and key in values and values[key].lower() != want:
                differ.append(f"[{section}] {key} is {values[key]}")
    if found.get("user", {}).get("default") != user:
        differ.append("[user] default is not lab.json's user")
    if not found.get("network", {}).get("hostname"):
        differ.append("[network] names no hostname")
    if differ:
        raise LabError(
            "the distro's wsl.conf is not the one vllm-lab requires (vllm_lab.STAGE_2): "
            + "; ".join(differ)
        )


def nsswitch_hosts(text: str) -> list[list[str]]:
    """The words of each hosts line of an nsswitch.conf, its comments left out."""
    lines = (line.split("#", 1)[0].split() for line in text.splitlines())
    return [words for words in lines if words and words[0] == "hosts:"]


def check_distro(config: LabConfig, wsl: Wsl) -> dict[str, Any]:
    """The distro's isolation, checked from inside once it booted fresh: the marker; the boot
    script's hash; the wsl.conf vllm-lab requires (STAGE_2); no Windows drive; interop off, so
    that its copy of cmd.exe cannot run; an empty resolv.conf and `hosts: files`. Returns what
    labfacts.json keeps of them."""

    def run(*command: str) -> WslAnswer:
        return wsl(in_distro(config, *command))

    check_marker(config, wsl)
    answer = run("/usr/bin/sha256sum", "--", config.boot)
    words = answer.out.split()
    if answer.code != 0 or not words or words[0] != config.boot_sha256:
        raise LabError("the distro's boot script is not the one lab.json names (BOOT_SOURCE)")
    answer = run("/usr/bin/cat", "--", WSL_CONF)
    if answer.code != 0:
        raise LabError(f"the distro's {WSL_CONF} cannot be read")
    check_wsl_conf(answer.out, config.user)
    wsl_conf = answer.out
    drives = run("/usr/bin/test", "-e", "/mnt/c").code
    if drives != 1:
        raise LabError(
            "the distro has /mnt/c: Windows' drives are mounted"
            if drives == 0
            else "the distro's /mnt/c cannot be checked"
        )
    if run("/usr/bin/test", "-x", config.interop_test).code != 0:
        raise LabError(
            "the interop test's copy of cmd.exe is not there to run: the test would prove nothing"
        )
    if run(config.interop_test, "/c", "exit", "7").code == 7:
        raise LabError("the distro ran a Windows program: interop is on")
    answer = run("/usr/bin/stat", "-c", "%F", "/etc/resolv.conf")
    if answer.code != 0 or answer.out.strip() != "regular empty file":
        raise LabError("the distro's /etc/resolv.conf is not an empty file")
    answer = run("/usr/bin/cat", "--", "/etc/nsswitch.conf")
    if answer.code != 0 or nsswitch_hosts(answer.out) != [["hosts:", "files"]]:
        raise LabError("the distro's /etc/nsswitch.conf does not say `hosts: files` alone")
    return {"wsl_conf": wsl_conf}


def running_distros(wsl: Wsl) -> set[str]:
    """The names of the distros that run, in lower case. A query that fails refuses the run."""
    answer = wsl(["--list", "--running", "--quiet"])
    if answer.code != 0:
        raise LabError(
            f"`wsl.exe --list --running` exited with code {answer.code}: which distros run is "
            "unknown, so the one-engine check fails"
        )
    return {line.strip().lower() for line in answer.out.splitlines() if line.strip()}


# --- Windows: one engine at a time, memory ------------------------------------------------


def check_os(platform: str = sys.platform) -> None:
    if platform != "win32":
        raise LabError("vllm-lab runs on Windows only: it drives wsl.exe")


if sys.platform == "win32":
    import ctypes

    def process_names() -> set[str]:
        """The executable name of every process, in lower case, from one snapshot of them."""
        k = hf_lab._kernel32()
        snapshot = k.CreateToolhelp32Snapshot(hf_lab._SNAP_PROCESSES, 0)
        if not snapshot or snapshot == hf_lab._INVALID_HANDLE:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            entry = hf_lab._ProcessEntry()
            entry.dwSize = ctypes.sizeof(hf_lab._ProcessEntry)
            names: set[str] = set()
            more = k.Process32FirstW(snapshot, ctypes.byref(entry))
            while more:
                names.add(str(entry.szExeFile).lower())
                more = k.Process32NextW(snapshot, ctypes.byref(entry))
            return names
        finally:
            k.CloseHandle(snapshot)

else:

    def process_names() -> set[str]:
        """Windows only: vllm-lab runs nowhere else."""
        return set()


def _port(address: str) -> int | None:
    """The port of a netstat address: 127.0.0.1:8791 and [::1]:8791 give 8791."""
    _, colon, port = address.rpartition(":")
    return int(port) if colon and port.isdigit() else None


def listeners_on(netstat_text: str, ports: Collection[int]) -> list[str]:
    """The local addresses of the TCP sockets that listen on `ports`, whatever process holds
    them: those with no remote end, told apart as hf_lab.net_problems tells them."""
    found: set[str] = set()
    for line in netstat_text.splitlines():
        parts = line.split()
        proto = parts[0].upper() if parts else ""
        if (
            proto in ("TCP", "TCPV6")
            and len(parts) >= 5
            and _port(parts[1]) in ports
            and hf_lab._unspecified(hf_lab._host(parts[2]))
        ):
            found.add(parts[1])
    return sorted(found)


def check_one_engine(
    netstat_text: str, processes: Collection[str], distros: Collection[str], ports: Collection[int]
) -> None:
    """Refuse while another engine may run: a listener on one of `ports`, a process of
    ENGINE_PROCESSES, or OTHER_DISTRO among the distros that run (names in lower case)."""
    found = [f"something listens on {address}" for address in listeners_on(netstat_text, ports)]
    found += [f"{name} runs" for name in ENGINE_PROCESSES if name in processes]
    if OTHER_DISTRO in distros:
        found.append(f"the {OTHER_DISTRO} distro runs")
    if found:
        raise LabError("one engine at a time: " + "; ".join(found))


def check_free_memory(free: int) -> None:
    if free < hf_lab.MIN_FREE_BYTES:
        raise LabError(
            f"{free / 2**30:.1f} GiB of memory is free on Windows; vllm-lab starts with "
            f"{hf_lab.MIN_FREE_BYTES / 2**30:.1f} GiB free only"
        )


def _netstat_for(why: str) -> str:
    try:
        return hf_lab._netstat()
    except (OSError, subprocess.SubprocessError) as err:
        raise LabError(f"{why} cannot look: netstat failed ({type(err).__name__})") from err


# --- the Windows port check -----------------------------------------------------------------


class PortLook(NamedTuple):
    # The local addresses on the port off loopback, and whether HOST:port listens.
    off_loopback: list[str]
    listening: bool


def look_at_port(netstat_text: str, port: int) -> PortLook:
    """The sockets a `netstat -ano` table shows on local port `port`, whatever process holds
    them, told apart by their addresses, not by the state's translated name."""
    off: list[str] = []
    listening = False
    for line in netstat_text.splitlines():
        parts = line.split()
        proto = parts[0].upper() if parts else ""
        tcp = proto in ("TCP", "TCPV6") and len(parts) >= 5
        udp = proto in ("UDP", "UDPV6") and len(parts) == 4
        if not (tcp or udp) or _port(parts[1]) != port:
            continue
        host = hf_lab._host(parts[1])
        if host not in LOOPBACK_HOSTS:
            off.append(parts[1])
        elif tcp and host == HOST and hf_lab._unspecified(hf_lab._host(parts[2])):
            listening = True
    return PortLook(off, listening)


def not_listening(port: int) -> str:
    """The port check's problem while HOST:port does not listen."""
    return f"nothing listens on {HOST}:{port}"


def port_check(netstat_text: str, port: int) -> list[str]:
    """What the Windows port check finds: a socket on `port` off loopback (127.0.0.1 or [::1]),
    and HOST:port not listening, as WSL's forwarding of the server's port shows it."""
    seen = look_at_port(netstat_text, port)
    problems = [f"a socket on {address}, off loopback" for address in seen.off_loopback]
    if not seen.listening:
        problems.append(not_listening(port))
    return problems


def port_rows(netstat_text: str, port: int) -> list[str]:
    """netstat's rows for local port `port`, each as one line."""
    rows = []
    for line in netstat_text.splitlines():
        parts = line.split()
        if parts and parts[0].upper() in _PROTOCOLS and len(parts) >= 4 and _port(parts[1]) == port:
            rows.append(" ".join(parts))
    return rows


def wait_forwarded(port: int, timeout: float, check: Callable[[], None]) -> str:
    """Wait until Windows shows HOST:port listening, as WSL forwards the server's port; a socket
    on it off loopback refuses the run at once, as does what `check` raises: a launcher that
    has ended says why no port shows. Returns the netstat table that showed it."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            text = hf_lab._netstat()
        except (OSError, subprocess.SubprocessError) as err:
            raise NetworkError(
                f"the port check could not look: netstat failed ({type(err).__name__})"
            ) from err
        seen = look_at_port(text, port)
        if seen.off_loopback:
            raise NetworkError(
                f"at ready, a socket on port {port} is off loopback: {', '.join(seen.off_loopback)}"
            )
        if seen.listening:
            return text
        check()
        if time.monotonic() >= deadline:
            raise NetworkError(
                f"at ready, {not_listening(port)} on Windows: WSL did not forward the server's port"
            )
        time.sleep(0.25)


def wait_port_released(port: int, timeout: float = hf_lab.PORT_TIMEOUT) -> bool:
    """Wait until no process holds a socket on local port `port` on Windows (a TIME_WAIT row has
    PID 0 and holds nothing); False if one still does after `timeout`, or netstat fails."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            rows = port_rows(hf_lab._netstat(), port)
        except (OSError, subprocess.SubprocessError):
            return False
        if all(row.split()[-1] == "0" for row in rows):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


# --- the launcher ----------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _last_line(path: Path) -> str:
    try:
        lines = _decode(path.read_bytes()).splitlines()
    except OSError:
        return ""
    return next((line.strip()[:200] for line in reversed(lines) if line.strip()), "")


def early_end(end: Mapping[str, Any]) -> str:
    """Why the launcher ended by itself, from its end line, in words a record may carry."""
    why = end.get("why")
    if why == "exit":
        return f"the render server exited with code {end.get('code')}"
    if why == "heartbeat":
        return "the launcher lost vllm-lab's heartbeat and stopped the server"
    return f"the launcher ended during the run ({why})"


def ended_early(end: Mapping[str, Any] | None) -> list[str]:
    """That the launcher ended by itself, and why (early_end); nothing when vllm-lab ended it, or
    when its watch tripped, whose problems the end line lists."""
    if end is None or end.get("why") in (*ENDED_BY_VLLM_LAB, "net"):
        return []
    return [early_end(end)]


class LauncherClient:
    """vllm-lab's end of the launcher's channel, over wsl.exe's stdin and stdout: the launcher's
    source first, then requests and their replies (call), its events, and a ping every
    PING_INTERVAL seconds. Its stderr, wsl.exe's own messages and the boot script's included,
    goes to `log`.

    check() raises once the launcher has ended, its watch has tripped, the VM's memory fell
    below VM_FLOOR or the channel carried something else than the protocol. The server's log
    lines after ready are kept in `lines`, what the memory events said in `memory`, and the end
    line in `end`.
    """

    def __init__(self, proc: subprocess.Popen[bytes], log: Path) -> None:
        if proc.stdin is None or proc.stdout is None:
            raise ValueError("the launcher's stdin and stdout must be pipes")
        self.proc = proc
        self.log = log
        self._stdin: IO[bytes] = proc.stdin
        self._stdout: IO[bytes] = proc.stdout
        self._send_lock = threading.Lock()
        self._state = threading.Lock()
        self._replies: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._next_id = 0
        self._stop = threading.Event()
        self.ended = threading.Event()
        self.end: dict[str, Any] | None = None
        self.lines: list[str] = []
        self.memory: dict[str, Any] = {
            "events": 0,
            "lowest_available": None,
            "peak_rss": 0,
            "peak_hwm": 0,
            "peak_processes": 0,
        }
        self._trouble: list[str] = []
        self._reader = threading.Thread(target=self._read, name="seamcheck-launcher", daemon=True)
        self._pinger = threading.Thread(target=self._ping, name="seamcheck-ping", daemon=True)

    def begin(self, source: bytes) -> None:
        """Send the launcher's source, which the boot script reads first; then read and ping."""
        self._reader.start()
        try:
            with self._send_lock:
                self._stdin.write(source)
                self._stdin.flush()
        except (OSError, ValueError) as err:
            raise LabError(f"the launcher's source could not be sent: {self.why()}") from err
        self._pinger.start()

    def _send(self, message: Mapping[str, Any]) -> None:
        line = json.dumps(message, ensure_ascii=True).encode("ascii") + b"\n"
        with self._send_lock:
            self._stdin.write(line)
            self._stdin.flush()

    def _ping(self) -> None:
        while not self._stop.wait(PING_INTERVAL):
            try:
                self._send({"op": "ping"})
            except (OSError, ValueError):
                return

    def _read(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            for raw in iter(self._stdout.readline, b""):
                try:
                    message = json.loads(raw.decode("utf-8"))
                except ValueError:
                    self._add_trouble("the launcher's channel carried a line that is not JSON")
                    continue
                self._take(message)
        self.ended.set()
        self._replies.put(None)

    def _add_trouble(self, message: str) -> None:
        with self._state:
            if message not in self._trouble:
                self._trouble.append(message)

    def _take(self, message: Any) -> None:
        if not isinstance(message, dict):
            self._add_trouble("the launcher sent a line that is not a JSON object")
            return
        event = message.get("event")
        if event is None:
            self._replies.put(message)
        elif event == "log":
            with self._state:
                self.lines.append(str(message.get("line")))
        elif event == "memory":
            self._memory(message)
        elif event == "end":
            with self._state:
                self.end = message
            self.ended.set()
            self._replies.put(None)
        else:
            self._add_trouble(f"the launcher sent an event vllm-lab does not know: {event!r}")

    def _memory(self, message: Mapping[str, Any]) -> None:
        available = message.get("available")
        if not _is_int(available):
            available = None
        with self._state:
            seen = self.memory
            seen["events"] += 1
            for key in ("rss", "hwm", "processes"):
                value = message.get(key)
                if _is_int(value):
                    seen[f"peak_{key}"] = max(seen[f"peak_{key}"], value)
            lowest = seen["lowest_available"]
            if available is not None:
                seen["lowest_available"] = available if lowest is None else min(lowest, available)
        if available is None:
            self._add_trouble("the VM's available memory could not be read: the run stops")
        elif available < VM_FLOOR and (lowest is None or lowest >= VM_FLOOR):
            # Once, by the first reading below: each later one is another number.
            self._add_trouble(
                f"the VM has {available / 2**20:.0f} MiB available, below "
                f"{VM_FLOOR / 2**20:.0f} MiB: the run stops"
            )

    def seen(self) -> tuple[list[str], dict[str, Any]]:
        """The server's log lines since ready, and what the memory events said, so far."""
        with self._state:
            return list(self.lines), dict(self.memory)

    @property
    def trouble(self) -> list[str]:
        """The trouble reported so far: too little memory in the VM, or a line that is not the
        protocol's."""
        with self._state:
            return list(self._trouble)

    def why(self) -> str:
        """Why the channel ended, as far as vllm-lab can tell: the end line's reason, or the last
        line wsl.exe or the boot script wrote to the log."""
        with self._state:
            end = self.end
        if end is not None:
            return f"it ended ({end.get('why')})"
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(5)
        last = _last_line(self.log)
        return f"its channel closed: {last}" if last else "its channel closed"

    def call(self, op: str, timeout: float, **args: Any) -> dict[str, Any]:
        """Send request `op` and wait up to `timeout` seconds for its answer, an object."""
        with self._state:
            self._next_id += 1
            request_id = self._next_id
        try:
            self._send({"id": request_id, "op": op, **args})
        except (OSError, ValueError) as err:
            raise LabError(f"the launcher's channel is closed: {self.why()}") from err
        deadline = time.monotonic() + timeout
        try:
            reply = self._replies.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            raise TimeoutError(f"the launcher did not answer {op} in {timeout:.0f} s") from None
        if reply is None:
            self._replies.put(None)  # so that the next call ends at once too
            raise LabError(f"the launcher ended before it answered {op}: {self.why()}")
        if reply.get("id") != request_id:
            error = reply.get("error")
            said = f": {error}" if error else ""
            raise LabError(f"the launcher answered another request than {op}{said}")
        if "error" in reply:
            raise LabError(f"the launcher refused {op}: {reply['error']}")
        answer = reply.get("ok")
        if not isinstance(answer, dict):
            raise LabError(f"the launcher's answer to {op} is not an object")
        return answer

    def check(self) -> None:
        """Raise NetworkError once the launcher's watch has tripped, LabError once it has ended
        otherwise or reported trouble."""
        # Read before `end`, which _take sets first: an ended channel then shows its end line.
        ended = self.ended.is_set()
        with self._state:
            end, trouble = self.end, list(self._trouble)
        if end is not None:
            if end.get("why") == "net":
                problems = [str(problem) for problem in end.get("problems") or []]
                raise NetworkError(
                    "the launcher's watch tripped in the distro: " + "; ".join(problems[:5])
                )
            raise LabError(early_end(end))
        if ended:
            raise LabError(f"the launcher's channel closed during the run: {self.why()}")
        if trouble:
            raise LabError(trouble[0])

    def close(self, timeout: float = END_TIMEOUT) -> dict[str, Any] | None:
        """Stop pinging and end the launcher's stdin, which stops the server; wait for the end
        line and for wsl.exe to exit. Returns the end line, None if none came."""
        self._stop.set()
        # A ping whose write wsl.exe never reads keeps the lock, and its write would hold up the
        # close too: stdin then stays open until the caller stops wsl.exe.
        if self._send_lock.acquire(timeout=timeout):
            try:
                with contextlib.suppress(OSError, ValueError):
                    self._stdin.close()
            finally:
                self._send_lock.release()
        self.ended.wait(timeout)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout)
        with self._state:
            return self.end


class RenderWatch(hf_lab.NetWatch):
    """The helper's NetWatch, which also stops the run once the launcher has (check()), and,
    while armed, makes the Windows port check of `port` in every look (port_check). A look
    under way as the watch is armed or disarmed makes none: its table may be from before the
    port showed, or from after the server was told to stop."""

    def __init__(
        self,
        pids: Callable[[], Collection[int]],
        *,
        port: int,
        interval: float = hf_lab.POLL_INTERVAL,
    ) -> None:
        super().__init__(pids, interval=interval)
        self.port = port
        self.armed = False
        self.port_polls = 0
        self._port_problems: list[str] = []
        # `armed` as this thread's look began, before it took its table.
        self._table = threading.local()
        self.launcher: LauncherClient | None = None

    def poll(self) -> None:
        self._table.armed = self.armed
        super().poll()

    def look(self, netstat_text: str, pids: Collection[int]) -> list[str]:
        found = super().look(netstat_text, pids)
        if self._table.armed and self.armed:
            problems = port_check(netstat_text, self.port)
            with self._lock:
                self.port_polls += 1
                self._port_problems += [p for p in problems if p not in self._port_problems]
            found += problems
        return found

    @property
    def port_problems(self) -> list[str]:
        with self._lock:
            return list(self._port_problems)

    def check(self) -> None:
        """Raise NetworkError once the watch has tripped, with the launcher's trouble beside it,
        or else what the launcher reports. But the port of a server that stops by itself closes
        before the launcher's end line says why: when the port is all that is missing, wait up
        to END_TIMEOUT seconds for that line, and raise its reason first."""
        lost = [not_listening(self.port)]
        problems = self.problems
        trouble: list[str] = []
        if self.launcher is not None:
            if problems == lost:
                self.launcher.ended.wait(END_TIMEOUT)
                problems = self.problems
            if problems in ([], lost):
                self.launcher.check()
            trouble = self.launcher.trouble
        if problems:
            raise NetworkError("; ".join([*problems[:5], *trouble]))


# --- refusals before the server starts -------------------------------------------------------


def check_snapshot(vocab: HfVocab, snapshot: Path) -> None:
    """Refuse a snapshot whose control set seamcheck would read wrong, or that the render server
    cannot load: a tool_use template; a processor, whose chat template vLLM would render with;
    a tokenizer that turns the sanitizer on by default, which the server silently leaves off;
    a required file missing. read_hf_vocab has refused one without a chat template."""
    from . import cli  # cli imports this module's neighbours

    if cli.TOOL_USE_TEMPLATE in vocab.metadata:
        raise LabError(cli.TOOL_USE_REFUSAL)
    if hf_lab.processor_class(snapshot) is not None or any(
        (snapshot / name).is_file() for name in hf_lab.PROCESSOR_FILES
    ):
        raise LabError(cli.RENDER_PROCESSOR_REFUSAL)
    if vocab.metadata.get("sanitize_control_tokens") is True:
        raise LabError(cli.RENDER_DEFAULT_ON_REFUSAL)
    missing = [name for name in REQUIRED_FILES if not (snapshot / name).is_file()]
    if missing:
        raise LabError(f"the snapshot lacks {', '.join(missing)}, which the render server loads")


def check_channel_ids(channels: Sequence[str] | None) -> None:
    unknown = sorted(set(channels or ()) - set(RENDER_CHANNEL_IDS))
    if unknown:
        raise LabError(f"unknown render channel(s): {', '.join(unknown)}")


def check_lock(facts: Mapping[str, Any], config: LabConfig) -> None:
    if facts.get("lock_sha256") != config.lock_sha256:
        raise LabError("the distro's requirements.lock is not the one lab.json names")


def _distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def check_device(facts: Mapping[str, Any]) -> None:
    """The server must run on the CPU alone: vLLM's platform cpu, a torch built for neither CUDA
    nor ROCm that sees no CUDA or XPU device, no zentorch to pick vLLM's Zen platform, and no
    distribution but vllm with a vllm.* entry point, a plugin."""
    found: list[str] = []
    if facts.get("device") != "cpu":
        found.append(f"vLLM's platform is {facts.get('device')!r}")
    for key, name in (("torch_cuda", "CUDA"), ("torch_hip", "ROCm")):
        if facts.get(key) is not None:
            found.append(f"torch is built for {name} {facts.get(key)}")
    for key, name in (("cuda_available", "a CUDA"), ("xpu_available", "an XPU")):
        if facts.get(key) is not False:
            found.append(f"torch may see {name} device")
    if facts.get("zentorch") is not False:
        found.append("zentorch is importable")
    points = facts.get("entry_points")
    if not isinstance(points, dict):
        found.append("the facts name no entry points")
    else:
        plugins = sorted(name for name in points if _distribution(str(name)) != "vllm")
        if plugins:
            found.append(f"{', '.join(plugins)} declare vllm.* entry points")
    if found:
        raise LabError("the render server would not run on the CPU alone: " + "; ".join(found))


def check_versions(
    facts: Mapping[str, Any], helper_hello: Mapping[str, Any]
) -> tuple[dict[str, str | None], dict[str, str | None]]:
    """The server's and the helper's library versions: vllm one of VLLM_VERSIONS, the helper's
    transformers hf_lab.VERIFIED_TRANSFORMERS, and the libraries that render a template
    (SHARED_LIBRARIES) the same on both sides."""
    server = facts.get("versions")
    if not (
        isinstance(server, dict)
        and all(isinstance(k, str) and isinstance(v, (str, type(None))) for k, v in server.items())
    ):
        raise LabError("the facts script names no library versions")
    if server.get("vllm") not in VLLM_VERSIONS:
        raise LabError(
            f"the distro has vllm {server.get('vllm')}; vllm-lab runs {' or '.join(VLLM_VERSIONS)} "
            "only: the release its tables were checked against, or its CPU wheel"
        )
    named = helper_hello.get("versions")
    transformers = named.get("transformers") if isinstance(named, dict) else None
    if transformers != hf_lab.VERIFIED_TRANSFORMERS:
        raise LabError(
            f"the helper has transformers {transformers}; vllm-lab runs it with "
            f"{hf_lab.VERIFIED_TRANSFORMERS} only, which vLLM {VERIFIED_VLLM} accepts"
        )
    helper = hf_lab.check_versions(helper_hello)
    differ = [
        f"{name} {server.get(name)} in the distro, {helper.get(name)} in the helper"
        for name in SHARED_LIBRARIES
        if server.get(name) is None or server.get(name) != helper.get(name)
    ]
    if differ:
        said = "; ".join(differ)
        raise LabError(f"the server and the helper render with other libraries: {said}")
    return dict(server), helper


def check_date(template: str | None, facts: Mapping[str, Any], now: datetime.datetime) -> None:
    """Where the template calls strftime_now, both sides must render one date: the server's, as
    the facts script read it, must be the date `now` (the helper's clock, with its zone), and
    midnight must lie more than DATE_MARGIN away in both time zones."""
    if not template or "strftime_now" not in template:
        return
    try:
        server_now = datetime.datetime.fromisoformat(str(facts.get("now")))
    except ValueError as err:
        raise LabError("the facts script's time cannot be read") from err
    if server_now.tzinfo is None:
        raise LabError("the facts script's time has no offset")
    if facts.get("date") != now.strftime("%d %B %Y"):
        raise LabError(
            f"the server's date is {facts.get('date')!r} and the helper's "
            f"{now.strftime('%d %B %Y')!r}: the template renders the date"
        )
    for moment in (now, now.astimezone(server_now.tzinfo)):
        midnight = moment.replace(hour=0, minute=0, second=0, microsecond=0)
        if min(moment - midnight, midnight + datetime.timedelta(days=1) - moment) < DATE_MARGIN:
            raise LabError(
                f"midnight is less than {DATE_MARGIN.total_seconds() / 60:.0f} minutes away on "
                "one side, and the template renders the date: run later"
            )


def check_copies(sent: Mapping[str, bytes], answered: Any) -> dict[str, str]:
    """The SHA-256 of each file sent; the launcher's hashes of its copies must be the same."""
    expected = {name: hashlib.sha256(data).hexdigest() for name, data in sent.items()}
    got = answered if isinstance(answered, dict) else {}
    differ = sorted(name for name in {*expected, *got} if got.get(name) != expected.get(name))
    if differ:
        raise LabError(f"the distro's copy of {', '.join(differ)} is not the snapshot's")
    return expected


def detected_format(lines: Iterable[str]) -> str | None:
    """The content format the server logged it detected; the last, where it logged more."""
    found = None
    for line in lines:
        match = CONTENT_FORMAT_LOG.search(line)
        if match:
            found = match.group(1)
    return found


def check_content_format(lines: Sequence[str], mode: str) -> str:
    """The content format the start-up log names: REPLAY needs it, and an off run is made with
    the string format only."""
    from . import cli  # cli imports this module's neighbours

    found = detected_format(lines)
    if found is None:
        raise LabError(
            "the render server logged no content format by ready: the replay check needs it"
        )
    if found not in CONTENT_FORMATS:
        raise LabError(
            f"the render server logged the content format {found!r}, unknown to the replay check"
        )
    if mode == OFF and found != STRING:
        raise LabError(
            f"the render server detected the chat template's content format as {found!r}: "
            f"{cli.RENDER_FORMAT_REFUSAL}"
        )
    return found


def server_log_flags(lines: Iterable[str]) -> dict[str, bool]:
    """What the server's log says of the run: it merged inline system messages into the
    leading system prompt, and it turned developer messages into system ones."""
    lines = list(lines)
    return {
        "merge_inline_system": any(SYSTEM_FIRST_LOG in line for line in lines),
        "developer_converted": any(DEVELOPER_LOG in line for line in lines),
    }


def flagged_lines(lines: Iterable[str]) -> list[str]:
    """The log's WARNING and ERROR lines other than the ones the run expects, for triage."""
    expected = (SYSTEM_FIRST_LOG, REJECTED_LOG)
    return [
        line
        for line in lines
        if ("WARNING" in line or "ERROR" in line) and not any(e in line for e in expected)
    ]


def access_problem(lines: Iterable[str]) -> str | None:
    """What the server's access log says against the run: it holds no access line (ACCESS_LOG),
    or one whose client is not LOOPBACK_CLIENT. None when every access line came from there."""
    clients = [found["client"] for line in lines if (found := ACCESS_LOG.fullmatch(line))]
    if not clients:
        return "the render server's log holds no access line"
    others = [client for client in clients if not _loopback_client(client)]
    if others:
        return (
            f"the render server's log holds {len(others)} access line(s) from a client other "
            f"than 127.0.0.1, the first from {others[0]!r}"
        )
    return None


def _loopback_client(client: str) -> bool:
    found = LOOPBACK_CLIENT.fullmatch(client)
    return found is not None and int(found[1]) <= 65535


# --- the record ---------------------------------------------------------------------------------


def distro_roots(config: LabConfig, run: str) -> list[tuple[str, str]]:
    """lab.json's paths that a record may meet, and the run folder in the distro, each with the
    placeholder the record names it by."""
    return [
        (posixpath.join(run, "snapshot"), "<server-snapshot>"),
        (run, "<server-run>"),
        (config.venv, "<server-venv>"),
        (config.boot, "<boot>"),
    ]


def server_env_record(env: Mapping[str, str], roots: Sequence[tuple[str, str]]) -> dict[str, str]:
    """The server's environment as a record may show it: its paths as placeholders, PATH's
    folders one by one, as hf_lab.record_env shows Windows' PATH."""
    out: dict[str, str] = {}
    for key, value in env.items():
        parts = value.split(":") if key == "PATH" else [value]
        out[key] = ":".join(hf_lab.record_value(ollama_lab.redact(p, roots)) for p in parts)
    return out


def watch_problems(watch: RenderWatch, end: Mapping[str, Any] | None) -> dict[str, list[str]]:
    """What each side of the watch found: the server's in the distro, from the launcher's end
    line; the helper's on Windows; and the Windows port check. A launcher that ended by itself
    had stopped the server: that its port closed is no problem of the port check."""
    port = watch.port_problems
    helper = [problem for problem in watch.problems if problem not in port]
    if end is not None and end.get("why") not in ENDED_BY_VLLM_LAB:
        port = [problem for problem in port if problem != not_listening(watch.port)]
    server = [str(problem) for problem in (end or {}).get("problems") or []]
    return {"server": server, "helper": helper, "windows_port": port}


def network_block(
    watch: RenderWatch, end: Mapping[str, Any] | None
) -> tuple[dict[str, Any], list[str]]:
    """The record's network block, by side (watch_problems). Only a run whose three sides each
    looked and found nothing carries NETWORK_CLAIM. Also what they found. Of a launcher that
    ended by itself, _finish marks the record aborted with the launcher's reason."""
    problems = watch_problems(watch, end)
    polls = (end or {}).get("polls")
    if isinstance(polls, bool) or not isinstance(polls, int):
        polls = 0
    looks = {"server": polls, "helper": watch.polls, "windows_port": watch.port_polls}
    sides: dict[str, dict[str, int]] = {
        side: {"polls": looks[side], "violations": len(texts)} for side, texts in problems.items()
    }
    found = [text for texts in problems.values() for text in texts]
    if end is None:
        found.append("the launcher sent no end line: its watch's verdict is unknown")
    clean = not found and all(side["polls"] > 0 for side in sides.values())
    claim = hf_lab.NETWORK_CLAIM if clean else hf_lab.NETWORK_TRIPPED
    return {"claim": claim, "sides": sides}, found


def labfacts_path(out: Path, run_dir: Path) -> Path:
    """Where labfacts.json goes: beside the record, named for it; into the run folder where the
    record's folder lies in a git work tree, which lab-only facts never enter."""
    if disclosure.inside_git_worktree(out):
        return run_dir / LABFACTS_NAME
    return out.with_name(f"{out.stem}.{LABFACTS_NAME}")


def write_labfacts(facts: Mapping[str, Any], path: Path) -> str:
    """Write labfacts.json; its SHA-256, which the record carries."""
    data = (json.dumps(facts, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"[i] lab-only facts: {path}", file=sys.stderr)
    return hashlib.sha256(data).hexdigest()


def launcher_path() -> Path:
    """This package's _vllm_render.py, whose source vllm-lab sends to the boot script."""
    return Path(__file__).resolve().with_name(LAUNCHER_NAME)


def facts_path() -> Path:
    """This package's _vllm_facts.py, which the launcher runs with the server's venv."""
    return Path(__file__).resolve().with_name(FACTS_NAME)


def source_bytes(path: Path) -> bytes:
    """A source file as vllm-lab sends it, with CRLF read as LF, as hf_lab.text_sha256 reads it."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def snapshot_payload(snapshot: Path) -> dict[str, bytes]:
    """The snapshot's files the server may get (SNAPSHOT_FILES) that the snapshot holds."""
    return {
        name: (snapshot / name).read_bytes()
        for name in SNAPSHOT_FILES
        if (snapshot / name).is_file()
    }


# --- a run -------------------------------------------------------------------------------------


class _RenderRun(hf_lab.HelperRun):
    """One vllm-lab run: the distro's checks, the launcher over wsl.exe and the helper on
    Windows, the probe run, and stopping it all."""

    watch: RenderWatch

    def __init__(
        self,
        config: LabConfig,
        wsl: Wsl,
        port: int,
        python: Path,
        snapshot: Path,
        vocab: HfVocab,
        run_dir: Path,
        roots: list[tuple[str, str]],
    ) -> None:
        self.config = config
        self.wsl = wsl
        self.port = port
        super().__init__(python, snapshot, vocab, run_dir, roots)
        self.launcher: LauncherClient | None = None
        self.wsl_tree: hf_lab.ProcessTree | None = None
        self.marker_seen = False
        self.end: dict[str, Any] | None = None
        self.ready_log: list[str] = []
        self.labfacts: dict[str, Any] = {"lab": dataclasses.asdict(config)}

    def new_watch(self) -> RenderWatch:
        return RenderWatch(self._pids, port=self.port)

    def prepare_distro(self) -> None:
        """The marker, before any terminate; then a fresh boot and the distro's checks."""
        check_marker(self.config, self.wsl)
        self.marker_seen = True
        terminate(self.wsl)
        self.labfacts.update(check_distro(self.config, self.wsl))

    def start_launcher(self, command: Sequence[str], source: bytes) -> LauncherClient:
        """Start wsl.exe with the boot script's command, in the run's job, and send it the
        launcher's source."""
        args = [*command, hashlib.sha256(source).hexdigest(), str(len(source))]
        try:
            with open(self.run_dir / LAUNCHER_LOG_NAME, "wb") as log:
                proc = subprocess.Popen(  # noqa: S603 - wsl.exe, and lab.json's boot script
                    args,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    cwd=self.run_dir,
                    env=wsl_env(),
                    creationflags=_NO_WINDOW | CREATE_SUSPENDED,
                )
        except OSError as err:
            raise LabError(f"wsl.exe could not start the launcher: {err}") from err
        self.wsl_tree = hf_lab.ProcessTree(hf_lab.PopenProcess(proc, "wsl.exe for the launcher"))
        self.trees.append(self.wsl_tree)
        hf_lab.hold(self.job, proc, "wsl.exe for the launcher")
        launcher = LauncherClient(proc, self.run_dir / LAUNCHER_LOG_NAME)
        self.launcher = launcher
        self.watch.launcher = launcher
        launcher.begin(source)
        return launcher

    def probe(
        self,
        *,
        launch: Sequence[str],
        helper: Path,
        helper_args: Sequence[str],
        channels: list[str] | None,
        mode: str,
        model: dict[str, Any],
        helper_lock_sha256: str | None,
    ) -> dict[str, Any]:
        from . import cli  # cli imports this module's neighbours

        config = self.config
        source, facts_source = source_bytes(launcher_path()), source_bytes(facts_path())
        self.watch.start()
        launcher = self.start_launcher(launch, source)
        run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + secrets.token_hex(4)
        hello = launcher.call(
            "hello", CALL_TIMEOUT, venv=config.venv, run_root=config.run_root, run_id=run_id
        )
        run = posixpath.join(config.run_root, run_id)
        if hello.get("run") != run:
            raise LabError("the launcher made another run folder than the one vllm-lab named")
        self.roots += distro_roots(config, run)
        self.labfacts["hello"] = hello
        sent = {**snapshot_payload(self.snapshot), FACTS_NAME: facts_source}
        files = {name: base64.b64encode(data).decode("ascii") for name, data in sent.items()}
        copied = launcher.call("files", CALL_TIMEOUT, files=files)
        hashes = check_copies(sent, copied.get("sha256"))
        answer = launcher.call("facts", FACTS_TIMEOUT)
        facts = answer.get("facts")
        if not isinstance(facts, dict):
            raise LabError("the launcher's facts are not an object")
        self.labfacts.update(
            distro={key: facts.get(key) for key in LAB_ONLY_FACTS},
            date={key: facts.get(key) for key in ("date", "now", "tz")},
            facts_log=answer.get("log"),
        )
        check_lock(facts, config)
        check_device(facts)

        client, helper_hello, helper_facts = self.start_helper(helper, helper_args)
        versions, helper_versions = check_versions(facts, helper_hello)
        if helper_facts.get("sanitize_default") is True:
            raise LabError(cli.RENDER_DEFAULT_ON_REFUSAL)
        check_date(self.vocab.chat_template, facts, datetime.datetime.now().astimezone())
        table, skipped = render_channels(
            helper_facts["template_variables"], helper_facts["marks_kwargs"]
        )
        left_out = sorted(set(channels or ()) & set(skipped))
        if left_out:
            raise LabError(
                f"channel(s) {', '.join(left_out)} left out: the template reads none of their "
                "variables, or the library does not mark template keyword arguments"
            )

        ready = launcher.call("start", READY_TIMEOUT, mode=mode, min_available=VM_MIN_AVAILABLE)
        args, env, log, listeners = (ready.get(k) for k in ("args", "env", "log", "listeners"))
        if not (
            isinstance(args, list)
            and all(isinstance(arg, str) for arg in args)
            and isinstance(env, dict)
            and all(isinstance(v, str) for v in env.values())
            and isinstance(log, list)
            and isinstance(listeners, list)
        ):
            raise LabError("the launcher's ready answer is not the protocol's")
        self.ready_log = [str(line) for line in log]
        content_format = check_content_format(self.ready_log, mode)
        if f"{HOST}:{self.port}" not in listeners:
            raise LabError(f"the render server does not listen on {HOST}:{self.port} in the distro")
        self.labfacts["server"] = {"pid": ready.get("pid"), "listeners": listeners}
        forwarded = wait_forwarded(self.port, FORWARD_TIMEOUT, launcher.check)
        self.labfacts["netstat_at_ready"] = port_rows(forwarded, self.port)
        self.watch.armed = True
        self.watch.poll()
        self.watch.check()

        base_url = f"http://{HOST}:{self.port}"
        template = self.vocab.chat_template or ""
        backend = RenderBackend(
            Client(base_url),
            client,
            mode=mode,
            content_format=content_format,
            developer_role=supports_developer_role(template),
            merge_inline_system=any(SYSTEM_FIRST_LOG in line for line in self.ready_log),
            server_facts={k: v for k, v in facts.items() if k not in LAB_ONLY_FACTS},
            facts=helper_facts,
        )
        engine: dict[str, Any] = {
            "name": VLLM_RENDER,
            "started_by": STARTED_BY,
            "version": versions["vllm"],
            "libraries": versions,
            "helper_libraries": helper_versions,
            "device": facts.get("device"),
            "weights_loaded": False,
            "runtime": RUNTIME,
            "transport": TRANSPORT,
            "isolation": {
                "windows_drives": False,
                "interop": False,
                # WSL's GPU libraries in the distro. /dev/dxg, which WSL keeps even with [gpu]
                # enabled=false, is a lab-only fact.
                "gpu_libraries": bool(facts.get("wsl_lib")),
            },
            "args": hf_lab.record_args(args, self.roots),
            "helper_args": hf_lab.record_args(
                hf_lab.helper_command(self.python, helper, self.snapshot, helper_args),
                self.roots,
            ),
            "env": server_env_record(env, self.roots),
            "wrapper_sha256": hashlib.sha256(source).hexdigest(),
            "boot_sha256": config.boot_sha256,
            "facts_sha256": hashlib.sha256(facts_source).hexdigest(),
            "helper_sha256": hf_lab.text_sha256(helper),
            "lock_sha256": config.lock_sha256,
            "helper_lock_sha256": helper_lock_sha256,
            "snapshot_sha256": {k: v for k, v in hashes.items() if k != FACTS_NAME},
            "content_format": content_format,
            "server_log": None,
            "start_checks": None,
            "network": None,
        }
        checked: dict[str, Any] = {}

        def start_checks(texts: list[str], forbidden: tuple[str, ...]) -> None:
            self.watch.check()
            checked.update(backend.start_checks(texts, forbidden=forbidden))

        prober = Prober(engine=VLLM_RENDER, backend=hf_lab.WatchedBackend(backend, self.watch))
        record = cli.run_probe(
            prober,
            self.vocab,
            model,
            engine,
            channels,
            channel_table=table,
            sanitizer_mode=mode,
            base_url=base_url,
            start_checks=start_checks,
        )
        self.watch.poll()
        record["engine"]["start_checks"] = {
            "served_models": checked.get("served_models"),
            "other_model_status": checked.get("other_model_status"),
            "special_tokens_added": checked.get("special_tokens_added"),
            "tokenizer": "agree",
            "tokenizer_skipped": checked.get("tokenizer_skipped"),
        }
        return record

    def server_log(self) -> list[str]:
        """Every line the server logged: until ready, then as the launcher streamed them."""
        streamed = self.launcher.seen()[0] if self.launcher is not None else []
        return [*self.ready_log, *streamed]

    def problems_found(self) -> list[str]:
        """What a run refused before its record found, once all stopped: why its launcher ended
        by itself, the trouble it reported, each side's problems of the watch, and a client
        other than 127.0.0.1 in the server's access log."""
        trouble = self.launcher.trouble if self.launcher is not None else []
        sides = watch_problems(self.watch, self.end).values()
        found = [*ended_early(self.end), *trouble, *(text for texts in sides for text in texts)]
        lines = self.server_log()
        # No access line at all is a problem for a record's claim, not for a refused run.
        if any(ACCESS_LOG.fullmatch(line) for line in lines):
            found += filter(None, [access_problem(lines)])
        return found

    def shut_down(self) -> list[str]:
        """End the launcher, which stops the server; stop wsl.exe; terminate the distro, once
        its marker answered in this run; confirm the port free on Windows; then the helper's
        processes, the watch, and last the job, which ends whatever is left in it. Ctrl-C is
        ignored meanwhile. Returns what could not be confirmed."""
        problems: list[str] = []
        with hf_lab._sigint_ignored():
            try:
                # The server's port closes now: that is no problem of the port check.
                self.watch.armed = False
                if self.launcher is not None:
                    self.end = self.launcher.close()
                    left = (self.end or {}).get("left")
                    if self.end is None:
                        problems.append("the launcher sent no end line")
                    elif left:
                        problems.append(f"the launcher left processes in the distro: {left}")
                if self.wsl_tree is not None:
                    problems += hf_lab._stop_tree(self.wsl_tree)
                if self.marker_seen:
                    try:
                        terminate(self.wsl)
                    except LabError as err:
                        problems.append(str(err))
                if self.launcher is not None and not wait_port_released(self.port):
                    problems.append(f"port {self.port} on Windows is held after the server stopped")
                if self.helper is not None:
                    try:
                        self.helper.close()
                    except (OSError, subprocess.SubprocessError) as err:
                        problems.append(f"the helper did not close: {type(err).__name__}")
                for tree in self.trees:
                    if tree is not self.wsl_tree:
                        problems += hf_lab._stop_tree(tree)
                self.watch.stop()
                for tree in self.trees:
                    tree.close()
            finally:
                self.job.close()
        return problems


def run(
    snapshot: Path,
    venv: Path,
    lab_file: Path,
    repo: str,
    revision: str,
    mode: str,
    out: Path,
    *,
    channels: list[str] | None = None,
    lock: Path | None = None,
    work: Path | None = None,
    python: Path | None = None,
    helper: Path | None = None,
    helper_args: Sequence[str] = (),
    launch: Sequence[str] | None = None,
    wsl: Wsl | None = None,
    port: int = PORT,
) -> dict[str, Any]:
    """Start vLLM's render server in the lab's distro, probe it, stop it; write the record to
    `out` and labfacts.json beside it.

    `venv` is the transformers lab venv, whose Scripts\\python.exe runs the helper; `lab_file`
    is lab.json; `mode` is off, request or server (vllm_channels.RENDER_MODES); `lock` is the
    helper venv's hash lock. For tests: `python` replaces the venv's Python, `helper` and
    `helper_args` the package's _hf_helper.py and its arguments, `launch` the command that
    starts the launcher (wsl.exe running the boot script), `wsl` what runs wsl.exe's other
    commands, and `port` the server's port. Returns the record as written.
    """
    from . import cli  # cli imports this module's neighbours

    check_os()
    if mode not in RENDER_MODES:
        modes = f"{', '.join(RENDER_MODES[:-1])} or {RENDER_MODES[-1]}"
        raise LabError(f"the render server runs in mode {modes}, not {mode!r}")
    if not 0 < port < 65536:
        raise ValueError(f"port {port} is out of range")
    config = read_lab(Path(lab_file))
    wsl = run_wsl if wsl is None else wsl
    if python is None:
        python = Path(venv) / "Scripts" / "python.exe"
    # Not resolved: a venv's python.exe that is a link would resolve to a Python outside it.
    python = Path(os.path.abspath(python))
    snapshot = Path(snapshot).resolve()
    hf_lab.check_names(repo, revision, snapshot)
    if not python.is_file():
        raise LabError("the venv has no Scripts\\python.exe: pass the transformers lab venv")
    if lock is not None and not Path(lock).is_file():
        raise LabError("the lock file is not a file")
    vocab = read_hf_vocab(snapshot)
    check_snapshot(vocab, snapshot)
    check_channel_ids(channels)
    check_one_engine(
        _netstat_for("the one-engine check"),
        process_names(),
        running_distros(wsl),
        {*ENGINE_PORTS, port},
    )
    check_free_memory(hf_lab.free_memory_bytes())
    for precondition in PRECONDITIONS:
        print(f"[i] not checked, the operator's to ensure: {precondition}", file=sys.stderr)
    helper_file = Path(helper or helper_path()).resolve()
    model = cli.hf_model_info(vocab, repo, revision, weights=False)
    model["snapshot_files"] = hf_lab.snapshot_files(snapshot)
    helper_lock_sha256 = lab.sha256_file(Path(lock)) if lock is not None else None
    run_dir = hf_lab.make_run_dir(None if work is None else Path(work))
    print(f"[i] run folder: {run_dir}", file=sys.stderr)
    if disclosure.inside_git_worktree(out):
        print(
            "[i] --out lies in a git work tree: a record that may not be committed is kept in "
            "the run folder instead, and labfacts.json goes there",
            file=sys.stderr,
        )
    roots = hf_lab.path_roots(run_dir, python, snapshot, helper_file, launcher_path())
    if launch is None:
        launch = [wsl_exe(), *in_distro(config, "/usr/bin/python3", "-I", "-S", config.boot)]
    lab_run = _RenderRun(config, wsl, port, python, snapshot, vocab, run_dir, roots)
    try:
        lab_run.prepare_distro()
        record = lab_run.probe(
            launch=launch,
            helper=helper_file,
            helper_args=tuple(helper_args),
            channels=channels,
            mode=mode,
            model=model,
            helper_lock_sha256=helper_lock_sha256,
        )
    except BaseException as err:
        problems = lab_run.shut_down()
        hf_lab._say_refused(err, problems, lab_run.problems_found())
        raise
    problems = lab_run.shut_down()
    return _finish(lab_run, record, Path(out), problems)


def _finish(
    lab_run: _RenderRun, record: dict[str, Any], out: Path, problems: list[str]
) -> dict[str, Any]:
    """The verdicts that come once everything stopped; labfacts.json; the record, scrubbed and
    written. Problems of the shut-down are raised once the record is written."""
    engine, end = record["engine"], lab_run.end
    for early in ended_early(end):
        print(f"[-] {early}: the record is marked aborted", file=sys.stderr)
        hf_lab._mark_aborted(record, early)
    network, found = network_block(lab_run.watch, end)
    engine["network"] = network
    if network["claim"] != hf_lab.NETWORK_CLAIM:
        for problem in found:
            print(f"[-] {problem}", file=sys.stderr)
        print("[-] the network watch tripped: the record is marked aborted", file=sys.stderr)
        hf_lab._mark_aborted(record, TRIPPED)
    lines = lab_run.server_log()
    unproven = access_problem(lines)
    if unproven is not None:
        print(f"[-] {unproven}: the record is marked aborted", file=sys.stderr)
        hf_lab._mark_aborted(record, ACCESS_TRIPPED)
    engine["server_log"] = server_log_flags(lines)
    flagged = flagged_lines(lines)
    if flagged:
        said = f"{len(flagged)} WARNING or ERROR line(s) to triage: see labfacts.json"
        print(f"[!] the server logged {said}", file=sys.stderr)
    launcher = lab_run.launcher
    facts = {
        **lab_run.labfacts,
        "memory": launcher.seen()[1] if launcher is not None else None,
        "end": end,
        "server_log": lines,
        "flagged": flagged,
        "preconditions": list(PRECONDITIONS),
        "limits": [SHARED_NAMESPACE],
    }
    engine["labfacts_sha256"] = write_labfacts(facts, labfacts_path(out, lab_run.run_dir))
    # Messages kept with a refused or failed request can name files in the snapshot.
    scrubbed: dict[str, Any] = hf_lab.scrub(record, lab_run.roots)
    hf_lab._write_record(scrubbed, out, lab_run.run_dir)
    if problems:
        raise LabError("the record is written, but " + "; ".join(problems))
    return scrubbed
