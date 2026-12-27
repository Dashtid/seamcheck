"""Start vLLM's render server inside the lab's WSL distro, watch it and stop it, for vllm-lab.

seamcheck never imports this file: vllm-lab sends its source to the distro's boot script, which
runs it as __main__ under /usr/bin/python3 -I -S once its sha256 matches. It ships in the package
so that every record's source hash covers it. It needs only the standard library, has no
__file__, and runs on Linux only.

Usage: /usr/bin/python3 -I -S <boot> <sha256> <length>, with this file's source as the first
<length> bytes of stdin. Before it reads a request or starts a thread or a process, the launcher
makes itself the subreaper of what it starts (become_subreaper); denies io_uring to itself and
to all it starts, with a seccomp filter on each of its threads that every process it starts
inherits and none can lift (deny_io_uring), and proves the filter holds (prove_filter); and
proves on sockets of its own that the watch reads each socket's own inode and protocol
(prove_protocols). When any of these fails, or the machine is not x86_64, it exits with status
2 and the reason on stderr.

Protocol, on the rest of stdin and on stdout:

- One JSON object per line in each direction, written with ensure_ascii=True and read as UTF-8.
- Request: {"id": n, "op": NAME, ...arguments}, n an integer. Requests are answered one at a
  time, in order: {"id": n, "ok": {...}}, or {"id": n, "error": "text"} for a request outside
  the protocol (the text starts "bad NAME request") or one that could not be done. A line that
  cannot be read gets {"id": null, "error": ...}.
- {"op": "ping"} gets no reply: vllm-lab sends one every second, and with none for
  HEARTBEAT_TIMEOUT seconds the launcher ends. {"op": "stop"} and the end of stdin end it too.
  These three are read as they come, while an op runs.
- Events, unasked: {"event": "log", "line": ...} for each line the server writes, held back
  until ready; {"event": "memory", "available", "rss", "hwm", "processes"} every
  MEMORY_INTERVAL seconds after ready: the VM's MemAvailable (null when /proc/meminfo cannot be
  read) and VmRSS and VmHWM summed over the server's processes, in bytes; and the end event,
  always the last line.

Ops:

  hello {venv, run_root, run_id} -> {run, python, pid}: makes the new run folder run_root/run_id
      with the folders server_env names, the snapshot folder and vllm-config/do_not_track; opens
      the watch's own listener on 127.0.0.1 and starts the watch. Once, before any other op.
  files {files: {name: base64}} -> {sha256: {name: hex}}: writes each of SNAPSHOT_FILES into the
      snapshot folder and FACTS_SCRIPT into the run folder, each a new file, and hashes them as
      read back.
  facts -> {facts, log}: runs FACTS_SCRIPT with the venv's Python, the server's environment and
      the lock beside the venv, watched as the server is; facts is its answer, log its stderr.
      Once, before start.
  start {mode, min_available} -> {pid, args, env, listeners, log}: refuses while a process of
      the facts script runs, below min_available bytes of MemAvailable, or while a socket holds
      port PORT; starts the server with server_args and server_env in a session of its own,
      waits for /health to answer 200, and answers once a look of the watch finds nothing and
      finds the server listening on 127.0.0.1:PORT: listeners are its tree's TCP listeners, log
      the lines it wrote until then. Once.

The watch looks every POLL_INTERVAL seconds from hello on, over the trees of the facts script
and the server (Tree): their processes, the sockets in the fd folders of each one's tasks, and
/proc/net's tables, which show every distro's sockets. A socket in tcp, tcp6, udp or udp6 must
keep the loopback rules (net_problems), and one in any other table read (OTHER_TABLES)
trips the watch. For each fd whose link names a socket, the watch pins the file the fd holds,
with an O_PATH open of the fd's /proc path, and reads the socket's inode and the protocol sockfs
names it by from that one file, so the two always belong to the same socket: AF_UNIX's and
AF_NETLINK's stay on the machine, the tables judge the sockets of their own protocols, and a
socket of any other protocol, such as AF_VSOCK's, which can reach the host, trips the watch. So
does a look that fails. The watch sees the sockets the trees' fd tables hold at each
look; the filter keeps io_uring, whose rings can hold sockets no fd table shows, from the
trees. Not seen: a socket that lives between two looks, one in flight in an SCM_RIGHTS message,
and one held by a ring made outside the trees and passed in, whose submissions need no syscall
under SQPOLL. An orphan among what the launcher starts becomes its child, as their subreaper:
it belongs to the tree of the root started most recently at or before it, the only tree that
watches and stops it, and the launcher reaps it.

The end: {"event": "end", "why", "code", "polls", "problems", "left"}. why is stop, eof (stdin
ended, or stdout could not be written), heartbeat, net (the watch tripped), exit (the server
exited), signal (SIGTERM, SIGINT or SIGHUP) or error; code is the server's exit status, or null;
polls counts the watch's looks and problems lists what they found; left names the PIDs still
running after the stop. Problems name addresses and protocols: they go to vllm-lab's terminal,
never into a record. The stop sends SIGTERM to the server's process group and to each process
of its tree, and SIGKILL STOP_GRACE seconds later; when the watch trips, SIGKILL at once.
"""

from __future__ import annotations

import base64
import contextlib
import ctypes
import hashlib
import http.client
import ipaddress
import json
import os
import platform
import posixpath
import queue
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import types
from collections.abc import Callable, Iterable, Mapping
from stat import S_ISSOCK
from typing import IO, Any, NamedTuple, TypeAlias, TypeVar

HOST = "127.0.0.1"
PORT = 8791
SERVED_MODEL = "seamcheck"
OFF = "off"
REQUEST = "request"
SERVER = "server"
MODES = (OFF, REQUEST, SERVER)
# Server mode's only way to the sanitizer: a default chat_template_kwargs on the command line.
SANITIZE_KWARGS = {"sanitize_control_tokens": True}

POLL_INTERVAL = 1.0
HEARTBEAT_TIMEOUT = 10.0
STOP_GRACE = 10.0
KILL_TIMEOUT = 5.0
MEMORY_INTERVAL = 5.0
READY_TIMEOUT = 300.0
FACTS_TIMEOUT = 300.0
# Between /health's first 200 and ready: time for the pump to read what the server logged before.
SETTLE = 0.5
WAIT_STEP = 0.5
STOP_STEP = 0.1
MESSAGE_LIMIT = 200
LINUX_ONLY = "the launcher runs on Linux only"

# The snapshot's files the server may get: tokenizer and config, never weights.
SNAPSHOT_FILES = frozenset(
    {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
    }
)
FACTS_SCRIPT = "_vllm_facts.py"
SNAPSHOT = "snapshot"
# The venv's hash lock lies beside the venv.
LOCK_NAME = "requirements.lock"
# vLLM's CPU wheels want Intel's OpenMP preloaded, from the venv's lib folder.
IOMP = "libiomp5.so"
# The folders server_env names, inside the run folder; hello makes them.
RUN_FOLDERS = {
    "HOME": "home",
    "XDG_CACHE_HOME": "cache",
    "HF_HOME": "hf-home",
    "TMPDIR": "temp",
    "VLLM_CACHE_ROOT": "vllm-cache",
    "VLLM_CONFIG_ROOT": "vllm-config",
}
FIXED_ENV = {
    "LANG": "C.UTF-8",
    "TZ": "UTC",
    "TOKENIZERS_PARALLELISM": "false",
    # Hugging Face's offline switches.
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_UPDATE_CHECK": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "USE_HUB_KERNELS": "NO",
    # No usage stats, which vLLM would otherwise send to its stats server.
    "DO_NOT_TRACK": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_DO_NOT_TRACK": "1",
    # No plugins, the CPU only, and the INFO lines vllm-lab reads.
    "VLLM_PLUGINS": "",
    "VLLM_TARGET_DEVICE": "cpu",
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "VLLM_LOGGING_LEVEL": "INFO",
}

LISTEN = 0x0A  # TCP_LISTEN, as the st column of /proc/net/tcp has it
TCP_TABLES = ("tcp", "tcp6")
TABLES = (*TCP_TABLES, "udp", "udp6")
# The tables of sockets the server has no use for: UDP-Lite, raw, ping and packet sockets. Any of
# the trees' inodes in one trips the watch; a table the kernel lacks holds no socket.
OTHER_TABLES = ("udplite", "udplite6", "raw", "raw6", "icmp", "icmp6", "packet")
# sockfs names each socket after its protocol's struct proto, and the xattr SOCKPROTONAME of its
# fd gives that name (net/socket.c). Here, the name of each table's protocol: the table judges
# such a socket, and one absent from its table can carry no traffic until it appears there.
TABLE_PROTOCOLS = {
    "tcp": "TCP",
    "tcp6": "TCPv6",
    "udp": "UDP",
    "udp6": "UDPv6",
    "udplite": "UDP-Lite",
    "udplite6": "UDPLITEv6",
    "raw": "RAW",
    "raw6": "RAWv6",
    "icmp": "PING",
    "icmp6": "PINGv6",
    "packet": "PACKET",
}
JUDGED_PROTOCOLS = frozenset(TABLE_PROTOCOLS.values())
# The local-only protocols: AF_UNIX's, whose stream sockets have a name of their own since Linux
# 5.15, and AF_NETLINK's. A socket of any protocol in neither class trips the watch.
LOCAL_PROTOCOLS = frozenset({"UNIX", "UNIX-STREAM", "NETLINK"})
SOCKPROTONAME = "system.sockprotoname"
# A process that has exited: it holds no files any more.
DEAD = frozenset({"Z", "X", "x"})
# prctl's option that makes a process the subreaper of its descendants (linux/prctl.h).
PR_SET_CHILD_SUBREAPER = 36
# prctl's option that bars a process, and all it starts, from gaining privileges by execve
# (linux/prctl.h): without it, seccomp installs no filter for a process that is not root.
PR_SET_NO_NEW_PRIVS = 38
# seccomp(2) (linux/seccomp.h): the operation that installs a filter, the flag that gives it to
# every thread of the process in the same step, the mode /proc/<pid>/status shows for a filter,
# and a filter's answers: the call fails with an errno, runs, or kills the process.
SECCOMP_SET_MODE_FILTER = 1
SECCOMP_FILTER_FLAG_TSYNC = 1
SECCOMP_MODE_FILTER = 2
SECCOMP_RET_KILL_PROCESS = 0x80000000
SECCOMP_RET_ERRNO = 0x00050000
SECCOMP_RET_ALLOW = 0x7FFF0000
# The arch a filter sees (linux/audit.h): AUDIT_ARCH_X86_64 for a 64-bit call and for an x32
# one, whose number has X32_SYSCALL_BIT set (asm/unistd.h); AUDIT_ARCH_I386 for a 32-bit call.
AUDIT_ARCH_X86_64 = 0xC000003E
AUDIT_ARCH_I386 = 0x40000003
X32_SYSCALL_BIT = 0x40000000
# x86_64's call numbers (syscall_64.tbl); io_uring's three are the same in syscall_32.tbl.
NR_GETPID = 39
NR_SECCOMP = 317
NR_IO_URING_SETUP = 425
NR_IO_URING_ENTER = 426
NR_IO_URING_REGISTER = 427
# Linux's ENOSYS (asm-generic/errno.h), whatever this host's errno module says: the filter's
# answer to io_uring, as a kernel without io_uring answers, which its users fall back from.
ENOSYS = 38
# Classic BPF's opcode parts (linux/bpf_common.h), for a 32-bit load from struct seccomp_data,
# two jumps on the word loaded and a return; and the most instructions a program may have.
BPF_LD, BPF_JMP, BPF_RET = 0x00, 0x05, 0x06
BPF_W, BPF_ABS, BPF_K = 0x00, 0x20, 0x00
BPF_JEQ, BPF_JSET = 0x10, 0x40
BPF_MAXINSNS = 4096

IPAddress: TypeAlias = ipaddress.IPv4Address | ipaddress.IPv6Address
# The C types a variadic call through ctypes takes its arguments as.
CArg: TypeAlias = ctypes.c_ulong | ctypes.c_long | ctypes.c_void_p
LOOPBACK = ipaddress.IPv4Address(HOST)
_ADDRESS = re.compile(r"([0-9A-Fa-f]{8}|[0-9A-Fa-f]{32}):([0-9A-Fa-f]{4})")
_STATE = re.compile(r"[0-9A-Fa-f]{2}")
_NUMBER = re.compile(r"[0-9]+")
_SOCKET = re.compile(r"socket:\[[0-9]+\]")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")

Op = Callable[[dict[str, Any]], dict[str, Any] | None]
_T = TypeVar("_T")


class BadRequest(Exception):
    """A request outside the protocol: a missing or mistyped argument, or an op out of turn."""


class LauncherError(RuntimeError):
    """An op that could not be done: a refusal, or a process that did not do its part."""


def first_line(exc: BaseException) -> str:
    """An exception's message as a reply carries it: the first line, at most MESSAGE_LIMIT long."""
    lines = str(exc).splitlines()
    return lines[0][:MESSAGE_LIMIT] if lines else ""


def argument(request: Mapping[str, Any], name: str, kind: type[_T]) -> _T:
    """The request's argument `name`, which must be a `kind`; a bool never passes for an int."""
    value = request.get(name)
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        json_kind = {int: "an integer", str: "a string", dict: "an object"}.get(kind, kind.__name__)
        raise BadRequest(f"{name} must be {json_kind}")
    return value


def _absolute(request: Mapping[str, Any], name: str) -> str:
    value = argument(request, name, str)
    if not value.startswith("/") or posixpath.normpath(value) != value or "\0" in value:
        raise BadRequest(f"{name} must be an absolute, normalized path")
    return value


def _is_id(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- the server's command ------------------------------------------------------------


def server_args(venv: str, run: str, mode: str) -> list[str]:
    """The server's fixed argv: the mode chooses, a request never adds a flag."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    args = [
        posixpath.join(venv, "bin", "vllm"),
        "launch",
        "render",
        posixpath.join(run, SNAPSHOT),
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--served-model-name",
        SERVED_MODEL,
    ]
    if mode == SERVER:
        # One argv element, which vLLM reads with json.loads.
        args += ["--default-chat-template-kwargs", json.dumps(SANITIZE_KWARGS)]
    return args


def server_env(venv: str, run: str, *, iomp: bool) -> dict[str, str]:
    """The whole environment of the server and of the facts script, built from nothing.

    PATH is the venv's bin folder, then /usr/bin and /bin; the home, cache, temp, Hugging Face
    and vLLM folders lie in the run folder; FIXED_ENV sets the offline switches, turns usage
    stats and plugins off and keeps every GPU out of sight. LD_PRELOAD names the venv's Intel
    OpenMP when `iomp` says it is there. Nothing is inherited: no token, no proxy.
    """
    env = {"PATH": f"{posixpath.join(venv, 'bin')}:/usr/bin:/bin"}
    env.update({key: posixpath.join(run, folder) for key, folder in RUN_FOLDERS.items()})
    env.update(FIXED_ENV)
    if iomp:
        env["LD_PRELOAD"] = posixpath.join(venv, "lib", IOMP)
    return env


def facts_args(venv: str, run: str) -> list[str]:
    """The facts script's command: the venv's Python, isolated, and the lock beside the venv."""
    return [
        posixpath.join(venv, "bin", "python"),
        "-I",
        posixpath.join(run, FACTS_SCRIPT),
        "--lock",
        posixpath.join(posixpath.dirname(venv), LOCK_NAME),
    ]


# --- /proc ---------------------------------------------------------------------------


class Proc:
    """Reads /proc. The watch reads nothing else, so a test can stand in for it."""

    def read(self, *parts: str) -> str:
        with open(posixpath.join("/proc", *parts), "rb") as fh:
            return fh.read().decode("utf-8", errors="replace")

    def pids(self) -> list[int]:
        return [int(name) for name in os.listdir("/proc") if _NUMBER.fullmatch(name)]

    def tasks(self, pid: int) -> list[int]:
        """The IDs of the process's tasks: its threads, its own ID among them."""
        folder = posixpath.join("/proc", str(pid), "task")
        return [int(name) for name in os.listdir(folder) if _NUMBER.fullmatch(name)]

    def fds(self, pid: int, task: int) -> list[str]:
        return os.listdir(posixpath.join("/proc", str(pid), "task", str(task), "fd"))

    def link(self, pid: int, task: int, fd: str) -> str:
        return os.readlink(posixpath.join("/proc", str(pid), "task", str(task), "fd", fd))

    def pinned_socket(self, pid: int, task: int, fd: str) -> tuple[int, str] | None:
        """The inode and the protocol's name of the socket an fd holds, both from one pinned
        file: an O_PATH open of the fd's path follows its link to the file the fd holds at that
        moment, and pins it, whatever the fd holds next. The inode comes from fstat, the name
        sockfs gives the socket from SOCKPROTONAME. None for a file that is no socket. The
        pinned fd is closed whatever happens."""
        if sys.platform != "linux":
            raise OSError(LINUX_ONLY)
        path = posixpath.join("/proc", str(pid), "task", str(task), "fd", fd)
        pinned = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            status = os.fstat(pinned)
            if not S_ISSOCK(status.st_mode):
                return None
            # fgetxattr refuses an O_PATH fd; this thread's /proc link to it leads to the file.
            name = os.getxattr(f"/proc/thread-self/fd/{pinned}", SOCKPROTONAME)
        finally:
            os.close(pinned)
        # The kernel ends the name with a NUL.
        return status.st_ino, name.partition(b"\0")[0].decode("ascii", "replace")


class Stat(NamedTuple):
    """The fields of /proc/<pid>/stat the tree and the watch read: start is in clock ticks after
    boot; vsize is 0 only once an exiting process has let its memory go; threads counts a
    zombie's first thread and every thread still running."""

    state: str
    ppid: int
    pgrp: int
    session: int
    start: int
    vsize: int
    threads: int


def parse_stat(text: str) -> Stat:
    """/proc/<pid>/stat, split after the command's closing parenthesis, which it may contain;
    ProcessLookupError for a process reaped meanwhile."""
    _, paren, tail = text.rpartition(")")
    fields = tail.split()
    if not paren or len(fields) < 21:
        raise ValueError("a process's stat cannot be read")
    if fields[1:4] == ["0", "-1", "-1"]:
        # What the kernel leaves there for a task it released since the read found it
        # (fs/proc/array.c, do_task_stat): no other has a session of -1.
        raise ProcessLookupError("a process was reaped as its stat was read")
    numbers = (*fields[1:4], *fields[19:21], fields[17])
    if not all(_NUMBER.fullmatch(field) for field in numbers):
        raise ValueError("a process's stat holds a field that is not a number")
    ppid, pgrp, session, start, vsize, threads = map(int, numbers)
    return Stat(fields[0], ppid, pgrp, session, start, vsize, threads)


def _exited(stat: Stat) -> bool:
    """True for a process that has exited: dead, or a zombie with no other thread. A zombie whose
    first thread exited while others run has not; its files are theirs."""
    return stat.state in DEAD and stat.threads <= 1


class Socket(NamedTuple):
    """One row of /proc/net/tcp, tcp6, udp or udp6."""

    table: str
    local: IPAddress
    local_port: int
    remote: IPAddress
    remote_port: int
    state: int
    inode: int


def _address(field: str, v6: bool) -> tuple[IPAddress, int]:
    """An address as /proc/net prints it: the IP's 32-bit words in hex, each in the machine's
    byte order, then a colon and the port in hex."""
    match = _ADDRESS.fullmatch(field)
    if match is None or len(match.group(1)) != (32 if v6 else 8):
        raise ValueError(f"not an IPv{6 if v6 else 4} address: {field[:60]!r}")
    words = match.group(1)
    packed = b"".join(
        int(words[i : i + 8], 16).to_bytes(4, sys.byteorder) for i in range(0, len(words), 8)
    )
    address: IPAddress = ipaddress.IPv6Address(packed) if v6 else ipaddress.IPv4Address(packed)
    return address, int(match.group(2), 16)


def parse_table(table: str, text: str) -> list[Socket]:
    """The sockets of /proc/net/`table`. Text that is not such a table raises ValueError, so that
    the watch fails closed."""
    if table not in TABLES:
        raise ValueError(f"no such table: {table}")
    lines = text.splitlines()
    if not lines or lines[0].split()[:1] != ["sl"]:
        raise ValueError(f"/proc/net/{table} has no header")
    v6 = table.endswith("6")
    sockets = []
    for line in lines[1:]:
        fields = line.split()
        if not fields:
            continue
        if (
            len(fields) < 10
            or not fields[0].endswith(":")
            or not _STATE.fullmatch(fields[3])
            or not _NUMBER.fullmatch(fields[9])
        ):
            raise ValueError(f"/proc/net/{table} has a line that cannot be read")
        local, local_port = _address(fields[1], v6)
        remote, remote_port = _address(fields[2], v6)
        state, inode = int(fields[3], 16), int(fields[9])
        sockets.append(Socket(table, local, local_port, remote, remote_port, state, inode))
    return sockets


def table_inodes(table: str, text: str) -> list[int]:
    """The socket inodes of /proc/net/`table`, one of OTHER_TABLES: the tenth field of a row, as
    in udp, or the ninth and last of packet's. Text that is not such a table raises ValueError,
    so that the watch fails closed."""
    if table not in OTHER_TABLES:
        raise ValueError(f"no such table: {table}")
    head, column = ("sk", 8) if table == "packet" else ("sl", 9)
    lines = text.splitlines()
    if not lines or lines[0].split()[:1] != [head]:
        raise ValueError(f"/proc/net/{table} has no header")
    inodes = []
    for line in lines[1:]:
        fields = line.split()
        if not fields:
            continue
        if (
            len(fields) <= column
            or not _NUMBER.fullmatch(fields[column])
            or (head == "sl" and not fields[0].endswith(":"))
        ):
            raise ValueError(f"/proc/net/{table} has a line that cannot be read")
        inodes.append(int(fields[column]))
    return inodes


def _v4(address: IPAddress) -> IPAddress:
    """An IPv4-mapped IPv6 address as the IPv4 address it maps; any other as it is."""
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _show(address: IPAddress, port: int) -> str:
    return f"[{address}]:{port}" if address.version == 6 else f"{address}:{port}"


def net_problems(sockets: Iterable[Socket], owners: Mapping[int, int]) -> list[str]:
    """What the watched sockets (`owners`: inode to PID) may not have.

    A TCP socket with no remote end listens, and may do so on 127.0.0.1 only (in tcp6 as
    ::ffff:127.0.0.1); one with a remote end must have it on loopback. A UDP socket may be bound
    to 127.0.0.1 only, and a connected one must have its remote end on loopback.
    """
    problems: list[str] = []
    for sock in sockets:
        pid = owners.get(sock.inode)
        if pid is None:
            continue
        local = _show(sock.local, sock.local_port)
        remote = _show(sock.remote, sock.remote_port)
        connected = not _v4(sock.remote).is_unspecified
        if sock.table in TCP_TABLES:
            if not connected:
                if _v4(sock.local) != LOOPBACK:
                    problems.append(f"process {pid} listens on {local}")
            elif not _v4(sock.remote).is_loopback:
                problems.append(f"process {pid} has a connection to {remote}")
        elif _v4(sock.local) != LOOPBACK:
            problems.append(f"process {pid} has a UDP socket on {local}")
        elif connected and not _v4(sock.remote).is_loopback:
            problems.append(f"process {pid} has a UDP connection to {remote}")
    return problems


class Held(NamedTuple):
    """A socket of the trees' as one fd showed it: the PID whose fd folder held it, its inode
    and its protocol's name."""

    pid: int
    inode: int
    protocol: str


def protocol_problems(held: Iterable[Held]) -> list[str]:
    """What the watched sockets may not be: of a protocol neither local-only (LOCAL_PROTOCOLS)
    nor of a table the watch reads (JUDGED_PROTOCOLS), such as AF_VSOCK's, which can reach the
    host, SCTP's or MPTCP's: no rule judges them."""
    return sorted(
        {
            f"process {sock.pid} has a socket of protocol {sock.protocol!r}"
            for sock in held
            if sock.protocol not in LOCAL_PROTOCOLS and sock.protocol not in JUDGED_PROTOCOLS
        }
    )


def listening(sockets: Iterable[Socket], owners: Mapping[int, int]) -> list[str]:
    """The addresses the watched TCP sockets listen on."""
    return sorted(
        {
            _show(sock.local, sock.local_port)
            for sock in sockets
            if sock.table in TCP_TABLES and sock.state == LISTEN and sock.inode in owners
        }
    )


def port_holders(sockets: Iterable[Socket], port: int) -> list[str]:
    """The live TCP sockets on local `port`: a TIME_WAIT row has no inode and holds nothing."""
    return sorted(
        {
            _show(sock.local, sock.local_port)
            for sock in sockets
            if sock.table in TCP_TABLES and sock.local_port == port and sock.inode != 0
        }
    )


def _own_listener(sock: Socket, inode: int) -> bool:
    return (
        sock.table == "tcp"
        and sock.inode == inode
        and sock.state == LISTEN
        and sock.local == LOOPBACK
    )


def _server_listener(sock: Socket, owners: Mapping[int, int]) -> bool:
    return (
        sock.table in TCP_TABLES
        and sock.inode in owners
        and sock.state == LISTEN
        and _v4(sock.local) == LOOPBACK
        and sock.local_port == PORT
    )


def _kib(line: str) -> int:
    fields = line.split()
    if len(fields) != 3 or fields[2] != "kB" or not _NUMBER.fullmatch(fields[1]):
        raise ValueError(f"cannot read {line[:60]!r}")
    return int(fields[1]) * 1024


def mem_available(meminfo: str) -> int:
    """MemAvailable from /proc/meminfo, in bytes."""
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            return _kib(line)
    raise ValueError("/proc/meminfo has no MemAvailable")


def status_bytes(status: str, key: str) -> int:
    """A Vm line of /proc/<pid>/status in bytes; 0 when there is none, as for a zombie."""
    for line in status.splitlines():
        if line.startswith(f"{key}:"):
            return _kib(line)
    return 0


# --- the tree and the watch ----------------------------------------------------------


class Tree:
    """The processes of one start: the root; every process in its session while the root is
    unreaped, so that the session's ID is still its own; every process whose parent is a
    member; and with `foster`, the PID of the launcher as their subreaper, each child of the
    launcher that `owner` gives this root (`owner` takes a PID and a start time, and names a
    root by both): an orphan it adopted, which a double fork may have taken out of the session.
    `owner` alone places a child of the launcher, so that each orphan has one tree. Each member
    started no earlier than the root, and than its parent where that is a member (so that a
    process whose PID was reused stays out). A member that is gone leaves the tree. Every member
    descends from the launcher, so it runs under the launcher's io_uring filter (deny_io_uring):
    the kernel copies the filter at each fork and clone, and execve keeps it. The watch reads
    each member's sockets from files it pins (Proc.pinned_socket).
    """

    def __init__(
        self,
        proc: Proc,
        root: int,
        start: int,
        *,
        foster: int | None = None,
        owner: Callable[[int, int], tuple[int, int] | None] | None = None,
    ) -> None:
        self.proc = proc
        self.root = root
        self.start = start
        self.foster = foster
        self.owner = owner
        self._members = {root: start}
        self._lock = threading.Lock()

    def members(self) -> dict[int, int]:
        """PID to start time, as the last refresh left them."""
        with self._lock:
            return dict(self._members)

    def refresh(self) -> dict[int, Stat]:
        """Read every process, drop the members that are gone and take in the new ones; return
        the members' stats. A process that vanishes while it is read is skipped; any other
        failure raises."""
        with self._lock:
            stats: dict[int, Stat] = {}
            for pid in self.proc.pids():
                try:
                    stats[pid] = parse_stat(self.proc.read(str(pid), "stat"))
                except (FileNotFoundError, ProcessLookupError):
                    continue
            # `owner` places each child of the launcher, kept or taken in; None for the rest.
            fostered = {pid: self._fostered(pid, stat) for pid, stat in stats.items()}
            members = {
                pid: start
                for pid, start in self._members.items()
                if pid in stats and stats[pid].start == start and fostered[pid] is not False
            }
            grew = True
            while grew:
                grew = False
                for pid, stat in stats.items():
                    if pid in members or stat.start < self.start:
                        continue
                    joins = fostered[pid]
                    if joins is None:
                        parent = members.get(stat.ppid)
                        by_parent = parent is not None and stat.start >= parent
                        in_session = self.root in members and stat.session == self.root
                        joins = by_parent or in_session
                    if joins:
                        members[pid] = stat.start
                        grew = True
            self._members = members
            return {pid: stats[pid] for pid in members}

    def _fostered(self, pid: int, stat: Stat) -> bool | None:
        """For a child of the launcher, as their subreaper: whether `owner` gives it this root.
        None for any other process, which its parent and session place."""
        if self.foster is None or self.owner is None or stat.ppid != self.foster:
            return None
        return self.owner(pid, stat.start) == (self.root, self.start)


class Look(NamedTuple):
    problems: list[str]
    listeners: list[str]


class Watch:
    """The distro watch over `trees`: a look reads their processes, the sockets in the fd
    folders of each one's tasks (a thread may have a file table of its own), each socket's
    inode and protocol from the file its fd held when the watch pinned it (Proc.pinned_socket),
    and /proc/net's tables, TABLES and OTHER_TABLES, which hold every distro's sockets, so only
    the trees' inodes count. Not seen: a socket that lives between two looks, one in flight in
    an SCM_RIGHTS message, and one held by a ring made outside the trees and passed in, whose
    submissions need no syscall under SQPOLL; the trees can make no ring of their own
    (deny_io_uring).

    Whatever net_problems finds trips the watch, as does any of the trees' sockets in
    OTHER_TABLES or of a protocol that protocol_problems finds no rule for, and so does a look
    that fails: any read or parse error, but for a process, a thread or an fd that goes while
    it is read, an fd that another file takes over, or a table the kernel lacks.
    Every look must also find the launcher's own listener (`own`, its inode) on 127.0.0.1 in
    /proc/net/tcp, and, once server_listening is set, a listener of the trees on
    127.0.0.1:PORT, unless the server has exited: that ends the launcher by itself, with its
    own reason (Launcher._exited).
    """

    def __init__(self, proc: Proc, own: int) -> None:
        self.proc = proc
        self.own = own
        self.trees: tuple[Tree, ...] = ()
        self.server_listening = False
        self._polls = 0
        self._problems: list[str] = []
        self._lock = threading.Lock()

    def report(self) -> tuple[int, list[str]]:
        """The looks so far, and every problem they found, each once."""
        with self._lock:
            return self._polls, list(self._problems)

    def look(self) -> Look:
        """One look, in the caller's thread."""
        with self._lock:
            try:
                members: dict[int, Stat] = {}
                for tree in self.trees:
                    members.update(tree.refresh())
                held = self._held(members)
                owners = {sock.inode: sock.pid for sock in held}
                sockets = [
                    sock
                    for table in TABLES
                    for sock in parse_table(table, self.proc.read("net", table))
                ]
                found = (
                    net_problems(sockets, owners)
                    + self._other_sockets(owners)
                    + protocol_problems(held)
                )
                if not any(_own_listener(sock, self.own) for sock in sockets):
                    found.append(
                        "the network watch could not look: /proc/net/tcp does not show its socket"
                    )
                if (
                    self.server_listening
                    and not any(_server_listener(sock, owners) for sock in sockets)
                    and not self._server_gone(members)
                ):
                    found.append(f"the server's processes do not listen on {HOST}:{PORT}")
                listeners = listening(sockets, owners)
            except Exception as err:
                # A look that fails trips the watch: it fails closed.
                failed = f"{type(err).__name__}: {first_line(err)}"
                found = [f"the network watch could not look: {failed}"]
                listeners = []
            self._polls += 1
            for problem in found:
                if problem not in self._problems:
                    self._problems.append(problem)
            return Look(found, listeners)

    def _server_gone(self, members: Mapping[int, Stat]) -> bool:
        """True when the server, the root of the last tree, has exited or is exiting, by stats
        read after the tables: each of its threads lets its memory go before its files, so once
        its exit has closed its listener, _task_gone sees them all gone. A server that closed
        its listener and runs on, in any thread, is not gone."""
        root = self.trees[-1].root
        if root not in members:
            return True
        try:
            tasks = self.proc.tasks(root)
        except (FileNotFoundError, ProcessLookupError):
            return True
        return all(self._task_gone(root, task, members[root]) for task in tasks)

    def _other_sockets(self, owners: Mapping[int, int]) -> list[str]:
        """A problem for each of the trees' sockets in OTHER_TABLES."""
        found: list[str] = []
        for table in OTHER_TABLES:
            try:
                text = self.proc.read("net", table)
            except FileNotFoundError:
                continue  # a protocol this kernel lacks: no socket of it
            found += [
                f"process {owners[inode]} has a socket in /proc/net/{table}"
                for inode in table_inodes(table, text)
                if inode in owners
            ]
        return found

    def _held(self, members: Mapping[int, Stat]) -> list[Held]:
        """The members' sockets, one for each fd that showed one, so that no fd's reading hides
        another's; from the fd folders of their tasks: a thread may have a file table of its own
        (unshare(CLONE_FILES)), and the threads of a process whose first thread exited hold its
        files."""
        held: list[Held] = []
        for pid, stat in members.items():
            if _exited(stat):
                continue
            try:
                tasks = self.proc.tasks(pid)
            except (FileNotFoundError, ProcessLookupError):
                continue  # exited since its stat was read
            for task in tasks:
                held += self._sockets(pid, task, stat)
        return held

    def _sockets(self, pid: int, task: int, stat: Stat) -> list[Held]:
        """The sockets among the fds of one task of `pid`; none for a task that exits while read.
        Each fd whose link names a socket is pinned (Proc.pinned_socket), and the socket kept is
        the pinned one, by its own inode and protocol, even when the fd held another socket as
        its link was read. An fd that is closed or holds a file that is no socket by the pin, or
        whose task or process goes, is skipped; any other error raises."""
        try:
            fds = self.proc.fds(pid, task)
        except OSError:
            if self._task_gone(pid, task, stat):
                return []
            raise
        found: list[Held] = []
        for fd in fds:
            try:
                target = self.proc.link(pid, task, fd)
            except FileNotFoundError:
                continue  # closed since the folder was read
            except OSError:
                if self._task_gone(pid, task, stat):
                    break
                raise
            if _SOCKET.fullmatch(target) is None:
                continue
            try:
                pinned = self.proc.pinned_socket(pid, task, fd)
            except (FileNotFoundError, ProcessLookupError):
                continue  # the fd, its task or its process gone since the link was read
            except OSError:
                # As for a link: denied once an exiting process's fd folder is root's.
                if self._task_gone(pid, task, stat):
                    break
                raise
            if pinned is not None:
                inode, protocol = pinned
                found.append(Held(pid, inode, protocol))
        return found

    def _task_gone(self, pid: int, task: int, stat: Stat) -> bool:
        """_gone for the process's own task; for another, true when `pid` names another process
        since `stat` was read, or the task has exited or let its memory go."""
        if task == pid:
            return self._gone(pid, stat)
        try:
            first = parse_stat(self.proc.read(str(pid), "stat"))
            now = parse_stat(self.proc.read(str(pid), "task", str(task), "stat"))
        except (FileNotFoundError, ProcessLookupError):
            return True
        return first.start != stat.start or now.state in DEAD or now.vsize == 0

    def _gone(self, pid: int, stat: Stat) -> bool:
        """True when `pid` has exited, or names another process, since `stat` was read; or is
        exiting: once it has let its memory go, the kernel gives its fd folder to root, while
        its stat still says it runs."""
        try:
            now = parse_stat(self.proc.read(str(pid), "stat"))
        except (FileNotFoundError, ProcessLookupError):
            return True
        return now.start != stat.start or now.state in DEAD or now.vsize == 0


# --- processes -----------------------------------------------------------------------


def _wait_unreaped(pid: int) -> None:
    """Wait until child `pid` exits, leaving it unreaped: until it is reaped, its PID and its
    process group's ID stay its own."""
    if sys.platform != "linux":
        raise OSError(LINUX_ONLY)
    with contextlib.suppress(ChildProcessError):
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)


def _signal_group(pgid: int, sig: int) -> None:
    if sys.platform != "linux":
        raise OSError(LINUX_ONLY)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, sig)


def _signal_process(proc: Proc, pid: int, start: int, sig: int) -> None:
    """Signal `pid` through a pidfd opened before its start time is checked again: the signal
    reaches the process that start time names, or none."""
    if sys.platform != "linux":
        raise OSError(LINUX_ONLY)
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            if parse_stat(proc.read(str(pid), "stat")).start == start:
                signal.pidfd_send_signal(fd, sig)
    finally:
        os.close(fd)


def _kill_unreaped(popen: subprocess.Popen[bytes]) -> None:
    """SIGKILL a child's group and reap the child, before any thread waits for it."""
    if sys.platform != "linux":
        raise OSError(LINUX_ONLY)
    _signal_group(popen.pid, signal.SIGKILL)
    popen.wait()


def _reap(proc: Proc, pid: int, start: int) -> None:
    """Reap `pid` if it is a child of the launcher that has exited and started at `start`; leave
    any other alone. An exited child keeps its PID until it is reaped, so the check holds."""
    if sys.platform != "linux":
        raise OSError(LINUX_ONLY)
    with contextlib.suppress(ChildProcessError, FileNotFoundError, ProcessLookupError, ValueError):
        if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
            return  # still running
        if parse_stat(proc.read(str(pid), "stat")).start == start:
            os.waitpid(pid, os.WNOHANG)


def _libc() -> ctypes.CDLL:
    """The C library, keeping each call's errno, with the result types of prctl and syscall
    set: both are variadic, so each caller passes every argument as an explicit CArg."""
    if sys.platform != "linux":
        raise OSError(LINUX_ONLY)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.restype = ctypes.c_int
    libc.syscall.restype = ctypes.c_long
    return libc


def _prctl(option: int, value: int, name: str) -> None:
    """prctl(option, value, 0, 0, 0); OSError naming the option (`name`) when it fails."""
    zero = ctypes.c_ulong(0)
    if _libc().prctl(ctypes.c_long(option), ctypes.c_ulong(value), zero, zero, zero) != 0:
        number = ctypes.get_errno()
        raise OSError(number, f"prctl({name}) failed: {os.strerror(number)}")


def _syscall(number: int, *args: CArg) -> tuple[int, int]:
    """syscall(number, *args): its result, and the errno it left when that is -1, else 0."""
    libc = _libc()
    ctypes.set_errno(0)
    result = int(libc.syscall(ctypes.c_long(number), *args))
    return result, ctypes.get_errno() if result == -1 else 0


def become_subreaper() -> None:
    """Make the launcher the subreaper of what it starts: an orphan among their descendants,
    a double fork's grandchild among them, becomes its child, not init's, for the trees to keep
    (Tree's foster) and for the launcher to reap."""
    _prctl(PR_SET_CHILD_SUBREAPER, 1, "PR_SET_CHILD_SUBREAPER")


class Instruction(NamedTuple):
    """One classic BPF instruction, as struct sock_filter holds it (linux/filter.h): a jump
    skips jt instructions when its test holds and jf when it fails."""

    code: int
    jt: int
    jf: int
    k: int


LOAD = BPF_LD | BPF_W | BPF_ABS
JUMP_IF_EQUAL = BPF_JMP | BPF_JEQ | BPF_K
JUMP_IF_SET = BPF_JMP | BPF_JSET | BPF_K
RETURN = BPF_RET | BPF_K
# struct seccomp_data (linux/seccomp.h): the call's number at offset 0, its arch at offset 4.
NR_OFFSET, ARCH_OFFSET = 0, 4

# deny_io_uring's filter: io_uring's three calls, of x86_64 or of i386, and every x32 call fail
# with ENOSYS; every other call of the two runs; a call of any other arch kills the process.
FILTER = (
    Instruction(LOAD, 0, 0, ARCH_OFFSET),  # 0
    Instruction(JUMP_IF_EQUAL, 3, 0, AUDIT_ARCH_I386),  # 1: i386 to 5
    Instruction(JUMP_IF_EQUAL, 0, 8, AUDIT_ARCH_X86_64),  # 2: any other arch to 11
    Instruction(LOAD, 0, 0, NR_OFFSET),  # 3
    Instruction(JUMP_IF_SET, 5, 1, X32_SYSCALL_BIT),  # 4: x32 to 10, the rest to 6
    Instruction(LOAD, 0, 0, NR_OFFSET),  # 5
    Instruction(JUMP_IF_EQUAL, 3, 0, NR_IO_URING_SETUP),  # 6-8: io_uring to 10
    Instruction(JUMP_IF_EQUAL, 2, 0, NR_IO_URING_ENTER),
    Instruction(JUMP_IF_EQUAL, 1, 0, NR_IO_URING_REGISTER),
    Instruction(RETURN, 0, 0, SECCOMP_RET_ALLOW),  # 9
    Instruction(RETURN, 0, 0, SECCOMP_RET_ERRNO | ENOSYS),  # 10
    Instruction(RETURN, 0, 0, SECCOMP_RET_KILL_PROCESS),  # 11
)


def pack_filter(program: Iterable[Instruction]) -> bytes:
    """`program` as the kernel reads it: an array of struct sock_filter, 8 bytes each, in this
    machine's byte order."""
    return b"".join(struct.pack("=HBBI", *instruction) for instruction in program)


class SockFprog(ctypes.Structure):
    """struct sock_fprog (linux/filter.h): a program's length in instructions, and its address."""

    _fields_ = (("len", ctypes.c_ushort), ("filter", ctypes.c_void_p))


def deny_io_uring() -> None:
    """Deny io_uring to the launcher and to all it starts: set no_new_privs, then install FILTER
    on every thread of the launcher at once (SECCOMP_FILTER_FLAG_TSYNC). The kernel does that
    under the lock clone takes to add a thread, so no thread starts between a check and the
    install; a thread that cannot take the filter fails the call, and then no thread has it.
    The kernel copies the filter and no_new_privs to each process and thread a task starts
    (kernel/fork.c, copy_seccomp), execve keeps both, and nothing lifts either: filters only
    stack, and the lowest answer wins (kernel/seccomp.c). OSError for a step that fails, and in
    anything but a 64-bit Python on x86_64, whose call numbers FILTER and the seccomp call use."""
    machine, bits = platform.machine(), struct.calcsize("P") * 8
    if machine != "x86_64" or bits != 64:
        raise OSError(f"the io_uring filter needs a 64-bit Python on x86_64: {bits}-bit, {machine}")
    _prctl(PR_SET_NO_NEW_PRIVS, 1, "PR_SET_NO_NEW_PRIVS")
    program = pack_filter(FILTER)
    buffer = ctypes.create_string_buffer(program, len(program))
    fprog = SockFprog(len(FILTER), ctypes.addressof(buffer))
    result, number = _syscall(
        NR_SECCOMP,
        ctypes.c_ulong(SECCOMP_SET_MODE_FILTER),
        ctypes.c_ulong(SECCOMP_FILTER_FLAG_TSYNC),
        ctypes.c_void_p(ctypes.addressof(fprog)),
    )
    if result == -1:
        raise OSError(number, f"seccomp(SECCOMP_SET_MODE_FILTER) failed: {os.strerror(number)}")
    if result != 0:
        # With TSYNC, the ID of a thread that cannot take the filter.
        raise OSError(f"seccomp(SECCOMP_SET_MODE_FILTER) failed: thread {result} cannot take it")


def status_field(status: str, key: str) -> str | None:
    """A field of /proc/<pid>/status, its value alone; None when there is none."""
    for line in status.splitlines():
        if line.startswith(f"{key}:"):
            return line[len(key) + 1 :].strip()
    return None


def prove_filter(proc: Proc) -> None:
    """The filter's self-test, right after deny_io_uring: every task of the launcher shows
    NoNewPrivs 1 and Seccomp 2 (SECCOMP_MODE_FILTER) in its status; io_uring_setup(0, NULL),
    io_uring_enter(-1, 0, 0, 0, NULL, 0) and io_uring_register(-1, 0, NULL, 0), each made so
    that it would fail before doing anything without the filter, fail with ENOSYS; and getpid
    still answers. OSError for what does not hold."""
    pid = os.getpid()
    for task in proc.tasks(pid):
        status = proc.read(str(pid), "task", str(task), "status")
        for key, value in (("NoNewPrivs", "1"), ("Seccomp", str(SECCOMP_MODE_FILTER))):
            if status_field(status, key) != value:
                raise OSError(f"task {task} of the launcher does not show {key} {value}")
    unsigned, signed, null = ctypes.c_ulong, ctypes.c_long, ctypes.c_void_p(None)
    calls: tuple[tuple[str, int, tuple[CArg, ...]], ...] = (
        ("io_uring_setup", NR_IO_URING_SETUP, (unsigned(0), null)),
        (
            "io_uring_enter",
            NR_IO_URING_ENTER,
            (signed(-1), unsigned(0), unsigned(0), unsigned(0), null, unsigned(0)),
        ),
        ("io_uring_register", NR_IO_URING_REGISTER, (signed(-1), unsigned(0), null, unsigned(0))),
    )
    for name, number, args in calls:
        result, error = _syscall(number, *args)
        if (result, error) != (-1, ENOSYS):
            answer = f"errno {error}" if result == -1 else f"result {result}"
            raise OSError(f"{name} answers {answer}, not the filter's ENOSYS ({ENOSYS})")
    result = _syscall(NR_GETPID)[0]
    if result != pid:
        raise OSError(f"getpid answers {result} under the filter, not {pid}")


class OwnSocket(NamedTuple):
    """A socket of the start's self-test: what it is, and the protocols it may read as."""

    what: str
    sock: socket.socket
    allowed: frozenset[str]


def own_sockets() -> list[OwnSocket]:
    """The self-test's sockets: a socketpair of each type, TCP and UDP sockets bound to
    127.0.0.1 and a NETLINK_ROUTE socket. When one cannot be opened, those open are closed."""
    if sys.platform != "linux":
        raise OSError(LINUX_ONLY)
    opened: list[OwnSocket] = []
    try:
        for kind, name in ((socket.SOCK_STREAM, "stream"), (socket.SOCK_DGRAM, "datagram")):
            for end in socket.socketpair(socket.AF_UNIX, kind):
                opened.append(
                    OwnSocket(f"an AF_UNIX {name} socketpair's end", end, LOCAL_PROTOCOLS)
                )
        for kind, name in ((socket.SOCK_STREAM, "TCP"), (socket.SOCK_DGRAM, "UDP")):
            sock = socket.socket(socket.AF_INET, kind)
            opened.append(OwnSocket(f"a {name} socket on {HOST}", sock, JUDGED_PROTOCOLS))
            sock.bind((HOST, 0))
        netlink = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, socket.NETLINK_ROUTE)
        opened.append(OwnSocket("a NETLINK_ROUTE socket", netlink, LOCAL_PROTOCOLS))
    except BaseException:
        for own in opened:
            own.sock.close()
        raise
    return opened


def check_protocols(proc: Proc, sockets: Iterable[OwnSocket]) -> None:
    """Read each socket as the watch reads the trees' (Proc.pinned_socket), through the
    launcher's own /proc/<pid>/task/<tid>/fd folder. OSError for one that cannot be read, that
    does not read as a socket, that reads as an inode other than its own, or whose protocol is
    outside its class."""
    pid, task = os.getpid(), threading.get_native_id()
    for own in sockets:
        fd = own.sock.fileno()
        try:
            pinned = proc.pinned_socket(pid, task, str(fd))
        except OSError as exc:
            raise OSError(f"the watch cannot read the protocol of {own.what}: {exc}") from exc
        if pinned is None:
            raise OSError(f"the watch does not read {own.what} as a socket")
        inode, protocol = pinned
        own_inode = os.fstat(fd).st_ino
        if inode != own_inode:
            raise OSError(f"the watch reads {own.what} as inode {inode}, not its own {own_inode}")
        if protocol not in own.allowed:
            raise OSError(f"the watch reads {own.what} as {protocol!r}, outside its class")


def prove_protocols(proc: Proc) -> None:
    """The start's self-test, before any server starts: check_protocols on own_sockets, which
    are closed after, whatever it finds."""
    sockets = own_sockets()
    try:
        check_protocols(proc, sockets)
    finally:
        for own in sockets:
            own.sock.close()


class Group:
    """A process the launcher started in a session of its own, and the tree found under it.

    Only the thread it starts reaps the process, once it has exited; until then the group is
    signalled through its ID, which cannot yet name another group. Each member is signalled
    on its own as well, through _signal_process.
    """

    def __init__(
        self,
        popen: subprocess.Popen[bytes],
        tree: Tree,
        on_exit: Callable[[], None] | None = None,
    ) -> None:
        self.popen = popen
        self.tree = tree
        self.code: int | None = None
        self.exited = threading.Event()
        self._on_exit = on_exit
        self._lock = threading.Lock()
        name = f"seamcheck-wait-{popen.pid}"
        threading.Thread(target=self._wait, name=name, daemon=True).start()

    def _wait(self) -> None:
        _wait_unreaped(self.popen.pid)
        with self._lock:
            self.code = self.popen.wait()
        self.exited.set()
        if self._on_exit is not None:
            self._on_exit()

    def _to_group(self, sig: int) -> None:
        with self._lock, contextlib.suppress(OSError):
            if self.code is None:
                _signal_group(self.popen.pid, sig)

    def _to_member(self, pid: int, start: int, sig: int) -> None:
        with contextlib.suppress(OSError, ValueError):
            _signal_process(self.tree.proc, pid, start, sig)

    def kill(self) -> None:
        """SIGKILL the group and every member, at once."""
        if sys.platform != "linux":
            raise OSError(LINUX_ONLY)
        self._to_group(signal.SIGKILL)
        for pid, start in self.tree.members().items():
            self._to_member(pid, start, signal.SIGKILL)

    def running(self) -> dict[int, int]:
        """The members still running, PID to start time; a zombie counts as gone unless other
        threads of it run. When the processes cannot be read, every member counts as running."""
        try:
            stats = self.tree.refresh()
        except Exception:
            return self.tree.members()
        return {pid: stat.start for pid, stat in stats.items() if not _exited(stat)}

    def _until_gone(self, sig: int, timeout: float, hurry: threading.Event | None) -> list[int]:
        """Send `sig` to the group, and to each running member once, until none runs, `timeout`
        seconds have passed or `hurry` is set; return the members still running."""
        deadline = time.monotonic() + timeout
        self._to_group(sig)
        sent: set[int] = set()
        while True:
            running = self.running()
            for pid, start in running.items():
                if pid not in sent:
                    self._to_member(pid, start, sig)
                    sent.add(pid)
            hurried = hurry is not None and hurry.is_set()
            if not running or hurried or time.monotonic() >= deadline:
                return sorted(running)
            time.sleep(STOP_STEP)

    def stop(self, grace: float, hurry: threading.Event) -> list[int]:
        """SIGTERM, then SIGKILL once `grace` seconds have passed or `hurry` is set, at once if
        it is already. Returns the PIDs still running KILL_TIMEOUT seconds after SIGKILL."""
        if sys.platform != "linux":
            raise OSError(LINUX_ONLY)
        if not hurry.is_set() and not self._until_gone(signal.SIGTERM, grace, hurry):
            self.exited.wait(KILL_TIMEOUT)
            return []
        left = self._until_gone(signal.SIGKILL, KILL_TIMEOUT, None)
        self.exited.wait(KILL_TIMEOUT)
        return left


def _healthy() -> bool:
    """True when 127.0.0.1:PORT answers GET /health with 200."""
    connection = http.client.HTTPConnection(HOST, PORT, timeout=2.0)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def _read_text(path: str) -> str:
    with open(path, "rb") as fh:
        return fh.read().decode("utf-8", errors="replace")


# --- the launcher --------------------------------------------------------------------


class Unreadable(NamedTuple):
    """A request line that is not JSON, queued so that its error goes out in turn."""

    message: str


class Launcher:
    """One run of the protocol over `stdin` and `stdout`: run() answers requests until the end,
    stops whatever was started and sends the end line."""

    def __init__(
        self,
        stdin: IO[bytes],
        stdout: IO[bytes],
        *,
        proc: Proc | None = None,
        heartbeat: float = HEARTBEAT_TIMEOUT,
        grace: float = STOP_GRACE,
        interval: float = POLL_INTERVAL,
        memory_interval: float = MEMORY_INTERVAL,
        ready_timeout: float = READY_TIMEOUT,
    ) -> None:
        self.proc = proc if proc is not None else Proc()
        self.heartbeat = heartbeat
        self.grace = grace
        self.interval = interval
        self.memory_interval = memory_interval
        self.ready_timeout = ready_timeout
        self._stdin = stdin
        self._stdout = stdout
        self._requests: queue.Queue[Any] = queue.Queue()
        self._state = threading.Lock()
        self._why: str | None = None
        self._signalled = False
        self._stopping = False
        self._last_ping = time.monotonic()
        self._out = threading.Lock()
        self._broken = False
        # Set when the end begins: waits return early, background loops stop.
        self._wake = threading.Event()
        # Set when the watch trips: every stop goes straight to SIGKILL.
        self._hurry = threading.Event()
        self._watch_stop = threading.Event()
        self._log = threading.Lock()
        self._early: list[str] = []
        self._streaming = False
        self._run: str | None = None
        self._venv: str | None = None
        self._own: socket.socket | None = None
        self._watch: Watch | None = None
        self._watcher: threading.Thread | None = None
        self._groups: list[Group] = []
        self._server: Group | None = None
        self._pump: threading.Thread | None = None
        # The processes the launcher started, the roots, PID to start time: each orphan is the
        # tree's of one of them (_owner). _spawning is held while one starts, so that no tree
        # takes in a new root as an orphan.
        self._roots: dict[int, int] = {}
        self._spawning = threading.Lock()

    def ops(self) -> dict[str, Op]:
        return {"hello": self.hello, "files": self.files, "facts": self.facts, "start": self.start}

    def on_signal(self, signum: int, frame: types.FrameType | None) -> None:
        """A signal handler: the main loop ends the launcher at its next turn."""
        self._signalled = True

    def run(self) -> int:
        """Answer requests until the end; return 0 when it ended on stop or on the end of stdin,
        with nothing found and nothing left running, and 1 otherwise."""
        self._last_ping = time.monotonic()
        threading.Thread(target=self._read, name="seamcheck-read", daemon=True).start()
        threading.Thread(target=self._beat, name="seamcheck-heartbeat", daemon=True).start()
        try:
            while not self._ending():
                try:
                    request = self._requests.get(timeout=WAIT_STEP)
                except queue.Empty:
                    continue
                if request is not None and not self._ending():
                    self._handle(request)
        except Exception as exc:
            traceback.print_exception(exc)  # to stderr, for whoever reads the lab's log
            self._end("error")
        if self._signalled:
            self._end("signal")
        return self._finish()

    def _ending(self) -> bool:
        return self._why is not None or self._signalled

    def _end(self, why: str) -> None:
        """Begin the end, for the first reason given."""
        with self._state:
            if self._why is None:
                self._why = why
        self._wake.set()
        self._requests.put(None)

    def _send(self, message: Mapping[str, Any]) -> None:
        line = json.dumps(message, ensure_ascii=True).encode("ascii") + b"\n"
        with self._out:
            if not self._broken:
                try:
                    self._stdout.write(line)
                    self._stdout.flush()
                except (OSError, ValueError):
                    self._broken = True
            broken = self._broken
        if broken:
            self._end("eof")

    def _read(self) -> None:
        """Read requests as they come: ping and stop at once, the rest for the main loop."""
        with contextlib.suppress(OSError, ValueError):
            for raw in iter(self._stdin.readline, b""):
                if not raw.strip():
                    continue
                try:
                    request = json.loads(raw.decode("utf-8"))
                except ValueError as exc:  # UnicodeDecodeError included
                    self._requests.put(Unreadable(f"a request line is not JSON: {first_line(exc)}"))
                    continue
                op = request.get("op") if isinstance(request, dict) else None
                if op == "ping":
                    self._last_ping = time.monotonic()
                elif op == "stop":
                    self._end("stop")
                else:
                    self._requests.put(request)
        self._end("eof")

    def _beat(self) -> None:
        step = min(WAIT_STEP, self.heartbeat / 4)
        while not self._wake.wait(step):
            if time.monotonic() - self._last_ping > self.heartbeat:
                self._end("heartbeat")
                return

    def _handle(self, request: Any) -> None:
        if isinstance(request, Unreadable):
            self._send({"id": None, "error": request.message})
            return
        if not isinstance(request, dict):
            self._send({"id": None, "error": "a request must be a JSON object"})
            return
        request_id = request.get("id")
        if not _is_id(request_id):
            self._send({"id": None, "error": "a request needs an integer id"})
            return
        op = request.get("op")
        handler = self.ops().get(op) if isinstance(op, str) else None
        if handler is None:
            self._send({"id": request_id, "error": f"unknown op {op!r}"})
            return
        try:
            result = handler(request)
        except BadRequest as exc:
            self._send({"id": request_id, "error": f"bad {op} request: {first_line(exc)}"})
        except LauncherError as exc:
            self._send({"id": request_id, "error": first_line(exc)})
        except Exception as exc:
            self._send({"id": request_id, "error": f"{type(exc).__name__}: {first_line(exc)}"})
        else:
            if result is not None:
                self._send({"id": request_id, "ok": result})

    def _hello_done(self) -> tuple[str, str, Watch]:
        if self._run is None or self._venv is None or self._watch is None:
            raise BadRequest("hello must come first")
        return self._run, self._venv, self._watch

    def hello(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._run is not None:
            raise BadRequest("hello came twice")
        venv = _absolute(request, "venv")
        run_root = _absolute(request, "run_root")
        run_id = argument(request, "run_id", str)
        if not _RUN_ID.fullmatch(run_id):
            raise BadRequest("run_id must be a name of letters, digits, '.', '_' and '-'")
        run = posixpath.join(run_root, run_id)
        os.makedirs(run_root, mode=0o700, exist_ok=True)
        os.mkdir(run, 0o700)
        for folder in sorted({*RUN_FOLDERS.values(), SNAPSHOT}):
            os.mkdir(posixpath.join(run, folder), 0o700)
        # vLLM sends no usage stats while this file is in VLLM_CONFIG_ROOT.
        with open(posixpath.join(run, RUN_FOLDERS["VLLM_CONFIG_ROOT"], "do_not_track"), "xb"):
            pass
        own = socket.create_server((HOST, 0))
        watch = Watch(self.proc, os.fstat(own.fileno()).st_ino)
        self._own, self._watch = own, watch
        self._run, self._venv = run, venv
        self._watcher = threading.Thread(
            target=self._look, args=(watch,), name="seamcheck-watch", daemon=True
        )
        self._watcher.start()
        return {"run": run, "python": platform.python_version(), "pid": os.getpid()}

    def files(self, request: dict[str, Any]) -> dict[str, Any]:
        run, _, _ = self._hello_done()
        if self._server is not None:
            raise BadRequest("files come before start")
        files = argument(request, "files", dict)
        decoded: dict[str, bytes] = {}
        for name, text in files.items():
            if name not in SNAPSHOT_FILES and name != FACTS_SCRIPT:
                raise BadRequest(f"{name!r} is not a file the server may get")
            if not isinstance(text, str):
                raise BadRequest(f"{name} must be base64 text")
            try:
                decoded[name] = base64.b64decode(text, validate=True)
            except ValueError as exc:
                raise BadRequest(f"{name} is not base64") from exc
        hashes: dict[str, str] = {}
        for name, data in sorted(decoded.items()):
            folder = run if name == FACTS_SCRIPT else posixpath.join(run, SNAPSHOT)
            path = posixpath.join(folder, name)
            with open(path, "xb") as fh:
                fh.write(data)
            hashes[name] = file_sha256(path)
        return {"sha256": hashes}

    def facts(self, request: dict[str, Any]) -> dict[str, Any]:
        run, venv, watch = self._hello_done()
        if self._server is not None:
            raise BadRequest("facts come before start")
        if not os.path.isfile(posixpath.join(run, FACTS_SCRIPT)):
            raise BadRequest(f"send {FACTS_SCRIPT} with files first")
        answer, log = posixpath.join(run, "facts.json"), posixpath.join(run, "facts.log")
        if os.path.exists(answer):
            raise BadRequest("facts came twice")
        with open(answer, "xb") as out, open(log, "xb") as err:
            group = self._spawn(facts_args(venv, run), self._env(venv, run), out, err)
        self._groups.append(group)
        watch.trees = tuple(g.tree for g in self._groups)
        try:
            deadline = time.monotonic() + FACTS_TIMEOUT
            while not group.exited.wait(WAIT_STEP):
                if self._ending():
                    break
                if time.monotonic() >= deadline:
                    raise LauncherError(
                        f"the facts script did not end within {FACTS_TIMEOUT:.0f} s"
                    )
        finally:
            left = group.stop(0.0, self._hurry)
        if self._ending():
            raise LauncherError("the facts script was stopped: the launcher is ending")
        if left:
            raise LauncherError(f"the facts script left processes running: {left}")
        lines = _read_text(log).splitlines()
        if group.code != 0:
            last = lines[-1] if lines else "no output"
            raise LauncherError(f"the facts script exited with code {group.code}: {last}")
        try:
            facts = json.loads(_read_text(answer))
        except ValueError as exc:
            raise LauncherError(
                f"the facts script's answer is not JSON: {first_line(exc)}"
            ) from exc
        if not isinstance(facts, dict):
            raise LauncherError("the facts script's answer is not an object")
        return {"facts": facts, "log": lines}

    def start(self, request: dict[str, Any]) -> None:
        run, venv, watch = self._hello_done()
        if self._server is not None:
            raise BadRequest("start came twice")
        mode = argument(request, "mode", str)
        if mode not in MODES:
            raise BadRequest(f"mode must be one of {', '.join(MODES)}")
        floor = argument(request, "min_available", int)
        if floor < 0:
            raise BadRequest("min_available must not be negative")
        # The trees stay apart only while no process of the facts script outlives the server's
        # start: _owner gives the server's tree every orphan younger than the server.
        left = sorted(pid for group in self._groups for pid in group.running())
        if left:
            raise LauncherError(f"the facts script's processes still run: {left}")
        available = mem_available(self.proc.read("meminfo"))
        if available < floor:
            raise LauncherError(f"the VM has {available} bytes available, below {floor}")
        tables = [s for t in TCP_TABLES for s in parse_table(t, self.proc.read("net", t))]
        holders = port_holders(tables, PORT)
        if holders:
            raise LauncherError(f"port {PORT} is busy in the distro: {', '.join(holders)}")
        args = server_args(venv, run, mode)
        env = self._env(venv, run)
        group = self._spawn(args, env, subprocess.PIPE, subprocess.STDOUT, self._exited)
        self._server = group
        self._groups.append(group)
        watch.trees = tuple(g.tree for g in self._groups)
        if group.popen.stdout is not None:
            self._pump = threading.Thread(
                target=self._pump_log, args=(group.popen.stdout,), name="seamcheck-log", daemon=True
            )
            self._pump.start()
        try:
            self._wait_ready(group)
            watch.server_listening = True
            look = watch.look()
            if look.problems:
                self._trip()
                raise LauncherError(
                    "the network watch tripped at ready: " + "; ".join(look.problems)
                )
            if f"{HOST}:{PORT}" not in look.listeners:
                # A look reports no problem for a server that is gone (Watch._server_gone).
                group.exited.wait(KILL_TIMEOUT)
                self._check_up(group)
                raise LauncherError(f"the server does not listen on {HOST}:{PORT} at ready")
        except LauncherError:
            self._release_log()
            raise
        ready: dict[str, Any] = {
            "pid": group.popen.pid,
            "args": args,
            "env": env,
            "listeners": look.listeners,
        }
        with self._log:
            # The reply goes out before any line the server writes after it.
            ready["log"], self._early = self._early, []
            self._streaming = True
            self._send({"id": request["id"], "ok": ready})
        threading.Thread(
            target=self._report_memory, args=(group,), name="seamcheck-memory", daemon=True
        ).start()

    def _env(self, venv: str, run: str) -> dict[str, str]:
        return server_env(venv, run, iomp=os.path.isfile(posixpath.join(venv, "lib", IOMP)))

    def _spawn(
        self,
        args: list[str],
        env: dict[str, str],
        stdout: int | IO[bytes],
        stderr: int | IO[bytes],
        on_exit: Callable[[], None] | None = None,
    ) -> Group:
        """Start `args` in a session of its own, in the run folder, and hold it as a Group."""
        with self._spawning:
            popen = subprocess.Popen(  # noqa: S603 - a fixed argv: a request names a mode, never a flag
                args,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                env=env,
                cwd=self._run,
                start_new_session=True,
            )
            try:
                start = parse_stat(self.proc.read(str(popen.pid), "stat")).start
            except Exception:
                _kill_unreaped(popen)
                raise
            self._roots[popen.pid] = start
        tree = Tree(self.proc, popen.pid, start, foster=os.getpid(), owner=self._owner)
        return Group(popen, tree, on_exit)

    def _is_root(self, pid: int, start: int) -> bool:
        """True for a process the launcher started itself; waits while one starts."""
        with self._spawning:
            return self._roots.get(pid) == start

    def _owner(self, pid: int, start: int) -> tuple[int, int] | None:
        """The root a child of the launcher belongs to, by PID and start time: a root to itself,
        an orphan to the root registered most recently at or before the orphan's start, and an
        orphan older than every root to none. Waits while a root starts."""
        with self._spawning:
            if self._roots.get(pid) == start:
                return pid, start
            owner: tuple[int, int] | None = None
            for root, root_start in self._roots.items():
                if root_start <= start and (owner is None or root_start >= owner[1]):
                    owner = root, root_start
            return owner

    def _reap_adopted(self) -> None:
        """Reap the orphans the trees adopted that have exited, each by its PID and start time;
        a root is its group's to reap."""
        for group in list(self._groups):
            for pid, start in group.tree.members().items():
                if not self._is_root(pid, start):
                    _reap(self.proc, pid, start)

    def _wait_ready(self, group: Group) -> None:
        """Wait for /health to answer 200, then SETTLE seconds for the pump."""
        deadline = time.monotonic() + self.ready_timeout
        while not _healthy():
            self._check_up(group)
            if time.monotonic() >= deadline:
                raise LauncherError(f"/health did not answer 200 within {self.ready_timeout:.0f} s")
            self._wake.wait(WAIT_STEP)
        self._wake.wait(SETTLE)
        self._check_up(group)

    def _check_up(self, group: Group) -> None:
        """Raise LauncherError, saying why, once the end has begun or the server has exited."""
        if self._ending() and self._why != "exit":
            raise LauncherError(f"the server was stopped before ready ({self._why or 'signal'})")
        if group.exited.is_set():
            raise LauncherError(f"the render server exited with code {group.code}")

    def _exited(self) -> None:
        if not self._stopping:
            self._end("exit")

    def _pump_log(self, stream: IO[bytes]) -> None:
        """Hold each line the server writes until ready, and send it as a log event after."""
        with contextlib.suppress(OSError, ValueError):
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                with self._log:
                    if self._streaming:
                        self._send({"event": "log", "line": line})
                    else:
                        self._early.append(line)

    def _release_log(self) -> None:
        """Send the lines held back as log events, and stream from then on."""
        with self._log:
            early, self._early = self._early, []
            self._streaming = True
            for line in early:
                self._send({"event": "log", "line": line})

    def _report_memory(self, group: Group) -> None:
        while not self._wake.wait(self.memory_interval):
            self._send({"event": "memory", **self._memory(group.tree)})

    def _memory(self, tree: Tree) -> dict[str, int | None]:
        try:
            available: int | None = mem_available(self.proc.read("meminfo"))
        except (OSError, ValueError):
            available = None
        rss = hwm = processes = 0
        for pid in tree.members():
            try:
                status = self.proc.read(str(pid), "status")
                rss += status_bytes(status, "VmRSS")
                hwm += status_bytes(status, "VmHWM")
            except (OSError, ValueError):
                continue  # gone, or unreadable: the watch answers for the rest
            processes += 1
        return {"available": available, "rss": rss, "hwm": hwm, "processes": processes}

    def _look(self, watch: Watch) -> None:
        while not self._watch_stop.is_set():
            if watch.look().problems:
                self._trip()
            self._reap_adopted()
            self._watch_stop.wait(self.interval)

    def _trip(self) -> None:
        """The watch found a problem: end, and SIGKILL every group at once. The end comes first,
        so that the server's exit, which the kill causes, cannot take its place as the reason."""
        self._hurry.set()
        self._end("net")
        if self._watch is not None:
            # A killed server listens nowhere: that is no further problem.
            self._watch.server_listening = False
        for group in list(self._groups):
            with contextlib.suppress(OSError):
                group.kill()

    def _finish(self) -> int:
        """Stop every group, the server's after STOP_GRACE, while the watch looks on; send the
        lines still held back and the end line."""
        why = self._why or "error"
        self._stopping = True
        watch = self._watch
        if watch is not None:
            watch.server_listening = False
        left: list[int] = []
        for group in self._groups:
            left += group.stop(self.grace if group is self._server else 0.0, self._hurry)
        if self._groups:
            self._reap_adopted()
        self._release_log()
        if self._pump is not None:
            self._pump.join(KILL_TIMEOUT)
        self._watch_stop.set()
        if self._watcher is not None:
            self._watcher.join(KILL_TIMEOUT + self.interval)
        if self._own is not None:
            self._own.close()
        polls, problems = watch.report() if watch is not None else (0, [])
        server = self._server
        self._send(
            {
                "event": "end",
                "why": why,
                "code": server.code if server is not None else None,
                "polls": polls,
                "problems": problems,
                "left": sorted(left),
            }
        )
        return 0 if why in ("stop", "eof") and not problems and not left else 1


def main() -> int:
    """Run the launcher on this process's stdin and stdout, once it is the subreaper of what it
    starts, has denied io_uring to itself and to all it starts (deny_io_uring, before it reads a
    request or starts a thread or a process) and proved the filter (prove_filter), and the watch
    has read its own sockets, each as itself and by its protocol, from pinned files
    (prove_protocols); otherwise exit with status 2, the reason on stderr. It takes no
    arguments: sys.argv is the boot script's."""
    if sys.platform != "linux":
        print("_vllm_render.py runs inside the lab's Linux distro only", file=sys.stderr)
        return 2
    try:
        become_subreaper()
        deny_io_uring()
        proc = Proc()
        prove_filter(proc)
        prove_protocols(proc)
    except OSError as exc:
        print(f"_vllm_render.py: {exc}", file=sys.stderr)
        return 2
    launcher = Launcher(sys.stdin.buffer, sys.stdout.buffer)
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, launcher.on_signal)
    code = launcher.run()
    # Leave without the interpreter's shut-down: the reader may still block on stdin, whose
    # buffer the shut-down would try to close.
    os._exit(code)


if __name__ == "__main__":
    sys.exit(main())
