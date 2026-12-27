"""Run transformers on this machine for a probe run: CPU only, offline, on loopback only.

transformers-lab probes the library: the lab venv's Python runs this package's helper
(_hf_helper.py) on a Hugging Face snapshot, and each request is rendered as a caller's
apply_chat_template renders it. serve-lab probes stock `transformers serve`, which the same
Python starts through the package's capture wrapper (_hf_serve.py) on 127.0.0.1, with the
helper beside it for the cross-checks. Windows only: the processes are found, watched and
stopped through Windows' own interfaces.

Every process gets an environment built from nothing (lab_env): the Hugging Face offline
switches set, no GPU visible, no token and no proxy, and the profile, temp and Hugging Face
folders inside the run folder. Before anything is probed, the helper's hello must show a torch
that can reach no GPU, and its facts must name the snapshot's chat template and added tokens.
Before serve starts, its port must be free and MIN_FREE_BYTES of memory free. Once it answers,
the process the capture's hello names must be under the launcher seamcheck started, each model
process under that one, serve must listen on 127.0.0.1:port and nowhere else, and it must have
imported the helper's transformers.

A ProcessTree holds what a run started. On Windows each process found under it is held by a
handle of its own, so that its PID can never come to name another process, and the tree is
stopped through those handles, the deepest process first, each confirmed gone; serve's port
must then no longer answer. os.kill is never used: on Windows it ends a process whatever the
signal. Each process seamcheck starts runs in the run's job object (Job), which ends it and
every process under it once seamcheck lets go of the job, however seamcheck ends. A NetWatch
polls `netstat -ano` every second while anything runs: a socket of these processes that
listens off 127.0.0.1, or is connected off loopback, stops the run, and so does a look that
fails or does not show the watch's own listener; only a record whose watch saw none of these
carries NETWORK_CLAIM. The record names local paths by placeholders only.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import http.client
import ipaddress
import json
import ntpath
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from . import disclosure, lab, ollama_lab
from .backend import Backend, Sent
from .channels import Body, Channel
from .client import Client, ServerError
from .helper import CREATE_SUSPENDED, HelperClient, HelperError, helper_path, serve_wrapper_path
from .hf_backends import (
    DEFAULT,
    LIBRARY_MODES,
    ON,
    SERVE_MODES,
    Capture,
    LibraryBackend,
    ServeBackend,
    ServeError,
)
from .hf_channels import SERVE_CHANNELS, library_channels
from .hf_vocab import HfVocab, HfVocabError, read_hf_vocab
from .probe import TRANSFORMERS, TRANSFORMERS_SERVE, ModelMismatchError, Prober

HOST = "127.0.0.1"
DEFAULT_PORT = 8790
# serve's API server and model process take about 2.1 GB on the CPU; start only with room to spare.
MIN_FREE_BYTES = int(3.5 * 2**30)
READY_TIMEOUT = 300.0
POLL_INTERVAL = 1.0
STOP_TIMEOUT = 20.0
KILL_TIMEOUT = 5.0
PORT_TIMEOUT = 30.0
# The release whose library and serve the channel tables were checked against.
VERIFIED_TRANSFORMERS = "5.25.1"
STARTED_BY = {
    TRANSFORMERS: "seamcheck transformers-lab",
    TRANSFORMERS_SERVE: "seamcheck serve-lab",
}
NETWORK_CLAIM = (
    "no non-loopback connection observed, polled every 1 s, with the offline switches set"
)
NETWORK_TRIPPED = (
    "the network watch saw a socket off loopback, or could not look: the run is marked aborted"
)
# serve's only way to the sanitizer: a default chat_template_kwargs on its command line.
SANITIZE_KWARGS = {"sanitize_control_tokens": True}
CAPTURE_NAME = "capture.jsonl"
SERVE_LOG_NAME = "serve.log"
# Where a record that may not go into --out's git work tree is kept instead.
KEPT_RECORD_NAME = "record.json"

# Copied from this process into lab_env: Windows itself needs them.
HOST_VARIABLES = (
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "OS",
)
# The profile, temp and Hugging Face folders lab_env names, inside the run folder.
RUN_PATHS = {
    "HOME": "profile",
    "USERPROFILE": "profile",
    "APPDATA": "appdata",
    "LOCALAPPDATA": "localappdata",
    "TEMP": "temp",
    "TMP": "temp",
    "HF_HOME": "hf-home",
}
OFFLINE = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_UPDATE_CHECK": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "USE_HUB_KERNELS": "NO",
    "DO_NOT_TRACK": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
}

# The placeholders a record names local paths by; a value copied from this machine is <host>.
PATH_PLACEHOLDERS = (
    "<snapshot>",
    "<python>",
    "<python-dir>",
    "<helper>",
    "<wrapper>",
    "<capture>",
    "<hf-home>",
    "<work>",
    "<windows>",
)
HOST_VALUE = "<host>"

_REVISION = re.compile(r"[0-9a-f]{40}")
_REPO = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+", re.ASCII)
_UNDER = re.compile("(" + "|".join(map(re.escape, PATH_PLACEHOLDERS)) + r")([\\/][^\s\"'<>|]*)")
# Files whose processor_class names the processor AutoProcessor loads, in the order it reads them;
# the model's config.json last.
_PROCESSOR_CLASS_FILES = (
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer_config.json",
    "config.json",
)
# Files that give serve a processor, or a processor a chat template of its own: serve then
# renders with the processor's template.
PROCESSOR_FILES = (
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "chat_template.json",
)
_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class LabError(RuntimeError):
    """A lab run refused to start or to go on: one of its own checks failed."""


class NetworkError(LabError):
    """A process of the run had a socket off loopback, or the network watch could not look."""


# What stops a lab run before it has a record; the command line says each in one line.
ERRORS: tuple[type[Exception], ...] = (
    LabError,
    HelperError,
    ServeError,
    ModelMismatchError,
    HfVocabError,
    TimeoutError,
)


# --- the environment and the run folder -------------------------------------------


def system_root() -> str:
    """The Windows folder, as this process's environment names it."""
    return os.environ.get("SYSTEMROOT") or ollama_lab._SYSTEM_ROOT


def lab_env(run_dir: Path, python: Path) -> dict[str, str]:
    """The whole environment of the helper and of serve, built from nothing and never inherited.

    HOST_VARIABLES are copied from this process; PATH is the folder of the lab venv's Python
    (its Scripts folder), then System32 and the Windows folder; USERNAME is lab; the profile,
    temp and Hugging Face folders lie in the run folder (make_run_dir creates them); the
    offline switches are set and no GPU is visible. No token or proxy variable is passed on.
    """
    env = {key: os.environ[key] for key in HOST_VARIABLES if key in os.environ}
    root = env.get("SYSTEMROOT") or ollama_lab._SYSTEM_ROOT
    env["PATH"] = ";".join((str(python.parent), ntpath.join(root, "System32"), root))
    env["USERNAME"] = "lab"
    env.update({key: str(run_dir / folder) for key, folder in RUN_PATHS.items()})
    env.update(OFFLINE)
    return env


def make_run_dir(work: Path | None) -> Path:
    """The run folder with lab_env's folders in it: `work`, new or empty, or a new temporary one.

    It holds the capture and serve's log, which name local paths, so it may not lie inside a
    git work tree.
    """
    if work is None:
        run_dir = Path(tempfile.mkdtemp(prefix="seamcheck-hf-")).resolve()
    else:
        run_dir = work.resolve()
        if run_dir.exists() and (not run_dir.is_dir() or any(run_dir.iterdir())):
            raise LabError("the run folder (--work) must be new or empty")
    if disclosure.inside_git_worktree(run_dir / CAPTURE_NAME):
        raise LabError(
            "the run folder lies inside a git work tree; its capture and logs name local "
            "paths: pick a folder outside"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    for folder in sorted(set(RUN_PATHS.values())):
        (run_dir / folder).mkdir(exist_ok=True)
    return run_dir


def port_free(port: int) -> bool:
    """True when nothing accepts connections on HOST:port."""
    return not lab.port_in_use(port)


# --- Windows: memory and processes --------------------------------------------------


class Tracked(Protocol):
    """A process of a lab run, as ProcessTree stops it."""

    pid: int
    role: str

    def alive(self) -> bool: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout: float) -> bool:
        """True once the process has exited, after waiting up to `timeout` seconds."""
        ...

    def close(self) -> None: ...


class PopenProcess:
    """A process seamcheck started itself, through its Popen object."""

    def __init__(self, proc: subprocess.Popen[bytes], role: str) -> None:
        self.proc = proc
        self.pid = proc.pid
        self.role = role

    def alive(self) -> bool:
        return self.proc.poll() is None

    def terminate(self) -> None:
        if self.alive():
            self.proc.terminate()

    def kill(self) -> None:
        if self.alive():
            self.proc.kill()

    def wait(self, timeout: float) -> bool:
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return True

    def close(self) -> None:
        pass  # Popen closes its own handle


if sys.platform == "win32":
    import ctypes

    _SYNCHRONIZE = 0x00100000
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_SET_QUOTA = 0x0100
    _QUERY_LIMITED = 0x1000
    _THREAD_SUSPEND_RESUME = 0x0002
    _WAIT_OBJECT_0 = 0x0
    _WAIT_TIMEOUT = 0x102
    _SNAP_PROCESSES = 0x2
    _SNAP_THREADS = 0x4
    _INVALID_HANDLE = ctypes.c_void_p(-1).value
    _RESUME_FAILED = 0xFFFFFFFF
    # JobObjectExtendedLimitInformation, and its limit JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
    _JOB_EXTENDED_LIMITS = 9
    _KILL_ON_JOB_CLOSE = 0x2000

    class _MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_ulong),
            ("cntUsage", ctypes.c_ulong),
            ("th32ProcessID", ctypes.c_ulong),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", ctypes.c_ulong),
            ("cntThreads", ctypes.c_ulong),
            ("th32ParentProcessID", ctypes.c_ulong),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", ctypes.c_ulong),
            ("szExeFile", ctypes.c_wchar * 260),
        ]

    class _ThreadEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_ulong),
            ("cntUsage", ctypes.c_ulong),
            ("th32ThreadID", ctypes.c_ulong),
            ("th32OwnerProcessID", ctypes.c_ulong),
            ("tpBasePri", ctypes.c_long),
            ("tpDeltaPri", ctypes.c_long),
            ("dwFlags", ctypes.c_ulong),
        ]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", ctypes.c_ulong),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_ulong),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_ulong),
            ("SchedulingClass", ctypes.c_ulong),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", ctypes.c_ulonglong * 6),  # IO_COUNTERS: six counters
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    @functools.cache
    def _kernel32() -> ctypes.WinDLL:
        """kernel32 with prototypes of this module's own, so no 64-bit handle is cut short."""
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        handle, dword, boolean = ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int
        filetime = ctypes.POINTER(ctypes.c_ulonglong)
        k.OpenProcess.argtypes = (dword, boolean, dword)
        k.OpenProcess.restype = handle
        k.CloseHandle.argtypes = (handle,)
        k.CloseHandle.restype = boolean
        k.WaitForSingleObject.argtypes = (handle, dword)
        k.WaitForSingleObject.restype = dword
        k.TerminateProcess.argtypes = (handle, ctypes.c_uint)
        k.TerminateProcess.restype = boolean
        k.GetProcessTimes.argtypes = (handle, filetime, filetime, filetime, filetime)
        k.GetProcessTimes.restype = boolean
        k.CreateToolhelp32Snapshot.argtypes = (dword, dword)
        k.CreateToolhelp32Snapshot.restype = handle
        k.Process32FirstW.argtypes = (handle, ctypes.POINTER(_ProcessEntry))
        k.Process32FirstW.restype = boolean
        k.Process32NextW.argtypes = (handle, ctypes.POINTER(_ProcessEntry))
        k.Process32NextW.restype = boolean
        k.GlobalMemoryStatusEx.argtypes = (ctypes.POINTER(_MemoryStatus),)
        k.GlobalMemoryStatusEx.restype = boolean
        k.GetSystemTimePreciseAsFileTime.argtypes = (filetime,)
        k.GetSystemTimePreciseAsFileTime.restype = None
        k.CreateJobObjectW.argtypes = (ctypes.c_void_p, ctypes.c_wchar_p)
        k.CreateJobObjectW.restype = handle
        k.SetInformationJobObject.argtypes = (
            handle,
            ctypes.c_int,
            ctypes.POINTER(_ExtendedLimits),
            dword,
        )
        k.SetInformationJobObject.restype = boolean
        k.AssignProcessToJobObject.argtypes = (handle, handle)
        k.AssignProcessToJobObject.restype = boolean
        k.Thread32First.argtypes = (handle, ctypes.POINTER(_ThreadEntry))
        k.Thread32First.restype = boolean
        k.Thread32Next.argtypes = (handle, ctypes.POINTER(_ThreadEntry))
        k.Thread32Next.restype = boolean
        k.OpenThread.argtypes = (dword, boolean, dword)
        k.OpenThread.restype = handle
        k.ResumeThread.argtypes = (handle,)
        k.ResumeThread.restype = dword
        return k

    class WinProcess:
        """A process held by a handle of its own: while held, its PID names no other process.

        Its state is read with WaitForSingleObject, never with os.kill, which on Windows
        ends the process whatever the signal.
        """

        def __init__(self, handle: int, pid: int, role: str) -> None:
            self._handle: int | None = handle
            self.pid = pid
            self.role = role

        def _wait(self, milliseconds: int) -> int:
            if self._handle is None:
                return _WAIT_OBJECT_0
            return int(_kernel32().WaitForSingleObject(self._handle, milliseconds))

        def alive(self) -> bool:
            return self._wait(0) == _WAIT_TIMEOUT

        def terminate(self) -> None:
            # This fails only for a process that has exited, which wait() then confirms.
            if self._handle is not None:
                _kernel32().TerminateProcess(self._handle, 1)

        def kill(self) -> None:
            self.terminate()

        def wait(self, timeout: float) -> bool:
            return self._wait(max(0, int(timeout * 1000))) == _WAIT_OBJECT_0

        def created(self) -> int | None:
            """When the process started, in Windows' 100 ns units; None if that cannot be read."""
            if self._handle is None:
                return None
            times = [ctypes.c_ulonglong() for _ in range(4)]
            if not _kernel32().GetProcessTimes(self._handle, *map(ctypes.byref, times)):
                return None
            return int(times[0].value)

        def close(self) -> None:
            if self._handle is not None:
                _kernel32().CloseHandle(self._handle)
                self._handle = None

    def open_process(pid: int, role: str) -> WinProcess | None:
        """Process `pid`, held by a new handle; None when it cannot be opened (it has exited)."""
        access = _SYNCHRONIZE | _PROCESS_TERMINATE | _QUERY_LIMITED
        handle = _kernel32().OpenProcess(access, False, pid)
        return WinProcess(handle, pid, role) if handle else None

    def creation_time(pid: int) -> int | None:
        """When process `pid` started; for a PID something holds open, as a tree's members are."""
        process = open_process(pid, "")
        if process is None:
            return None
        try:
            return process.created()
        finally:
            process.close()

    def process_parents() -> dict[int, int]:
        """Every process's parent PID, from one snapshot of the system's processes."""
        k = _kernel32()
        snapshot = k.CreateToolhelp32Snapshot(_SNAP_PROCESSES, 0)
        if not snapshot or snapshot == _INVALID_HANDLE:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            entry = _ProcessEntry()
            entry.dwSize = ctypes.sizeof(_ProcessEntry)
            parents: dict[int, int] = {}
            more = k.Process32FirstW(snapshot, ctypes.byref(entry))
            while more:
                parents[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                more = k.Process32NextW(snapshot, ctypes.byref(entry))
            return parents
        finally:
            k.CloseHandle(snapshot)

    def free_memory_bytes() -> int:
        """The physical memory available now, in bytes: GlobalMemoryStatusEx's ullAvailPhys."""
        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        if not _kernel32().GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(status.ullAvailPhys)

    def system_time() -> int:
        """The time now, in the 100 ns units WinProcess.created() gives a start time in, by
        the precise clock: GetSystemTimeAsFileTime moves on only as the system timer ticks,
        and can read earlier than the start time of a process that already runs."""
        now = ctypes.c_ulonglong()
        _kernel32().GetSystemTimePreciseAsFileTime(ctypes.byref(now))
        return int(now.value)

    def _resume(pid: int) -> None:
        """Let the threads of process `pid`, started suspended, run."""
        k = _kernel32()
        snapshot = k.CreateToolhelp32Snapshot(_SNAP_THREADS, 0)
        if not snapshot or snapshot == _INVALID_HANDLE:
            raise ctypes.WinError(ctypes.get_last_error())
        resumed = 0
        try:
            entry = _ThreadEntry()
            entry.dwSize = ctypes.sizeof(_ThreadEntry)
            more = k.Thread32First(snapshot, ctypes.byref(entry))
            while more:
                if entry.th32OwnerProcessID == pid:
                    thread = k.OpenThread(_THREAD_SUSPEND_RESUME, False, entry.th32ThreadID)
                    if not thread:
                        raise ctypes.WinError(ctypes.get_last_error())
                    try:
                        if k.ResumeThread(thread) == _RESUME_FAILED:
                            raise ctypes.WinError(ctypes.get_last_error())
                    finally:
                        k.CloseHandle(thread)
                    resumed += 1
                more = k.Thread32Next(snapshot, ctypes.byref(entry))
        finally:
            k.CloseHandle(snapshot)
        if not resumed:
            raise OSError(f"process {pid} has no thread to resume")

    class Job:
        """A job object that ends every process in it once seamcheck lets go of its handle.

        A process put into it before it runs has every process it starts born into it too, so
        closing the job, or seamcheck ending however it ends, ends them all.
        """

        def __init__(self) -> None:
            k = _kernel32()
            handle = k.CreateJobObjectW(None, None)
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            limits = _ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
            info, size = ctypes.byref(limits), ctypes.sizeof(limits)
            if not k.SetInformationJobObject(handle, _JOB_EXTENDED_LIMITS, info, size):
                error = ctypes.get_last_error()
                k.CloseHandle(handle)
                raise ctypes.WinError(error)
            self._handle: int | None = handle

        def add(self, pid: int) -> None:
            """Put process `pid`, started suspended, into the job; then let it run."""
            if self._handle is None:
                raise OSError("the job is closed")
            k = _kernel32()
            process = k.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
            if not process:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if not k.AssignProcessToJobObject(self._handle, process):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                k.CloseHandle(process)
            _resume(pid)

        def close(self) -> None:
            """Let go of the job: every process still in it ends."""
            if self._handle is not None:
                _kernel32().CloseHandle(self._handle)
                self._handle = None

else:

    def process_parents() -> dict[int, int]:
        """Windows only: elsewhere no process is found under one seamcheck started."""
        return {}

    def free_memory_bytes() -> int:
        """The physical memory available now, in bytes, where sysconf reports it."""
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError) as err:
            raise LabError("this system does not report its free memory") from err

    class Job:
        """Windows only: elsewhere a run's processes are tied to nothing."""

        def add(self, pid: int) -> None:
            """Nothing to do: no process was started suspended."""

        def close(self) -> None:
            """Nothing to let go of."""


def hold(job: Job, proc: subprocess.Popen[bytes], role: str) -> None:
    """Put `proc`, started suspended, into the run's job and let it run. One that cannot be put
    there is stopped, and the run with it: nothing seamcheck starts may outlive it."""
    try:
        job.add(proc.pid)
    except OSError as err:
        with contextlib.suppress(OSError):
            proc.kill()
        raise LabError(f"{role} could not be put into the run's job object: {err}") from err


@contextlib.contextmanager
def _sigint_ignored() -> Iterator[None]:
    """Ignore Ctrl-C while the block runs, so that a second one cannot cut a shut-down short.

    Python handles signals in its main thread only; in another the block runs as it is.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, signal.SIG_DFL if previous is None else previous)


@dataclass
class _Member:
    process: Tracked
    parent: int | None
    depth: int
    order: int
    created: int | None = None


class ProcessTree:
    """A process seamcheck started, and on Windows every process found under it.

    refresh() reads the system's processes and takes in each new one whose parent is a member
    and that started after that parent did, held by a handle of its own from then on; an
    older process whose parent's PID was reused stays out, and so does one that started after
    the processes were read, whose PID was a process's that has exited since. A member stays
    after it exits. stop() stops the members still running, the deepest first and the started
    one last.
    """

    def __init__(self, root: Tracked) -> None:
        self.root = root
        self._lock = threading.Lock()
        self._members: dict[int, _Member] = {root.pid: _Member(root, None, 0, 0)}

    def add(self, process: Tracked, parent: int, created: int | None = None) -> None:
        """Take in `process`, found under member `parent`."""
        with self._lock:
            self._add(process, parent, created)

    def _add(self, process: Tracked, parent: int, created: int | None) -> None:
        above = self._members[parent]
        order = len(self._members)
        self._members[process.pid] = _Member(process, parent, above.depth + 1, order, created)

    def pids(self) -> set[int]:
        with self._lock:
            return set(self._members)

    def contains(self, pid: int) -> bool:
        with self._lock:
            return pid in self._members

    def descends(self, pid: int, ancestor: int) -> bool:
        """True when member `pid` is `ancestor` or lies under it."""
        with self._lock:
            current: int | None = pid
            while current is not None and current in self._members:
                if current == ancestor:
                    return True
                current = self._members[current].parent
            return False

    def name(self, pid: int, role: str) -> None:
        """Name a member's role, for the messages about it."""
        with self._lock:
            member = self._members.get(pid)
            if member is not None:
                member.process.role = role

    def refresh(self) -> None:
        """Take in each new process under a member; on Windows only."""
        if sys.platform == "win32":
            taken = system_time()
            self._take_in(process_parents(), taken)

    if sys.platform == "win32":

        def _take_in(self, parents: Mapping[int, int], taken: int) -> None:
            """Take in each process of `parents` (PID to parent PID, read once the time was
            `taken`) found under a member."""
            with self._lock:
                grew = True
                while grew:
                    grew = False
                    for pid, parent in parents.items():
                        if pid in self._members or parent not in self._members:
                            continue
                        above = self._members[parent]
                        if above.created is None:
                            above.created = creation_time(parent)
                        child = open_process(pid, f"a process under PID {parent}")
                        if child is None:
                            continue  # it has exited already
                        created = child.created()
                        # Older than its parent: the parent's PID was reused. Newer than the
                        # list: its own PID was, by a process the list never named.
                        if (
                            created is None
                            or above.created is None
                            or created < above.created
                            or created > taken
                        ):
                            child.close()
                            continue
                        self._add(child, parent, created)
                        grew = True

    def stop(self, timeout: float = STOP_TIMEOUT) -> list[str]:
        """Stop each member still running, the deepest first, and confirm each is gone.

        Returns what could not be confirmed gone, one message each; empty when all are. A
        member that cannot be stopped, even by an interrupt, leaves the others to be stopped.
        """
        with self._lock:
            members = sorted(self._members.values(), key=lambda m: (-m.depth, -m.order))
        problems: list[str] = []
        for member in members:
            process = member.process
            try:
                if process.alive():
                    process.terminate()
                if not process.wait(timeout):
                    process.kill()
                    if not process.wait(KILL_TIMEOUT):
                        problems.append(f"{process.role} (PID {process.pid}) still runs")
            except (OSError, KeyboardInterrupt) as err:
                problems.append(
                    f"{process.role} (PID {process.pid}) could not be stopped: {type(err).__name__}"
                )
        return problems

    def close(self) -> None:
        """Let go of every member's handle."""
        with self._lock:
            for member in self._members.values():
                member.process.close()


def wait_port_closed(port: int, timeout: float = PORT_TIMEOUT) -> bool:
    """Wait until nothing answers on HOST:port; False if something still does after `timeout`."""
    deadline = time.monotonic() + timeout
    while not port_free(port):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)
    return True


# --- the network --------------------------------------------------------------------


def _host(address: str) -> str:
    """The host of a netstat address: 127.0.0.1:8790 gives 127.0.0.1, [::1]:8790 gives ::1."""
    host = address.rsplit(":", 1)[0] if ":" in address else address
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    return host.split("%", 1)[0]


def _ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _unspecified(host: str) -> bool:
    address = _ip(host)
    return host == "*" or (address is not None and address.is_unspecified)


def _loopback(host: str) -> bool:
    address = _ip(host)
    return address is not None and address.is_loopback


def net_problems(netstat_text: str, pids: Collection[int]) -> list[str]:
    """What `netstat -ano` shows of the processes `pids` that a lab run may not have.

    A TCP socket with no remote end listens, and may do so on 127.0.0.1 only; one with a
    remote end must have it on loopback. A UDP socket may be bound to 127.0.0.1 only. The
    sockets are told apart by their addresses, not by the state's name, which Windows
    translates.
    """
    watched = {str(pid) for pid in pids}
    problems: list[str] = []
    for line in netstat_text.splitlines():
        parts = line.split()
        proto = parts[0].upper() if parts else ""
        if proto in ("TCP", "TCPV6") and len(parts) >= 5 and parts[-1] in watched:
            local, remote, pid = parts[1], parts[2], parts[-1]
            if _unspecified(_host(remote)):
                if _host(local) != HOST:
                    problems.append(f"process {pid} listens on {local}")
            elif not _loopback(_host(remote)):
                problems.append(f"process {pid} has a connection to {remote}")
        elif proto in ("UDP", "UDPV6") and len(parts) == 4 and parts[3] in watched:
            if _host(parts[1]) != HOST:
                problems.append(f"process {parts[3]} has a UDP socket on {parts[1]}")
    return problems


def _listening(netstat_text: str, pids: Collection[int]) -> set[str]:
    """The local addresses the TCP sockets of `pids` listen on: those with no remote end, told
    apart by their addresses as net_problems tells them, not by the state's translated name."""
    watched = {str(pid) for pid in pids}
    found: set[str] = set()
    for line in netstat_text.splitlines():
        parts = line.split()
        proto = parts[0].upper() if parts else ""
        if (
            proto in ("TCP", "TCPV6")
            and len(parts) >= 5
            and parts[-1] in watched
            and _unspecified(_host(parts[2]))
        ):
            found.add(parts[1])
    return found


def check_serve_listening(netstat_text: str, pids: Collection[int], port: int) -> None:
    """serve's processes must listen on HOST:port, and on nothing outside HOST."""
    found = _listening(netstat_text, pids)
    if f"{HOST}:{port}" not in found:
        raise LabError(f"transformers serve does not listen on {HOST}:{port}")
    beyond = sorted(a for a in found if _host(a) != HOST)
    if beyond:
        raise LabError(f"transformers serve listens beyond {HOST}: {', '.join(beyond)}")


def _netstat() -> str:
    """`netstat -ano`'s table, read as ollama_lab reads it; a netstat that fails raises."""
    exe = ntpath.join(ollama_lab._SYSTEM_ROOT, "System32", "netstat.exe")
    out = subprocess.run(  # noqa: S603 - a fixed system tool, fixed arguments
        [exe, "-ano"], capture_output=True, timeout=120, check=False
    )
    out.check_returncode()
    return out.stdout.decode("ascii", errors="replace")


class NetWatch:
    """Polls `netstat -ano` every `interval` seconds, from start() to stop(), for `pids()`.

    Whatever net_problems finds trips the watch, and so does a look that fails: the watch
    fails closed. A netstat that exits with an error fails, and so, once start() has opened
    the watch's own listener on HOST, does a table that does not show it. check() raises
    NetworkError once the watch has tripped. Problems name addresses, so they go to the
    terminal only, never into a record.
    """

    def __init__(
        self, pids: Callable[[], Collection[int]], *, interval: float = POLL_INTERVAL
    ) -> None:
        self._pids = pids
        self.interval = interval
        self.polls = 0
        # The address of the watch's own listener, once start() has opened it.
        self.own_address: str | None = None
        self._own: socket.socket | None = None
        self._problems: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def look(self, netstat_text: str, pids: Collection[int]) -> list[str]:
        """What one netstat table shows that trips the watch: what net_problems finds for
        `pids`, and, once start() has opened it, the watch's own listener missing."""
        found = net_problems(netstat_text, pids)
        own = self.own_address
        if own is not None and own not in _listening(netstat_text, [os.getpid()]):
            found.append("the network watch could not look: netstat does not show its socket")
        return found

    def poll(self) -> None:
        """One look, in the caller's thread."""
        try:
            pids = self._pids()
            found = self.look(_netstat(), pids)
        except Exception as err:
            # A look that fails trips the watch: it fails closed.
            found = [f"the network watch could not look: {type(err).__name__}"]
        with self._lock:
            self.polls += 1
            for problem in found:
                if problem not in self._problems:
                    self._problems.append(problem)

    @property
    def problems(self) -> list[str]:
        with self._lock:
            return list(self._problems)

    def check(self) -> None:
        """Raise NetworkError if the watch has tripped."""
        problems = self.problems
        if problems:
            raise NetworkError("; ".join(problems[:5]))

    def start(self) -> None:
        """Open the watch's own listener on HOST, which every look must show; then poll."""
        if self._thread is None:
            try:
                self._own = socket.create_server((HOST, 0))
            except OSError as err:
                raise NetworkError(
                    f"the network watch could not open its socket: {type(err).__name__}"
                ) from err
            self.own_address = f"{HOST}:{self._own.getsockname()[1]}"
            self._thread = threading.Thread(target=self._run, name="seamcheck-net", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll()
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=150)
        if self._own is not None:
            self._own.close()


class WatchedBackend:
    """A backend that stops the run at its next step once the network watch has tripped."""

    def __init__(self, backend: Backend, watch: NetWatch) -> None:
        self._backend = backend
        self._watch = watch

    @property
    def name(self) -> str:
        return self._backend.name

    @property
    def sanitizer_requested(self) -> bool:
        return self._backend.sanitizer_requested

    def finish(self, endpoint: str, body: Body) -> Body:
        self._watch.check()
        return self._backend.finish(endpoint, body)

    def observe(self, channel: Channel, body: Body) -> Sent:
        self._watch.check()
        return self._backend.observe(channel, body)

    def tokenize(self, text: str, parse_special: bool) -> list[int]:
        self._watch.check()
        return self._backend.tokenize(text, parse_special)

    def detokenize(self, ids: list[int]) -> str:
        self._watch.check()
        return self._backend.detokenize(ids)

    def sanitized_form(self, text: str) -> list[int] | None:
        self._watch.check()
        return self._backend.sanitized_form(text)

    def cross_check(
        self, channel: Channel, body: Body, ids: list[int], *, sendable: Callable[[str], None]
    ) -> str:
        self._watch.check()
        return self._backend.cross_check(channel, body, ids, sendable=sendable)

    def endpoint_covered(self, endpoint: str) -> bool:
        return self._backend.endpoint_covered(endpoint)

    def facts(self) -> dict[str, Any]:
        self._watch.check()
        return self._backend.facts()


# --- the record ---------------------------------------------------------------------


def path_roots(
    run_dir: Path,
    python: Path,
    snapshot: Path,
    helper: Path,
    wrapper: Path | None = None,
    capture: Path | None = None,
) -> list[tuple[str, str]]:
    """The local paths a run knows of, each with the placeholder a record names it by."""
    roots = [
        (str(snapshot), "<snapshot>"),
        (str(python), "<python>"),
        (str(python.parent), "<python-dir>"),
        (str(helper), "<helper>"),
        (str(run_dir / RUN_PATHS["HF_HOME"]), "<hf-home>"),
        (str(run_dir), "<work>"),
        (system_root(), "<windows>"),
    ]
    if wrapper is not None:
        roots.append((str(wrapper), "<wrapper>"))
    if capture is not None:
        roots.append((str(capture), "<capture>"))
    return roots


def record_value(value: str) -> str:
    """A value fit for a record: this lab's placeholders in slash style, anything else that
    still looks like a local path dropped whole as <path>."""
    if any(placeholder in value for placeholder in PATH_PLACEHOLDERS):
        value = value.replace("\\", "/")
    return "<path>" if ollama_lab._PATHLIKE.search(value) else value


def record_args(args: Sequence[str], roots: Sequence[tuple[str, str]]) -> list[str]:
    """A command line as a record may show it, one argument per item."""
    return [record_value(ollama_lab.redact(str(arg), roots)) for arg in args]


def record_env(env: Mapping[str, str], roots: Sequence[tuple[str, str]]) -> dict[str, str]:
    """lab_env as a record may show it: each value copied from this machine as <host>, PATH's
    folders and the run's folders as placeholders, every switch as it is."""
    out: dict[str, str] = {}
    for key, value in env.items():
        if key in HOST_VARIABLES:
            out[key] = HOST_VALUE
        elif key == "PATH":
            parts = (record_value(ollama_lab.redact(part, roots)) for part in value.split(";"))
            out[key] = ";".join(parts)
        else:
            out[key] = record_value(ollama_lab.redact(value, roots))
    return out


def _slashes(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _slashes(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_slashes(item) for item in value]
    if isinstance(value, str):
        return _UNDER.sub(lambda m: m.group(1) + re.sub(r"[\\/]+", "/", m.group(2)), value)
    return value


def scrub(value: Any, roots: Sequence[tuple[str, str]]) -> Any:
    """A copy of a record with every local path in its strings, keys included, replaced as
    ollama_lab.scrub replaces it: each root by its placeholder, in slash style, and any other
    local path by <path>."""
    if isinstance(value, dict):
        return {scrub(key, roots): scrub(item, roots) for key, item in value.items()}
    if isinstance(value, list):
        return [scrub(item, roots) for item in value]
    return _slashes(ollama_lab.scrub(value, roots))


def text_sha256(path: Path) -> str:
    """SHA-256 of a source file with CRLF read as LF, as cli.source_sha256 reads sources."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def snapshot_files(snapshot: Path) -> dict[str, str]:
    """The SHA-256 of every file in the snapshot folder, by its path there in slash style.

    Folders whose names start with a dot, a download tool's cache, are left out.
    """
    files: dict[str, str] = {}
    paths = [p for p in snapshot.rglob("*") if p.is_file()]
    for path in sorted(paths, key=lambda p: p.relative_to(snapshot).as_posix()):
        relative = path.relative_to(snapshot)
        if any(part.startswith(".") for part in relative.parts[:-1]):
            continue
        files[relative.as_posix()] = lab.sha256_file(path)
    return files


def processor_class(snapshot: Path) -> str | None:
    """The processor class the snapshot names for AutoProcessor, if any."""
    for name in _PROCESSOR_CLASS_FILES:
        try:
            data = json.loads((snapshot / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        value = data.get("processor_class") if isinstance(data, dict) else None
        if isinstance(value, str) and value:
            return value
    return None


def _mark_aborted(record: dict[str, Any], reason: str) -> None:
    run = record["run"]
    run["aborted"] = "; ".join(filter(None, (run.get("aborted"), reason)))


def _network_verdict(record: dict[str, Any], watch: NetWatch) -> None:
    """The watch's verdict in the engine block; a watch that tripped marks the run aborted."""
    problems = watch.problems
    if problems or watch.polls == 0:
        for problem in problems:
            print(f"[-] {problem}", file=sys.stderr)
        print("[-] the network watch tripped: the record is marked aborted", file=sys.stderr)
        record["engine"]["network"] = NETWORK_TRIPPED
        _mark_aborted(record, "the network watch saw a socket off loopback, or could not look")
    else:
        record["engine"]["network"] = NETWORK_CLAIM


def _say_refused(err: BaseException, problems: Sequence[str], found: Sequence[str]) -> None:
    """For a run refused before there is a record: print the shut-down's `problems`, then what
    a record would have said the run `found`, its network watch above all, but for what `err`,
    the reason the command prints, says already."""
    # A whole problem, as "; " joins them: one's text can begin another's.
    for problem in [*problems, *(text for text in found if f"{text};" not in f"{err};")]:
        print(f"[-] {problem}", file=sys.stderr)


def _write_record(record: dict[str, Any], out: Path, run_dir: Path) -> None:
    """Write the record to `out`; one that may not go into out's git work tree goes into the
    run folder instead, and the refusal is raised."""
    from . import cli  # cli imports this module

    try:
        cli._write(record, out)
    except disclosure.DisclosureError:
        kept = run_dir / KEPT_RECORD_NAME
        cli._write(record, kept)
        print(f"[i] the record is kept in the run folder: {kept}", file=sys.stderr)
        raise


# --- checks -------------------------------------------------------------------------


def check_repo(repo: str) -> str:
    """`repo`, if it is a Hugging Face repo id: owner/name."""
    if not _REPO.fullmatch(repo):
        raise LabError(f"{repo!r} is not a Hugging Face repo id (owner/name)")
    return repo


def check_revision(revision: str) -> str:
    """`revision`, if it is a commit's 40 lower-case hex digits."""
    if not _REVISION.fullmatch(revision):
        raise LabError("the revision must be the commit's 40 lower-case hex digits")
    return revision


def check_names(repo: str, revision: str, snapshot: Path) -> None:
    """check_repo and check_revision; and a snapshot folder named for a commit, as in the
    Hugging Face cache, must be named for this one."""
    check_repo(repo)
    check_revision(revision)
    if _REVISION.fullmatch(snapshot.name) and snapshot.name != revision:
        raise LabError("the snapshot folder is named for another commit than the revision")


def check_versions(hello: Mapping[str, Any]) -> dict[str, str | None]:
    """The library versions the helper's hello names; transformers must be among them."""
    versions = hello.get("versions")
    if not (
        isinstance(versions, dict)
        and all(
            isinstance(k, str) and isinstance(v, (str, type(None))) for k, v in versions.items()
        )
        and isinstance(versions.get("transformers"), str)
    ):
        raise HelperError("the helper's hello names no transformers version")
    if versions["transformers"] != VERIFIED_TRANSFORMERS:
        print(
            f"[!] transformers {versions['transformers']}: the channel tables were checked "
            f"against {VERIFIED_TRANSFORMERS}",
            file=sys.stderr,
        )
    return dict(versions)


def check_identity(vocab: HfVocab, facts: Mapping[str, Any]) -> None:
    """The helper must hold the chat template and added tokens seamcheck read from the
    snapshot; otherwise nothing is probed."""
    from . import cli  # cli imports this module

    if facts.get("template_sha256") != cli._sha256_text(vocab.chat_template):
        raise LabError("the helper's chat template is not the one seamcheck read from the snapshot")
    cli._check_added_tokens(vocab, facts.get("added_tokens"))


def check_snapshot(vocab: HfVocab, snapshot: Path, *, serve: bool, mode: str) -> None:
    """Refuse, before anything starts, a snapshot whose control set seamcheck would read wrong.

    seamcheck reads the default chat template's, as the tokenizer holds it. A tool_use
    template renders every request with tools; serve renders with a processor's template
    where the snapshot names a processor or holds a processor file; and serve's mode default
    leaves a tokenizer that turns the sanitizer on by default unmeasured.
    """
    from . import cli  # cli imports this module

    if cli.TOOL_USE_TEMPLATE in vocab.metadata:
        raise LabError(cli.TOOL_USE_REFUSAL)
    if not serve:
        return
    if processor_class(snapshot) is not None or any(
        (snapshot / name).is_file() for name in PROCESSOR_FILES
    ):
        raise LabError(cli.PROCESSOR_REFUSAL)
    if mode == DEFAULT and vocab.metadata.get("sanitize_control_tokens") is True:
        raise LabError(cli.DEFAULT_ON_REFUSAL)


def helper_command(
    python: Path, helper: Path, snapshot: Path, extra_args: Sequence[str] = ()
) -> list[str]:
    """The helper's command line, as HelperClient.start runs it."""
    return [str(python), "-I", str(helper), "--snapshot", str(snapshot), *extra_args]


def serve_command(
    python: Path, wrapper: Path, capture: Path, snapshot: Path, port: int, mode: str
) -> list[str]:
    """serve's command line: the wrapper and its capture file, then serve's own arguments.

    serve loads the snapshot at start, on the CPU, and listens on HOST:port; mode on adds
    the sanitizer as its default chat_template_kwargs.
    """
    args = [str(python), "-I", str(wrapper), str(capture), "--", str(snapshot)]
    args += ["--device", "cpu", "--host", HOST, "--port", str(port)]
    if mode == ON:
        args += ["--chat-template-kwargs", json.dumps(SANITIZE_KWARGS)]
    return args


# --- a run --------------------------------------------------------------------------


class HelperRun:
    """What every lab run starts on Windows: the helper on the snapshot, in the run's job
    object, and the network watch over every process the run started (trees)."""

    def __init__(
        self,
        python: Path,
        snapshot: Path,
        vocab: HfVocab,
        run_dir: Path,
        roots: list[tuple[str, str]],
    ) -> None:
        self.python = python
        self.snapshot = snapshot
        self.vocab = vocab
        self.run_dir = run_dir
        self.roots = roots
        self.env = lab_env(run_dir, python)
        self.helper: HelperClient | None = None
        self.trees: list[ProcessTree] = []
        self.watch = self.new_watch()
        try:
            self.job = Job()
        except OSError as err:
            raise LabError(f"the run's job object could not be made: {err}") from err

    def new_watch(self) -> NetWatch:
        """The run's network watch, over the processes of every tree."""
        return NetWatch(self._pids)

    def _pids(self) -> set[int]:
        pids: set[int] = set()
        for tree in list(self.trees):
            tree.refresh()
            pids |= tree.pids()
        return pids

    def start_helper(
        self, helper: Path, extra_args: Sequence[str]
    ) -> tuple[HelperClient, dict[str, Any], dict[str, Any]]:
        """Start the helper, in the run's job, and the watch; its hello (CPU only) and facts
        (the snapshot's)."""
        client = HelperClient.start(
            self.python,
            helper,
            self.snapshot,
            self.env,
            self.run_dir,
            extra_args=extra_args,
            suspended=True,
        )
        self.helper = client
        self.trees.append(ProcessTree(PopenProcess(client.proc, "the helper")))
        hold(self.job, client.proc, "the helper")
        self.watch.start()
        hello = client.hello()
        facts = client.call_ok("facts")
        check_identity(self.vocab, facts)
        return client, hello, facts


class _LabRun(HelperRun):
    """One lab run: what it starts, its checks, the probe run, and stopping it all."""

    def __init__(
        self,
        engine: str,
        mode: str,
        python: Path,
        snapshot: Path,
        vocab: HfVocab,
        run_dir: Path,
        roots: list[tuple[str, str]],
    ) -> None:
        super().__init__(python, snapshot, vocab, run_dir, roots)
        self.engine = engine
        self.mode = mode
        self.capture = run_dir / CAPTURE_NAME
        self.serve: ProcessTree | None = None
        self.port: int | None = None

    def start_serve(self, wrapper: Path, port: int) -> subprocess.Popen[bytes]:
        """Start serve through the wrapper, in the run's job, once its port is free and memory
        enough is."""
        if not port_free(port):
            raise LabError(f"port {port} on {HOST} is already in use; pick another with --port")
        free = free_memory_bytes()
        if free < MIN_FREE_BYTES:
            raise LabError(
                f"{free / 2**30:.1f} GiB of memory is free; serve starts with "
                f"{MIN_FREE_BYTES / 2**30:.1f} GiB free only"
            )
        args = serve_command(self.python, wrapper, self.capture, self.snapshot, port, self.mode)
        self.port = port
        with open(self.run_dir / SERVE_LOG_NAME, "wb") as log:
            proc = subprocess.Popen(  # noqa: S603 - the lab names its own venv's Python
                args,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=self.run_dir,
                env=self.env,
                creationflags=_NO_WINDOW | CREATE_SUSPENDED,
            )
        self.serve = ProcessTree(PopenProcess(proc, "serve's launcher"))
        self.trees.append(self.serve)
        hold(self.job, proc, "serve's launcher")
        return proc

    def wait_ready(self, proc: subprocess.Popen[bytes], base_url: str, timeout: float) -> None:
        """Wait until serve's /health answers ok, while the watch looks on."""
        client = Client(base_url, timeout=5.0)
        deadline = time.monotonic() + timeout
        last = "no answer yet"
        while True:
            self.watch.check()
            if proc.poll() is not None:
                raise LabError(
                    f"transformers serve exited with code {proc.returncode} during start-up; "
                    f"its log is {SERVE_LOG_NAME} in the run folder"
                )
            try:
                answer = client.get("/health")
            except ServerError as err:
                last = f"HTTP {err.status}"
            except (OSError, ValueError, http.client.HTTPException) as err:
                last = type(err).__name__
            else:
                if isinstance(answer, dict) and answer.get("status") == "ok":
                    return
                last = "an answer other than status ok"
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"transformers serve did not answer /health in {timeout:.0f} s ({last})"
                )
            time.sleep(0.5)

    def check_serve(self, capture: Capture, port: int, transformers: str) -> list[int]:
        """The capture must name serve's own processes, serve must listen on HOST:port only,
        and it must have imported the helper's transformers; the model PIDs."""
        tree = self.serve
        if tree is None:
            raise LabError("serve was not started")
        if capture.transformers != transformers:
            raise LabError(
                f"serve imported transformers {capture.transformers} and the helper "
                f"{transformers}: both must run from one venv"
            )
        api = (capture.hello or {}).get("pid")
        tree.refresh()
        if not isinstance(api, int) or not tree.contains(api):
            raise LabError("the capture's hello names a process that is not the serve started")
        models = list(capture.model_pids)
        if not models:
            raise LabError("the capture names no model process: serve did not load the model")
        for pid in models:
            if not tree.descends(pid, api):
                raise LabError(f"the capture names model process {pid}, not one under serve's")
        tree.name(api, "serve's API server")
        for pid in models:
            if pid != api:
                tree.name(pid, "the model's process")
        try:
            table = _netstat()
        except (OSError, subprocess.SubprocessError) as err:
            raise LabError(
                f"serve's listener cannot be checked: netstat failed ({type(err).__name__})"
            ) from err
        check_serve_listening(table, tree.pids(), port)
        return models

    def probe(
        self,
        *,
        helper: Path,
        helper_args: Sequence[str],
        wrapper: Path | None,
        port: int | None,
        channels: list[str] | None,
        model: dict[str, Any],
        lock_sha256: str | None,
        ready_timeout: float,
    ) -> dict[str, Any]:
        from . import cli  # cli imports this module

        client, hello, facts = self.start_helper(helper, helper_args)
        if self.engine == TRANSFORMERS_SERVE and self.mode == DEFAULT:
            # check_snapshot read the tokenizer's config; where that leaves the default to
            # transformers, only the helper knows it. Refused before serve starts.
            if facts.get("sanitize_default") is True:
                raise LabError(cli.DEFAULT_ON_REFUSAL)
        versions = check_versions(hello)
        helper_args_record = record_args(
            helper_command(self.python, helper, self.snapshot, helper_args), self.roots
        )
        engine: dict[str, Any] = {
            "name": self.engine,
            "started_by": STARTED_BY[self.engine],
            "version": versions["transformers"],
            "libraries": versions,
            "device": hello.get("device"),
        }
        backend: Backend
        serve: ServeBackend | None = None
        models: list[int] = []
        base_url: str | None = None
        if self.engine == TRANSFORMERS:
            backend = LibraryBackend(client, sanitize=self.mode == ON, facts=facts)
            table, skipped = library_channels(facts["template_variables"], facts["marks_kwargs"])
            left_out = sorted(set(channels or ()) & set(skipped))
            if left_out:
                raise LabError(
                    f"channel(s) {', '.join(left_out)} left out: the template reads none of "
                    "their variables, or the library does not mark template keyword arguments"
                )
            engine["args"] = helper_args_record
            engine["channels_skipped"] = list(skipped)
        else:
            if wrapper is None or port is None:
                raise ValueError("a serve run needs the wrapper and a port")
            proc = self.start_serve(wrapper, port)
            base_url = f"http://{HOST}:{port}"
            self.wait_ready(proc, base_url, ready_timeout)
            kwargs = dict(SANITIZE_KWARGS) if self.mode == ON else {}
            serve = ServeBackend(
                Client(base_url),
                client,
                self.capture,
                mode=self.mode,
                server_kwargs=kwargs,
                facts=facts,
            )
            models = self.check_serve(serve.capture, port, str(versions["transformers"]))
            backend = serve
            table = SERVE_CHANNELS
            engine["args"] = record_args(
                serve_command(self.python, wrapper, self.capture, self.snapshot, port, self.mode),
                self.roots,
            )
            engine["helper_args"] = helper_args_record
            engine["wrapper_sha256"] = text_sha256(wrapper)
        engine["env"] = record_env(self.env, self.roots)
        engine["helper_sha256"] = text_sha256(helper)
        engine["lock_sha256"] = lock_sha256
        engine["network"] = None
        prober = Prober(engine=self.engine, backend=WatchedBackend(backend, self.watch))
        record = cli.run_probe(
            prober,
            self.vocab,
            model,
            engine,
            channels,
            channel_table=table,
            sanitizer_mode=self.mode,
            base_url=base_url,
        )
        self.watch.poll()
        if serve is not None and serve.capture.model_pids != models:
            restarted = "serve started another model process during the run"
            print(f"[-] {restarted}: the record is marked aborted", file=sys.stderr)
            _mark_aborted(record, restarted)
        return record

    def shut_down(self) -> list[str]:
        """Stop serve's processes, then the helper's; confirm each gone and serve's port
        closed; end the watch; last, close the job, which ends whatever is left in it. Ctrl-C
        is ignored meanwhile. Returns what could not be confirmed."""
        problems: list[str] = []
        with _sigint_ignored():
            try:
                if self.serve is not None:
                    problems += _stop_tree(self.serve)
                    if self.port is not None and not wait_port_closed(self.port):
                        problems.append(
                            f"port {self.port} on {HOST} still answers after serve stopped"
                        )
                if self.helper is not None:
                    try:
                        self.helper.close()
                    except (OSError, subprocess.SubprocessError) as err:
                        problems.append(f"the helper did not close: {type(err).__name__}")
                for tree in self.trees:
                    if tree is not self.serve:
                        problems += _stop_tree(tree)
                self.watch.stop()
                for tree in self.trees:
                    tree.close()
            finally:
                self.job.close()
        return problems


def _stop_tree(tree: ProcessTree) -> list[str]:
    problems: list[str] = []
    try:
        tree.refresh()
    except OSError as err:
        problems.append(f"the processes under {tree.root.role} cannot be listed: {err}")
    return problems + tree.stop()


def _run(
    engine: str,
    python: Path,
    snapshot: Path,
    repo: str,
    revision: str,
    mode: str,
    out: Path,
    *,
    channels: list[str] | None,
    lock: Path | None,
    work: Path | None,
    helper: Path | None,
    helper_args: Sequence[str],
    port: int | None = None,
    wrapper: Path | None = None,
    ready_timeout: float = READY_TIMEOUT,
) -> dict[str, Any]:
    from . import cli  # cli imports this module

    serve = engine == TRANSFORMERS_SERVE
    # Not resolved: a venv's python.exe that is a link would resolve to a Python outside it.
    python, snapshot = Path(os.path.abspath(python)), Path(snapshot).resolve()
    check_names(repo, revision, snapshot)
    if not python.is_file():
        raise LabError("the Python to run is not a file: pass the lab venv's python.exe")
    if lock is not None and not Path(lock).is_file():
        raise LabError("the lock file is not a file")
    vocab = read_hf_vocab(snapshot)
    check_snapshot(vocab, snapshot, serve=serve, mode=mode)
    helper_file = Path(helper or helper_path()).resolve()
    wrapper_file = Path(wrapper or serve_wrapper_path()).resolve() if serve else None
    model = cli.hf_model_info(
        vocab, repo, revision, weights=serve, processor_class=processor_class(snapshot)
    )
    model["snapshot_files"] = snapshot_files(snapshot)
    lock_sha256 = lab.sha256_file(Path(lock)) if lock is not None else None
    run_dir = make_run_dir(None if work is None else Path(work))
    print(f"[i] run folder: {run_dir}", file=sys.stderr)
    if disclosure.inside_git_worktree(out):
        print(
            "[i] --out lies in a git work tree: a record that may not be committed is kept in "
            "the run folder instead",
            file=sys.stderr,
        )
    capture = run_dir / CAPTURE_NAME if serve else None
    roots = path_roots(run_dir, python, snapshot, helper_file, wrapper_file, capture)
    run = _LabRun(engine, mode, python, snapshot, vocab, run_dir, roots)
    try:
        record = run.probe(
            helper=helper_file,
            helper_args=tuple(helper_args),
            wrapper=wrapper_file,
            port=port,
            channels=channels,
            model=model,
            lock_sha256=lock_sha256,
            ready_timeout=ready_timeout,
        )
    except BaseException as err:
        problems = run.shut_down()
        _say_refused(err, problems, run.watch.problems)
        raise
    problems = run.shut_down()
    _network_verdict(record, run.watch)
    # Messages kept with a refused or failed request can name files in the snapshot.
    scrubbed: dict[str, Any] = scrub(record, roots)
    _write_record(scrubbed, Path(out), run_dir)
    if problems:
        raise LabError("the record is written, but " + "; ".join(problems))
    return scrubbed


def run_library(
    python: Path,
    snapshot: Path,
    repo: str,
    revision: str,
    mode: str,
    out: Path,
    *,
    channels: list[str] | None = None,
    lock: Path | None = None,
    work: Path | None = None,
    helper: Path | None = None,
    helper_args: Sequence[str] = (),
) -> dict[str, Any]:
    """Probe transformers' apply_chat_template through the helper; write the record to `out`.

    `mode` is off or on, the library's sanitize_control_tokens. `helper` replaces the
    package's _hf_helper.py and `helper_args` go on its command line, for tests. Returns the
    record as written.
    """
    if mode not in LIBRARY_MODES:
        raise ValueError(f"the library runs in mode {' or '.join(LIBRARY_MODES)}, not {mode!r}")
    return _run(
        TRANSFORMERS,
        python,
        snapshot,
        repo,
        revision,
        mode,
        out,
        channels=channels,
        lock=lock,
        work=work,
        helper=helper,
        helper_args=helper_args,
    )


def run_serve(
    python: Path,
    snapshot: Path,
    repo: str,
    revision: str,
    mode: str,
    out: Path,
    *,
    channels: list[str] | None = None,
    lock: Path | None = None,
    work: Path | None = None,
    port: int = DEFAULT_PORT,
    helper: Path | None = None,
    helper_args: Sequence[str] = (),
    wrapper: Path | None = None,
    ready_timeout: float = READY_TIMEOUT,
) -> dict[str, Any]:
    """Start `transformers serve` on HOST:port, probe it, stop it; write the record to `out`.

    `mode` is default (the tokenizer's own setting) or on (serve started with the
    sanitizer). `helper`, `helper_args` and `wrapper`, which replaces the package's
    _hf_serve.py, are for tests. Returns the record as written.
    """
    if mode not in SERVE_MODES:
        raise ValueError(f"serve runs in mode {' or '.join(SERVE_MODES)}, not {mode!r}")
    if not 0 < port < 65536:
        raise ValueError(f"port {port} is out of range")
    return _run(
        TRANSFORMERS_SERVE,
        python,
        snapshot,
        repo,
        revision,
        mode,
        out,
        channels=channels,
        lock=lock,
        work=work,
        helper=helper,
        helper_args=helper_args,
        port=port,
        wrapper=wrapper,
        ready_timeout=ready_timeout,
    )
