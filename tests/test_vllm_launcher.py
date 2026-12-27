"""The launcher vllm-lab runs in the lab's distro (_vllm_render.py) and its facts script
(_vllm_facts.py), each loaded by path: no module of seamcheck imports them.

The watch, the server's command and the protocol are tested everywhere, over a fake /proc that
prints its tables as the kernel does, in this machine's byte order. Starting and stopping a
server takes Linux, its /proc and a free port 8791: those tests run there only, against a fake
vllm that serves /health.
"""

import base64
import contextlib
import ctypes
import errno
import gc
import hashlib
import http.client
import importlib.util
import io
import ipaddress
import json
import os
import platform
import queue
import re
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta, timezone
from stat import S_IFIFO, S_IFSOCK
from types import ModuleType, SimpleNamespace

import pytest
from test_results import ROOT

from seamcheck import vllm_channels, vllm_lab

SRC = ROOT / "src" / "seamcheck"
LINUX_ONLY = pytest.mark.skipif(sys.platform != "linux", reason="the launcher runs on Linux only")
# The launcher's io_uring filter is x86_64's: on any other machine, main() refuses to run.
X86_64_ONLY = pytest.mark.skipif(
    platform.machine() != "x86_64", reason="the launcher's io_uring filter is x86_64's"
)
VENV = "/lab/venv"
RUN = "/lab/runs/r1"
ANY4 = "0.0.0.0"  # noqa: S104 - test data, nothing binds here
ANY6 = "::"
# ::ffff:127.0.0.1 as this Python prints it.
MAPPED = str(ipaddress.ip_address("::ffff:127.0.0.1"))
LISTEN, ESTABLISHED, TIME_WAIT, CLOSE = 0x0A, 0x01, 0x06, 0x07
SERVER, CHILD = 100, 101
# A thread of the child, and the launcher's own PID, the subreaper of what it starts.
THREAD, LAUNCHER = 201, 50
START = 5000
# Socket inodes: the launcher's own listener, the server's listener and the one its child holds.
OWN, SERVED, HELD = 9000, 7001, 7002
LOG_LINE = "INFO the fake server logs a line before it listens"


def _load(stem):
    spec = importlib.util.spec_from_file_location(f"lab_script{stem}", SRC / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


render = _load("_vllm_render")
facts = _load("_vllm_facts")


# --- a fake /proc ----------------------------------------------------------------------


def hexip(address):
    """An IP as /proc/net prints it: each 32-bit word in hex, in this machine's byte order."""
    packed = ipaddress.ip_address(address).packed
    words = (packed[i : i + 4] for i in range(0, len(packed), 4))
    return "".join(f"{int.from_bytes(word, sys.byteorder):08X}" for word in words)


def row(local, port, remote=None, remote_port=0, state=LISTEN, inode=0):
    """One row of a /proc/net table, its remote end unspecified unless given."""
    if remote is None:
        remote = ANY6 if ipaddress.ip_address(local).version == 6 else ANY4
    return (
        f"   0: {hexip(local)}:{port:04X} {hexip(remote)}:{remote_port:04X} {state:02X} "
        f"00000000:00000000 00:00000000 00000000  1000        0 {inode} 1 0000000000000000 "
        "100 0 0 10 0"
    )


def table(*rows):
    header = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid"
    return "\n".join([f"{header}  timeout inode", *rows]) + "\n"


def other_table(name, *inodes):
    """/proc/net/`name`, one of the tables the server has no use for, with a socket for each
    inode: packet's rows end with the inode, the others' are laid out as udp's."""
    if name != "packet":
        unspecified = ANY6 if name.endswith("6") else ANY4
        return table(*(row(unspecified, 0, state=CLOSE, inode=inode) for inode in inodes))
    header = "sk               RefCnt Type Proto  Iface R Rmem   User   Inode"
    rows = [
        f"0000000000000000 3      3    0003   2     1 0      1000   {inode}" for inode in inodes
    ]
    return "\n".join([header, *rows]) + "\n"


def stat(pid, ppid, start, session, state="S", vsize=4096000, threads=1):
    """A /proc/<pid>/stat line, its command holding parentheses and spaces as a command may."""
    fields = [state, ppid, session, session, 0, -1, 4194560, *[0] * 10, threads, 0, start, vsize]
    return f"{pid} (vllm (render) x) " + " ".join(map(str, [*fields, 100])) + "\n"


def reaped(pid, start):
    """The stat line of a process or a thread reaped since the read found it: it has no parent,
    group, session, memory or threads any more (fs/proc/array.c, do_task_stat)."""
    return stat(pid, 0, start, -1, "X", vsize=0, threads=0)


class FakeProc(render.Proc):
    """/proc as data: files by their parts, processes by PID, their threads, and what a read
    raises. A process's first task has its PID, and the fd folder of its own."""

    def __init__(self):
        self.files = {("net", name): table() for name in render.TABLES}
        self.files[("meminfo",)] = "MemTotal:  6000000 kB\nMemAvailable:  4000000 kB\n"
        self.stats = {}
        # A PID to its other threads: thread ID to the thread's stat.
        self.threads = {}
        # A task ID to its fds' links.
        self.links = {}
        # A task's fd to what it holds at each read of its link and at each pin, one after
        # another, the last for good: the kernel resolves the fd anew at each. None: closed.
        self.reads = {}
        # A socket inode to the protocol sockfs names it by: TCP's unless named here.
        self.protocols = {}
        # Keyed by a read's parts, by ("task", pid), by ("fd", task), by ("link", task, fd), by
        # ("socket", task, fd), the pin, or by "pids".
        self.errors = {}
        # A PID to the stat it has once its fd folder is read: another process's, or None.
        self.exiting = {}
        # The same, once one of its fds is pinned.
        self.exiting_at_pin = {}

    def add(self, pid, ppid, start, session=SERVER, state="S", fds=(), threads=1):
        self.stats[pid] = stat(pid, ppid, start, session, state, threads=threads)
        self.links[pid] = {str(fd): target for fd, target in enumerate(fds)}

    def thread(self, pid, task, start, state="S", vsize=4096000, fds=()):
        """A thread of `pid` with a file table of its own, as unshare(CLONE_FILES) leaves it."""
        self.threads.setdefault(pid, {})[task] = stat(task, 1, start, pid, state, vsize)
        self.links[task] = {str(fd): target for fd, target in enumerate(fds)}

    def read(self, *parts):
        if parts in self.errors:
            raise self.errors[parts]
        if len(parts) == 4 and parts[1] == "task" and parts[3] == "stat" and parts[0] != parts[2]:
            threads = self.threads.get(int(parts[0]), {})
            if int(parts[2]) not in threads:
                raise FileNotFoundError("/".join(parts))
            return threads[int(parts[2])]
        if parts[1:] == ("stat",) or (parts[1:2] == ("task",) and parts[3:] == ("stat",)):
            if int(parts[0]) not in self.stats:
                raise FileNotFoundError(parts[0])
            return self.stats[int(parts[0])]
        if parts not in self.files:
            raise FileNotFoundError("/".join(parts))
        return self.files[parts]

    def pids(self):
        if "pids" in self.errors:
            raise self.errors["pids"]
        return sorted(self.stats)

    def tasks(self, pid):
        if ("task", pid) in self.errors:
            raise self.errors[("task", pid)]
        if pid not in self.stats:
            raise FileNotFoundError(str(pid))
        return [pid, *sorted(self.threads.get(pid, {}))]

    def _exit(self, pid, exiting):
        """`pid` exits as `exiting` says: its stat replaced, or gone; its fd folder is root's."""
        replaced = exiting.pop(pid)
        if replaced is None:
            del self.stats[pid]
        else:
            self.stats[pid] = replaced
        raise PermissionError(errno.EACCES, f"the fd folder of {pid}")

    def fds(self, pid, task):
        if ("fd", task) in self.errors:
            raise self.errors[("fd", task)]
        if task == pid and pid in self.exiting:
            self._exit(pid, self.exiting)
        if pid not in self.stats or (task != pid and task not in self.threads.get(pid, {})):
            raise FileNotFoundError(str(task))
        return list(self.links[task])

    def _target(self, task, fd):
        """What `fd` of `task` holds at this read: its link, or the next of its reads."""
        reads = self.reads.get((task, fd))
        target = (reads.pop(0) if len(reads) > 1 else reads[0]) if reads else self.links[task][fd]
        if target is None:
            raise FileNotFoundError(f"fd {fd} of task {task}")
        return target

    def link(self, pid, task, fd):
        if ("link", task, fd) in self.errors:
            raise self.errors[("link", task, fd)]
        return self._target(task, fd)

    def pinned_socket(self, pid, task, fd):
        """The pin: what `fd` holds at this read, its inode and protocol when it is a socket."""
        if ("socket", task, fd) in self.errors:
            raise self.errors[("socket", task, fd)]
        if pid in self.exiting_at_pin:
            self._exit(pid, self.exiting_at_pin)
        match = re.fullmatch(r"socket:\[([0-9]+)\]", self._target(task, fd))
        if match is None:
            return None
        inode = int(match.group(1))
        return inode, self.protocols.get(inode, "TCP")


SERVER_ROW = row("127.0.0.1", 8791, inode=SERVED)


def fake(tcp=(SERVER_ROW,), tcp6=(), udp=(), udp6=(), own=True):
    """The server, PID 100, listening on 127.0.0.1:8791, and its child, PID 101, holding socket
    HELD; the launcher's own listener shows in tcp unless `own` is false."""
    proc = FakeProc()
    own_rows = [row("127.0.0.1", 41000, inode=OWN)] if own else []
    proc.files[("net", "tcp")] = table(*own_rows, *tcp)
    proc.files[("net", "tcp6")] = table(*tcp6)
    proc.files[("net", "udp")] = table(*udp)
    proc.files[("net", "udp6")] = table(*udp6)
    proc.add(SERVER, 1, START, fds=["/dev/null", "pipe:[7]", f"socket:[{SERVED}]"])
    proc.add(CHILD, SERVER, START + 50, fds=["/dev/null", f"socket:[{HELD}]", "anon_inode:[x]"])
    return proc


def watching(proc, listening=True):
    """A watch over the server's tree, once the server is ready unless `listening` is false. As
    in a run, the tree of the facts script, which is gone, comes first."""
    watch = render.Watch(proc, OWN)
    watch.trees = (render.Tree(proc, 90, START - 10), render.Tree(proc, SERVER, START))
    watch.server_listening = listening
    return watch


def look_with(name, sock):
    """One look of the ready server's watch, with the row `sock` added to /proc/net/`name`."""
    tables = {"tcp": [SERVER_ROW]}
    tables.setdefault(name, []).append(sock)
    return watching(fake(**tables)).look()


# --- reading /proc -------------------------------------------------------------------


@pytest.mark.skipif(sys.byteorder != "little", reason="rows as a little-endian kernel prints them")
def test_rows_read_as_a_little_endian_kernel_prints_them():
    header = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid"
    v4 = (
        "   0: 0100007F:2257 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000"
        "        0 4242 1 0000000000000000 100 0 0 10 0"
    )
    v6 = (
        "   0: 0000000000000000FFFF00000100007F:2257 00000000000000000000000001000000:0050 01"
        " 00000000:00000000 00:00000000 00000000  1000        0 4343 1 0000000000000000 20 4 0"
    )
    loopback, mapped = ipaddress.ip_address("127.0.0.1"), ipaddress.ip_address(MAPPED)
    assert render.parse_table("tcp", f"{header}\n{v4}\n") == [
        render.Socket("tcp", loopback, 8791, ipaddress.ip_address(ANY4), 0, LISTEN, 4242)
    ]
    assert render.parse_table("tcp6", f"{header}\n{v6}\n") == [
        render.Socket("tcp6", mapped, 8791, ipaddress.ip_address("::1"), 80, ESTABLISHED, 4343)
    ]


@pytest.mark.parametrize("name", ["tcp", "tcp6", "udp", "udp6"])
def test_each_table_reads_its_rows(name):
    v6 = name.endswith("6")
    local = ipaddress.ip_address(MAPPED if v6 else "127.0.0.1")
    remote = ipaddress.ip_address("2001:db8::7" if v6 else "192.0.2.7")
    unspecified = ipaddress.ip_address(ANY6 if v6 else ANY4)
    text = table(
        row(str(local), 8791, inode=7), row(str(local), 50000, str(remote), 443, ESTABLISHED, 8)
    )
    assert render.parse_table(name, text) == [
        render.Socket(name, local, 8791, unspecified, 0, LISTEN, 7),
        render.Socket(name, local, 50000, remote, 443, ESTABLISHED, 8),
    ]


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("tcp", "", "has no header"),
        ("tcp", "local_address rem_address\n", "has no header"),
        ("tcp", table("   0: 0100007F:2257 00000000:0000 0A"), "a line that cannot be read"),
        ("tcp", table(row("127.0.0.1", 80).replace(" 0A ", " XY ")), "a line that cannot be read"),
        ("tcp", table(row("127.0.0.1", 80, inode=5).replace(" 5 1 ", " x 1 ")), "cannot be read"),
        ("tcp", table(row("::1", 80)), "not an IPv4 address"),
        ("tcp6", table(row("127.0.0.1", 80)), "not an IPv6 address"),
        ("udp", table(row("127.0.0.1", 80).replace(":0050 ", ":50 ")), "not an IPv4 address"),
        ("raw", table(), "no such table"),
    ],
)
def test_text_that_is_not_a_table_raises(name, text, message):
    with pytest.raises(ValueError, match=message):
        render.parse_table(name, text)


@pytest.mark.parametrize("name", render.OTHER_TABLES)
def test_each_other_table_reads_its_inodes(name):
    assert render.table_inodes(name, other_table(name, 7, 8)) == [7, 8]
    assert render.table_inodes(name, other_table(name)) == []


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("tcp", table(), "no such table"),
        ("raw", "", "has no header"),
        ("raw", other_table("packet"), "has no header"),
        ("packet", table(), "has no header"),
        ("raw", table("   0: 0100007F:0001 00000000:0000 07"), "a line that cannot be read"),
        ("raw", other_table("raw", 5).replace(" 5 1 ", " x 1 "), "a line that cannot be read"),
        ("raw", other_table("raw", 5).replace("   0: ", "   0 "), "a line that cannot be read"),
        ("packet", other_table("packet", 9).replace(" 9\n", " x\n"), "cannot be read"),
    ],
)
def test_text_that_is_not_another_table_raises(name, text, message):
    with pytest.raises(ValueError, match=message):
        render.table_inodes(name, text)


def test_a_stat_line_reads_after_the_commands_last_parenthesis():
    assert render.parse_stat(stat(4242, 1, 777, 4242, "Z", 0, threads=3)) == render.Stat(
        "Z", 1, 4242, 4242, 777, 0, 3
    )
    with pytest.raises(ValueError, match="cannot be read"):
        render.parse_stat("4242 (vllm S 1 2 3")
    with pytest.raises(ValueError, match="not a number"):
        render.parse_stat(stat(4242, "x", 777, 4242))
    with pytest.raises(ValueError, match="not a number"):
        render.parse_stat(stat(4242, 1, 777, 4242, vsize=-1))
    with pytest.raises(ValueError, match="not a number"):
        render.parse_stat(stat(4242, 1, 777, 4242, threads="x"))


def test_the_stat_of_a_process_reaped_as_it_is_read_says_that_it_is_gone():
    with pytest.raises(ProcessLookupError, match="reaped"):
        render.parse_stat(reaped(4242, 777))
    # A session of -1 beside a parent is nothing the kernel prints.
    with pytest.raises(ValueError, match="not a number"):
        render.parse_stat(stat(4242, 1, 777, -1))


@pytest.mark.parametrize(
    ("state", "threads", "exited"),
    [("S", 1, False), ("R", 4, False), ("Z", 1, True), ("X", 1, True), ("Z", 3, False)],
)
def test_a_zombie_has_exited_unless_other_threads_of_it_run(state, threads, exited):
    assert render._exited(render.parse_stat(stat(4242, 1, 777, 4242, state, threads=threads))) is (
        exited
    )


def test_memory_is_read_in_bytes():
    assert render.mem_available("MemTotal: 2 kB\nMemAvailable:   3 kB\n") == 3 * 1024
    assert render.status_bytes("Name:\tx\nVmHWM:\t  10 kB\n", "VmHWM") == 10 * 1024
    assert render.status_bytes("Name:\tzombie\n", "VmRSS") == 0
    with pytest.raises(ValueError, match="no MemAvailable"):
        render.mem_available("MemTotal: 2 kB\n")
    with pytest.raises(ValueError, match="cannot read"):
        render.mem_available("MemAvailable: 3 MB\n")


# --- the rules -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "sock", "problem"),
    [
        ("tcp", row(ANY4, 8791, inode=HELD), "process 101 listens on 0.0.0.0:8791"),
        ("tcp", row("127.0.0.2", 8000, inode=HELD), "process 101 listens on 127.0.0.2:8000"),
        # A TCP socket with no remote end is held to a listener's rule, whatever its state.
        (
            "tcp",
            row("10.0.0.5", 8000, state=CLOSE, inode=HELD),
            "process 101 listens on 10.0.0.5:8000",
        ),
        ("tcp6", row(ANY6, 8791, inode=HELD), "process 101 listens on [::]:8791"),
        ("tcp6", row("::1", 8791, inode=HELD), "process 101 listens on [::1]:8791"),
        (
            "tcp",
            row("10.0.0.5", 50000, "192.0.2.7", 443, ESTABLISHED, HELD),
            "process 101 has a connection to 192.0.2.7:443",
        ),
        (
            "tcp6",
            row("2001:db8::5", 50000, "2001:db8::7", 443, ESTABLISHED, HELD),
            "process 101 has a connection to [2001:db8::7]:443",
        ),
        (
            "udp",
            row(ANY4, 5353, state=CLOSE, inode=HELD),
            "process 101 has a UDP socket on 0.0.0.0:5353",
        ),
        (
            "udp",
            row("127.0.0.1", 40000, "192.0.2.53", 53, ESTABLISHED, HELD),
            "process 101 has a UDP connection to 192.0.2.53:53",
        ),
        (
            "udp6",
            row(ANY6, 5353, state=CLOSE, inode=HELD),
            "process 101 has a UDP socket on [::]:5353",
        ),
        (
            "udp6",
            row("::1", 5353, state=CLOSE, inode=HELD),
            "process 101 has a UDP socket on [::1]:5353",
        ),
    ],
)
def test_a_socket_the_rules_refuse_trips_the_watch(name, sock, problem):
    assert look_with(name, sock).problems == [problem]


@pytest.mark.parametrize(
    ("name", "sock"),
    [
        ("tcp6", row(MAPPED, 8792, inode=HELD)),
        ("tcp", row("127.0.0.1", 50000, "127.0.0.5", 80, ESTABLISHED, HELD)),
        ("tcp6", row("::1", 50000, "::1", 80, ESTABLISHED, HELD)),
        ("tcp6", row(MAPPED, 50000, "::ffff:127.0.0.9", 80, ESTABLISHED, HELD)),
        ("udp", row("127.0.0.1", 40000, state=CLOSE, inode=HELD)),
        ("udp", row("127.0.0.1", 40000, "127.0.0.53", 53, ESTABLISHED, HELD)),
        ("udp6", row(MAPPED, 40000, state=CLOSE, inode=HELD)),
        # Another distro's sockets, which the shared namespace shows: not the tree's inodes.
        ("tcp", row(ANY4, 9999, inode=555)),
        ("udp", row(ANY4, 53, state=CLOSE, inode=556)),
        # A closed connection waiting out its time holds no inode at all.
        ("tcp", row("10.0.0.5", 50000, "192.0.2.7", 443, TIME_WAIT, 0)),
    ],
)
def test_a_socket_the_rules_accept_leaves_the_watch_quiet(name, sock):
    assert look_with(name, sock).problems == []


# --- socket protocols ----------------------------------------------------------------

# The names sockfs gives sockets, each its struct proto's (net/socket.c, sock_alloc_file), as
# Linux v6.6 and v7.3 have them; with the table that judges the protocol, LOCAL for one that
# stays on the machine, and None for one no rule judges.
LOCAL = "local"
KERNEL_PROTOCOLS = [
    # net/unix/af_unix.c: unix_dgram_proto, for datagram and seqpacket sockets, and since Linux
    # 5.15 unix_stream_proto for stream sockets; before, unix_proto named them all "UNIX".
    ("UNIX", LOCAL),
    ("UNIX-STREAM", LOCAL),
    ("NETLINK", LOCAL),  # net/netlink/af_netlink.c: netlink_proto
    ("TCP", "tcp"),  # net/ipv4/tcp_ipv4.c: tcp_prot
    ("TCPv6", "tcp6"),  # net/ipv6/tcp_ipv6.c: tcpv6_prot
    ("UDP", "udp"),  # net/ipv4/udp.c: udp_prot
    ("UDPv6", "udp6"),  # net/ipv6/udp.c: udpv6_prot
    # net/ipv4/udplite.c and net/ipv6/udplite.c, which Linux 7.1 removed.
    ("UDP-Lite", "udplite"),
    ("UDPLITEv6", "udplite6"),
    ("RAW", "raw"),  # net/ipv4/raw.c: raw_prot
    ("RAWv6", "raw6"),  # net/ipv6/raw.c: rawv6_prot
    ("PING", "icmp"),  # net/ipv4/ping.c: ping_prot
    ("PINGv6", "icmp6"),  # net/ipv6/ping.c: pingv6_prot
    ("PACKET", "packet"),  # net/packet/af_packet.c: packet_proto
    ("AF_VSOCK", None),  # net/vmw_vsock/af_vsock.c: vsock_proto
    ("SCTP", None),  # net/sctp/socket.c: sctp_prot
    ("SCTPv6", None),  # net/sctp/socket.c: sctpv6_prot
    ("MPTCP", None),  # net/mptcp/protocol.c: mptcp_prot
    ("MPTCPv6", None),  # net/mptcp/protocol.c: mptcp_v6_prot, named in mptcp_proto_v6_init
    ("", None),  # net/socket.c: a socket that had no sock when its file was made
]


def holding(protocol, **tables):
    """fake(**tables), the child's socket HELD of `protocol`."""
    proc = fake(**tables)
    proc.protocols[HELD] = protocol
    return proc


def test_the_kernels_protocols_fall_in_their_classes():
    assert render.LOCAL_PROTOCOLS == {name for name, where in KERNEL_PROTOCOLS if where == LOCAL}
    assert render.TABLE_PROTOCOLS == {
        where: name for name, where in KERNEL_PROTOCOLS if where not in (LOCAL, None)
    }
    assert set(render.TABLE_PROTOCOLS) == {*render.TABLES, *render.OTHER_TABLES}
    held = [render.Held(CHILD, HELD, name) for name, _ in KERNEL_PROTOCOLS]
    assert render.protocol_problems(held) == sorted(
        f"process 101 has a socket of protocol {name!r}"
        for name, where in KERNEL_PROTOCOLS
        if where is None
    )


@pytest.mark.parametrize("protocol", sorted(render.LOCAL_PROTOCOLS))
def test_a_local_only_socket_leaves_the_watch_quiet(protocol):
    assert watching(holding(protocol)).look() == render.Look([], ["127.0.0.1:8791"])


@pytest.mark.parametrize(
    ("name", "problem"),
    [
        ("tcp", "process 101 listens on 0.0.0.0:9000"),
        ("tcp6", "process 101 listens on [::]:9000"),
        ("udp", "process 101 has a UDP socket on 0.0.0.0:9000"),
        ("udp6", "process 101 has a UDP socket on [::]:9000"),
        *((name, f"process 101 has a socket in /proc/net/{name}") for name in render.OTHER_TABLES),
    ],
)
def test_a_socket_of_a_tables_protocol_is_judged_by_its_table(name, problem):
    protocol = render.TABLE_PROTOCOLS[name]
    # Absent from its table, the socket can carry no traffic until it appears there.
    assert watching(holding(protocol)).look().problems == []
    if name in render.OTHER_TABLES:
        proc = holding(protocol)
        proc.files[("net", name)] = other_table(name, HELD)
    else:
        unspecified = ANY6 if name.endswith("6") else ANY4
        tables = {"tcp": [SERVER_ROW]}
        tables.setdefault(name, []).append(row(unspecified, 9000, state=CLOSE, inode=HELD))
        proc = holding(protocol, **tables)
    assert watching(proc).look().problems == [problem]


@pytest.mark.parametrize("protocol", [name for name, where in KERNEL_PROTOCOLS if where is None])
def test_a_socket_of_any_other_protocol_trips_the_watch(protocol):
    assert watching(holding(protocol)).look().problems == [
        f"process 101 has a socket of protocol {protocol!r}"
    ]


def test_a_threads_socket_of_another_protocol_trips_the_watch():
    # In the thread's own file table only (unshare(CLONE_FILES)).
    proc = fake()
    proc.thread(CHILD, THREAD, START + 60, fds=["socket:[8000]"])
    proc.protocols[8000] = "AF_VSOCK"
    assert watching(proc).look().problems == ["process 101 has a socket of protocol 'AF_VSOCK'"]


@pytest.mark.parametrize(
    "error", [FileNotFoundError(errno.ENOENT, "gone"), ProcessLookupError(errno.ESRCH, "gone")]
)
def test_a_socket_whose_fd_goes_before_it_is_pinned_is_skipped(error):
    proc = holding("AF_VSOCK")
    proc.errors[("socket", CHILD, "1")] = error
    assert watching(proc).look() == render.Look([], ["127.0.0.1:8791"])


def test_a_process_that_exits_before_its_socket_is_pinned_is_skipped():
    proc = holding("AF_VSOCK")
    # Its memory let go between the link and the pin: its fd folder is root's now (EACCES).
    proc.exiting_at_pin[CHILD] = stat(CHILD, SERVER, START + 50, SERVER, "R", vsize=0)
    assert watching(proc).look() == render.Look([], ["127.0.0.1:8791"])


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(errno.EPERM, "not permitted"),
        # Denied while the task still runs: the watch cannot tell it from a hidden socket.
        PermissionError(errno.EACCES, "denied"),
        OSError(errno.EOPNOTSUPP, "not supported"),
    ],
)
def test_a_socket_that_cannot_be_pinned_and_read_trips_the_watch(error):
    proc = fake()
    proc.errors[("socket", CHILD, "1")] = error
    assert watching(proc).look().problems == [
        f"the network watch could not look: {type(error).__name__}: {error}"
    ]


def test_only_an_fd_whose_link_names_a_socket_is_pinned():
    # A pin opens and fstats the file, which its filesystem may answer late or with an error:
    # fake()'s files that are no sockets, /dev/null, a pipe and an anon inode, are never pinned.
    proc = fake()
    for task, fd in ((SERVER, "0"), (SERVER, "1"), (CHILD, "0"), (CHILD, "2")):
        proc.errors[("socket", task, fd)] = PermissionError(errno.EPERM, "pinned a non-socket")
    assert watching(proc).look() == render.Look([], ["127.0.0.1:8791"])


@pytest.mark.parametrize(
    ("protocol", "tcp", "problem"),
    [
        ("AF_VSOCK", [SERVER_ROW], "process 101 has a socket of protocol 'AF_VSOCK'"),
        # Judged by its table under its own inode.
        ("TCP", [SERVER_ROW, row(ANY4, 9000, inode=8000)], "process 101 listens on 0.0.0.0:9000"),
    ],
)
def test_a_socket_pinned_after_its_fd_took_another_is_judged_as_itself(protocol, tcp, problem):
    # Between the link and the pin, fd 1 was closed and its number reused by socket 8000: the
    # pinned file is 8000's, so the look keeps 8000, by its own inode and protocol.
    proc = holding("UNIX-STREAM", tcp=tcp)
    proc.protocols[8000] = protocol
    proc.reads[(CHILD, "1")] = [f"socket:[{HELD}]", "socket:[8000]"]
    assert watching(proc).look().problems == [problem]


def test_each_fds_socket_is_kept_so_that_none_hides_another():
    # HELD, an AF_VSOCK socket, is in a thread's own file table too; that fd is closed and its
    # number reused by TCP socket 8000 between its link and its pin: the look keeps 8000 for
    # the thread's fd and HELD for the child's.
    proc = holding("AF_VSOCK")
    proc.thread(CHILD, THREAD, START + 60, fds=[f"socket:[{HELD}]"])
    proc.reads[(THREAD, "0")] = [f"socket:[{HELD}]", "socket:[8000]"]
    assert watching(proc).look().problems == ["process 101 has a socket of protocol 'AF_VSOCK'"]


@pytest.mark.parametrize("then", ["/etc/hosts", None])
def test_a_socket_whose_fd_takes_another_file_before_it_is_pinned_is_skipped(then):
    # getaddrinfo closed its NETLINK socket and opened /etc/hosts at the same fd: the pinned
    # file is no socket, or the fd is closed by the pin.
    proc = holding("NETLINK")
    proc.reads[(CHILD, "1")] = [f"socket:[{HELD}]", then]
    assert watching(proc).look() == render.Look([], ["127.0.0.1:8791"])


# The pin in Linux, at v6.6's line, then v7.3's: an O_PATH open follows the fd's link (fs/namei.c,
# do_o_path: 3765, 4967; fs/proc/base.c: 1741, 1800; fs/proc/fd.c: 169, 174) and never calls the
# socket's open, which fails with ENXIO (fs/inode.c: 143, 208; fs/open.c: 886, 947).
class FakeOs:
    """os as Proc.pinned_socket uses it, faked: each open of a path in `files` gives a new fd,
    for which fstat and getxattr answer as `files` says; each open's flags and each close are
    noted."""

    O_PATH, O_CLOEXEC = 0o10000000, 0o2000000  # Linux's, on x86

    def __init__(self, files):
        # A path to its file's mode, its inode and the name getxattr gives, or what it raises.
        self.files = files
        self.opened = {}
        self.flags = []
        self.closed = []

    def open(self, path, flags):
        self.flags.append(flags)
        if path not in self.files:
            raise FileNotFoundError(errno.ENOENT, path)
        fd = 100 + len(self.opened)
        self.opened[fd] = path
        return fd

    def fstat(self, fd):
        mode, inode, _ = self.files[self.opened[fd]]
        return SimpleNamespace(st_mode=mode, st_ino=inode)

    def getxattr(self, path, attribute):
        # fgetxattr refuses an O_PATH fd (fs/file.c, fdget: 1030, 1206), but fget_task takes it
        # (945, 1128) for its link under /proc/thread-self (fs/proc/thread_self.c: 11, 11), and
        # sockfs names the socket (net/socket.c: 370, 403; system.* is open, fs/xattr.c: 114, 126).
        fd = int(path.rpartition("/")[2])
        assert (path, attribute) == (f"/proc/thread-self/fd/{fd}", "system.sockprotoname")
        name = self.files[self.opened[fd]][2]
        if isinstance(name, OSError):
            raise name
        return name

    def close(self, fd):
        self.closed.append(fd)


def test_the_pin_reads_one_file_and_closes_it_whatever_happens(monkeypatch):
    fd_path = "/proc/101/task/201/fd/"
    files = {
        f"{fd_path}1": (S_IFSOCK | 0o777, HELD, b"UNIX-STREAM\0"),
        f"{fd_path}2": (S_IFIFO | 0o600, 7, None),
        f"{fd_path}3": (S_IFSOCK | 0o777, 8000, OSError(errno.EOPNOTSUPP, "no such name")),
    }
    fake_os = FakeOs(files)
    monkeypatch.setattr(render, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(render, "os", fake_os)
    proc = render.Proc()
    assert proc.pinned_socket(CHILD, THREAD, "1") == (HELD, "UNIX-STREAM")
    assert proc.pinned_socket(CHILD, THREAD, "2") is None
    with pytest.raises(OSError, match="no such name"):
        proc.pinned_socket(CHILD, THREAD, "3")
    with pytest.raises(FileNotFoundError):
        proc.pinned_socket(CHILD, THREAD, "4")
    # Each open follows the fd's link (no O_NOFOLLOW), and each pinned fd is closed once.
    assert fake_os.flags == [FakeOs.O_PATH | FakeOs.O_CLOEXEC] * 4
    assert fake_os.closed == [100, 101, 102]


class FakeSocket:
    """A socket of the start's self-test, faked by a new file at `path`, open at an fd of this
    process; it notes that it was closed."""

    def __init__(self, path):
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL)
        self.closed = False

    def fileno(self):
        return self.fd

    def close(self):
        if not self.closed:
            os.close(self.fd)
        self.closed = True


def own_fakes(proc, folder, *protocols):
    """The self-test's sockets as own_sockets opens them, faked: for each (class, protocol), a
    file in `folder` whose fd, in this thread's own task in `proc`, pins as a socket of
    `protocol` with the file's own inode. Each is named by its place, from 3."""
    task = threading.get_native_id()
    sockets = []
    for place, (allowed, protocol) in enumerate(protocols, start=3):
        sock = FakeSocket(folder / f"socket-{place}")
        inode = os.fstat(sock.fileno()).st_ino
        proc.links.setdefault(task, {})[str(sock.fileno())] = f"socket:[{inode}]"
        proc.protocols[inode] = protocol
        sockets.append(render.OwnSocket(f"socket {place}", sock, allowed))
    return sockets


# own_sockets' classes, in its order: a stream socketpair, a datagram one, TCP, UDP and netlink.
SELF_TEST_CLASSES = [
    *[render.LOCAL_PROTOCOLS] * 4,
    *[render.JUDGED_PROTOCOLS] * 2,
    render.LOCAL_PROTOCOLS,
]


@pytest.mark.parametrize(
    ("protocols", "refusal"),
    [
        (["UNIX-STREAM", "UNIX-STREAM", "UNIX", "UNIX", "TCP", "UDP", "NETLINK"], None),
        # Before Linux 5.15, every AF_UNIX socket was "UNIX".
        (["UNIX", "UNIX", "UNIX", "UNIX", "TCP", "UDP", "NETLINK"], None),
        (
            ["UNIX-STREAM", "UNIX-STREAM", "UNIX", "UNIX", "UNIX", "UDP", "NETLINK"],
            "the watch reads socket 7 as 'UNIX', outside its class",
        ),
        (
            ["UNIX-STREAM", "UNIX-STREAM", "UNIX", "UNIX", "TCP", "UDP", "AF_VSOCK"],
            "the watch reads socket 9 as 'AF_VSOCK', outside its class",
        ),
        (
            ["", "UNIX-STREAM", "UNIX", "UNIX", "TCP", "UDP", "NETLINK"],
            "the watch reads socket 3 as '', outside its class",
        ),
    ],
)
def test_the_start_self_test_holds_each_socket_to_its_class(
    monkeypatch, tmp_path, protocols, refusal
):
    proc = FakeProc()
    sockets = own_fakes(proc, tmp_path, *zip(SELF_TEST_CLASSES, protocols, strict=True))
    monkeypatch.setattr(render, "own_sockets", lambda: sockets)
    if refusal is None:
        render.prove_protocols(proc)
    else:
        with pytest.raises(OSError, match=re.escape(refusal)):
            render.prove_protocols(proc)
    assert all(own.sock.closed for own in sockets)


SELF_TEST_NAMES = ["UNIX-STREAM", "UNIX-STREAM", "UNIX", "UNIX", "TCP", "UDP", "NETLINK"]


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(errno.EPERM, "not permitted"),
        OSError(errno.EOPNOTSUPP, "not supported"),
        FileNotFoundError(errno.ENOENT, "gone"),
    ],
)
def test_the_start_self_test_refuses_a_protocol_it_cannot_read(monkeypatch, tmp_path, error):
    proc = FakeProc()
    sockets = own_fakes(proc, tmp_path, *zip(SELF_TEST_CLASSES, SELF_TEST_NAMES, strict=True))
    proc.errors[("socket", threading.get_native_id(), str(sockets[4].sock.fileno()))] = error
    monkeypatch.setattr(render, "own_sockets", lambda: sockets)
    with pytest.raises(OSError, match=re.escape(f"the protocol of socket 7: {error}")):
        render.prove_protocols(proc)
    assert all(own.sock.closed for own in sockets)


@pytest.mark.parametrize("then", ["/dev/null", "another socket"])
def test_the_start_self_test_refuses_a_socket_pinned_as_anything_but_itself(
    monkeypatch, tmp_path, then
):
    proc = FakeProc()
    sockets = own_fakes(proc, tmp_path, *zip(SELF_TEST_CLASSES, SELF_TEST_NAMES, strict=True))
    fd = sockets[4].sock.fileno()
    own_inode = os.fstat(fd).st_ino
    other = max(os.fstat(own.sock.fileno()).st_ino for own in sockets) + 1
    proc.protocols[other] = "UNIX"
    if then == "/dev/null":
        refusal = "the watch does not read socket 7 as a socket"
    else:
        then = f"socket:[{other}]"
        refusal = f"the watch reads socket 7 as inode {other}, not its own {own_inode}"
    task = threading.get_native_id()
    proc.reads[(task, str(fd))] = [then]
    # The inode, like the protocol, comes from the pin alone: the self-test reads no link.
    proc.errors[("link", task, str(fd))] = PermissionError(errno.EACCES, "no link is read")
    monkeypatch.setattr(render, "own_sockets", lambda: sockets)
    with pytest.raises(OSError, match=re.escape(refusal)):
        render.prove_protocols(proc)
    assert all(own.sock.closed for own in sockets)


@pytest.mark.skipif(sys.platform == "linux", reason="the launcher runs on Linux")
def test_sockets_are_pinned_on_linux_only():
    with pytest.raises(OSError, match="Linux only"):
        render.Proc().pinned_socket(1, 1, "0")
    with pytest.raises(OSError, match="Linux only"):
        render.own_sockets()


@LINUX_ONLY
def test_the_pin_reads_real_sockets_by_their_inodes_and_protocols():
    # Linux 5.15 gave AF_UNIX stream sockets a name of their own.
    release = tuple(int(part) for part in re.findall(r"[0-9]+", platform.release())[:2])
    stream = "UNIX-STREAM" if release >= (5, 15) else "UNIX"
    proc, pid, task = render.Proc(), os.getpid(), threading.get_native_id()
    # Garbage from earlier tests may hold fds that a collection between the two reads would close.
    gc.collect()
    before = sorted(os.listdir("/proc/thread-self/fd"))
    sockets = render.own_sockets()
    try:
        pins = [proc.pinned_socket(pid, task, str(own.sock.fileno())) for own in sockets]
        inodes = [os.fstat(own.sock.fileno()).st_ino for own in sockets]
    finally:
        for own in sockets:
            own.sock.close()
    assert [own.allowed for own in sockets] == SELF_TEST_CLASSES
    names = [stream, stream, "UNIX", "UNIX", "TCP", "UDP", "NETLINK"]
    assert pins == list(zip(inodes, names, strict=True))
    # A file that is no socket: a pipe.
    read_end, write_end = os.pipe()
    try:
        assert proc.pinned_socket(pid, task, str(read_end)) is None
    finally:
        os.close(read_end)
        os.close(write_end)
    # Every pinned fd was closed.
    assert sorted(os.listdir("/proc/thread-self/fd")) == before
    render.prove_protocols(proc)


@LINUX_ONLY
def test_a_pinned_socket_reads_as_itself_once_its_fd_is_closed():
    proc, pid, task = render.Proc(), os.getpid(), threading.get_native_id()
    first = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    number, inode = first.fileno(), os.fstat(first.fileno()).st_ino
    pinned = os.open(f"/proc/{pid}/task/{task}/fd/{number}", os.O_PATH | os.O_CLOEXEC)
    try:
        first.close()
        # Only the pin holds the socket now, and its fd number is free for the next.
        second = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            assert proc.pinned_socket(pid, task, str(pinned)) == (inode, "UDP")
            assert proc.pinned_socket(pid, task, str(second.fileno())) == (
                os.fstat(second.fileno()).st_ino,
                "TCP",
            )
        finally:
            second.close()
    finally:
        os.close(pinned)


@LINUX_ONLY
@X86_64_ONLY
def test_the_launcher_exits_2_when_its_self_test_fails():
    # In a process of its own: main() makes the process a subreaper and installs the filter.
    path = str(SRC / "_vllm_render.py")
    script = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('launcher', {path!r})\n"
        "launcher = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(launcher)\n"
        "def refuse(proc):\n"
        "    raise OSError('the watch reads socket 7 as UNIX, outside its class')\n"
        "launcher.prove_protocols = refuse\n"
        "sys.exit(launcher.main())\n"
    )
    out = subprocess.run(  # noqa: S603 - this test's own Python, fixed arguments
        [sys.executable, "-I", "-c", script],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert out.returncode == 2
    assert out.stderr == b"_vllm_render.py: the watch reads socket 7 as UNIX, outside its class\n"


# --- the io_uring filter -------------------------------------------------------------

# include/uapi/linux/elf-em.h, lines 9, 31 and 46 in v6.6 and v7.3; include/uapi/linux/audit.h,
# __AUDIT_ARCH_64BIT and __AUDIT_ARCH_LE at 385-386 in v6.6 and 393-394 in v7.3.
EM_386, EM_X86_64, EM_AARCH64 = 3, 62, 183
AUDIT_64BIT, AUDIT_LE = 0x80000000, 0x40000000
X86_64, I386 = EM_X86_64 | AUDIT_64BIT | AUDIT_LE, EM_386 | AUDIT_LE
AARCH64 = EM_AARCH64 | AUDIT_64BIT | AUDIT_LE  # audit.h: AUDIT_ARCH_AARCH64, 388 and 396
X32 = 0x40000000
# The filter's constants as Linux v6.6 and v7.3 both define them: each with its file and its
# line in v6.6, then in v7.3.
KERNEL_CONSTANTS = [
    ("SECCOMP_MODE_FILTER", 2, "include/uapi/linux/seccomp.h:12, 12"),
    ("SECCOMP_SET_MODE_FILTER", 1, "include/uapi/linux/seccomp.h:16, 16"),
    ("SECCOMP_FILTER_FLAG_TSYNC", 1 << 0, "include/uapi/linux/seccomp.h:21, 21"),
    ("SECCOMP_RET_KILL_PROCESS", 0x80000000, "include/uapi/linux/seccomp.h:38, 38"),
    ("SECCOMP_RET_ERRNO", 0x00050000, "include/uapi/linux/seccomp.h:42, 42"),
    ("SECCOMP_RET_ALLOW", 0x7FFF0000, "include/uapi/linux/seccomp.h:46, 46"),
    # struct seccomp_data (seccomp.h:62-67, both): int nr, then __u32 arch.
    ("NR_OFFSET", 0, "include/uapi/linux/seccomp.h:63, 63"),
    ("ARCH_OFFSET", 4, "include/uapi/linux/seccomp.h:64, 64"),
    ("AUDIT_ARCH_I386", I386, "include/uapi/linux/audit.h:403, 411"),
    ("AUDIT_ARCH_X86_64", X86_64, "include/uapi/linux/audit.h:440, 448"),
    ("X32_SYSCALL_BIT", X32, "arch/x86/include/uapi/asm/unistd.h:13, 13"),
    ("NR_GETPID", 39, "arch/x86/entry/syscalls/syscall_64.tbl:50, 51"),
    ("NR_SECCOMP", 317, "arch/x86/entry/syscalls/syscall_64.tbl:328, 329"),
    ("NR_IO_URING_SETUP", 425, "arch/x86/entry/syscalls/syscall_64.tbl:349, 352"),
    ("NR_IO_URING_ENTER", 426, "arch/x86/entry/syscalls/syscall_64.tbl:350, 353"),
    ("NR_IO_URING_REGISTER", 427, "arch/x86/entry/syscalls/syscall_64.tbl:351, 354"),
    ("PR_SET_CHILD_SUBREAPER", 36, "include/uapi/linux/prctl.h:158, 158"),
    ("PR_SET_NO_NEW_PRIVS", 38, "include/uapi/linux/prctl.h:175, 175"),
    ("ENOSYS", 38, "include/uapi/asm-generic/errno.h:18, 18"),
    ("BPF_LD", 0x00, "include/uapi/linux/bpf_common.h:7, 7"),
    ("BPF_JMP", 0x05, "include/uapi/linux/bpf_common.h:12, 12"),
    ("BPF_RET", 0x06, "include/uapi/linux/bpf_common.h:13, 13"),
    ("BPF_W", 0x00, "include/uapi/linux/bpf_common.h:18, 18"),
    ("BPF_ABS", 0x20, "include/uapi/linux/bpf_common.h:24, 24"),
    ("BPF_JEQ", 0x10, "include/uapi/linux/bpf_common.h:45, 45"),
    ("BPF_JSET", 0x40, "include/uapi/linux/bpf_common.h:48, 48"),
    ("BPF_K", 0x00, "include/uapi/linux/bpf_common.h:50, 50"),
    ("BPF_MAXINSNS", 4096, "include/uapi/linux/bpf_common.h:54, 54"),
]


@pytest.mark.parametrize(("name", "value", "where"), KERNEL_CONSTANTS)
def test_the_filters_constants_are_the_kernels(name, value, where):
    assert getattr(render, name) == value, where


# The opcodes of the four instructions a seccomp filter may use here, from bpf_common.h:
# BPF_LD|BPF_W|BPF_ABS, BPF_JMP|BPF_JEQ|BPF_K, BPF_JMP|BPF_JSET|BPF_K and BPF_RET|BPF_K.
LD_W_ABS, JEQ_K, JSET_K, RET_K = 0x20, 0x15, 0x45, 0x06
# struct seccomp_data, 64 bytes: nr, arch, instruction_pointer and six arguments.
SECCOMP_DATA = struct.Struct("=iIQ6Q")
ALLOWED, KILLED = 0x7FFF0000, 0x80000000
DENIED = 0x00050000 | 38  # SECCOMP_RET_ERRNO with Linux's ENOSYS


def instructions(packed):
    """A packed program as struct sock_filter's fields: code, jt, jf and k."""
    return list(struct.iter_unpack("=HBBI", packed))


def run_filter(packed, nr, arch):
    """The answer of a packed program to call `nr` of `arch`, run as the kernel runs a seccomp
    filter (kernel/seccomp.c, seccomp_run_filters: v6.6 406, v7.3 404): a load reads a 32-bit
    word of struct seccomp_data in this machine's byte order (net/core/filter.c, the seccomp
    load: v6.6 862-866, v7.3 887-889); a jump skips jt or jf instructions."""
    program = instructions(packed)
    data = SECCOMP_DATA.pack(nr, arch, 0, *[0] * 6)
    pc = accumulator = 0
    while True:
        code, jt, jf, k = program[pc]
        if code == LD_W_ABS:
            (accumulator,) = struct.unpack_from("=I", data, k)
            pc += 1
        elif code == JEQ_K:
            pc += 1 + (jt if accumulator == k else jf)
        elif code == JSET_K:
            pc += 1 + (jt if accumulator & k else jf)
        elif code == RET_K:
            return k
        else:
            raise AssertionError(f"instruction {pc} has opcode {code:#x}")


# What the filter answers: io_uring's three calls are 425-427 in syscall_64.tbl (v6.6 349-351,
# v7.3 352-354) and in syscall_32.tbl (v6.6 432-434, v7.3 433-435).
FILTER_ANSWERS = [
    *((nr, arch, DENIED) for nr in (425, 426, 427) for arch in (X86_64, I386)),
    *((nr | X32, X86_64, DENIED) for nr in (425, 426, 427)),
    # syscall_64.tbl, at v6.6's line and v7.3's.
    (424, X86_64, ALLOWED),  # pidfd_send_signal: 348, 351
    (428, X86_64, ALLOWED),  # open_tree: 352, 355
    (0, X86_64, ALLOWED),  # read: 11, 12
    (1, X86_64, ALLOWED),  # write: 12, 13
    (41, X86_64, ALLOWED),  # socket: 52, 53
    (42, X86_64, ALLOWED),  # connect: 53, 54
    (56, X86_64, ALLOWED),  # clone: 67, 68
    (59, X86_64, ALLOWED),  # execve: 70, 71
    (39, X86_64, ALLOWED),  # getpid: 50, 51
    (231, X86_64, ALLOWED),  # exit_group: 242, 243
    (257, X86_64, ALLOWED),  # openat: 268, 269
    (435, X86_64, ALLOWED),  # clone3: 359, 362
    (102, I386, ALLOWED),  # socketcall, syscall_32.tbl: 116, 117
    # An x32 call has the 64-bit arch and X32 set in its number (arch/x86/include/asm/syscall.h,
    # syscall_get_arch: v6.6 121-127, v7.3 159-165): any of them is denied.
    (0 | X32, X86_64, DENIED),
    (41 | X32, X86_64, DENIED),
    (59 | X32, X86_64, DENIED),
    (520 | X32, X86_64, DENIED),
    # Any other arch is killed: AArch64's, and none.
    (39, AARCH64, KILLED),
    (425, AARCH64, KILLED),
    (39, 0, KILLED),
]


@pytest.mark.parametrize(("nr", "arch", "answer"), FILTER_ANSWERS)
def test_the_filter_denies_io_uring_and_x32_and_kills_other_arches(nr, arch, answer):
    assert run_filter(render.pack_filter(render.FILTER), nr, arch) == answer


def test_the_filter_lets_every_other_call_of_x86_64_and_i386_run():
    packed = render.pack_filter(render.FILTER)
    for nr in range(1024):
        expected = DENIED if nr in (425, 426, 427) else ALLOWED
        assert [run_filter(packed, nr, arch) for arch in (X86_64, I386)] == [expected] * 2, nr
        assert run_filter(packed, nr | X32, X86_64) == DENIED, nr


def endings(program, pc=0):
    """Where each path through `program` from `pc` ends: at a return, or past the end."""
    if pc >= len(program):
        return [pc]
    code, jt, jf, _ = program[pc]
    if code == RET_K:
        return [pc]
    if code in (JEQ_K, JSET_K):
        return endings(program, pc + 1 + jt) + endings(program, pc + 1 + jf)
    return endings(program, pc + 1)


def test_the_filter_is_a_program_the_kernel_takes():
    # bpf_check_basics_ok and bpf_check_classic (net/core/filter.c: v6.6 1030 and 1055, v7.3
    # 1054 and 1079): 1 to BPF_MAXINSNS instructions, each jump in range, the last a return.
    # seccomp_check_filter (kernel/seccomp.c: v6.6 280, v7.3 278): only these classes, and
    # each load an aligned word inside struct seccomp_data.
    packed = render.pack_filter(render.FILTER)
    program = instructions(packed)
    assert len(packed) == 8 * len(render.FILTER) and 0 < len(program) <= 4096
    for pc, (code, jt, jf, k) in enumerate(program):
        assert code in (LD_W_ABS, JEQ_K, JSET_K, RET_K), pc
        if code == LD_W_ABS:
            assert k % 4 == 0 and k + 4 <= SECCOMP_DATA.size, pc
        if code in (JEQ_K, JSET_K):
            assert pc + 1 + max(jt, jf) < len(program), pc
    assert program[-1][0] == RET_K
    assert all(program[pc][0] == RET_K for pc in endings(program))
    assert {program[pc][3] for pc in endings(program)} == {ALLOWED, DENIED, KILLED}


def test_an_instruction_packs_as_struct_sock_filter():
    # include/uapi/linux/filter.h (v6.6 and v7.3, 24-29): __u16 code, __u8 jt, __u8 jf, __u32 k.
    packed = render.pack_filter([render.Instruction(0x1234, 0x56, 0x78, 0x9ABCDEF0)])
    order = sys.byteorder
    assert packed == (0x1234).to_bytes(2, order) + b"\x56\x78" + (0x9ABCDEF0).to_bytes(4, order)
    # filter.h (31-34): unsigned short len, then the pointer, at the pointer's alignment.
    pointer = ctypes.sizeof(ctypes.c_void_p)
    assert (render.SockFprog.len.offset, render.SockFprog.len.size) == (0, 2)
    assert (render.SockFprog.filter.offset, ctypes.sizeof(render.SockFprog)) == (
        pointer,
        2 * pointer,
    )


def denying(monkeypatch, machine="x86_64", result=0, error=0):
    """deny_io_uring on `machine`, its prctl and its seccomp call faked: the call answers
    `result` and `error`. The calls made, the seccomp call with the program it was handed."""
    calls = []
    monkeypatch.setattr(render, "platform", SimpleNamespace(machine=lambda: machine))
    monkeypatch.setattr(
        render, "_prctl", lambda option, value, name: calls.append(("prctl", option, value, name))
    )

    def syscall(number, *args):
        fprog = render.SockFprog.from_address(args[2].value)
        program = ctypes.string_at(fprog.filter, 8 * fprog.len)
        types = [type(arg) for arg in args]
        calls.append(("syscall", number, types, args[0].value, args[1].value, program))
        return result, error

    monkeypatch.setattr(render, "_syscall", syscall)
    return calls


def test_the_filter_goes_on_every_thread_once_no_new_privs_is_set(monkeypatch):
    calls = denying(monkeypatch)
    render.deny_io_uring()
    # seccomp(SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &prog): kernel/seccomp.c gives
    # it every thread under the sighand lock (v6.6 1962, v7.3 2015), which kernel/fork.c takes
    # to add a thread (2646, 2489) and to copy the filter to it (copy_seccomp: 2670, 2517).
    assert calls == [
        ("prctl", 38, 1, "PR_SET_NO_NEW_PRIVS"),
        (
            "syscall",
            317,
            [ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p],
            1,
            1,
            render.pack_filter(render.FILTER),
        ),
    ]


@pytest.mark.parametrize(
    ("machine", "pointer", "shown"),
    [
        ("aarch64", 8, "64-bit, aarch64"),
        ("i686", 4, "32-bit, i686"),
        ("x86_64", 4, "32-bit, x86_64"),
    ],
)
def test_the_filter_needs_a_64_bit_python_on_x86_64(monkeypatch, machine, pointer, shown):
    calls = denying(monkeypatch, machine)
    monkeypatch.setattr(render, "struct", SimpleNamespace(calcsize=lambda code: pointer))
    with pytest.raises(OSError, match=re.escape(f"a 64-bit Python on x86_64: {shown}")):
        render.deny_io_uring()
    assert calls == []


def test_no_filter_is_installed_when_no_new_privs_cannot_be_set(monkeypatch):
    calls = denying(monkeypatch)

    def refuse(option, value, name):
        raise OSError(errno.EINVAL, f"prctl({name}) failed: {os.strerror(errno.EINVAL)}")

    monkeypatch.setattr(render, "_prctl", refuse)
    with pytest.raises(OSError, match=re.escape("prctl(PR_SET_NO_NEW_PRIVS) failed")):
        render.deny_io_uring()
    assert calls == []


@pytest.mark.parametrize(
    ("result", "error", "refusal"),
    [
        (-1, errno.EINVAL, f"seccomp(SECCOMP_SET_MODE_FILTER) failed: {os.strerror(errno.EINVAL)}"),
        (-1, errno.EACCES, f"seccomp(SECCOMP_SET_MODE_FILTER) failed: {os.strerror(errno.EACCES)}"),
        # With TSYNC, a thread that cannot take the filter fails the call with its ID.
        (4242, 0, "seccomp(SECCOMP_SET_MODE_FILTER) failed: thread 4242 cannot take it"),
    ],
)
def test_a_filter_the_kernel_refuses_refuses_the_start(monkeypatch, result, error, refusal):
    denying(monkeypatch, result=result, error=error)
    with pytest.raises(OSError, match=re.escape(refusal)) as raised:
        render.deny_io_uring()
    assert raised.value.errno == (error or None)


class FakeLibc:
    """prctl and syscall as _libc gives them, faked: each call notes its arguments' C types and
    values, answers `result` and leaves `error` as errno."""

    def __init__(self, result=0, error=0):
        self.calls = []
        self.result = result
        self.error = error

    def _call(self, name, args):
        self.calls.append((name, [(type(arg), arg.value) for arg in args]))
        ctypes.set_errno(self.error)
        return self.result

    def prctl(self, *args):
        return self._call("prctl", args)

    def syscall(self, *args):
        return self._call("syscall", args)


def test_prctl_and_syscall_get_each_argument_as_an_explicit_c_type(monkeypatch):
    libc = FakeLibc()
    monkeypatch.setattr(render, "_libc", lambda: libc)
    render.become_subreaper()
    assert render._syscall(425, ctypes.c_ulong(0), ctypes.c_void_p(None)) == (0, 0)
    zero = (ctypes.c_ulong, 0)
    assert libc.calls == [
        ("prctl", [(ctypes.c_long, 36), (ctypes.c_ulong, 1), zero, zero, zero]),
        ("syscall", [(ctypes.c_long, 425), zero, (ctypes.c_void_p, None)]),
    ]


def test_a_failing_call_gives_its_errno(monkeypatch):
    libc = FakeLibc(result=-1, error=errno.EINVAL)
    monkeypatch.setattr(render, "_libc", lambda: libc)
    with pytest.raises(OSError) as raised:
        render._prctl(38, 1, "PR_SET_NO_NEW_PRIVS")
    failed = f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(errno.EINVAL)}"
    assert (raised.value.errno, raised.value.strerror) == (errno.EINVAL, failed)
    assert render._syscall(39) == (-1, errno.EINVAL)


@pytest.mark.skipif(sys.platform == "linux", reason="the launcher runs on Linux")
def test_the_c_library_is_called_on_linux_only():
    with pytest.raises(OSError, match="Linux only"):
        render._syscall(render.NR_GETPID)
    with pytest.raises(OSError, match="Linux only"):
        render._prctl(render.PR_SET_NO_NEW_PRIVS, 1, "PR_SET_NO_NEW_PRIVS")


# A task's status from NoNewPrivs on, as fs/proc/array.c (task_seccomp: v6.6 333-337, v7.3
# 332-336) prints it: under one filter, and under none.
FILTERED = "NoNewPrivs:\t1\nSeccomp:\t2\nSeccomp_filters:\t1\n"
UNFILTERED = "NoNewPrivs:\t0\nSeccomp:\t0\nSeccomp_filters:\t0\n"


def launcher_proc(first=FILTERED, thread=FILTERED):
    """This process as the filter's self-test reads it: its first task and a thread, each with
    a status."""
    proc, pid = FakeProc(), os.getpid()
    proc.add(pid, 1, START)
    proc.thread(pid, pid + 1, START + 1)
    for task, status in ((pid, first), (pid + 1, thread)):
        proc.files[(str(pid), "task", str(task), "status")] = f"Name:\tpython3\n{status}"
    return proc


def answering(monkeypatch, **answers):
    """_syscall faked as under the filter: io_uring's calls fail with ENOSYS and getpid answers
    this process's PID, unless `answers` gives a call, by its name, another result and errno."""
    made = []
    names = {425: "io_uring_setup", 426: "io_uring_enter", 427: "io_uring_register", 39: "getpid"}

    def syscall(number, *args):
        made.append((number, [(type(arg), arg.value) for arg in args]))
        default = (os.getpid(), 0) if number == 39 else (-1, 38)
        return answers.get(names[number], default)

    monkeypatch.setattr(render, "_syscall", syscall)
    return made


def test_the_filters_self_test_reads_every_task_and_makes_each_call(monkeypatch):
    made = answering(monkeypatch)
    render.prove_filter(launcher_proc())
    unsigned, signed, null = ctypes.c_ulong, ctypes.c_long, (ctypes.c_void_p, None)
    assert made == [
        (425, [(unsigned, 0), null]),
        (426, [(signed, -1), (unsigned, 0), (unsigned, 0), (unsigned, 0), null, (unsigned, 0)]),
        (427, [(signed, -1), (unsigned, 0), null, (unsigned, 0)]),
        (39, []),
    ]


@pytest.mark.parametrize(
    ("first", "thread", "task", "missing"),
    [
        (UNFILTERED, FILTERED, 0, "NoNewPrivs 1"),
        ("NoNewPrivs:\t1\nSeccomp:\t0\n", FILTERED, 0, "Seccomp 2"),
        # A kernel built without seccomp prints no Seccomp line.
        ("NoNewPrivs:\t1\n", FILTERED, 0, "Seccomp 2"),
        # A thread without the filter.
        (FILTERED, UNFILTERED, 1, "NoNewPrivs 1"),
    ],
)
def test_the_filters_self_test_refuses_a_task_without_the_filter(
    monkeypatch, first, thread, task, missing
):
    answering(monkeypatch)
    refusal = f"task {os.getpid() + task} of the launcher does not show {missing}"
    with pytest.raises(OSError, match=re.escape(refusal)):
        render.prove_filter(launcher_proc(first, thread))


@pytest.mark.parametrize(
    ("call", "answer", "shown"),
    [
        # As each call answers without the filter: setup's NULL is EFAULT (EPERM where io_uring
        # is disabled), enter's fd -1 EBADF, and register's fd -1 EBADF, or from Linux 6.13 on,
        # where it asks for a blind register, EINVAL.
        ("io_uring_setup", (-1, errno.EFAULT), "errno 14"),
        ("io_uring_enter", (-1, errno.EBADF), "errno 9"),
        ("io_uring_register", (-1, errno.EINVAL), "errno 22"),
        ("io_uring_setup", (3, 0), "result 3"),
    ],
)
def test_the_filters_self_test_refuses_a_call_the_filter_does_not_answer(
    monkeypatch, call, answer, shown
):
    answering(monkeypatch, **{call: answer})
    refusal = f"{call} answers {shown}, not the filter's ENOSYS (38)"
    with pytest.raises(OSError, match=re.escape(refusal)):
        render.prove_filter(launcher_proc())


def test_the_filters_self_test_refuses_a_getpid_that_does_not_answer(monkeypatch):
    answering(monkeypatch, getpid=(-1, 38))
    refusal = f"getpid answers -1 under the filter, not {os.getpid()}"
    with pytest.raises(OSError, match=re.escape(refusal)):
        render.prove_filter(launcher_proc())


STEPS = ("become_subreaper", "deny_io_uring", "prove_filter", "prove_protocols")


@pytest.mark.parametrize("failing", STEPS)
def test_main_installs_and_proves_the_filter_between_the_subreaper_and_the_protocols(
    monkeypatch, failing
):
    taken, procs = [], []
    stderr = io.StringIO()
    # main's own sys: Linux's, with a stderr of its own; main reads nothing else of it here.
    monkeypatch.setattr(render, "sys", SimpleNamespace(platform="linux", stderr=stderr))

    def step(name):
        def run(*proc):
            taken.append(name)
            procs.extend(proc)
            if name == failing:
                raise OSError(f"{name} refuses")

        return run

    for name in STEPS:
        monkeypatch.setattr(render, name, step(name))
    assert render.main() == 2
    assert taken == list(STEPS[: STEPS.index(failing) + 1])
    assert stderr.getvalue() == f"_vllm_render.py: {failing} refuses\n"
    # Both self-tests read the one Proc.
    assert all(isinstance(proc, render.Proc) for proc in procs)
    assert len({id(proc) for proc in procs}) <= 1


# Run as its own process: installs the launcher's filter (the launcher's path its argument),
# then prints its status, the io_uring calls' answers and those of a grandchild it starts.
FILTERED_CHILD = '''\
import ctypes
import importlib.util
import json
import subprocess
import sys


def status():
    with open("/proc/self/status", encoding="ascii") as fh:
        fields = dict(line.split(":", 1) for line in fh.read().splitlines())
    return {key: fields[key].strip() for key in ("NoNewPrivs", "Seccomp")}


def io_uring():
    """io_uring_setup(0, NULL), io_uring_enter(-1, 0, 0, 0, NULL, 0) and
    io_uring_register(-1, 0, NULL, 0): each one's result and errno."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    unsigned, signed, null = ctypes.c_ulong, ctypes.c_long, ctypes.c_void_p(None)
    calls = [
        (signed(425), unsigned(0), null),
        (signed(426), signed(-1), unsigned(0), unsigned(0), unsigned(0), null, unsigned(0)),
        (signed(427), signed(-1), unsigned(0), null, unsigned(0)),
    ]
    answers = []
    for args in calls:
        ctypes.set_errno(0)
        answers.append([libc.syscall(*args), ctypes.get_errno()])
    return answers


if sys.argv[1:] == ["--grandchild"]:
    print(json.dumps({"status": status(), "io_uring": io_uring()}))
    sys.exit(0)
spec = importlib.util.spec_from_file_location("launcher", sys.argv[1])
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
launcher.deny_io_uring()
launcher.prove_filter(launcher.Proc())
# subprocess starts the grandchild with fork and execve.
grandchild = subprocess.run(
    [sys.executable, "-I", __file__, "--grandchild"], capture_output=True, check=True
)
found = {"status": status(), "io_uring": io_uring(), "grandchild": json.loads(grandchild.stdout)}
print(json.dumps(found))
'''


@LINUX_ONLY
@X86_64_ONLY
def test_the_filter_holds_in_its_process_and_in_what_that_execs(tmp_path):
    # In a process of its own: a filter, once installed, stays for good. kernel/fork.c's
    # copy_seccomp (v6.6 1900, v7.3 1804) gives each child the filter and no_new_privs, execve
    # keeps both, and kernel/seccomp.c stacks filters, the lowest answer winning (428, 426).
    script = tmp_path / "filtered.py"
    script.write_text(FILTERED_CHILD, encoding="utf-8")
    out = subprocess.run(  # noqa: S603 - this test's own Python, fixed arguments
        [sys.executable, "-I", str(script), str(SRC / "_vllm_render.py")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    filtered = {"NoNewPrivs": "1", "Seccomp": "2"}
    denied = [[-1, errno.ENOSYS]] * 3
    assert json.loads(out.stdout) == {
        "status": filtered,
        "io_uring": denied,
        "grandchild": {"status": filtered, "io_uring": denied},
    }


@LINUX_ONLY
@X86_64_ONLY
def test_the_launcher_exits_2_when_the_filters_self_test_fails():
    # With deny_io_uring a no-op, the self-test finds the launcher's task without the filter.
    with open("/proc/self/status", encoding="ascii") as fh:
        status = fh.read()
    if render.status_field(status, "NoNewPrivs") != "1":
        missing = "NoNewPrivs 1"
    elif render.status_field(status, "Seccomp") != "2":
        missing = "Seccomp 2"
    else:
        pytest.skip("this test's process runs under a seccomp filter already")
    path = str(SRC / "_vllm_render.py")
    script = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('launcher', {path!r})\n"
        "launcher = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(launcher)\n"
        "launcher.deny_io_uring = lambda: None\n"
        "sys.exit(launcher.main())\n"
    )
    out = subprocess.run(  # noqa: S603 - this test's own Python, fixed arguments
        [sys.executable, "-I", "-c", script],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert out.returncode == 2
    shown = rf"_vllm_render\.py: task [0-9]+ of the launcher does not show {missing}\n"
    assert re.fullmatch(shown, out.stderr.decode("utf-8", "replace"))


# --- the watch -----------------------------------------------------------------------


def test_a_clean_look_finds_nothing_and_names_the_trees_listeners():
    connection = row("127.0.0.1", 50000, "127.0.0.1", 8791, ESTABLISHED, HELD)
    mapped = row(MAPPED, 8792, inode=HELD)
    watch = watching(fake(tcp=[SERVER_ROW, connection], tcp6=[mapped]))
    assert watch.look() == render.Look([], ["127.0.0.1:8791", f"[{MAPPED}]:8792"])
    assert watch.look().problems == []
    assert watch.report() == (2, [])


def test_each_problem_is_kept_once_however_often_it_is_seen():
    watch = watching(fake(tcp=[SERVER_ROW, row(ANY4, 8791, inode=HELD)]))
    for _ in range(3):
        assert watch.look().problems == ["process 101 listens on 0.0.0.0:8791"]
    assert watch.report() == (3, ["process 101 listens on 0.0.0.0:8791"])


@pytest.mark.parametrize("name", [*render.TABLES, *render.OTHER_TABLES])
def test_a_table_that_cannot_be_read_trips_the_watch(name):
    proc = fake()
    proc.errors[("net", name)] = PermissionError("denied")
    assert watching(proc).look().problems == [
        "the network watch could not look: PermissionError: denied"
    ]


@pytest.mark.parametrize("name", render.OTHER_TABLES)
def test_a_socket_of_the_tree_in_another_table_trips_the_watch(name):
    proc = fake()
    proc.files[("net", name)] = other_table(name, 555, HELD)
    assert watching(proc).look().problems == [f"process 101 has a socket in /proc/net/{name}"]


@pytest.mark.parametrize("name", render.OTHER_TABLES)
def test_another_table_without_the_trees_sockets_leaves_the_watch_quiet(name):
    proc = fake()
    # Another distro's socket, which the shared namespace shows.
    proc.files[("net", name)] = other_table(name, 555)
    assert watching(proc).look() == render.Look([], ["127.0.0.1:8791"])
    # A table the kernel lacks: a protocol it was built without.
    del proc.files[("net", name)]
    assert watching(proc).look() == render.Look([], ["127.0.0.1:8791"])


@pytest.mark.parametrize(
    ("how", "problem"),
    [
        ("table", "ValueError: /proc/net/udp6 has no header"),
        ("other table", "ValueError: /proc/net/raw has a line that cannot be read"),
        ("fd folder", "PermissionError: denied"),
        ("link", "PermissionError: denied"),
        ("stat", "ValueError: a process's stat cannot be read"),
        ("pids", "FileNotFoundError: /proc"),
        ("tasks", "PermissionError: denied"),
        ("thread's fd folder", "PermissionError: denied"),
        ("thread's link", "PermissionError: denied"),
    ],
)
def test_a_look_that_fails_trips_the_watch(how, problem):
    proc = fake()
    if how == "table":
        proc.files[("net", "udp6")] = "garbage\n"
    elif how == "other table":
        proc.files[("net", "raw")] = table("   0: garbage")
    elif how == "fd folder":
        # A live process whose fd folder cannot be listed.
        proc.errors[("fd", CHILD)] = PermissionError("denied")
    elif how == "link":
        proc.errors[("link", CHILD, "1")] = PermissionError("denied")
    elif how == "stat":
        proc.stats[CHILD] = "101 (vllm) S 100\n"
    elif how == "pids":
        proc.errors["pids"] = FileNotFoundError("/proc")
    elif how == "tasks":
        proc.errors[("task", CHILD)] = PermissionError("denied")
    elif how == "thread's fd folder":
        # A live thread whose fd folder cannot be listed.
        proc.thread(CHILD, THREAD, START + 60)
        proc.errors[("fd", THREAD)] = PermissionError("denied")
    else:
        proc.thread(CHILD, THREAD, START + 60, fds=["/dev/null"])
        proc.errors[("link", THREAD, "0")] = PermissionError("denied")
    assert watching(proc).look().problems == [f"the network watch could not look: {problem}"]


@pytest.mark.parametrize(
    "how", ["stat", "reaped", "fd folder", "reused", "exiting", "link", "zombie", "tasks"]
)
def test_a_process_that_exits_while_it_is_read_is_skipped(how):
    proc = fake(tcp=[SERVER_ROW, row(ANY4, 9000, inode=HELD)])
    if how == "stat":
        # Listed, then gone before its stat is read.
        proc.errors[(str(CHILD), "stat")] = FileNotFoundError("gone")
    elif how == "reaped":
        # Listed, then reaped as its stat is read.
        proc.stats[CHILD] = reaped(CHILD, START + 50)
    elif how == "tasks":
        # Gone before its threads are listed.
        proc.errors[("task", CHILD)] = FileNotFoundError("gone")
    elif how == "fd folder":
        proc.exiting[CHILD] = None
    elif how == "reused":
        # Gone, and its PID another process's, by the time its fd folder is read.
        proc.exiting[CHILD] = stat(CHILD, 1, START + 900, 999)
    elif how == "exiting":
        # Still running by its stat, its memory let go: its fd folder is root's now.
        proc.exiting[CHILD] = stat(CHILD, SERVER, START + 50, SERVER, "R", vsize=0)
    elif how == "link":
        # A file closed between the folder's listing and its link.
        proc.errors[("link", CHILD, "1")] = FileNotFoundError("closed")
    else:
        # A zombie holds no files any more, and only root may list its fd folder.
        proc.add(CHILD, SERVER, START + 50, state="Z", fds=[f"socket:[{HELD}]"])
        proc.errors[("fd", CHILD)] = PermissionError("root's")
    assert watching(proc).look() == render.Look([], ["127.0.0.1:8791"])


def test_a_threads_own_file_table_is_read_too():
    # The thread called unshare(CLONE_FILES): its sockets are in its fd folder only.
    proc = fake(tcp=[SERVER_ROW, row(ANY4, 9000, inode=8000)])
    proc.thread(CHILD, THREAD, START + 60, fds=["/dev/null", "socket:[8000]"])
    assert watching(proc).look().problems == ["process 101 listens on 0.0.0.0:9000"]


def test_a_zombie_whose_other_threads_run_has_its_files_read_through_them():
    # Its first thread exited: the zombie's fd folder is root's, and its threads hold its files.
    proc = fake(tcp=[SERVER_ROW, row(ANY4, 9000, inode=HELD)])
    proc.add(CHILD, SERVER, START + 50, state="Z", threads=2)
    proc.errors[("fd", CHILD)] = PermissionError("root's")
    proc.thread(CHILD, THREAD, START + 60, fds=[f"socket:[{HELD}]"])
    assert watching(proc).look().problems == ["process 101 listens on 0.0.0.0:9000"]


@pytest.mark.parametrize("how", ["gone", "reaped", "exiting", "dead"])
def test_a_thread_that_exits_while_it_is_read_is_skipped(how):
    proc = fake(tcp=[SERVER_ROW, row(ANY4, 9000, inode=8000)])
    proc.thread(CHILD, THREAD, START + 60, fds=["socket:[8000]"])
    proc.errors[("fd", THREAD)] = PermissionError("root's")
    if how == "gone":
        # Listed, then released before its stat is read.
        proc.errors[(str(CHILD), "task", str(THREAD), "stat")] = FileNotFoundError("gone")
    elif how == "reaped":
        # Listed, then released as its stat is read.
        proc.threads[CHILD][THREAD] = reaped(THREAD, START + 60)
    elif how == "exiting":
        # Its memory let go: its fd folder is root's now.
        proc.thread(CHILD, THREAD, START + 60, vsize=0, fds=["socket:[8000]"])
    else:
        proc.thread(CHILD, THREAD, START + 60, state="X", fds=["socket:[8000]"])
    assert watching(proc).look() == render.Look([], ["127.0.0.1:8791"])


def test_a_look_that_does_not_find_the_launchers_own_listener_trips_the_watch():
    assert watching(fake(own=False)).look().problems == [
        "the network watch could not look: /proc/net/tcp does not show its socket"
    ]


@pytest.mark.parametrize(
    "tcp",
    [
        [],
        # Another distro's listener on the same address is not the server's.
        [row("127.0.0.1", 8791, inode=777)],
        # Nor is the server listening elsewhere.
        [row("127.0.0.1", 8792, inode=SERVED)],
    ],
)
def test_after_ready_a_look_without_the_servers_listener_trips_the_watch(tcp):
    assert watching(fake(tcp=tcp)).look().problems == [
        "the server's processes do not listen on 127.0.0.1:8791"
    ]
    assert watching(fake(tcp=tcp), listening=False).look().problems == []


@pytest.mark.parametrize(
    "how",
    [
        "gone",
        "gone as listed",
        "reaped",
        "reused",
        "zombie",
        "exiting",
        "thread exiting",
        "gone before",
        "reused before",
    ],
)
def test_a_server_that_exited_has_no_listener_to_miss(monkeypatch, how):
    # Its exit ends the launcher with its own reason: a look that comes first takes none.
    now = {
        "reaped": reaped(SERVER, START),
        "reused": stat(SERVER, 1, START + 900, 999),
        "zombie": stat(SERVER, 1, START, SERVER, "Z"),
        # Its memory let go, its files closed, not yet dead by its stat.
        "exiting": stat(SERVER, 1, START, SERVER, "R", vsize=0),
        # Its first thread is dead, and another only as far as that.
        "thread exiting": stat(SERVER, 1, START, SERVER, "Z", vsize=0, threads=2),
    }
    proc = fake(tcp=[])
    read = proc.read

    def exit_first(*parts):
        # The server exits after its fds were read, just before the tables are.
        if parts == ("net", "tcp"):
            proc.stats.pop(SERVER, None)
            if how in now:
                proc.stats[SERVER] = now[how]
            if how == "thread exiting":
                proc.thread(SERVER, THREAD, START + 60, "R", vsize=0)
            if how == "gone as listed":
                # Released between the lookup of its folder and the listing of its threads.
                proc.errors[("task", SERVER)] = ProcessLookupError("gone")
        return read(*parts)

    if how == "gone before":
        del proc.stats[SERVER]
    elif how == "reused before":
        proc.stats[SERVER] = now["reused"]
    else:
        monkeypatch.setattr(proc, "read", exit_first)
    assert watching(proc).look().problems == []


def test_a_childs_exit_excuses_no_missing_listener(monkeypatch):
    proc = fake(tcp=[])
    read = proc.read

    def child_exits(*parts):
        # The server's child exits during the look; the server runs, and listens no more.
        if parts == ("net", "tcp"):
            proc.stats.pop(CHILD, None)
        return read(*parts)

    monkeypatch.setattr(proc, "read", child_exits)
    assert watching(proc).look().problems == [
        "the server's processes do not listen on 127.0.0.1:8791"
    ]


@pytest.mark.parametrize(
    ("tcp", "problems"),
    [
        ([SERVER_ROW], []),
        ([], ["the server's processes do not listen on 127.0.0.1:8791"]),
        (
            [row("127.0.0.1", 8791, inode=777)],
            ["the server's processes do not listen on 127.0.0.1:8791"],
        ),
    ],
    ids=["listens", "listens-no-more", "another-listens"],
)
def test_a_server_whose_first_thread_exited_has_not_while_another_runs(tcp, problems):
    # The zombie's fd folder is root's, and the thread that runs holds the server's files.
    proc = fake(tcp=tcp)
    proc.stats[SERVER] = stat(SERVER, 1, START, SERVER, "Z", vsize=0, threads=2)
    proc.errors[("fd", SERVER)] = PermissionError("root's")
    proc.thread(SERVER, THREAD, START + 60, fds=[f"socket:[{SERVED}]"])
    assert watching(proc).look().problems == problems


def test_the_servers_listener_may_show_in_tcp6_on_mapped_loopback():
    proc = fake(tcp=[], tcp6=[row(MAPPED, 8791, inode=SERVED)])
    assert watching(proc).look() == render.Look([], [f"[{MAPPED}]:8791"])


def test_the_tree_takes_in_the_session_and_what_started_after_the_root():
    proc = FakeProc()
    proc.add(100, 1, 5000)
    proc.add(101, 100, 5100)
    proc.add(102, 101, 5200)
    proc.add(103, 1, 5300)  # reparented, still in the session
    proc.add(104, 101, 5150, session=777)  # a session of its own, under a member
    proc.add(200, 100, 4000, session=200)  # older than the root: its parent was another 100
    proc.add(201, 1, 4999)  # older than the root, in a session of the same number
    proc.add(202, 101, 5050, session=202)  # older than its parent
    proc.add(300, 1, 9000, session=300)
    tree = render.Tree(proc, 100, 5000)
    assert set(tree.refresh()) == {100, 101, 102, 103, 104}
    del proc.stats[100]
    proc.add(105, 1, 9100)  # in the session once the root is gone, whose ID may be reused
    proc.add(106, 101, 9200)
    proc.add(102, 1, 9300, session=999)  # PID 102 reused
    assert set(tree.refresh()) == {101, 103, 104, 106}
    assert tree.members() == {101: 5100, 103: 5300, 104: 5150, 106: 9200}


def adopting(proc, roots):
    """The trees of `roots`, PID to start time in the order the launcher started them, under the
    launcher as their subreaper, which places each orphan by its own rule (_owner)."""
    launcher = render.Launcher(io.BytesIO(), io.BytesIO(), proc=proc)
    launcher._roots.update(roots)
    return {
        root: render.Tree(proc, root, start, foster=LAUNCHER, owner=launcher._owner)
        for root, start in roots.items()
    }


def test_each_orphan_joins_the_tree_of_the_last_root_started_at_or_before_it():
    proc = FakeProc()
    proc.add(100, LAUNCHER, 5000)  # the facts script
    proc.add(101, 100, 5100)
    # A double fork between two looks: the middle process is gone, and the orphan, in a session
    # of its own, has the launcher as its parent; the orphan's child joins through it.
    proc.add(300, LAUNCHER, 5200, session=300)
    proc.add(301, 300, 5300, session=300)
    proc.add(302, LAUNCHER, 4000, session=302)  # older than every root
    proc.add(303, 1, 5400, session=303)  # another subreaper's orphan: init's
    proc.add(400, LAUNCHER, 5500, session=400)  # the server
    proc.add(500, LAUNCHER, 5500, session=500)  # an orphan of the server's own tick
    proc.add(600, LAUNCHER, 5600, session=600)
    trees = adopting(proc, {100: 5000, 400: 5500})
    # 300 started between the roots, so it is the facts script's; 500 and 600 the server's.
    assert set(trees[100].refresh()) == {100, 101, 300, 301}
    assert set(trees[400].refresh()) == {400, 500, 600}
    # Without the launcher as their subreaper, no orphan is taken in.
    assert set(render.Tree(proc, 100, 5000).refresh()) == {100, 101}


def test_an_orphan_with_a_reaped_roots_pid_is_no_root():
    proc = FakeProc()
    proc.add(400, LAUNCHER, 5500, session=400)
    # The facts script, 100, is reaped, and an orphan of the server's has its PID.
    proc.add(100, LAUNCHER, 5700, session=700)
    trees = adopting(proc, {100: 5000, 400: 5500})
    assert trees[100].refresh() == {}
    assert set(trees[400].refresh()) == {100, 400}


def test_a_member_the_owner_gives_a_later_root_leaves_the_earlier_tree():
    proc = FakeProc()
    proc.add(100, LAUNCHER, 5000)
    proc.add(101, 100, 5600)  # forked after the server started
    proc.add(400, LAUNCHER, 5500, session=400)  # the server
    trees = adopting(proc, {100: 5000, 400: 5500})
    assert set(trees[100].refresh()) == {100, 101}
    assert set(trees[400].refresh()) == {400}
    # 100 exits, and 101, now an orphan of the launcher's, is younger than the server.
    del proc.stats[100]
    proc.add(101, LAUNCHER, 5600)
    assert trees[100].refresh() == {}
    assert set(trees[400].refresh()) == {101, 400}


def test_an_orphan_on_the_tick_of_two_roots_goes_to_the_one_registered_later():
    proc = FakeProc()
    proc.add(100, LAUNCHER, 5500, session=100)
    proc.add(400, LAUNCHER, 5500, session=400)
    proc.add(500, LAUNCHER, 5500, session=500)
    trees = adopting(proc, {100: 5500, 400: 5500})
    assert set(trees[100].refresh()) == {100}
    assert set(trees[400].refresh()) == {400, 500}


def test_start_refuses_while_a_process_of_the_facts_script_runs(monkeypatch):
    launcher = render.Launcher(io.BytesIO(), io.BytesIO(), proc=FakeProc())
    launcher._run, launcher._venv = RUN, VENV
    launcher._watch = render.Watch(launcher.proc, OWN)
    running = {300: 5200}
    launcher._groups.append(SimpleNamespace(running=lambda: running))

    def spawn(*args):
        raise render.LauncherError("spawned")

    monkeypatch.setattr(launcher, "_spawn", spawn)
    request = {"id": 4, "op": "start", "mode": "off", "min_available": 0}
    with pytest.raises(render.LauncherError, match=re.escape("processes still run: [300]")):
        launcher.start(request)
    # Once none runs, start goes on to start the server.
    running.clear()
    with pytest.raises(render.LauncherError, match="spawned"):
        launcher.start(request)


def test_start_refuses_below_min_available_bytes_of_memavailable(monkeypatch):
    launcher = render.Launcher(io.BytesIO(), io.BytesIO(), proc=FakeProc())
    launcher._run, launcher._venv = RUN, VENV
    launcher._watch = render.Watch(launcher.proc, OWN)

    def spawn(*args):
        raise render.LauncherError("spawned")

    monkeypatch.setattr(launcher, "_spawn", spawn)
    available = 4000000 * 1024  # FakeProc's MemAvailable
    request = {"id": 4, "op": "start", "mode": "off"}
    below = f"the VM has {available} bytes available, below {available + 1}"
    with pytest.raises(render.LauncherError, match=re.escape(below)):
        launcher.start(request | {"min_available": available + 1})
    # At exactly min_available bytes, start goes on to start the server.
    with pytest.raises(render.LauncherError, match="spawned"):
        launcher.start(request | {"min_available": available})
    # vllm-lab's threshold must come as a JSON integer, never negative.
    with pytest.raises(render.BadRequest, match="min_available must not be negative"):
        launcher.start(request | {"min_available": -1})
    with pytest.raises(render.BadRequest, match="min_available must be an integer"):
        launcher.start(request | {"min_available": float(available)})


# As vllm-lab reads the end line that follows, so that a refused run says it once.
EXITED_EARLY = vllm_lab.early_end({"why": "exit", "code": 3})


@pytest.mark.parametrize("healthy", [False, True], ids=["no-answer", "settling"])
@pytest.mark.parametrize(
    ("why", "signalled", "code", "reason"),
    [
        ("exit", False, 3, EXITED_EARLY),
        # The launcher has noticed its exit and is about to end for it.
        (None, False, 3, EXITED_EARLY),
        # The kill that follows a trip makes the server exit too.
        ("net", False, -9, "the server was stopped before ready (net)"),
        ("heartbeat", False, None, "the server was stopped before ready (heartbeat)"),
        (None, True, None, "the server was stopped before ready (signal)"),
    ],
    ids=["exit", "exit-noticed", "net", "heartbeat", "signal"],
)
def test_the_wait_for_ready_ends_with_the_reason(
    monkeypatch, why, signalled, code, reason, healthy
):
    launcher = render.Launcher(io.BytesIO(), io.BytesIO(), proc=FakeProc())
    launcher._why, launcher._signalled = why, signalled
    launcher._wake.set()
    monkeypatch.setattr(render, "_healthy", lambda: healthy)
    group = SimpleNamespace(exited=threading.Event(), code=code)
    if code is not None:
        group.exited.set()
    with pytest.raises(render.LauncherError) as caught:
        launcher._wait_ready(group)
    assert str(caught.value) == reason


class Started:
    """The group start gets for a server that is up. While start waits for its exit, the launcher
    ends for `why`, unless None, and the server's exit status, `code`, is known; `waits` keeps
    how long each wait would have been. `killed` once a trip has killed it."""

    def __init__(self, launcher, why=None, code=None):
        self.popen = SimpleNamespace(pid=SERVER, stdout=None)
        self.tree = render.Tree(launcher.proc, SERVER, START)
        self.launcher, self.why, self.status = launcher, why, code
        self.exited, self.code, self.waits, self.killed = self, None, [], False

    def kill(self):
        self.killed = True

    def wait(self, timeout):
        self.waits.append(timeout)
        self.code = self.status
        if self.why is not None:
            self.launcher._end(self.why)

    def is_set(self):
        return self.code is not None


def starting(monkeypatch, tcp, *, exits=False, **end):
    """Have a launcher start a server whose rows are `tcp`, and which answers /health at once; it
    exits right after that if `exits`. Returns the launcher, the server's group (Started, with
    `end`) and the error start raised, None when it answered."""
    proc = fake(tcp=[])
    launcher = render.Launcher(io.BytesIO(), io.BytesIO(), proc=proc)
    launcher._run, launcher._venv = RUN, VENV
    launcher._watch = render.Watch(proc, OWN)
    group = Started(launcher, **end)

    def spawn(*args):
        proc.files[("net", "tcp")] = table(row("127.0.0.1", 41000, inode=OWN), *tcp)
        return group

    def wait_ready(group):
        # The watch's thread looks until then, so its tree holds the server's child.
        launcher._watch.look()
        if exits:
            del proc.stats[SERVER]

    monkeypatch.setattr(launcher, "_spawn", spawn)
    monkeypatch.setattr(launcher, "_wait_ready", wait_ready)
    try:
        launcher.start({"id": 4, "op": "start", "mode": "off", "min_available": 0})
    except render.LauncherError as err:
        return launcher, group, str(err)
    finally:
        launcher._wake.set()  # ends the thread that reports the memory
    return launcher, group, None


def test_start_answers_ok_once_its_look_finds_the_server_listening(monkeypatch):
    launcher, group, error = starting(monkeypatch, [SERVER_ROW])
    assert (error, group.waits) == (None, [])
    answer = json.loads(launcher._stdout.getvalue().splitlines()[0])
    assert (answer["id"], answer["ok"]["listeners"]) == (4, ["127.0.0.1:8791"])


@pytest.mark.parametrize(
    ("why", "code", "reason"),
    [
        ("exit", 3, EXITED_EARLY),
        ("net", -9, "the server was stopped before ready (net)"),
        (None, None, "the server does not listen on 127.0.0.1:8791 at ready"),
    ],
    ids=["exit", "net", "exit-unnoticed"],
)
@pytest.mark.parametrize("left", [[], [row("127.0.0.1", 9000, inode=HELD)]], ids=["none", "child"])
def test_start_is_refused_when_the_server_is_gone_by_its_look(monkeypatch, left, why, code, reason):
    # That a server which is gone does not listen is no problem to the look, whether or not a
    # child of it still listens elsewhere.
    launcher, group, error = starting(monkeypatch, left, exits=True, why=why, code=code)
    assert error == reason
    assert group.waits == [render.KILL_TIMEOUT]
    # What it had logged goes out all the same.
    assert launcher._streaming


@pytest.mark.parametrize(
    ("tcp", "problem"),
    [
        ([SERVER_ROW, row(ANY4, 9000, inode=HELD)], "process 101 listens on 0.0.0.0:9000"),
        ([], "the server's processes do not listen on 127.0.0.1:8791"),
    ],
    ids=["off-loopback", "listens-no-more"],
)
def test_start_trips_on_what_its_own_look_finds(monkeypatch, tcp, problem):
    launcher, group, error = starting(monkeypatch, tcp)
    assert error == f"the network watch tripped at ready: {problem}"
    assert (launcher._why, group.killed, group.waits) == ("net", True, [])


class Stopping:
    """A group whose processes outlive the stop: stop notes the grace it was given and the
    members it stopped, and returns them as still running."""

    code = None

    def __init__(self, tree):
        self.tree = tree
        self.stops = []

    def stop(self, grace, hurry):
        running = sorted(self.tree.refresh())
        self.stops.append((grace, running))
        return running


def test_each_orphan_is_stopped_once_by_its_own_roots_group(monkeypatch):
    proc = FakeProc()
    # The facts script, 100, is reaped; an orphan it left runs on.
    proc.add(300, LAUNCHER, 5200, session=300)
    proc.add(400, LAUNCHER, 5500, session=400)  # the server
    proc.add(401, 400, 5600, session=400)
    proc.add(600, LAUNCHER, 5700, session=600)  # the server's daemon, by a double fork
    out = io.BytesIO()
    launcher = render.Launcher(io.BytesIO(), out, proc=proc, grace=7.0)
    launcher._roots.update({100: 5000, 400: 5500})
    facts_group, server = (
        Stopping(render.Tree(proc, root, start, foster=LAUNCHER, owner=launcher._owner))
        for root, start in launcher._roots.items()
    )
    launcher._groups += [facts_group, server]
    launcher._server = server
    launcher._why = "stop"
    monkeypatch.setattr(render, "_reap", lambda proc, pid, start: None)
    assert launcher._finish() == 1
    end = json.loads(out.getvalue().splitlines()[-1])
    assert (end["why"], end["left"]) == ("stop", [300, 400, 401, 600])
    # The facts script's group, stopped first and with no grace, holds none of the server's.
    assert facts_group.stops == [(0.0, [300])]
    assert server.stops == [(7.0, [400, 401, 600])]


@pytest.mark.parametrize(
    "held", [[], ["INFO held back until ready"]], ids=["after-ready", "before-ready"]
)
def test_every_line_the_server_logged_goes_out_before_the_end_line(held):
    # vllm-lab judges the access lines it has once the end line came (access_problem). The last
    # ones are still unread as the server has stopped, so the launcher waits for the thread that
    # reads them, whose join reads them here.
    last = ["INFO the last request", "INFO the server stopped"]
    unread = io.BytesIO("".join(f"{line}\n" for line in last).encode())
    out, order = io.BytesIO(), []
    launcher = render.Launcher(io.BytesIO(), out, proc=FakeProc())
    launcher._why, launcher._early, launcher._streaming = "eof", list(held), not held

    def stop(grace, hurry):
        order.append("stop")
        return []

    def join(timeout):
        order.append("join")
        launcher._pump_log(unread)

    launcher._server = SimpleNamespace(code=0, tree=SimpleNamespace(members=dict), stop=stop)
    launcher._groups.append(launcher._server)
    launcher._pump = SimpleNamespace(join=join)
    assert launcher._finish() == 0
    assert order == ["stop", "join"]
    *lines, end = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [line["line"] for line in lines] == [*held, *last]
    assert (end["event"], end["why"]) == ("end", "eof")


def test_an_orphan_the_launcher_adopted_joins_the_watch():
    proc = fake(tcp=[SERVER_ROW, row(ANY4, 9000, inode=8000)])
    watch = render.Watch(proc, OWN)
    watch.trees = (
        render.Tree(proc, SERVER, START, foster=LAUNCHER, owner=lambda pid, start: (SERVER, START)),
    )
    # A double fork's orphan in a session of its own, reparented to init: out of the tree.
    proc.add(300, 1, START + 100, session=300, fds=["socket:[8000]"])
    assert watch.look().problems == []
    # Reparented to the launcher, its subreaper: in.
    proc.add(300, LAUNCHER, START + 100, session=300, fds=["socket:[8000]"])
    assert watch.look().problems == ["process 300 listens on 0.0.0.0:9000"]


def test_the_launcher_reaps_its_orphans_and_leaves_its_roots_to_their_groups(monkeypatch):
    proc = FakeProc()
    proc.add(100, LAUNCHER, 5000)
    proc.add(101, 100, 5100)
    proc.add(300, LAUNCHER, 5200, session=300)
    launcher = render.Launcher(io.BytesIO(), io.BytesIO(), proc=proc)
    launcher._roots[100] = 5000
    tree = render.Tree(proc, 100, 5000, foster=LAUNCHER, owner=launcher._owner)
    tree.refresh()
    launcher._groups.append(SimpleNamespace(tree=tree))
    reaped = []
    monkeypatch.setattr(render, "_reap", lambda proc, pid, start: reaped.append((pid, start)))
    launcher._reap_adopted()
    # 101 is no child of the launcher's: _reap leaves it alone.
    assert reaped == [(101, 5100), (300, 5200)]


# What waitid gives, in part, for a child that has exited: _reap reads only that it is not None.
EXITED = SimpleNamespace(si_pid=300)


class FakeWaits:
    """os as _reap uses it, faked, with Linux's constants (include/uapi/linux/wait.h): waitid
    answers `exited`, None while the child runs, or raises it; each call is noted."""

    P_PID, WNOHANG, WEXITED, WNOWAIT = 1, 0x00000001, 0x00000004, 0x01000000

    def __init__(self, exited):
        self.exited = exited
        self.calls = []

    def waitid(self, idtype, pid, options):
        self.calls.append(("waitid", idtype, pid, options))
        if isinstance(self.exited, OSError):
            raise self.exited
        return self.exited

    def waitpid(self, pid, options):
        self.calls.append(("waitpid", pid, options))
        return pid, 0


@pytest.mark.parametrize(
    ("exited", "start", "reaped"),
    [
        (None, 5200, False),
        (EXITED, 5200, True),
        # Its PID names another child now, one that has exited: a root, say, its group's to reap.
        (EXITED, 5300, False),
        # Reaped between the peek and the check: it has no entry.
        (EXITED, None, False),
        (ChildProcessError(errno.ECHILD, "no child"), 5200, False),
    ],
    ids=["running", "exited", "pid reused", "no entry", "no child of the launcher's"],
)
def test_a_child_is_reaped_only_once_it_has_exited_and_its_start_time_holds(
    monkeypatch, exited, start, reaped
):
    proc = FakeProc()
    if start is not None:
        proc.add(300, LAUNCHER, start, session=300, state="S" if exited is None else "Z")
    waits = FakeWaits(exited)
    monkeypatch.setattr(render, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(render, "os", waits)
    render._reap(proc, 300, 5200)
    # A peek that leaves the child unreaped (WNOWAIT), so that its PID stays its own while its
    # start time is checked; then the reap, which waits for nothing.
    flags = FakeWaits.WEXITED | FakeWaits.WNOHANG | FakeWaits.WNOWAIT
    peek, reap = ("waitid", FakeWaits.P_PID, 300, flags), ("waitpid", 300, FakeWaits.WNOHANG)
    assert waits.calls == ([peek, reap] if reaped else [peek])


def test_a_trips_kill_reaches_the_group_and_each_member_at_once(monkeypatch):
    proc = FakeProc()
    proc.add(400, LAUNCHER, 5500, session=400)  # the server
    proc.add(401, 400, 5600, session=400)
    proc.add(600, LAUNCHER, 5700, session=600)  # its orphan, out of its process group
    tree = render.Tree(proc, 400, 5500, foster=LAUNCHER, owner=lambda pid, start: (400, 5500))
    tree.refresh()
    sent = []
    monkeypatch.setattr(render, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(render, "signal", SimpleNamespace(SIGKILL=9))
    monkeypatch.setattr(render, "_signal_group", lambda pgid, sig: sent.append((pgid, sig)))
    monkeypatch.setattr(
        render, "_signal_process", lambda _, pid, start, sig: sent.append((pid, start, sig))
    )
    # The server runs: the thread that waits for it waits until the test lets it go.
    exits = threading.Event()
    monkeypatch.setattr(render, "_wait_unreaped", lambda pid: exits.wait(60))
    group = render.Group(SimpleNamespace(pid=400, wait=lambda: -9), tree)
    try:
        group.kill()
    finally:
        exits.set()
    assert group.exited.wait(60)
    # kill() itself, with no stop after it: the group through its ID, which the unreaped server
    # keeps its own, and each member through a pidfd, the orphan out of the group among them.
    assert sent == [(400, 9), (400, 5500, 9), (401, 5600, 9), (600, 5700, 9)]


@pytest.mark.skipif(sys.platform == "linux", reason="the launcher runs on Linux")
def test_the_launcher_is_no_subreaper_off_linux():
    with pytest.raises(OSError, match="Linux only"):
        render.become_subreaper()
    with pytest.raises(OSError, match="Linux only"):
        render._reap(FakeProc(), 300, 5200)


def test_memory_is_summed_over_the_trees_processes():
    proc = FakeProc()
    proc.add(SERVER, 1, START)
    proc.add(CHILD, SERVER, START + 1)
    proc.files[(str(SERVER), "status")] = "Name:\tvllm\nVmHWM:\t  2000 kB\nVmRSS:\t  1500 kB\n"
    proc.files[(str(CHILD), "status")] = "Name:\tx\nVmHWM:\t  100 kB\nVmRSS:\t  50 kB\n"
    tree = render.Tree(proc, SERVER, START)
    tree.refresh()
    launcher = render.Launcher(io.BytesIO(), io.BytesIO(), proc=proc)
    assert launcher._memory(tree) == {
        "available": 4000000 * 1024,
        "rss": 1550 * 1024,
        "hwm": 2100 * 1024,
        "processes": 2,
    }
    proc.errors[("meminfo",)] = PermissionError("denied")
    del proc.files[(str(CHILD), "status")]
    assert launcher._memory(tree) == {
        "available": None,
        "rss": 1500 * 1024,
        "hwm": 2000 * 1024,
        "processes": 1,
    }


def test_a_port_is_held_by_any_live_socket_on_it():
    sockets = render.parse_table(
        "tcp",
        table(
            row("127.0.0.1", 8791, "127.0.0.1", 50000, TIME_WAIT, 0),
            row("127.0.0.1", 8792, inode=3),
        ),
    )
    assert render.port_holders(sockets, 8791) == []
    assert render.port_holders(sockets, 8792) == ["127.0.0.1:8792"]


# --- the server's command ------------------------------------------------------------


def test_the_environment_is_built_from_nothing(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "not-a-token")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/lab/elsewhere")
    env = render.server_env(VENV, RUN, iomp=False)
    assert env == {
        "PATH": "/lab/venv/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "TZ": "UTC",
        "TOKENIZERS_PARALLELISM": "false",
        "HOME": "/lab/runs/r1/home",
        "XDG_CACHE_HOME": "/lab/runs/r1/cache",
        "HF_HOME": "/lab/runs/r1/hf-home",
        "TMPDIR": "/lab/runs/r1/temp",
        "VLLM_CACHE_ROOT": "/lab/runs/r1/vllm-cache",
        "VLLM_CONFIG_ROOT": "/lab/runs/r1/vllm-config",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_UPDATE_CHECK": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "USE_HUB_KERNELS": "NO",
        "DO_NOT_TRACK": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_DO_NOT_TRACK": "1",
        "VLLM_PLUGINS": "",
        "VLLM_TARGET_DEVICE": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "VLLM_LOGGING_LEVEL": "INFO",
    }
    assert render.server_env(VENV, RUN, iomp=True) == {
        **env,
        "LD_PRELOAD": "/lab/venv/lib/libiomp5.so",
    }


def test_the_argv_is_fixed_and_only_server_mode_adds_the_sanitizer():
    base = [
        "/lab/venv/bin/vllm",
        "launch",
        "render",
        "/lab/runs/r1/snapshot",
        "--host",
        "127.0.0.1",
        "--port",
        "8791",
        "--served-model-name",
        "seamcheck",
    ]
    assert render.server_args(VENV, RUN, "off") == base
    assert render.server_args(VENV, RUN, "request") == base
    assert render.server_args(VENV, RUN, "server") == [
        *base,
        "--default-chat-template-kwargs",
        '{"sanitize_control_tokens": true}',
    ]
    with pytest.raises(ValueError, match="mode must be one of off, request, server"):
        render.server_args(VENV, RUN, "--host")


def test_the_facts_script_runs_isolated_with_the_lock_beside_the_venv():
    assert render.facts_args(VENV, RUN) == [
        "/lab/venv/bin/python",
        "-I",
        "/lab/runs/r1/_vllm_facts.py",
        "--lock",
        "/lab/requirements.lock",
    ]


def test_the_launcher_names_the_modes_model_and_sanitizer_as_seamcheck_does():
    assert render.MODES == vllm_channels.RENDER_MODES
    assert render.SERVED_MODEL == vllm_channels.SERVED_MODEL
    assert list(render.SANITIZE_KWARGS) == [vllm_channels.SANITIZE_KEY]


@pytest.mark.parametrize(
    ("given", "name", "kind", "message"),
    [
        ({"n": True}, "n", int, "n must be an integer"),
        ({"n": "3"}, "n", int, "n must be an integer"),
        ({}, "files", dict, "files must be an object"),
        ({"mode": None}, "mode", str, "mode must be a string"),
    ],
)
def test_an_argument_must_have_its_json_kind(given, name, kind, message):
    assert render.argument({"n": 3}, "n", int) == 3
    with pytest.raises(render.BadRequest, match=message):
        render.argument(given, name, kind)


# --- the protocol --------------------------------------------------------------------


class Lines:
    """The stdout of a launcher in this process: each line it writes goes to `lines`, parsed."""

    def __init__(self, lines):
        self.lines = lines
        self.ascii = True
        self._pending = b""

    def write(self, data):
        self.ascii = self.ascii and data.isascii()
        self._pending += data
        *complete, self._pending = self._pending.split(b"\n")
        for line in complete:
            self.lines.put(json.loads(line))
        return len(data)

    def flush(self):
        pass


class Session:
    """The test's ends of a launcher's pipes: send writes a request line to its stdin, next
    returns the next line it wrote, parsed."""

    def __init__(self, write_end):
        self.lines = queue.Queue()
        self._write_end = write_end
        self._writing = threading.Lock()

    def send(self, message):
        data = message if isinstance(message, bytes) else (json.dumps(message) + "\n").encode()
        with self._writing:
            view = memoryview(data)
            while view:
                view = view[os.write(self._write_end, view) :]

    def close(self):
        """End the launcher's stdin, once."""
        with self._writing:
            if self._write_end is not None:
                os.close(self._write_end)
                self._write_end = None

    def next(self, timeout=60):
        return self.lines.get(timeout=timeout)

    def until_end(self, timeout=60):
        """Every line up to the end event, which is the last, within `timeout` seconds in all."""
        deadline = time.monotonic() + timeout
        lines = [self.next(timeout)]
        while lines[-1].get("event") != "end":
            lines.append(self.next(max(0.0, deadline - time.monotonic())))
        return lines


class InProcess(Session):
    """A Launcher running in a thread of this process; code is what its run returned."""

    def __init__(self, **options):
        read_end, write_end = os.pipe()
        super().__init__(write_end)
        self.stdin = os.fdopen(read_end, "rb")
        self.out = Lines(self.lines)
        self.launcher = render.Launcher(self.stdin, self.out, **options)
        self.code = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        self.code = self.launcher.run()

    def until_end(self, timeout=60):
        lines = super().until_end(timeout)
        self.thread.join(timeout)
        assert not self.thread.is_alive()
        return lines


@pytest.fixture
def session():
    """Starts launchers in this process; after the test, ends each one's stdin and waits."""
    started = []

    def start(**options):
        started.append(InProcess(**options))
        return started[-1]

    yield start
    for each in started:
        each.close()
        each.thread.join(60)
        each.stdin.close()


@contextlib.contextmanager
def pinging(s, every):
    """Ping the launcher every `every` seconds, as vllm-lab does, while the block runs."""
    done = threading.Event()

    def ping():
        while not done.wait(every):
            s.send({"op": "ping"})

    thread = threading.Thread(target=ping, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join(10)


def ended(why):
    """The end line of a launcher that started nothing."""
    return {"event": "end", "why": why, "code": None, "polls": 0, "problems": [], "left": []}


def test_requests_are_answered_line_by_line_and_the_end_of_stdin_ends_the_launcher(session):
    s = session()
    s.send(b"not json\n")
    assert s.next()["error"].startswith("a request line is not JSON")
    s.send(b"\n[1]\n")
    assert s.next() == {"id": None, "error": "a request must be a JSON object"}
    s.send({"op": "hello"})
    assert s.next() == {"id": None, "error": "a request needs an integer id"}
    s.send({"id": True, "op": "hello"})
    assert s.next() == {"id": None, "error": "a request needs an integer id"}
    s.send({"id": 1, "op": "files", "files": {}})
    assert s.next() == {"id": 1, "error": "bad files request: hello must come first"}
    s.send({"id": 2, "op": "http", "method": "GET", "path": "/health"})
    assert s.next() == {"id": 2, "error": "unknown op 'http'"}
    # A ping gets no answer: the next line answers the request after it.
    s.send({"op": "ping"})
    s.send({"id": 3, "op": "start", "mode": "off", "min_available": 0})
    assert s.next() == {"id": 3, "error": "bad start request: hello must come first"}
    # Requests are read as UTF-8, answers written as ASCII.
    cafe = "caf" + chr(0xE9)
    s.send(json.dumps({"id": 4, "op": cafe}, ensure_ascii=False).encode() + b"\n")
    assert s.next() == {"id": 4, "error": f"unknown op {cafe!r}"}
    s.send(b"\xff\n")
    assert s.next()["error"].startswith("a request line is not JSON")
    s.close()
    assert s.until_end() == [ended("eof")]
    assert s.code == 0 and s.out.ascii


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [
        ({"venv": "lab/venv"}, "venv must be an absolute, normalized path"),
        ({"run_root": "/lab/runs/../x"}, "run_root must be an absolute, normalized path"),
        ({"run_id": "../r1"}, "run_id must be a name of letters, digits, '.', '_' and '-'"),
        ({"run_id": 1}, "run_id must be a string"),
    ],
)
def test_hello_refuses_a_path_or_run_id_it_cannot_trust(session, arguments, problem):
    s = session()
    request = {"id": 1, "op": "hello", "venv": VENV, "run_root": "/lab/runs", "run_id": "r1"}
    s.send(request | arguments)
    assert s.next() == {"id": 1, "error": f"bad hello request: {problem}"}
    s.close()
    assert s.until_end() == [ended("eof")]


def test_stop_ends_the_launcher_while_stdin_stays_open(session):
    s = session()
    s.send({"id": 1, "op": "stop"})
    assert s.until_end() == [ended("stop")]
    assert s.code == 0


def test_a_lost_heartbeat_ends_the_launcher(session):
    s = session(heartbeat=0.3)
    assert s.until_end(timeout=10) == [ended("heartbeat")]
    assert s.code == 1


def test_pings_keep_the_launcher_alive(session, monkeypatch):
    # The launcher's clock is the test's, so that no pause of the machine counts as silence.
    now = [0.0]
    monkeypatch.setattr(render, "time", SimpleNamespace(monotonic=lambda: now[0]))
    s = session(heartbeat=1.0)
    for _ in range(10):
        now[0] += 0.25
        s.send({"op": "ping"})
        time.sleep(0.25)
    # Still running, it has answered no ping; once it answers this, it has read them all.
    s.send({"id": 1, "op": "nope"})
    assert s.next() == {"id": 1, "error": "unknown op 'nope'"}
    now[0] += 1.1
    assert s.until_end() == [ended("heartbeat")]


def test_a_signal_ends_the_launcher(session):
    s = session()
    s.launcher.on_signal(signal.SIGTERM, None)
    assert s.until_end(timeout=10) == [ended("signal")]
    assert s.code == 1


def test_a_stdout_that_fails_ends_the_launcher_as_the_end_of_stdin():
    class Broken:
        writes = 0

        def write(self, data):
            Broken.writes += 1
            raise BrokenPipeError("vllm-lab is gone")

        def flush(self):
            pass

    read_end, write_end = os.pipe()
    with os.fdopen(read_end, "rb") as stdin:
        launcher = render.Launcher(stdin, Broken())
        os.write(write_end, b'{"id": 1, "op": "nope"}\n')
        try:
            assert launcher.run() == 0
        finally:
            os.close(write_end)
    assert Broken.writes == 1


@pytest.mark.skipif(sys.platform == "linux", reason="the launcher runs on Linux")
def test_the_launcher_refuses_to_run_off_linux(capsys):
    assert render.main() == 2
    assert "Linux distro only" in capsys.readouterr().err


# --- the facts script ----------------------------------------------------------------


def test_the_facts_name_vllms_platform_and_torchs_devices(monkeypatch):
    torch = _module(
        "torch",
        version=SimpleNamespace(cuda="12.4", hip=None),
        cuda=SimpleNamespace(is_available=lambda: True),
        xpu=SimpleNamespace(is_available=lambda: False),
    )
    platforms = _module("vllm.platforms", current_platform=SimpleNamespace(device_type="cpu"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm", _module("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    assert facts.device_type(True) == "cpu"
    assert facts.device_type(False) is None
    assert facts.torch_facts(True) == {
        "torch_cuda": "12.4",
        "torch_hip": None,
        "cuda_available": True,
        "xpu_available": False,
    }
    assert facts.torch_facts(False) == {
        "torch_cuda": None,
        "torch_hip": None,
        "cuda_available": False,
        "xpu_available": False,
    }


def test_entry_points_are_listed_by_distribution_and_group(monkeypatch):
    def dist(name, *points):
        entry_points = [SimpleNamespace(group=group, name=point) for group, point in points]
        return SimpleNamespace(name=name, entry_points=entry_points)

    dists = [
        dist("vllm", ("vllm.general_plugins", "b"), ("vllm.general_plugins", "a")),
        dist("other", ("vllm.platform_plugins", "gpu"), ("console_scripts", "other")),
        dist("plain", ("console_scripts", "plain")),
    ]
    monkeypatch.setattr(facts.importlib.metadata, "distributions", lambda: dists)
    assert facts.entry_points() == {
        "other": {"vllm.platform_plugins": ["gpu"]},
        "vllm": {"vllm.general_plugins": ["a", "b"]},
    }


def test_the_date_is_given_as_a_template_renders_it(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    assert facts.date_facts(datetime(2026, 12, 16, 23, 45, 7, tzinfo=UTC)) == {
        "date": "16 December 2026",
        "now": "2026-12-16T23:45:07+00:00",
        "tz": "UTC",
    }
    later = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone(timedelta(hours=1)))
    assert facts.date_facts(later)["now"] == "2026-01-02T03:04:05+01:00"


def test_the_lab_only_facts_read_the_distro(tmp_path, monkeypatch):
    (tmp_path / "cpuinfo").write_text("processor\t: 0\nflags\t\t: fpu avx2 sse\n", encoding="utf-8")
    (tmp_path / "dxg").write_bytes(b"")
    (tmp_path / "interop").write_text("enabled\ninterpreter /lab/init\n", encoding="utf-8")
    (tmp_path / "lib").mkdir()
    for name in ("libdxcore.so", "libcuda.so"):
        (tmp_path / "lib" / name).write_bytes(b"")
    paths = {"CPUINFO": "cpuinfo", "DXG": "dxg", "WSL_INTEROP": "interop", "WSL_LIB": "lib"}
    for constant, name in paths.items():
        monkeypatch.setattr(facts, constant, str(tmp_path / name))
    found = facts.lab_facts()
    assert found["cpu_flags"] == {"avx2": True, "avx512f": False}
    assert (found["dxg"], found["wsl_interop"]) == (True, "enabled")
    assert found["wsl_lib"] == ["libcuda.so", "libdxcore.so"]
    for constant in paths:
        monkeypatch.setattr(facts, constant, str(tmp_path / "missing"))
    found = facts.lab_facts()
    assert [found[key] for key in ("cpu_flags", "dxg", "wsl_interop", "wsl_lib")] == [
        None,
        False,
        None,
        None,
    ]


def test_the_lock_is_hashed_when_it_is_a_file(tmp_path):
    lock = tmp_path / "requirements.lock"
    lock.write_bytes(b"pins\n")
    assert facts.lock_sha256(str(lock)) == hashlib.sha256(b"pins\n").hexdigest()
    assert facts.lock_sha256(str(tmp_path / "missing")) is None
    assert facts.lock_sha256(str(tmp_path)) is None


@pytest.mark.skipif(
    any(importlib.util.find_spec(name) for name in ("vllm", "torch")),
    reason="vllm or torch is installed",
)
def test_the_real_facts_script_runs_isolated_on_the_standard_library(tmp_path):
    lock = tmp_path / "requirements.lock"
    lock.write_bytes(b"pins\n")
    out = subprocess.run(  # noqa: S603 - this test's own Python, fixed arguments
        [sys.executable, "-I", str(SRC / "_vllm_facts.py"), "--lock", str(lock)],
        capture_output=True,
        check=True,
        timeout=120,
    )
    answer = json.loads(out.stdout)
    assert answer["versions"]["python"] == platform.python_version()
    assert (answer["versions"]["vllm"], answer["versions"]["torch"]) == (None, None)
    assert (answer["device"], answer["torch_cuda"], answer["cuda_available"]) == (None, None, False)
    assert answer["zentorch"] is False
    assert answer["lock_sha256"] == hashlib.sha256(b"pins\n").hexdigest()
    assert re.fullmatch(r"[0-9]{2} [A-Z][a-z]+ [0-9]{4}", answer["date"])


# --- a server, on Linux --------------------------------------------------------------

# The fake vllm. The launcher's argv puts the snapshot third, so its config.json steers it.
FAKE_VLLM = f"""
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
print("pids", os.getpid(), child.pid, flush=True)
# As vLLM's server has them: each goes through the server's exit on its own.
for _ in range(8):
    threading.Thread(target=time.sleep, args=(120,), daemon=True).start()
with open(os.path.join(sys.argv[3], "config.json"), encoding="utf-8") as fh:
    config = json.load(fh)
if config.get("listen_also"):
    also = socket.socket()
    also.bind((config["listen_also"], 0))
    also.listen()
print({LOG_LINE!r}, flush=True)


class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/exit":
            os._exit(3)
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


http.server.HTTPServer(("127.0.0.1", 8791), Health).serve_forever()
"""


def fake_venv(tmp_path, server=FAKE_VLLM):
    """A venv in `tmp_path` whose vllm runs `server`, FAKE_VLLM unless given, and whose python is
    this test's, and the lock beside it. A Python built as a shared library may find libpython
    only through LD_LIBRARY_PATH, which the server's environment never has: the venv's scripts
    set it."""
    folder = tmp_path / "venv" / "bin"
    folder.mkdir(parents=True)
    script = tmp_path / "fake_vllm.py"
    script.write_text(server, encoding="utf-8")
    head = "#!/bin/sh\n"
    if "LD_LIBRARY_PATH" in os.environ:
        head += f"export LD_LIBRARY_PATH={shlex.quote(os.environ['LD_LIBRARY_PATH'])}\n"
    python = shlex.quote(sys.executable)
    runs = {"vllm": f"{python} {shlex.quote(str(script))}", "python": python}
    for name, command in runs.items():
        (folder / name).write_text(f'{head}exec {command} "$@"\n', encoding="utf-8")
        (folder / name).chmod(0o755)
    (tmp_path / "requirements.lock").write_bytes(b"pins\n")
    return str(tmp_path / "venv")


class Booted(Session):
    """The launcher as the lab runs it: the lab's boot script (vllm_lab.BOOT_SOURCE) under -I -S,
    which runs the source sent first on its stdin. Its stderr goes to launcher.err in
    `tmp_path`."""

    def __init__(self, tmp_path):
        source = (SRC / "_vllm_render.py").read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        boot = vllm_lab.BOOT_SOURCE
        read_end, write_end = os.pipe()
        super().__init__(write_end)
        self.errors = tmp_path / "launcher.err"
        with open(self.errors, "wb") as err:
            self.proc = subprocess.Popen(  # noqa: S603 - this test's own Python, fixed arguments
                [sys.executable, "-I", "-S", "-c", boot, digest, str(len(source))],
                stdin=read_end,
                stdout=subprocess.PIPE,
                stderr=err,
            )
        os.close(read_end)
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self.send(source)

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(json.loads(line))

    def _stderr(self):
        return self.errors.read_text(encoding="utf-8", errors="replace")

    def next(self, timeout=60):
        try:
            return super().next(timeout)
        except queue.Empty:
            raise AssertionError(
                f"no line from the launcher; its stderr: {self._stderr()}"
            ) from None

    def wait(self, timeout=120):
        """The launcher's exit status; one that does not exit in time is killed."""
        try:
            code = self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise AssertionError(
                f"the launcher did not exit; its stderr: {self._stderr()}"
            ) from None
        self._reader.join(timeout)
        self.proc.stdout.close()
        return code


def encoded(files):
    return {name: base64.b64encode(data).decode("ascii") for name, data in files.items()}


def ask(s, request_id, op, **arguments):
    """Send a request; return its answer, which must be ok."""
    s.send({"id": request_id, "op": op, **arguments})
    reply = s.next()
    assert reply.get("id") == request_id and "ok" in reply, reply
    return reply["ok"]


def hello(s, tmp_path):
    """Say hello with a fake venv in `tmp_path`; return the venv and the run folder."""
    venv = fake_venv(tmp_path)
    run = ask(s, 1, "hello", venv=venv, run_root=str(tmp_path / "runs"), run_id="r1")["run"]
    return venv, run


def logged(ready, lines):
    """Every line the server logged: those the ready answer holds, then the log events."""
    return ready["log"] + [line["line"] for line in lines if line.get("event") == "log"]


def logged_pids(log):
    """The PIDs FAKE_VLLM logs: its own and its child's."""
    for line in log:
        match = re.fullmatch(r"pids ([0-9]+) ([0-9]+)", line)
        if match:
            return [int(match.group(1)), int(match.group(2))]
    pytest.fail(f"no PIDs in {log}")


def gone(pid):
    """True when `pid` has exited: it has no stat, or a zombie's."""
    found = proc_stat(pid)
    return found is None or found.state in render.DEAD


@LINUX_ONLY
@X86_64_ONLY
def test_the_launcher_runs_from_its_source_and_stops_the_group_when_stdin_ends(tmp_path):
    s = Booted(tmp_path)
    try:
        with pinging(s, 1.0):
            venv, run = hello(s, tmp_path)
            files = {"_vllm_facts.py": (SRC / "_vllm_facts.py").read_bytes(), "config.json": b"{}"}
            sha256 = ask(s, 2, "files", files=encoded(files))["sha256"]
            found = ask(s, 3, "facts")["facts"]
            ready = ask(s, 4, "start", mode="server", min_available=0)
    finally:
        s.close()
        code = s.wait()
    assert sha256 == {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    assert os.path.isfile(os.path.join(run, "vllm-config", "do_not_track"))
    assert (found["versions"]["vllm"], found["tz"]) == (None, "UTC")
    assert found["lock_sha256"] == hashlib.sha256(b"pins\n").hexdigest()
    assert ready["args"] == render.server_args(venv, run, "server")
    assert ready["env"] == render.server_env(venv, run, iomp=False)
    assert ready["listeners"] == ["127.0.0.1:8791"]
    lines = s.until_end()
    end = lines[-1]
    assert (end["why"], end["code"], end["problems"], end["left"]) == (
        "eof",
        -signal.SIGTERM,
        [],
        [],
    )
    pids = logged_pids(logged(ready, lines))
    assert ready["pid"] == pids[0]
    assert all(gone(pid) for pid in pids)
    assert code == 0


@LINUX_ONLY
def test_a_lost_heartbeat_stops_the_server_and_its_group(tmp_path, session):
    s = session(heartbeat=60.0, grace=2.0, interval=0.2, memory_interval=0.2)
    with pinging(s, 0.2):
        hello(s, tmp_path)
        sha256 = ask(s, 2, "files", files=encoded({"config.json": b"{}"}))["sha256"]
        ready = ask(s, 3, "start", mode="off", min_available=0)
    # Only now may the heartbeat lapse: a pause of the machine during the start is none.
    s.launcher.heartbeat = 2.0
    assert sha256 == {"config.json": hashlib.sha256(b"{}").hexdigest()}
    lines = s.until_end()
    end = lines[-1]
    assert (end["why"], end["code"], end["problems"], end["left"]) == (
        "heartbeat",
        -signal.SIGTERM,
        [],
        [],
    )
    assert end["polls"] > 0
    log = logged(ready, lines)
    assert LOG_LINE in log
    memory = [line for line in lines if line.get("event") == "memory"]
    assert memory and memory[0]["available"] > 0 and memory[0]["processes"] == 2
    assert all(gone(pid) for pid in logged_pids(log))
    assert s.code == 1


@LINUX_ONLY
def test_a_server_that_exits_by_itself_ends_the_launcher_with_its_code(
    tmp_path, monkeypatch, session
):
    s = session(heartbeat=60.0, grace=2.0, interval=0.01)
    exits = render._wait_unreaped

    def exits_and_two_looks(pid):
        """Let the launcher notice the exit only once the watch has looked twice since."""
        exits(pid)
        polls = s.launcher._watch.report()[0]
        while s.launcher._watch.report()[0] < polls + 2:
            if s.launcher._watch_stop.wait(0.001):
                break

    monkeypatch.setattr(render, "_wait_unreaped", exits_and_two_looks)
    with pinging(s, 1.0):
        hello(s, tmp_path)
        ask(s, 2, "files", files=encoded({"config.json": b"{}"}))
        ready = ask(s, 3, "start", mode="off", min_available=0)
        connection = http.client.HTTPConnection("127.0.0.1", 8791, timeout=60)
        connection.request("GET", "/exit")
        with pytest.raises(ConnectionError):
            connection.getresponse()
        connection.close()
        lines = s.until_end()
    end = lines[-1]
    assert (end["why"], end["code"], end["problems"], end["left"]) == ("exit", 3, [], [])
    # The child it left running is stopped too.
    assert all(gone(pid) for pid in logged_pids(logged(ready, lines)))
    assert s.code == 1


@LINUX_ONLY
def test_a_listener_off_127_0_0_1_trips_the_watch_and_kills_the_group(tmp_path, session):
    s = session(heartbeat=60.0, interval=0.2)
    hello(s, tmp_path)
    s.send({"id": 2, "op": "files", "files": encoded({"model.safetensors": b"weights"})})
    assert s.next() == {
        "id": 2,
        "error": "bad files request: 'model.safetensors' is not a file the server may get",
    }
    s.send({"id": 3, "op": "files", "files": {"config.json": "@@"}})
    assert s.next() == {"id": 3, "error": "bad files request: config.json is not base64"}
    ask(s, 4, "files", files=encoded({"config.json": b'{"listen_also": "127.0.0.2"}'}))
    s.send({"id": 5, "op": "start", "mode": "off", "min_available": 0})
    lines = s.until_end()
    [reply] = [line for line in lines if line.get("id") == 5]
    assert "error" in reply
    end = lines[-1]
    assert (end["why"], end["left"]) == ("net", [])
    listens = re.compile(r"process [0-9]+ listens on 127\.0\.0\.2:[0-9]+")
    assert any(listens.fullmatch(problem) for problem in end["problems"])
    log = [line["line"] for line in lines if line.get("event") == "log"]
    assert all(gone(pid) for pid in logged_pids(log))
    assert s.code == 1


# --- orphans, on Linux ---------------------------------------------------------------

# What the fake vllm of the orphan tests runs first, before FAKE_VLLM: a double fork for each
# entry of config.json's "orphans". The middle process takes a session of its own, forks the
# orphan and exits, and the server reaps it. The kernel gives an exiting process's children their
# new parent, here the launcher as the subreaper of what it starts, before it makes the zombie a
# wait reaps (kernel/exit.c, exit_notify), so the orphan is the launcher's child by then. The
# server then writes each orphan's PID, its middle's and its start time to config.json's
# "report", before it serves /health. Each orphan lets go of the server's log pipe and gives its
# PID once it has blocked SIGUSR1; then a "stay" orphan waits to be killed, an "exit" orphan
# exits at SIGUSR1, and a "listen" orphan listens on 127.0.0.2 at SIGUSR1 and waits to be killed.
ORPHANING = """\
import json
import os
import signal
import socket
import sys

with open(os.path.join(sys.argv[3], "config.json"), encoding="utf-8") as fh:
    steer = json.load(fh)


def orphan(announce, then):
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null, fd)
    os.close(null)
    signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGUSR1])
    os.write(announce, str(os.getpid()).encode("ascii"))
    os.close(announce)
    if then != "stay":
        signal.sigwait([signal.SIGUSR1])
    if then == "listen":
        held = socket.socket()
        held.bind(("127.0.0.2", 0))
        held.listen()
    while then != "exit":
        signal.pause()


made = []
for then in steer.get("orphans", []):
    read_end, write_end = os.pipe()
    middle = os.fork()
    if middle == 0:
        try:
            os.close(read_end)
            os.setsid()
            if os.fork() == 0:
                orphan(write_end, then)
        finally:
            os._exit(0)
    os.close(write_end)
    with os.fdopen(read_end, "rb") as fh:
        pid = int(fh.read())
    os.waitpid(middle, 0)
    with open(f"/proc/{pid}/stat", "rb") as fh:
        start = int(fh.read().rpartition(b")")[2].split()[19])
    made.append([pid, middle, start])
if made:
    with open(steer["report"], "w", encoding="utf-8") as fh:
        json.dump(made, fh)
"""
REPORT = "orphans.json"
# The launcher reaps after each look of its watch, one a second: generous, for a loaded VM.
REAP_TIMEOUT = 15.0
PIDS_LINE = re.compile(r"pids [0-9]+ [0-9]+")
# FAKE_VLLM logs its pids line before it serves /health: in ready's log, or soon after ready.
PIDS_TIMEOUT = 60.0


def proc_stat(pid):
    """/proc/<pid>/stat, read; None once `pid` has no entry."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            return render.parse_stat(fh.read().decode("ascii", errors="replace"))
    except (FileNotFoundError, ProcessLookupError):
        return None


def running(pid, start):
    """True while `pid` is the process that started at `start`, and it has not exited."""
    found = proc_stat(pid)
    return found is not None and found.start == start and found.state not in render.DEAD


def ignores(pid, sig):
    """True when `pid` ignores `sig`: SigIgn in /proc/<pid>/status, a mask in hex, has bit
    sig - 1 (fs/proc/array.c, render_sigset_t)."""
    with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as fh:
        mask = int(render.status_field(fh.read(), "SigIgn"), 16)
    return bool(mask >> (sig - 1) & 1)


def send_signal(pid, start, sig):
    """Send `sig` to `pid` through a pidfd opened before its start time is checked."""
    fd = os.pidfd_open(pid)
    try:
        assert running(pid, start), f"process {pid} ended before it was sent {sig.name}"
        signal.pidfd_send_signal(fd, sig)
    finally:
        os.close(fd)


def kill_left(started):
    """SIGKILL each process of `started`, PID to start time, that still runs, through a pidfd
    opened before its start time is checked; return their PIDs."""
    left = []
    for pid, start in started.items():
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            if running(pid, start):
                signal.pidfd_send_signal(fd, signal.SIGKILL)
                left.append(pid)
        finally:
            os.close(fd)
    return sorted(left)


@contextlib.contextmanager
def booting(tmp_path, code):
    """The launcher booted as the lab boots it (Booted), and a dict in which the test notes the
    processes it learns the launcher started, PID to start time. At the end stdin ends, and the
    launcher must exit with `code`; the orphans of the server's report are noted too, and any
    noted process still running is then killed by its PID, which fails the test."""
    s, started = Booted(tmp_path), {}
    try:
        yield s, started
    finally:
        s.close()
        try:
            exited = s.wait()
        finally:
            with contextlib.suppress(OSError, ValueError):
                for pid, _, start in json.loads((tmp_path / REPORT).read_text(encoding="utf-8")):
                    started.setdefault(pid, start)
            left = kill_left(started)
    assert left == [], f"processes ran on after the launcher exited, and were killed: {left}"
    assert exited == code


def adopted(launcher, report, started):
    """The orphans `report` names, each as (PID, start time), noted in `started`, each found
    adopted: its PPid in /proc/<pid>/status is the launcher's PID. The server wrote `report`
    once it had reaped each orphan's middle process, and before it served /health, so before
    ready."""
    orphans = []
    for pid, middle, start in json.loads(report.read_text(encoding="utf-8")):
        started[pid] = start
        found = proc_stat(pid)
        assert found is not None and found.start == start, f"orphan {pid} is gone"
        # Its middle's session and process group, not the server's: no signal to the server's
        # group reaches it, and the server's tree holds it only as a child of the launcher.
        assert (found.session, found.pgrp) == (middle, middle), found
        with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as fh:
            parent = render.status_field(fh.read(), "PPid")
        assert parent == str(launcher), f"orphan {pid} has PPid {parent}, not {launcher}"
        orphans.append((pid, start))
    return orphans


def start_with_orphan(s, tmp_path, then, started):
    """Start the server with one orphan that does `then` (ORPHANING), note FAKE_VLLM's two
    processes in `started`, and the orphan, found adopted; return the orphan's PID and start
    time, and the lines read after ready to find FAKE_VLLM's pids line, if ready's log lacks it."""
    venv = fake_venv(tmp_path, server=ORPHANING + FAKE_VLLM)
    said = ask(s, 1, "hello", venv=venv, run_root=str(tmp_path / "runs"), run_id="r1")
    # The boot script runs the launcher in its own process: the one this test started.
    assert said["pid"] == s.proc.pid
    # A launcher that ignores SIGCHLD, as it would when its starter did (an ignored signal stays
    # ignored across fork and execve), has the kernel reap its children for it (kernel/signal.c,
    # do_notify_parent): an orphan's entry would go without its reap, and the server's exit
    # status would read as 0.
    assert not ignores(said["pid"], signal.SIGCHLD), "the launcher runs with SIGCHLD ignored"
    config = {"orphans": [then], "report": str(tmp_path / REPORT)}
    ask(s, 2, "files", files=encoded({"config.json": json.dumps(config).encode()}))
    ready = ask(s, 3, "start", mode="off", min_available=0)
    # The pings keep the launcher running and its memory events come every 5 s, so no read
    # times out: the deadline bounds the wait.
    lines, deadline = [], time.monotonic() + PIDS_TIMEOUT
    while not any(PIDS_LINE.fullmatch(line) for line in logged(ready, lines)):
        assert time.monotonic() < deadline, f"no pids line {PIDS_TIMEOUT:.0f} s on: {lines}"
        lines.append(s.next())
        assert lines[-1].get("event") != "end", lines
    pids = logged_pids(logged(ready, lines))
    assert pids[0] == ready["pid"]
    for pid in pids:
        found = proc_stat(pid)
        assert found is not None, f"the server's process {pid} is gone at ready"
        started[pid] = found.start
    [(orphan, start)] = adopted(said["pid"], tmp_path / REPORT, started)
    return orphan, start, lines


def state_until_gone(pid, start, timeout):
    """None once `pid`, started at `start`, has no /proc entry, within `timeout` seconds; its
    state then otherwise. An exited process keeps its entry, State Z, until its parent reaps it."""
    deadline = time.monotonic() + timeout
    while True:
        found = proc_stat(pid)
        if found is None or found.start != start:
            return None
        if time.monotonic() >= deadline:
            return found.state
        time.sleep(0.05)


@LINUX_ONLY
@X86_64_ONLY
def test_an_adopted_orphans_listener_off_127_0_0_1_trips_the_watch_of_its_roots_tree(tmp_path):
    with booting(tmp_path, 1) as (s, started):
        with pinging(s, 1.0):
            orphan, start, lines = start_with_orphan(s, tmp_path, "listen", started)
        # It listens only now, adopted, and only the server's tree can take it in, as the
        # launcher's child: the watch must trip and kill it with the server's group.
        send_signal(orphan, start, signal.SIGUSR1)
        lines += s.until_end()
        end = lines[-1]
        assert (end["why"], end["code"], end["left"]) == ("net", -signal.SIGKILL, []), end
        listens = re.compile(rf"process {orphan} listens on 127\.0\.0\.2:[0-9]+")
        assert any(listens.fullmatch(problem) for problem in end["problems"]), end
        assert [pid for pid, at in started.items() if running(pid, at)] == []


@LINUX_ONLY
@X86_64_ONLY
def test_an_adopted_orphan_that_exits_while_the_launcher_runs_is_reaped_by_it(tmp_path):
    with booting(tmp_path, 0) as (s, started):
        with pinging(s, 1.0):
            orphan, start, lines = start_with_orphan(s, tmp_path, "exit", started)
            send_signal(orphan, start, signal.SIGUSR1)
            # Only its parent can reap it: until the launcher does, its entry stays, State Z.
            state = state_until_gone(orphan, start, REAP_TIMEOUT)
            assert state is None, f"orphan {orphan} has State {state} {REAP_TIMEOUT:.0f} s on"
            assert s.proc.poll() is None, "the launcher ended before the orphan's entry went"
        s.close()
        lines += s.until_end()
        # The end of stdin ended the launcher: it ran on until then. The server's status is its
        # group's SIGTERM: had the kernel reaped the launcher's children itself, it would read 0.
        end = lines[-1]
        assert (end["why"], end["code"], end["problems"], end["left"]) == (
            "eof",
            -signal.SIGTERM,
            [],
            [],
        ), end


@LINUX_ONLY
@X86_64_ONLY
def test_an_adopted_orphan_running_when_stdin_ends_is_stopped_by_its_roots_group(tmp_path):
    with booting(tmp_path, 0) as (s, started):
        with pinging(s, 1.0):
            orphan, start, lines = start_with_orphan(s, tmp_path, "stay", started)
        assert running(orphan, start)
        s.close()
        lines += s.until_end()
        end = lines[-1]
        assert (end["why"], end["code"], end["problems"], end["left"]) == (
            "eof",
            -signal.SIGTERM,
            [],
            [],
        ), end
        # Out of the server's process group, the orphan is reached only as a member of the
        # server's tree: its group signals each member through a pidfd before the end event.
        assert not running(orphan, start), f"orphan {orphan} runs on after the end event"
        assert [pid for pid, at in started.items() if running(pid, at)] == []
