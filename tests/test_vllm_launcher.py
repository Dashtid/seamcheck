"""The launcher vllm-lab runs in the lab's distro (_vllm_render.py) and its facts script
(_vllm_facts.py), each loaded by path: no module of seamcheck imports them.

The watch, the server's command and the protocol are tested everywhere, over a fake /proc that
prints its tables as the kernel does, in this machine's byte order. Starting and stopping a
server takes Linux, its /proc and a free port 8791: those tests run there only, against a fake
vllm that serves /health.
"""

import base64
import contextlib
import errno
import hashlib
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
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta, timezone
from types import ModuleType, SimpleNamespace

import pytest
from test_results import ROOT

from seamcheck import vllm_channels, vllm_lab

SRC = ROOT / "src" / "seamcheck"
LINUX_ONLY = pytest.mark.skipif(sys.platform != "linux", reason="the launcher runs on Linux only")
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
        # A task's fd to what it holds at each read of its link or its protocol, one after
        # another, the last for good: the kernel resolves the fd anew at each read. None: closed.
        self.reads = {}
        # A socket inode to the protocol sockfs names it by: TCP's unless named here.
        self.protocols = {}
        # Keyed by a read's parts, by ("task", pid), by ("fd", task), by ("link", task, fd), by
        # ("protocol", task, fd) or by "pids".
        self.errors = {}
        # A PID to the stat it has once its fd folder is read: another process's, or None.
        self.exiting = {}
        # The same, once a socket's protocol is read through its fd.
        self.exiting_at_protocol = {}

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
        raise PermissionError(f"the fd folder of {pid}")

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

    def protocol(self, pid, task, fd):
        if ("protocol", task, fd) in self.errors:
            raise self.errors[("protocol", task, fd)]
        if pid in self.exiting_at_protocol:
            self._exit(pid, self.exiting_at_protocol)
        match = re.fullmatch(r"socket:\[([0-9]+)\]", self._target(task, fd))
        if match is None:
            raise OSError(errno.EOPNOTSUPP, "no socket")
        return self.protocols.get(int(match.group(1)), "TCP")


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
    """A watch over the server's tree, once the server is ready unless `listening` is false."""
    watch = render.Watch(proc, OWN)
    watch.trees = (render.Tree(proc, SERVER, START),)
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
def test_a_socket_whose_fd_goes_before_its_protocol_is_read_is_skipped(error):
    proc = holding("AF_VSOCK")
    proc.errors[("protocol", CHILD, "1")] = error
    assert watching(proc).look() == render.Look([], ["127.0.0.1:8791"])


def test_a_process_that_exits_before_its_sockets_protocol_is_read_is_skipped():
    proc = holding("AF_VSOCK")
    # Its memory let go between the link and the protocol: its fd folder is root's now.
    proc.exiting_at_protocol[CHILD] = stat(CHILD, SERVER, START + 50, SERVER, "R", vsize=0)
    assert watching(proc).look() == render.Look([], ["127.0.0.1:8791"])


@pytest.mark.parametrize(
    "error",
    [PermissionError(errno.EPERM, "not permitted"), OSError(errno.EOPNOTSUPP, "not supported")],
)
def test_a_protocol_that_cannot_be_read_trips_the_watch(error):
    # The fd still holds the socket when its link is read again: no other file took it over.
    proc = fake()
    proc.errors[("protocol", CHILD, "1")] = error
    assert watching(proc).look().problems == [
        f"the network watch could not look: {type(error).__name__}: {error}"
    ]


def test_a_name_read_after_the_fd_took_another_socket_waits_for_the_next_look():
    # Between the link and the name read, fd 1 was closed and its number reused by socket 8000:
    # the name is 8000's, not HELD's, and the link read again says so.
    proc = holding("UNIX-STREAM")
    proc.protocols[8000] = "AF_VSOCK"
    proc.reads[(CHILD, "1")] = [f"socket:[{HELD}]", "socket:[8000]"]
    watch = watching(proc)
    assert watch.look() == render.Look([], ["127.0.0.1:8791"])
    assert watch.look().problems == ["process 101 has a socket of protocol 'AF_VSOCK'"]


def test_a_reading_paired_with_the_wrong_socket_hides_no_other():
    # HELD, an AF_VSOCK socket, is in a thread's own file table too; while that fd is read, it
    # is closed, reused by TCP socket 8000 and given HELD again, so its reading is TCP's.
    proc = holding("AF_VSOCK")
    proc.thread(CHILD, THREAD, START + 60, fds=[f"socket:[{HELD}]"])
    proc.reads[(THREAD, "0")] = [f"socket:[{HELD}]", "socket:[8000]", f"socket:[{HELD}]"]
    assert watching(proc).look().problems == ["process 101 has a socket of protocol 'AF_VSOCK'"]


@pytest.mark.parametrize("then", ["/etc/hosts", None])
def test_a_socket_whose_fd_takes_another_file_before_its_protocol_is_read_is_skipped(then):
    # getaddrinfo closed its NETLINK socket and opened /etc/hosts at the same fd: the name read
    # fails with EOPNOTSUPP, and the fd, read again, holds the file or is closed.
    proc = holding("NETLINK")
    proc.reads[(CHILD, "1")] = [f"socket:[{HELD}]", "/etc/hosts", then]
    assert watching(proc).look() == render.Look([], ["127.0.0.1:8791"])


class FakeSocket:
    """A socket of the start's self-test, by its fd alone; it notes that it was closed."""

    def __init__(self, fd):
        self.fd = fd
        self.closed = False

    def fileno(self):
        return self.fd

    def close(self):
        self.closed = True


def own_fakes(proc, *protocols):
    """The self-test's sockets as own_sockets opens them, faked: for each (class, protocol), a
    socket of this thread's own task in `proc` that reads as `protocol`."""
    task = threading.get_native_id()
    sockets = []
    for fd, (allowed, protocol) in enumerate(protocols, start=3):
        proc.links.setdefault(task, {})[str(fd)] = f"socket:[{9100 + fd}]"
        proc.protocols[9100 + fd] = protocol
        sockets.append(render.OwnSocket(f"socket {fd}", FakeSocket(fd), allowed))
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
def test_the_start_self_test_holds_each_socket_to_its_class(monkeypatch, protocols, refusal):
    proc = FakeProc()
    sockets = own_fakes(proc, *zip(SELF_TEST_CLASSES, protocols, strict=True))
    monkeypatch.setattr(render, "own_sockets", lambda: sockets)
    if refusal is None:
        render.prove_protocols(proc)
    else:
        with pytest.raises(OSError, match=re.escape(refusal)):
            render.prove_protocols(proc)
    assert all(own.sock.closed for own in sockets)


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(errno.EPERM, "not permitted"),
        OSError(errno.EOPNOTSUPP, "not supported"),
        FileNotFoundError(errno.ENOENT, "gone"),
    ],
)
def test_the_start_self_test_refuses_a_protocol_it_cannot_read(monkeypatch, error):
    proc = FakeProc()
    names = ["UNIX-STREAM", "UNIX-STREAM", "UNIX", "UNIX", "TCP", "UDP", "NETLINK"]
    sockets = own_fakes(proc, *zip(SELF_TEST_CLASSES, names, strict=True))
    proc.errors[("protocol", threading.get_native_id(), "7")] = error
    monkeypatch.setattr(render, "own_sockets", lambda: sockets)
    with pytest.raises(OSError, match=re.escape(f"the protocol of socket 7: {error}")):
        render.prove_protocols(proc)
    assert all(own.sock.closed for own in sockets)


@pytest.mark.skipif(sys.platform == "linux", reason="the launcher runs on Linux")
def test_protocols_are_read_on_linux_only():
    with pytest.raises(OSError, match="Linux only"):
        render.Proc().protocol(1, 1, "0")
    with pytest.raises(OSError, match="Linux only"):
        render.own_sockets()


@LINUX_ONLY
def test_sockfs_names_real_sockets_by_their_protocols():
    # Linux 5.15 gave AF_UNIX stream sockets a name of their own.
    release = tuple(int(part) for part in re.findall(r"[0-9]+", platform.release())[:2])
    stream = "UNIX-STREAM" if release >= (5, 15) else "UNIX"
    proc, pid, task = render.Proc(), os.getpid(), threading.get_native_id()
    sockets = render.own_sockets()
    try:
        names = [proc.protocol(pid, task, str(own.sock.fileno())) for own in sockets]
    finally:
        for own in sockets:
            own.sock.close()
    assert [own.allowed for own in sockets] == SELF_TEST_CLASSES
    assert names == [stream, stream, "UNIX", "UNIX", "TCP", "UDP", "NETLINK"]
    # A file that is no socket has no protocol: a pipe's inode has no xattrs at all.
    read_end, write_end = os.pipe()
    try:
        with pytest.raises(OSError) as raised:
            proc.protocol(pid, task, str(read_end))
    finally:
        os.close(read_end)
        os.close(write_end)
    assert raised.value.errno == errno.EOPNOTSUPP
    render.prove_protocols(proc)


@LINUX_ONLY
def test_the_launcher_exits_2_when_its_self_test_fails():
    # In a process of its own: main() makes the process a subreaper.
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
    "how", ["stat", "fd folder", "reused", "exiting", "link", "zombie", "tasks"]
)
def test_a_process_that_exits_while_it_is_read_is_skipped(how):
    proc = fake(tcp=[SERVER_ROW, row(ANY4, 9000, inode=HELD)])
    if how == "stat":
        # Listed, then gone before its stat is read.
        proc.errors[(str(CHILD), "stat")] = FileNotFoundError("gone")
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


@pytest.mark.parametrize("how", ["gone", "exiting", "dead"])
def test_a_thread_that_exits_while_it_is_read_is_skipped(how):
    proc = fake(tcp=[SERVER_ROW, row(ANY4, 9000, inode=8000)])
    proc.thread(CHILD, THREAD, START + 60, fds=["socket:[8000]"])
    proc.errors[("fd", THREAD)] = PermissionError("root's")
    if how == "gone":
        # Listed, then released before its stat is read.
        proc.errors[(str(CHILD), "task", str(THREAD), "stat")] = FileNotFoundError("gone")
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
        """Every line up to the end event, which is the last."""
        lines = [self.next(timeout)]
        while lines[-1].get("event") != "end":
            lines.append(self.next(timeout))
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


def test_pings_keep_the_launcher_alive(session):
    s = session(heartbeat=1.0)
    with pinging(s, 0.1):
        time.sleep(2.5)
        assert s.thread.is_alive() and s.lines.empty()
    assert s.until_end(timeout=10) == [ended("heartbeat")]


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

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
print("pids", os.getpid(), child.pid, flush=True)
with open(os.path.join(sys.argv[3], "config.json"), encoding="utf-8") as fh:
    config = json.load(fh)
if config.get("listen_also"):
    also = socket.socket()
    also.bind((config["listen_also"], 0))
    also.listen()
print({LOG_LINE!r}, flush=True)


class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


http.server.HTTPServer(("127.0.0.1", 8791), Health).serve_forever()
"""


def fake_venv(tmp_path):
    """A venv in `tmp_path` whose vllm runs FAKE_VLLM and whose python is this test's, and the
    lock beside it. A Python built as a shared library may find libpython only through
    LD_LIBRARY_PATH, which the server's environment never has: the venv's scripts set it."""
    folder = tmp_path / "venv" / "bin"
    folder.mkdir(parents=True)
    script = tmp_path / "fake_vllm.py"
    script.write_text(FAKE_VLLM, encoding="utf-8")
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
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            text = fh.read().decode("ascii", errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return True
    return render.parse_stat(text).state in render.DEAD


@LINUX_ONLY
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
    s = session(heartbeat=2.0, grace=2.0, interval=0.2, memory_interval=0.2)
    with pinging(s, 0.2):
        hello(s, tmp_path)
        sha256 = ask(s, 2, "files", files=encoded({"config.json": b"{}"}))["sha256"]
        ready = ask(s, 3, "start", mode="off", min_available=0)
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
