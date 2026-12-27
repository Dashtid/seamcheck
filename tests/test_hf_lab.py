"""hf_lab: the lab's environment, record and checks, its process tree and network watch, and
whole runs: tests/_fake_hf_helper.py as the helper, and _build.FakeServe in a process of its own
as serve. Every look at the machine (netstat, free memory) is injected. The runs start processes
and find the ones under them as the lab does, so they run on Windows only.
"""

import hashlib
import json
import ntpath
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import _fake_hf_helper as fake
import pytest
from test_check_cli import BANNER
from test_report_cli import REPO, REVISION, write_snapshot
from test_results import (
    LOCAL,
    check_negative_control,
    check_no_local_detail,
    check_prompt_ids,
    check_sane,
)

from seamcheck import cli, disclosure, hf_lab
from seamcheck.cli import main
from seamcheck.helper import HelperError
from seamcheck.hf_channels import library_channels
from seamcheck.hf_vocab import read_hf_vocab
from seamcheck.probe import ModelMismatchError

DRIVE = "C:"
PYTHON = Path(sys.executable)
HELPER = Path(fake.__file__)
TESTS = Path(__file__).resolve().parent
FIXTURES = TESTS / "fixtures" / "hf"
GIB = 2**30
WINDOWS_ONLY = pytest.mark.skipif(sys.platform != "win32", reason="the lab runs on Windows only")
TRIPPED = "the network watch saw a socket off loopback, or could not look"


def _win(*parts):
    """A Windows path built from parts, so no source line spells a local path."""
    return PureWindowsPath(DRIVE + "\\", *parts)


def _outside_git(tmp_path):
    if disclosure.inside_git_worktree(tmp_path / "x"):
        pytest.skip("the temporary folder is inside a git work tree")


# The other process in these tables is System, PID 4, on sockets System holds. Windows gives
# every process a PID that is a multiple of 4 and gives 4 to System alone, so the watch of a
# whole run, which watches the real PIDs of what the run started, never takes System's rows for
# the run's. The fake PIDs, 4242 and 4343, are no multiple of 4: no real process has them.
QUIET = """
Active Connections

  Proto  Local Address          Foreign Address        State           PID
  TCP    0.0.0.0:445            0.0.0.0:0              LISTENING       4
"""

NETSTAT = """
Active Connections

  Proto  Local Address          Foreign Address        State           PID
  TCP    0.0.0.0:445            0.0.0.0:0              LISTENING       4
  TCP    127.0.0.1:8790         0.0.0.0:0              LISTENING       4242
  TCP    127.0.0.1:8790         127.0.0.1:50000        ESTABLISHED     4242
  TCP    127.0.0.1:50001        127.0.0.1:50002        ESTABLISHED     4343
  TCP    [::1]:50003            [::1]:50004            ESTABLISHED     4343
  TCP    10.0.0.5:50005         203.0.113.7:445        ESTABLISHED     4
  TCP    10.0.0.5:50006         203.0.113.7:443        TIME_WAIT       0
  UDP    10.0.0.5:137           *:*                                    4
  UDP    127.0.0.1:50007        *:*                                    4343
"""
WATCHED = {4242, 4343}
# What the watch of a run finds, in the tests of a run whose watch tripped.
OUTWARD = "process 1 has a connection to 203.0.113.7:443"


def _started_watches(monkeypatch):
    """Each network watch started from now on, kept as its start() is called."""
    watches = []
    start = hf_lab.NetWatch.start

    def keep(watch):
        watches.append(watch)
        start(watch)

    monkeypatch.setattr(hf_lab.NetWatch, "start", keep)
    return watches


def _said(capsys):
    """The lines marked [-] on the terminal, without their mark."""
    lines = capsys.readouterr().err.splitlines()
    return [line.removeprefix("[-] ") for line in lines if line.startswith("[-]")]


def _own_lines(watches):
    """netstat's line for each started watch's own listener, under this process's PID."""
    return "".join(
        f"  TCP    {watch.own_address}    0.0.0.0:0    LISTENING    {os.getpid()}\n"
        for watch in watches
        if watch.own_address is not None
    )


def _quiet(monkeypatch):
    """netstat as Windows shows a run whose processes hold no socket: another process's, and
    each started watch's own listener."""
    watches = _started_watches(monkeypatch)
    monkeypatch.setattr(hf_lab, "_netstat", lambda: QUIET + _own_lines(watches))


# --- the environment and the run folder ---------------------------------------------

# What a shell can hand down: tokens, an endpoint, proxies, a Python path, visible GPUs and an
# offline switch turned off.
INHERITED = (
    ("HF_TOKEN", "inherited"),
    ("HUGGING_FACE_HUB_TOKEN", "inherited"),
    ("HF_ENDPOINT", "https://example.invalid"),
    ("HF_HUB_ENABLE_HF_TRANSFER", "1"),
    ("HTTP_PROXY", "http://proxy.invalid:3128"),
    ("HTTPS_PROXY", "http://proxy.invalid:3128"),
    ("ALL_PROXY", "http://proxy.invalid:3128"),
    ("NO_PROXY", "example.invalid"),
    ("PYTHONPATH", "elsewhere"),
    ("CUDA_VISIBLE_DEVICES", "0"),
    ("HIP_VISIBLE_DEVICES", "0"),
    ("TRANSFORMERS_OFFLINE", "0"),
)


def test_the_environment_is_built_from_nothing(tmp_path, monkeypatch):
    for name, value in INHERITED:
        monkeypatch.setenv(name, value)
    for name in hf_lab.HOST_VARIABLES:
        monkeypatch.setenv(name, f"host-{name.lower()}")
    root = str(_win("Windows"))
    monkeypatch.setenv("SYSTEMROOT", root)
    run_dir = tmp_path / "run"
    python = tmp_path / "venv" / "Scripts" / "python.exe"
    env = hf_lab.lab_env(run_dir, python)
    fixed = {"PATH", "USERNAME", *hf_lab.RUN_PATHS, *hf_lab.OFFLINE}
    assert set(env) == fixed | set(hf_lab.HOST_VARIABLES)
    for name in hf_lab.HOST_VARIABLES:
        assert env[name] == (root if name == "SYSTEMROOT" else f"host-{name.lower()}")
    assert env["PATH"].split(";") == [str(python.parent), ntpath.join(root, "System32"), root]
    assert env["USERNAME"] == "lab"
    for name, folder in hf_lab.RUN_PATHS.items():
        assert env[name] == str(run_dir / folder)
    assert {name: env[name] for name in hf_lab.OFFLINE} == hf_lab.OFFLINE
    # The shell's values stay behind; where the lab sets a name, its own value wins.
    for name, _ in INHERITED:
        assert env.get(name) == hf_lab.OFFLINE.get(name), name


def test_without_a_systemroot_the_path_names_the_default_windows_folder(tmp_path, monkeypatch):
    for name in hf_lab.HOST_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    env = hf_lab.lab_env(tmp_path, tmp_path / "python.exe")
    default = str(_win("Windows"))
    assert env["PATH"].split(";")[1:] == [ntpath.join(default, "System32"), default]
    assert not set(hf_lab.HOST_VARIABLES) & set(env)


def test_a_run_folder_is_new_or_empty_and_outside_any_git_work_tree(tmp_path, monkeypatch):
    _outside_git(tmp_path)
    run_dir = hf_lab.make_run_dir(tmp_path / "run")
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "appdata",
        "hf-home",
        "localappdata",
        "profile",
        "temp",
    ]
    with pytest.raises(hf_lab.LabError, match="new or empty"):
        hf_lab.make_run_dir(run_dir)
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(hf_lab.LabError, match="inside a git work tree"):
        hf_lab.make_run_dir(tmp_path / "repo" / "run")
    assert not (tmp_path / "repo" / "run").exists()
    (tmp_path / "temporary").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temporary"))
    made = hf_lab.make_run_dir(None)
    assert made.parent == (tmp_path / "temporary").resolve()
    assert made.name.startswith("seamcheck-hf-") and (made / "hf-home").is_dir()


def test_free_memory_is_read_from_the_system():
    try:
        free = hf_lab.free_memory_bytes()
    except hf_lab.LabError:
        pytest.skip("this system does not report its free memory")
    assert isinstance(free, int) and free > 0


# --- the record ---------------------------------------------------------------------

RUN_DIR = _win("lab", "runs", "r1")
LAB_PYTHON = _win("lab", "venv", "Scripts", "python.exe")
SNAPSHOT = _win("lab", "models", "toy-chat")
PACKAGE = _win("code", "seamcheck", "src", "seamcheck")


def _roots(monkeypatch):
    monkeypatch.setenv("SYSTEMROOT", str(_win("Windows")))
    return hf_lab.path_roots(
        RUN_DIR,
        LAB_PYTHON,
        SNAPSHOT,
        PACKAGE / "_hf_helper.py",
        PACKAGE / "_hf_serve.py",
        RUN_DIR / hf_lab.CAPTURE_NAME,
    )


def test_command_lines_are_recorded_by_placeholders(monkeypatch):
    roots = _roots(monkeypatch)
    wrapper, capture = PACKAGE / "_hf_serve.py", RUN_DIR / hf_lab.CAPTURE_NAME
    serve = hf_lab.serve_command(LAB_PYTHON, wrapper, capture, SNAPSHOT, 8790, "on")
    assert hf_lab.record_args(serve, roots) == [
        "<python>",
        "-I",
        "<wrapper>",
        "<capture>",
        "--",
        "<snapshot>",
        "--device",
        "cpu",
        "--host",
        "127.0.0.1",
        "--port",
        "8790",
        "--chat-template-kwargs",
        '{"sanitize_control_tokens": true}',
    ]
    default = hf_lab.serve_command(LAB_PYTHON, wrapper, capture, SNAPSHOT, 8790, "default")
    assert default == serve[:-2]
    helper = hf_lab.helper_command(LAB_PYTHON, PACKAGE / "_hf_helper.py", SNAPSHOT, ["--x"])
    assert hf_lab.record_args(helper, roots) == [
        "<python>",
        "-I",
        "<helper>",
        "--snapshot",
        "<snapshot>",
        "--x",
    ]
    # A path no root covers is dropped whole.
    elsewhere = str(_win("elsewhere", "file.txt"))
    assert hf_lab.record_args([elsewhere, "plain"], roots) == ["<path>", "plain"]


def test_the_environment_is_recorded_by_placeholders(monkeypatch):
    roots = _roots(monkeypatch)
    for name in hf_lab.HOST_VARIABLES:
        monkeypatch.setenv(name, str(_win("Windows")) if name == "SYSTEMROOT" else "host")
    recorded = hf_lab.record_env(hf_lab.lab_env(RUN_DIR, LAB_PYTHON), roots)
    assert recorded["PATH"] == "<python-dir>;<windows>/System32;<windows>"
    assert recorded["HOME"] == recorded["USERPROFILE"] == "<work>/profile"
    assert recorded["APPDATA"] == "<work>/appdata"
    assert recorded["LOCALAPPDATA"] == "<work>/localappdata"
    assert recorded["TEMP"] == recorded["TMP"] == "<work>/temp"
    assert recorded["HF_HOME"] == "<hf-home>"
    assert recorded["USERNAME"] == "lab"
    for name in hf_lab.HOST_VARIABLES:
        assert recorded[name] == hf_lab.HOST_VALUE
    assert {name: recorded[name] for name in hf_lab.OFFLINE} == hf_lab.OFFLINE
    assert not any(LOCAL.search(value) for value in recorded.values())


def test_scrub_replaces_every_local_path_in_a_record(monkeypatch):
    roots = _roots(monkeypatch)
    record = {
        "run": {"aborted": f"HelperError: cannot read {SNAPSHOT / 'tokenizer.json'}"},
        "channels": [
            {"failed": {"message": f"open {_win('home', 'someone', 'x.txt')} failed"}},
            {"note": f"cache at {RUN_DIR / 'hf-home' / 'hub'}", "count": 3},
        ],
    }
    assert hf_lab.scrub(record, roots) == {
        "run": {"aborted": "HelperError: cannot read <snapshot>/tokenizer.json"},
        "channels": [
            {"failed": {"message": "open <path>"}},
            {"note": "cache at <hf-home>/hub", "count": 3},
        ],
    }
    # A copy: the record itself is left as it was.
    assert record["run"]["aborted"].endswith(str(SNAPSHOT / "tokenizer.json"))


def test_scrub_replaces_local_paths_in_keys_too(monkeypatch):
    roots = _roots(monkeypatch)
    files = {
        str(SNAPSHOT / "tokenizer.json"): "a" * 64,
        str(_win("elsewhere", "config.json")): "b" * 64,
        "tokenizer_config.json": "c" * 64,
    }
    assert hf_lab.scrub({"model": {"files": files}}, roots) == {
        "model": {
            "files": {
                "<snapshot>/tokenizer.json": "a" * 64,
                "<path>": "b" * 64,
                "tokenizer_config.json": "c" * 64,
            }
        }
    }


def test_the_model_block_hashes_every_snapshot_file(tmp_path):
    snapshot = write_snapshot(tmp_path / "snapshot")
    (snapshot / "sub").mkdir()
    (snapshot / "sub" / "weights.bin").write_bytes(b"\x00\x01")
    (snapshot / ".cache" / "huggingface").mkdir(parents=True)
    (snapshot / ".cache" / "huggingface" / "x.metadata").write_text("stamp", encoding="utf-8")
    (snapshot / ".gitattributes").write_text("*.bin lfs\n", encoding="utf-8")
    files = hf_lab.snapshot_files(snapshot)
    assert list(files) == [
        ".gitattributes",
        "sub/weights.bin",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    assert files["sub/weights.bin"] == hashlib.sha256(b"\x00\x01").hexdigest()
    assert hf_lab.processor_class(snapshot) is None
    (snapshot / "processor_config.json").write_text(
        json.dumps({"processor_class": "ToyProcessor"}), encoding="utf-8"
    )
    assert hf_lab.processor_class(snapshot) == "ToyProcessor"


def test_a_source_hash_reads_crlf_as_lf(tmp_path):
    lf, crlf = tmp_path / "lf.py", tmp_path / "crlf.py"
    lf.write_bytes(b"a = 1\nb = 2\n")
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert hf_lab.text_sha256(lf) == hf_lab.text_sha256(crlf)
    assert hf_lab.text_sha256(lf) == hashlib.sha256(b"a = 1\nb = 2\n").hexdigest()


# --- checks -------------------------------------------------------------------------


@pytest.mark.parametrize("repo", ["example/toy-chat", "Org_1/model.v2-chat"])
def test_repo_ids_that_pass(repo):
    assert hf_lab.check_repo(repo) == repo


@pytest.mark.parametrize("repo", ["toy-chat", "a/b/c", "a /b", "-a/b", "a/b\\c", ""])
def test_repo_ids_that_fail(repo):
    with pytest.raises(hf_lab.LabError, match="not a Hugging Face repo id"):
        hf_lab.check_repo(repo)


@pytest.mark.parametrize("revision", ["main", "0123abc", REVISION.upper(), REVISION + "0"])
def test_revisions_that_fail(revision):
    with pytest.raises(hf_lab.LabError, match="40 lower-case hex digits"):
        hf_lab.check_revision(revision)


def test_a_snapshot_folder_named_for_another_commit_is_refused(tmp_path):
    hf_lab.check_names(REPO, REVISION, tmp_path / REVISION)
    hf_lab.check_names(REPO, REVISION, tmp_path / "toy-chat")
    with pytest.raises(hf_lab.LabError, match="another commit"):
        hf_lab.check_names(REPO, REVISION, tmp_path / ("f" * 40))


def test_the_helpers_versions_must_name_transformers(capsys):
    versions = {"python": "3.13.0", "transformers": "5.25.1", "torch": None}
    assert hf_lab.check_versions({"versions": versions}) == versions
    assert capsys.readouterr().err == ""
    hf_lab.check_versions({"versions": {**versions, "transformers": "5.26.0"}})
    warning = "[!] transformers 5.26.0: the channel tables were checked against 5.25.1"
    assert warning in capsys.readouterr().err
    for hello in ({}, {"versions": {"transformers": None}}, {"versions": ["5.25.1"]}):
        with pytest.raises(HelperError, match="no transformers version"):
            hf_lab.check_versions(hello)


# --- the network --------------------------------------------------------------------


def test_netstat_shows_nothing_off_loopback_for_the_watched_processes():
    assert hf_lab.net_problems(NETSTAT, WATCHED) == []
    # The sockets of other processes are not the run's.
    assert hf_lab.net_problems(NETSTAT, {4}) == [
        "process 4 listens on 0.0.0.0:445",
        "process 4 has a connection to 203.0.113.7:445",
        "process 4 has a UDP socket on 10.0.0.5:137",
    ]


def test_no_row_of_the_tables_names_a_pid_a_process_of_a_run_could_have():
    # The idle process has PID 0 and System 4; Windows gives every other process a multiple of 4.
    for table in (QUIET, NETSTAT):
        rows = [line.split() for line in table.splitlines()]
        # Rows as net_problems reads them: TCPv6 and UDPv6 too, in any case.
        protos = ("TCP", "TCPV6", "UDP", "UDPV6")
        pids = [int(parts[-1]) for parts in rows if parts and parts[0].upper() in protos]
        assert pids and [pid for pid in pids if pid % 4 == 0 and pid not in (0, 4)] == []


@pytest.mark.parametrize(
    "line, problem",
    [
        ("TCP 0.0.0.0:8790 0.0.0.0:0 LISTENING 4242", "process 4242 listens on 0.0.0.0:8790"),
        ("TCP [::1]:8790 [::]:0 LISTENING 4242", "process 4242 listens on [::1]:8790"),
        ("TCP [::]:8791 [::]:0 LISTENING 4343", "process 4343 listens on [::]:8791"),
        (
            "TCP 10.0.0.5:50010 203.0.113.7:443 SYN_SENT 4343",
            "process 4343 has a connection to 203.0.113.7:443",
        ),
        # Windows translates the state's name; the addresses decide.
        (
            "TCP 10.0.0.5:50011 203.0.113.8:80 HERGESTELLT 4242",
            "process 4242 has a connection to 203.0.113.8:80",
        ),
        (
            "TCP [fe80::1%12]:50012 [2001:db8::1]:443 ESTABLISHED 4242",
            "process 4242 has a connection to [2001:db8::1]:443",
        ),
        ("UDP 0.0.0.0:5353 *:* 4343", "process 4343 has a UDP socket on 0.0.0.0:5353"),
        ("UDP [::]:5353 *:* 4343", "process 4343 has a UDP socket on [::]:5353"),
    ],
)
def test_netstat_lines_that_trip_the_watch(line, problem):
    assert hf_lab.net_problems(NETSTAT + "  " + line + "\n", WATCHED) == [problem]


def test_a_connection_to_mapped_loopback_is_loopback():
    line = "  TCP [::ffff:127.0.0.1]:50020 [::ffff:127.0.0.1]:8790 ESTABLISHED 4242\n"
    assert hf_lab.net_problems(NETSTAT + line, WATCHED) == []


def test_serve_must_listen_on_its_port_and_on_loopback_only():
    hf_lab.check_serve_listening(NETSTAT, WATCHED, 8790)
    with pytest.raises(hf_lab.LabError, match="does not listen on 127.0.0.1:8790"):
        hf_lab.check_serve_listening(NETSTAT, {4343}, 8790)
    with pytest.raises(hf_lab.LabError, match="does not listen on 127.0.0.1:8800"):
        hf_lab.check_serve_listening(NETSTAT, WATCHED, 8800)
    wider = NETSTAT + "  TCP    0.0.0.0:8791   0.0.0.0:0   LISTENING   4343\n"
    with pytest.raises(hf_lab.LabError, match="listens beyond 127.0.0.1: 0.0.0.0:8791"):
        hf_lab.check_serve_listening(wider, WATCHED, 8790)
    # Windows translates the state's name, as netstat's ASCII text shows it; the addresses decide.
    translated = NETSTAT.replace("LISTENING", "ABH?REN")
    hf_lab.check_serve_listening(translated, WATCHED, 8790)
    with pytest.raises(hf_lab.LabError, match="listens beyond 127.0.0.1: 0.0.0.0:8791"):
        hf_lab.check_serve_listening(wider.replace("LISTENING", "ABH?REN"), WATCHED, 8790)


class _OneProcessServe:
    """serve's tree as check_serve reads it: one process, serve's API server and its model."""

    pid = 4343

    def refresh(self):
        pass

    def contains(self, pid):
        return pid == self.pid

    def descends(self, pid, ancestor):
        return pid == ancestor == self.pid

    def name(self, pid, role):
        pass

    def pids(self):
        return {self.pid}


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.CalledProcessError(1, ["netstat", "-ano"]),
        subprocess.TimeoutExpired(["netstat", "-ano"], 120),
        FileNotFoundError("netstat"),
    ],
    ids=["exit-code", "timeout", "missing"],
)
def test_a_netstat_that_fails_at_serves_listener_check_stops_the_run_as_a_lab_error(
    monkeypatch, failure
):
    def failed():
        raise failure

    monkeypatch.setattr(hf_lab, "_netstat", failed)
    run = object.__new__(hf_lab._LabRun)  # no job, helper or watch: check_serve reads serve's tree
    run.serve = _OneProcessServe()
    capture = SimpleNamespace(transformers="5.0.0", hello={"pid": 4343}, model_pids=[4343])
    name = type(failure).__name__
    with pytest.raises(hf_lab.LabError, match=rf"cannot be checked: netstat failed \({name}\)"):
        run.check_serve(capture, 8790, "5.0.0")
    # A LabError is one of the errors the command line reports in one line, with exit 2.
    assert isinstance(hf_lab.LabError("x"), hf_lab.ERRORS)


def test_the_watch_trips_on_a_socket_off_loopback(monkeypatch):
    shown = {"text": NETSTAT}
    monkeypatch.setattr(hf_lab, "_netstat", lambda: shown["text"])
    watch = hf_lab.NetWatch(lambda: WATCHED)
    watch.poll()
    watch.check()
    assert (watch.polls, watch.problems) == (1, [])
    shown["text"] = NETSTAT + "  TCP 10.0.0.5:50010 203.0.113.7:443 SYN_SENT 4343\n"
    watch.poll()
    watch.poll()
    assert watch.problems == ["process 4343 has a connection to 203.0.113.7:443"]
    with pytest.raises(hf_lab.NetworkError, match="203.0.113.7:443"):
        watch.check()


def test_a_watch_that_cannot_look_fails_closed(monkeypatch):
    def broken():
        raise OSError("no netstat here")

    monkeypatch.setattr(hf_lab, "_netstat", broken)
    watch = hf_lab.NetWatch(lambda: WATCHED)
    watch.poll()
    with pytest.raises(hf_lab.NetworkError, match="could not look: OSError"):
        watch.check()


def _netstat_answers(monkeypatch, watch, *, code, shows_own):
    """netstat as subprocess.run returns it: NETSTAT, the watch's own listener if `shows_own`,
    and exit code `code`."""

    def run(args, **options):
        text = NETSTAT + (_own_lines([watch]) if shows_own else "")
        return subprocess.CompletedProcess(args, code, text.encode("ascii"), b"")

    monkeypatch.setattr(hf_lab.subprocess, "run", run)


def _look_once(watch):
    """Start the watch, which looks once in its thread, look once more, and stop it."""
    watch.start()
    try:
        watch.poll()
    finally:
        watch.stop()


@pytest.mark.parametrize(
    "code, shows_own, problem",
    [
        (1, True, "the network watch could not look: CalledProcessError"),
        (0, False, "the network watch could not look: netstat does not show its socket"),
    ],
    ids=["netstat-fails", "own-socket-missing"],
)
def test_a_look_that_fails_or_misses_the_watchs_own_socket_trips_it(
    monkeypatch, capsys, code, shows_own, problem
):
    watch = hf_lab.NetWatch(lambda: WATCHED, interval=3600)
    _netstat_answers(monkeypatch, watch, code=code, shows_own=shows_own)
    _look_once(watch)
    assert watch.problems == [problem]
    with pytest.raises(hf_lab.NetworkError, match=problem):
        watch.check()
    record = {"run": {}, "engine": {"network": None}}
    hf_lab._network_verdict(record, watch)
    assert record == {"run": {"aborted": TRIPPED}, "engine": {"network": hf_lab.NETWORK_TRIPPED}}
    assert f"[-] {problem}" in capsys.readouterr().err


def test_a_look_that_shows_the_watchs_own_socket_gives_the_claim(monkeypatch):
    watch = hf_lab.NetWatch(lambda: WATCHED, interval=3600)
    _netstat_answers(monkeypatch, watch, code=0, shows_own=True)
    _look_once(watch)
    assert watch.polls >= 1 and watch.problems == []
    record = {"run": {}, "engine": {"network": None}}
    hf_lab._network_verdict(record, watch)
    assert record == {"run": {}, "engine": {"network": hf_lab.NETWORK_CLAIM}}
    # stop() closed the watch's own socket.
    assert watch._own.fileno() == -1


def test_the_watch_polls_in_its_thread_until_stopped(monkeypatch):
    _quiet(monkeypatch)
    watch = hf_lab.NetWatch(lambda: WATCHED, interval=0.01)
    watch.start()
    deadline = time.monotonic() + 60
    while watch.polls < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    watch.stop()
    polls = watch.polls
    assert polls >= 3
    time.sleep(0.05)
    assert watch.polls == polls and watch.problems == []


def test_only_a_watch_that_looked_and_saw_nothing_gives_the_claim(monkeypatch, capsys):
    shown = {"text": QUIET}
    monkeypatch.setattr(hf_lab, "_netstat", lambda: shown["text"])
    watch = hf_lab.NetWatch(lambda: WATCHED)
    unseen = {"run": {}, "engine": {"network": None}}
    hf_lab._network_verdict(unseen, watch)  # it never looked
    assert unseen == {"run": {"aborted": TRIPPED}, "engine": {"network": hf_lab.NETWORK_TRIPPED}}
    watch.poll()
    clean = {"run": {}, "engine": {"network": None}}
    hf_lab._network_verdict(clean, watch)
    assert clean == {"run": {}, "engine": {"network": hf_lab.NETWORK_CLAIM}}
    shown["text"] = NETSTAT + "  UDP 0.0.0.0:5353 *:* 4242\n"
    watch.poll()
    stopped = {"run": {"aborted": "ServeError in channel 2 of 3"}, "engine": {"network": None}}
    hf_lab._network_verdict(stopped, watch)
    assert stopped["run"]["aborted"] == f"ServeError in channel 2 of 3; {TRIPPED}"
    assert stopped["engine"]["network"] == hf_lab.NETWORK_TRIPPED
    assert "[-] process 4242 has a UDP socket on 0.0.0.0:5353" in capsys.readouterr().err


class _Inner:
    name = "transformers"
    sanitizer_requested = False

    def __init__(self):
        self.calls = []

    def tokenize(self, text, parse_special):
        self.calls.append(text)
        return [1]

    def endpoint_covered(self, endpoint):
        return True


def test_a_watched_backend_stops_at_its_next_step_once_the_watch_trips(monkeypatch):
    shown = {"text": QUIET}
    monkeypatch.setattr(hf_lab, "_netstat", lambda: shown["text"])
    watch = hf_lab.NetWatch(lambda: WATCHED)
    inner = _Inner()
    backend = hf_lab.WatchedBackend(inner, watch)
    assert (backend.name, backend.sanitizer_requested) == ("transformers", False)
    assert backend.tokenize("a", True) == [1]
    shown["text"] = NETSTAT + "  UDP 0.0.0.0:5353 *:* 4242\n"
    watch.poll()
    with pytest.raises(hf_lab.NetworkError, match="UDP socket on 0.0.0.0:5353"):
        backend.tokenize("b", True)
    assert inner.calls == ["a"]
    assert backend.endpoint_covered("/v1/chat/completions")


# --- the process tree ---------------------------------------------------------------


class FakeProcess:
    """A process by PID that logs what is done to it; a stubborn one never exits."""

    def __init__(self, pid, role, log, *, running=True, stubborn=False):
        self.pid = pid
        self.role = role
        self.log = log
        self.running = running
        self.stubborn = stubborn

    def alive(self):
        return self.running

    def terminate(self):
        self.log.append(("terminate", self.pid))
        self.running = self.stubborn

    def kill(self):
        self.log.append(("kill", self.pid))
        self.running = self.stubborn

    def wait(self, timeout):
        self.log.append(("wait", self.pid))
        return not self.running

    def close(self):
        self.log.append(("close", self.pid))


def _serve_tree(log, **model_options):
    tree = hf_lab.ProcessTree(FakeProcess(10, "serve's launcher", log))
    tree.add(FakeProcess(20, "serve's API server", log), 10)
    tree.add(FakeProcess(30, "the model's process", log, **model_options), 20)
    return tree


def test_a_tree_stops_the_model_then_the_api_server_then_the_launcher():
    log = []
    tree = _serve_tree(log)
    assert tree.stop(timeout=0) == []
    # Each is confirmed gone before the next is stopped.
    assert log == [
        ("terminate", 30),
        ("wait", 30),
        ("terminate", 20),
        ("wait", 20),
        ("terminate", 10),
        ("wait", 10),
    ]
    tree.close()
    assert log[6:] == [("close", 10), ("close", 20), ("close", 30)]


def test_a_tree_knows_its_members_and_their_ancestry():
    tree = _serve_tree([])
    assert tree.pids() == {10, 20, 30}
    assert tree.contains(30) and not tree.contains(40)
    assert tree.descends(30, 20) and tree.descends(30, 10) and tree.descends(20, 20)
    assert not tree.descends(20, 30) and not tree.descends(40, 10)
    tree.add(FakeProcess(25, "a second child", []), 10)
    assert tree.descends(25, 10) and not tree.descends(25, 20)


def test_a_process_that_exited_is_only_confirmed_gone():
    log = []
    tree = _serve_tree(log, running=False)
    assert tree.stop(timeout=0) == []
    assert log[:2] == [("wait", 30), ("terminate", 20)]


def test_a_process_that_will_not_exit_is_reported_by_role_and_pid():
    log = []
    tree = _serve_tree(log, stubborn=True)
    assert tree.stop(timeout=0) == ["the model's process (PID 30) still runs"]
    assert log[:4] == [("terminate", 30), ("wait", 30), ("kill", 30), ("wait", 30)]
    # The others are stopped all the same.
    assert ("terminate", 20) in log and ("terminate", 10) in log


def test_wait_port_closed(monkeypatch):
    answers = iter([False, True])
    monkeypatch.setattr(hf_lab, "port_free", lambda port: next(answers))
    assert hf_lab.wait_port_closed(8790, timeout=60)
    monkeypatch.setattr(hf_lab, "port_free", lambda port: False)
    assert not hf_lab.wait_port_closed(8790, timeout=0)


@WINDOWS_ONLY
def test_the_process_list_names_this_process_and_its_parent():
    assert hf_lab.process_parents()[os.getpid()] == os.getppid()


# A process that runs another and waits for it; the innermost names itself, then sleeps.
NESTED = (
    "import subprocess, sys; subprocess.run([sys.executable, '-I', '-c', "
    "'import os, time; print(os.getpid(), flush=True); time.sleep(60)'])"
)


@WINDOWS_ONLY
def test_a_tree_stops_every_process_under_the_one_it_started(tmp_path):
    proc = subprocess.Popen(  # noqa: S603 - this test's own Python, fixed arguments
        [sys.executable, "-I", "-c", NESTED],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        cwd=tmp_path,
    )
    tree = hf_lab.ProcessTree(hf_lab.PopenProcess(proc, "the outer process"))
    try:
        inner = int(proc.stdout.readline())
        tree.refresh()
        assert tree.descends(inner, proc.pid)
    finally:
        problems = tree.stop(timeout=30)
        tree.close()
        proc.stdout.close()
    assert problems == []
    assert proc.poll() is not None


SLEEPER = [sys.executable, "-I", "-c", "import time; time.sleep(60)"]


@WINDOWS_ONLY
def test_the_time_is_the_precise_clocks():
    # The other clock stands still between two ticks of the system timer, so that a thousand
    # reads in a row show a time or two.
    assert len({hf_lab.system_time() for _ in range(1000)}) > 100


@WINDOWS_ONLY
def test_a_tree_takes_in_no_process_newer_than_its_list_or_older_than_its_parent(tmp_path):
    member = subprocess.Popen(SLEEPER, stdin=subprocess.DEVNULL, cwd=tmp_path)  # noqa: S603
    tree = hf_lab.ProcessTree(hf_lab.PopenProcess(member, "the member"))
    other = None
    try:
        other = subprocess.Popen(SLEEPER, stdin=subprocess.DEVNULL, cwd=tmp_path)  # noqa: S603
        # A list read before `other` started cannot have named it: that PID was another's.
        # This process started before the member, so it is not under the member either.
        taken = hf_lab.creation_time(other.pid) - 1
        tree._take_in({other.pid: member.pid, os.getpid(): member.pid}, taken)
        assert tree.pids() == {member.pid}
        assert tree.stop(timeout=30) == []
        assert other.poll() is None
    finally:
        tree.close()
        for proc in (member, other):
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(30)


@WINDOWS_ONLY
def test_closing_the_job_ends_every_process_under_one_put_into_it(tmp_path):
    job = hf_lab.Job()
    proc = subprocess.Popen(  # noqa: S603 - this test's own Python, fixed arguments
        [sys.executable, "-I", "-c", NESTED],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        cwd=tmp_path,
        creationflags=hf_lab.CREATE_SUSPENDED,
    )
    inner = None
    try:
        hf_lab.hold(job, proc, "the outer process")
        inner = hf_lab.open_process(int(proc.stdout.readline()), "the inner process")
        assert inner is not None and inner.alive()
        job.close()  # no tree, no stop(): the job alone ends them
        assert inner.wait(30)
        assert proc.wait(30) is not None
    finally:
        job.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(10)
        proc.stdout.close()
        if inner is not None:
            inner.close()


def test_a_process_the_job_cannot_take_is_stopped_and_stops_the_run(tmp_path):
    class Refusing:
        def add(self, pid):
            raise OSError("access is denied")

    proc = subprocess.Popen(  # noqa: S603 - this test's own Python, fixed arguments
        SLEEPER, stdin=subprocess.DEVNULL, cwd=tmp_path, creationflags=hf_lab.CREATE_SUSPENDED
    )
    try:
        with pytest.raises(hf_lab.LabError, match="the helper could not be put into the run's job"):
            hf_lab.hold(Refusing(), proc, "the helper")
        assert proc.wait(30) is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(10)


def test_a_shut_down_goes_on_past_an_interrupt_with_ctrl_c_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_lab, "process_parents", dict)
    log, handlers = [], []

    class Interrupted(FakeProcess):
        def terminate(self):
            handlers.append(signal.getsignal(signal.SIGINT))
            raise KeyboardInterrupt

    class Job:
        def close(self):
            log.append(("close the job", None))

    monkeypatch.setattr(hf_lab, "Job", Job)
    tree = hf_lab.ProcessTree(FakeProcess(10, "serve's launcher", log))
    tree.add(FakeProcess(20, "serve's API server", log), 10)
    tree.add(Interrupted(30, "the model's process", log), 20)
    run = hf_lab._LabRun("transformers", "off", PYTHON, tmp_path, None, tmp_path / "run", [])
    run.trees.append(tree)
    before = signal.getsignal(signal.SIGINT)
    problems = run.shut_down()
    assert problems == ["the model's process (PID 30) could not be stopped: KeyboardInterrupt"]
    # The first member's interrupt stops nothing else: the others are stopped all the same.
    terminated = [pid for step, pid in log if step == "terminate"]
    assert terminated == [20, 10]
    assert handlers == [signal.SIG_IGN]
    assert signal.getsignal(signal.SIGINT) is before
    # Last, after every handle is let go of, the job: it ends whatever is left in it.
    assert log[-4:] == [("close", 10), ("close", 20), ("close", 30), ("close the job", None)]


# --- whole runs ---------------------------------------------------------------------


def _library(tmp_path, mode="off", channels=("chat.system", "chat.user"), **options):
    """A transformers-lab run over the fake helper, its record to records/library.json."""
    _outside_git(tmp_path)
    snapshot = options.pop("snapshot", None) or write_snapshot(tmp_path / "snapshot")
    out = options.pop("out", tmp_path / "records" / "library.json")
    return hf_lab.run_library(
        PYTHON,
        snapshot,
        REPO,
        REVISION,
        mode,
        out,
        channels=list(channels),
        work=tmp_path / "run",
        helper=HELPER,
        **options,
    )


@WINDOWS_ONLY
def test_a_transformers_lab_run_writes_a_record_the_results_rules_accept(tmp_path, monkeypatch):
    _quiet(monkeypatch)
    lock = tmp_path / "requirements.lock"
    lock.write_text("toy==1.0 --hash=sha256:00\n", encoding="utf-8")
    record = _library(tmp_path, lock=lock)
    out = tmp_path / "records" / "library.json"
    assert json.loads(out.read_text(encoding="utf-8")) == record
    check_no_local_detail(record)
    check_sane(record)
    assert check_prompt_ids(record) > 0
    check_negative_control(record)
    assert disclosure.publishable(record)
    assert [channel["id"] for channel in record["channels"]] == ["chat.system", "chat.user"]
    engine = record["engine"]
    assert (engine["name"], engine["started_by"], engine["mode"]) == (
        "transformers",
        "seamcheck transformers-lab",
        "sanitizer:off",
    )
    assert (engine["version"], engine["device"]) == ("0.0.0", "cpu")
    assert engine["libraries"]["transformers"] == "0.0.0"
    assert engine["args"] == ["<python>", "-I", "<helper>", "--snapshot", "<snapshot>"]
    assert engine["helper_sha256"] == hf_lab.text_sha256(HELPER)
    assert engine["lock_sha256"] == hashlib.sha256(lock.read_bytes()).hexdigest()
    assert engine["env"]["HF_HOME"] == "<hf-home>"
    assert engine["env"]["HF_HUB_OFFLINE"] == engine["env"]["TRANSFORMERS_OFFLINE"] == "1"
    skipped = library_channels(fake.TEMPLATE_VARIABLES, True)[1]
    assert engine["channels_skipped"] == list(skipped)
    assert engine["network"] == hf_lab.NETWORK_CLAIM
    assert "wrapper_sha256" not in engine
    model = record["model"]
    assert (model["repo"], model["revision"], model["weights"]) == (REPO, REVISION, "absent")
    assert list(model["snapshot_files"]) == ["tokenizer.json", "tokenizer_config.json"]
    assert model["processor_class"] is None
    assert record["run"]["base_url"] is None


@WINDOWS_ONLY
def test_a_helper_that_could_reach_a_gpu_stops_the_run(tmp_path, monkeypatch):
    _quiet(monkeypatch)
    with pytest.raises(HelperError, match="CPU only, but torch is built for CUDA 12.4"):
        _library(tmp_path, helper_args=("--torch-cuda", "12.4"))
    assert not (tmp_path / "records").exists()


@WINDOWS_ONLY
def test_a_helper_with_another_chat_template_stops_the_run(tmp_path, monkeypatch):
    _quiet(monkeypatch)
    snapshot = write_snapshot(tmp_path / "snapshot", config={"chat_template": "{{ messages }}"})
    with pytest.raises(hf_lab.LabError, match="chat template is not the one seamcheck read"):
        _library(tmp_path, snapshot=snapshot)
    assert not (tmp_path / "records").exists()


def _add_token(snapshot, token_id, content):
    """Add a special token to both of the snapshot's tokenizer files."""
    tokenizer_file = snapshot / "tokenizer.json"
    tokenizer = json.loads(tokenizer_file.read_text(encoding="utf-8"))
    tokenizer["added_tokens"].append({"id": token_id, "content": content, "special": True})
    tokenizer_file.write_text(json.dumps(tokenizer), encoding="utf-8")
    config_file = snapshot / "tokenizer_config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["added_tokens_decoder"][str(token_id)] = {"content": content, "special": True}
    config_file.write_text(json.dumps(config), encoding="utf-8")


@WINDOWS_ONLY
def test_a_helper_with_other_added_tokens_stops_the_run(tmp_path, monkeypatch):
    _quiet(monkeypatch)
    snapshot = write_snapshot(tmp_path / "snapshot")
    _add_token(snapshot, 1003, "<|extra|>")
    with pytest.raises(ModelMismatchError, match="added tokens are not the snapshot's"):
        _library(tmp_path, snapshot=snapshot)
    assert not (tmp_path / "records").exists()


@WINDOWS_ONLY
def test_a_channel_the_template_leaves_out_is_refused(tmp_path, monkeypatch):
    _quiet(monkeypatch)
    skipped = library_channels(fake.TEMPLATE_VARIABLES, True)[1]
    with pytest.raises(hf_lab.LabError, match="left out"):
        _library(tmp_path, channels=["chat.user", skipped[0]])


def _tripping(monkeypatch):
    """netstat as _quiet has it, but the watch's first look finds a connection to outside."""
    _quiet(monkeypatch)
    monkeypatch.setattr(hf_lab, "net_problems", lambda text, pids: [OUTWARD])
    start = hf_lab.NetWatch.start

    def look_first(watch):
        watch.poll()  # before the thread's first look, so that the run's next step sees it
        start(watch)

    monkeypatch.setattr(hf_lab.NetWatch, "start", look_first)


@WINDOWS_ONLY
def test_a_socket_off_loopback_stops_the_run_at_its_next_step(tmp_path, monkeypatch, capsys):
    _tripping(monkeypatch)
    with pytest.raises(hf_lab.NetworkError, match="203.0.113.7:443"):
        _library(tmp_path)
    assert not (tmp_path / "records").exists()
    # The command prints the error: the run itself does not say it too.
    assert OUTWARD not in capsys.readouterr().err


@WINDOWS_ONLY
def test_a_refused_run_says_what_its_shut_down_and_its_watch_found(tmp_path, monkeypatch, capsys):
    _quiet(monkeypatch)
    stop, stuck = hf_lab._LabRun.shut_down, "the helper (PID 10) did not exit"

    def stopping(run):
        # The watch looks on until everything has stopped: it finds this only now.
        monkeypatch.setattr(hf_lab, "net_problems", lambda text, pids: [OUTWARD])
        run.watch.poll()
        return [*stop(run), stuck]

    monkeypatch.setattr(hf_lab._LabRun, "shut_down", stopping)
    with pytest.raises(HelperError, match="CPU only, but torch is built for CUDA 12.4"):
        _library(tmp_path, helper_args=("--torch-cuda", "12.4"))
    assert not (tmp_path / "records").exists()
    # The command prints the reason itself, after these.
    assert _said(capsys) == [stuck, OUTWARD]


@WINDOWS_ONLY
def test_an_interrupted_run_says_what_its_watch_found(tmp_path, monkeypatch, capsys):
    def interrupted(*args):
        raise KeyboardInterrupt

    _tripping(monkeypatch)
    monkeypatch.setattr(hf_lab, "check_identity", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _library(tmp_path)
    assert _said(capsys) == [OUTWARD]


def test_a_refusal_says_whatever_its_reason_does_not(capsys):
    # The reason may hold other words too, and one problem's text can begin another's.
    blind = "the network watch could not look: OSError"
    err = hf_lab.NetworkError(f"the launcher refused start: {OUTWARD}; {blind}: [Errno 12]")
    hf_lab._say_refused(err, ["a process still runs"], [OUTWARD, blind])
    assert _said(capsys) == ["a process still runs", blind]


@WINDOWS_ONLY
def test_a_watch_that_trips_after_the_last_channel_marks_the_record_aborted(tmp_path, monkeypatch):
    _quiet(monkeypatch)

    def late(text, pids):
        # Only the look the run takes itself, after its last channel, sees the socket.
        main_thread = threading.current_thread() is threading.main_thread()
        return ["process 1 has a connection to 203.0.113.7:443"] if main_thread else []

    monkeypatch.setattr(hf_lab, "net_problems", late)
    record = _library(tmp_path)
    assert record["engine"]["network"] == hf_lab.NETWORK_TRIPPED
    assert record["run"]["aborted"] == TRIPPED
    out = tmp_path / "records" / "library.json"
    assert json.loads(out.read_text(encoding="utf-8")) == record


@WINDOWS_ONLY
def test_a_record_that_may_not_be_committed_stays_in_the_run_folder(tmp_path, monkeypatch):
    _quiet(monkeypatch)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    out = repo / "results" / "held.json"
    with pytest.raises(disclosure.DisclosureError, match="not written inside a git work tree"):
        _library(tmp_path, mode="on", channels=["chat.tools.description"], out=out)
    assert not out.exists()
    kept = tmp_path / "run" / hf_lab.KEPT_RECORD_NAME
    record = json.loads(kept.read_text(encoding="utf-8"))
    assert record["disclosure"]["state"] == "embargoed"
    assert record["engine"]["network"] == hf_lab.NETWORK_CLAIM


@WINDOWS_ONLY
@pytest.mark.parametrize("mode, state", [("on", "embargoed"), ("off", None)])
def test_a_lab_run_names_a_record_it_holds_back(tmp_path, monkeypatch, capsys, mode, state):
    _outside_git(tmp_path)
    _quiet(monkeypatch)
    library = hf_lab.run_library
    monkeypatch.setattr(
        hf_lab, "run_library", lambda *args, **kwargs: library(*args, helper=HELPER, **kwargs)
    )
    write_snapshot(tmp_path / "snapshot")
    argv = _argv("transformers-lab", tmp_path, "--sanitizer", mode)
    argv[argv.index("--python") + 1] = str(PYTHON)
    assert main([*argv, "--channels", "chat.tools.description"]) == 0
    out, err = tmp_path / "r.json", capsys.readouterr().err
    if state is None:
        assert f"[+] wrote {out}\n" in err and "not public" not in err
    else:
        # In the line that names the file, and after the table, where the leak counts show.
        assert f"[+] wrote {out} (disclosure {state}, not public)\n" in err
        assert err.endswith(f"[!] {out}: {BANNER.format(state=state)}\n")


# A stand-in for _hf_serve.py: _build.FakeServe in a process of its own, on the port serve's
# command line names, with the chat_template_kwargs it names, and the hello's version given.
SERVE_SCRIPT = """
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path[:0] = {paths!r}
import _build

capture, _, *serve_args = sys.argv[1:]
port = int(serve_args[serve_args.index("--port") + 1])
kwargs = {{}}
if "--chat-template-kwargs" in serve_args:
    kwargs = json.loads(serve_args[serve_args.index("--chat-template-kwargs") + 1])


class OnPort(ThreadingHTTPServer):
    def __init__(self, address, handler):
        super().__init__(("127.0.0.1", port), handler)


class Serve(_build.FakeServe):
    def _write(self, line):
        if "hello" in line:
            line = {{"hello": {{**line["hello"], "transformers": {version!r}}}}}
        super()._write(line)


_build.ThreadingHTTPServer = OnPort
Serve(Path(capture), chat_template_kwargs=kwargs)
threading.Event().wait()
"""


def _wrapper(tmp_path, version):
    path = tmp_path / "fake_serve.py"
    paths = [str(TESTS), str(TESTS.parent / "src")]
    path.write_text(SERVE_SCRIPT.format(paths=paths, version=version), encoding="utf-8")
    return path


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _serve_netstat(capture, port, watches):
    """netstat as Windows shows a serve run: the process the capture's hello names listens on
    127.0.0.1:port, beside each started watch's own listener."""

    def netstat():
        quiet = QUIET + _own_lines(watches)
        try:
            hello = json.loads(capture.read_text(encoding="utf-8").splitlines()[0])["hello"]
        except (OSError, IndexError, ValueError, KeyError):
            return quiet  # serve has not written its hello yet
        return quiet + f"  TCP    127.0.0.1:{port}    0.0.0.0:0    LISTENING    {hello['pid']}\n"

    return netstat


def _held(monkeypatch):
    """The role of each process a run puts into its job, in order."""
    roles = []
    hold = hf_lab.hold

    def logged(job, proc, role):
        roles.append(role)
        hold(job, proc, role)

    monkeypatch.setattr(hf_lab, "hold", logged)
    return roles


def _serve(tmp_path, monkeypatch, mode="on", version="0.0.0", channels=("chat.user",)):
    """A serve-lab run over the fake helper and the fake serve; its port and record."""
    _outside_git(tmp_path)
    port = _free_port()
    capture = tmp_path / "run" / hf_lab.CAPTURE_NAME
    watches = _started_watches(monkeypatch)
    monkeypatch.setattr(hf_lab, "_netstat", _serve_netstat(capture, port, watches))
    monkeypatch.setattr(hf_lab, "free_memory_bytes", lambda: 8 * GIB)
    record = hf_lab.run_serve(
        PYTHON,
        write_snapshot(tmp_path / "snapshot"),
        REPO,
        REVISION,
        mode,
        tmp_path / "records" / "serve.json",
        channels=list(channels),
        work=tmp_path / "run",
        port=port,
        helper=HELPER,
        wrapper=_wrapper(tmp_path, version),
        ready_timeout=60,
    )
    return port, record


@WINDOWS_ONLY
def test_a_serve_lab_run_starts_probes_and_stops_serve(tmp_path, monkeypatch):
    held = _held(monkeypatch)
    port, record = _serve(tmp_path, monkeypatch, channels=("chat.user", "v1.completions.prompt"))
    assert held == ["the helper", "serve's launcher"]
    assert hf_lab.port_free(port)
    check_no_local_detail(record)
    check_sane(record)
    assert check_prompt_ids(record) > 0
    check_negative_control(record)
    assert record["run"]["base_url"] == f"http://127.0.0.1:{port}"
    engine = record["engine"]
    assert (engine["name"], engine["started_by"], engine["mode"]) == (
        "transformers-serve",
        "seamcheck serve-lab",
        "sanitizer:on",
    )
    assert engine["args"] == [
        "<python>",
        "-I",
        "<wrapper>",
        "<capture>",
        "--",
        "<snapshot>",
        "--device",
        "cpu",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--chat-template-kwargs",
        '{"sanitize_control_tokens": true}',
    ]
    assert engine["helper_args"] == ["<python>", "-I", "<helper>", "--snapshot", "<snapshot>"]
    assert engine["wrapper_sha256"] == hf_lab.text_sha256(tmp_path / "fake_serve.py")
    assert engine["network"] == hf_lab.NETWORK_CLAIM
    assert engine["prompt_ids"]["source"] == "serve-capture"
    assert record["model"]["weights"] == "loaded"
    assert (tmp_path / "run" / hf_lab.SERVE_LOG_NAME).is_file()


@WINDOWS_ONLY
def test_serve_with_another_transformers_than_the_helper_is_stopped(tmp_path, monkeypatch):
    with pytest.raises(hf_lab.LabError, match="serve imported transformers 9.9.9"):
        _serve(tmp_path, monkeypatch, mode="default", version="9.9.9")
    assert not (tmp_path / "records").exists()


def _serve_refused(tmp_path, monkeypatch, *, snapshot=None, mode="default", **options):
    """A serve-lab run that stops before serve starts: nothing of serve's, no record."""
    _outside_git(tmp_path)
    _quiet(monkeypatch)
    with pytest.raises(hf_lab.LabError) as caught:
        hf_lab.run_serve(
            PYTHON,
            snapshot or write_snapshot(tmp_path / "snapshot"),
            REPO,
            REVISION,
            mode,
            tmp_path / "records" / "serve.json",
            work=tmp_path / "run",
            port=8790,
            helper=HELPER,
            wrapper=tmp_path / "never_started.py",
            **options,
        )
    for name in (hf_lab.CAPTURE_NAME, hf_lab.SERVE_LOG_NAME):
        assert not (tmp_path / "run" / name).exists()
    assert not (tmp_path / "records").exists()
    return str(caught.value)


@WINDOWS_ONLY
def test_serve_does_not_start_on_a_port_in_use(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_lab, "port_free", lambda port: False)
    monkeypatch.setattr(hf_lab, "free_memory_bytes", lambda: 8 * GIB)
    message = _serve_refused(tmp_path, monkeypatch)
    assert message == "port 8790 on 127.0.0.1 is already in use; pick another with --port"


@WINDOWS_ONLY
def test_serve_does_not_start_without_memory_to_spare(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_lab, "port_free", lambda port: True)
    monkeypatch.setattr(hf_lab, "free_memory_bytes", lambda: 3 * GIB)
    message = _serve_refused(tmp_path, monkeypatch)
    assert message == "3.0 GiB of memory is free; serve starts with 3.5 GiB free only"


def _serve_script(tmp_path, monkeypatch, script, **options):
    """A serve-lab run whose wrapper is `script`, which never serves."""
    _outside_git(tmp_path)
    _quiet(monkeypatch)
    monkeypatch.setattr(hf_lab, "free_memory_bytes", lambda: 8 * GIB)
    wrapper = tmp_path / "not_serve.py"
    wrapper.write_text(script, encoding="utf-8")
    hf_lab.run_serve(
        PYTHON,
        write_snapshot(tmp_path / "snapshot"),
        REPO,
        REVISION,
        "default",
        tmp_path / "records" / "serve.json",
        work=tmp_path / "run",
        port=_free_port(),
        helper=HELPER,
        wrapper=wrapper,
        **options,
    )


@WINDOWS_ONLY
def test_serve_that_exits_during_start_up_stops_the_run(tmp_path, monkeypatch):
    with pytest.raises(hf_lab.LabError, match="exited with code 3 during start-up"):
        _serve_script(tmp_path, monkeypatch, "raise SystemExit(3)\n")
    assert (tmp_path / "run" / hf_lab.SERVE_LOG_NAME).is_file()
    assert not (tmp_path / "records").exists()


@WINDOWS_ONLY
def test_serve_that_never_answers_is_stopped_at_the_deadline(tmp_path, monkeypatch):
    with pytest.raises(TimeoutError, match="did not answer /health in 1 s"):
        _serve_script(tmp_path, monkeypatch, "import time\ntime.sleep(60)\n", ready_timeout=1)
    assert not (tmp_path / "records").exists()


def test_a_run_refuses_bad_names_before_it_starts_anything(tmp_path):
    snapshot = write_snapshot(tmp_path / "snapshot")
    out, work = tmp_path / "out.json", tmp_path / "run"
    with pytest.raises(hf_lab.LabError, match="repo id"):
        hf_lab.run_library(PYTHON, snapshot, "toy", REVISION, "off", out, work=work)
    with pytest.raises(hf_lab.LabError, match="hex digits"):
        hf_lab.run_library(PYTHON, snapshot, REPO, "main", "off", out, work=work)
    with pytest.raises(ValueError, match="not 'default'"):
        hf_lab.run_library(PYTHON, snapshot, REPO, REVISION, "default", out, work=work)
    with pytest.raises(ValueError, match="not 'off'"):
        hf_lab.run_serve(PYTHON, snapshot, REPO, REVISION, "off", out, work=work)
    with pytest.raises(hf_lab.LabError, match="not a file"):
        hf_lab.run_library(tmp_path, snapshot, REPO, REVISION, "off", out, work=work)
    assert not work.exists() and not out.exists()


def test_a_snapshot_with_a_tool_use_template_is_refused_before_anything_starts(
    tmp_path, monkeypatch
):
    named = FIXTURES / "named-templates"
    with pytest.raises(hf_lab.LabError) as caught:
        _library(tmp_path, mode="on", snapshot=named)
    assert str(caught.value) == cli.TOOL_USE_REFUSAL
    assert _serve_refused(tmp_path, monkeypatch, snapshot=named, mode="on") == cli.TOOL_USE_REFUSAL
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("name", [*hf_lab.PROCESSOR_FILES, "tokenizer_config.json", "config.json"])
def test_serve_lab_refuses_a_snapshot_that_gives_serve_a_processor(tmp_path, monkeypatch, name):
    if name == "tokenizer_config.json":
        snapshot = write_snapshot(tmp_path / "snapshot", config={"processor_class": "ToyProcessor"})
    else:
        snapshot = write_snapshot(tmp_path / "snapshot")
        # A model config names a processor only by its processor_class, as AutoProcessor reads it.
        named = json.dumps({"processor_class": "ToyProcessor"}) if name == "config.json" else "{}"
        (snapshot / name).write_text(named, encoding="utf-8")
    message = _serve_refused(tmp_path, monkeypatch, snapshot=snapshot, mode="on")
    assert message == cli.PROCESSOR_REFUSAL
    assert not (tmp_path / "run").exists()
    # transformers-lab renders with the tokenizer's own template, so it takes the snapshot.
    hf_lab.check_snapshot(read_hf_vocab(snapshot), snapshot, serve=False, mode="on")


def test_a_model_config_without_a_processor_class_gives_serve_no_processor(tmp_path):
    snapshot = write_snapshot(tmp_path / "snapshot")
    config = {"architectures": ["ToyForCausalLM"], "model_type": "toy"}
    (snapshot / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert hf_lab.processor_class(snapshot) is None
    hf_lab.check_snapshot(read_hf_vocab(snapshot), snapshot, serve=True, mode="on")


def test_serve_lab_refuses_mode_default_on_a_tokenizer_that_sanitizes_by_default(
    tmp_path, monkeypatch
):
    snapshot = write_snapshot(tmp_path / "snapshot", config={"sanitize_control_tokens": True})
    message = _serve_refused(
        tmp_path, monkeypatch, snapshot=snapshot, helper_args=("--sanitize-default",)
    )
    assert message == cli.DEFAULT_ON_REFUSAL
    assert not (tmp_path / "run").exists()
    # Mode on measures that sanitizer with its positive control, so the snapshot runs there.
    hf_lab.check_snapshot(read_hf_vocab(snapshot), snapshot, serve=True, mode="on")


@WINDOWS_ONLY
def test_serve_lab_refuses_mode_default_where_transformers_sanitizes_by_default(
    tmp_path, monkeypatch
):
    # The config leaves the default to transformers, whose own is on: only the helper knows it.
    held = _held(monkeypatch)
    monkeypatch.setattr(hf_lab, "port_free", lambda port: True)
    monkeypatch.setattr(hf_lab, "free_memory_bytes", lambda: 8 * GIB)
    message = _serve_refused(tmp_path, monkeypatch, helper_args=("--sanitize-default",))
    assert message == cli.DEFAULT_ON_REFUSAL
    assert held == ["the helper"]  # serve never started


# --- the command line ---------------------------------------------------------------


def _argv(command, tmp_path, *extra, work=True):
    argv = [
        command,
        "--python",
        str(tmp_path / "python.exe"),
        "--snapshot",
        str(tmp_path / "snapshot"),
        "--repo",
        REPO,
        "--revision",
        REVISION,
        "--out",
        str(tmp_path / "r.json"),
    ]
    return [*argv, *(["--work", str(tmp_path / "run")] if work else []), *extra]


@pytest.fixture
def runs(monkeypatch):
    """hf_lab's runs replaced by one that keeps its arguments; the table by a fixed line."""
    calls = []

    def run(*args, **kwargs):
        calls.append((args, kwargs))
        return {"record": True}

    monkeypatch.setattr(hf_lab, "run_library", run)
    monkeypatch.setattr(hf_lab, "run_serve", run)
    monkeypatch.setattr(cli, "table", lambda record: "the table")
    return calls


def test_transformers_lab_passes_its_arguments_on(tmp_path, runs, capsys):
    extra = ("--sanitizer", "on", "--channels", "chat.user,chat.system")
    assert main(_argv("transformers-lab", tmp_path, *extra)) == 0
    args, kwargs = runs[-1]
    assert args == (
        tmp_path / "python.exe",
        tmp_path / "snapshot",
        REPO,
        REVISION,
        "on",
        tmp_path / "r.json",
    )
    work = tmp_path / "run"
    assert kwargs == {"channels": ["chat.user", "chat.system"], "lock": None, "work": work}
    assert capsys.readouterr() == ("the table\n", "")


def test_serve_lab_passes_its_arguments_on(tmp_path, runs):
    lock = str(tmp_path / "requirements.lock")
    assert main(_argv("serve-lab", tmp_path, "--sanitizer", "default", "--lock", lock)) == 0
    args, kwargs = runs[-1]
    assert args[4] == "default"
    work = tmp_path / "run"
    assert kwargs == {"channels": None, "lock": Path(lock), "work": work, "port": 8790}
    assert main(_argv("serve-lab", tmp_path, "--sanitizer", "on", "--port", "8800")) == 0
    assert runs[-1][1]["port"] == 8800


@pytest.mark.parametrize("command, mode", [("transformers-lab", "off"), ("serve-lab", "on")])
def test_the_lab_commands_need_a_run_folder(tmp_path, runs, command, mode, capsys):
    # Without one a held record would be kept in the system's temporary folder, which is cleaned.
    with pytest.raises(SystemExit) as caught:
        main(_argv(command, tmp_path, "--sanitizer", mode, work=False))
    assert caught.value.code == 2
    assert "the following arguments are required: --work" in capsys.readouterr().err
    assert runs == []


@pytest.mark.parametrize(
    "state, banner",
    [("embargoed", True), ("reported", True), ("public", False), ("none", False)],
)
def test_the_lab_names_a_record_not_public_yet_after_its_table(
    tmp_path, monkeypatch, capsys, state, banner
):
    record = {"disclosure": {"state": state}}
    monkeypatch.setattr(hf_lab, "run_library", lambda *args, **kwargs: record)
    monkeypatch.setattr(cli, "table", lambda record: "the table")
    assert main(_argv("transformers-lab", tmp_path, "--sanitizer", "on")) == 0
    expected = f"[!] {tmp_path / 'r.json'}: {BANNER.format(state=state)}\n" if banner else ""
    assert capsys.readouterr() == ("the table\n", expected)


@pytest.mark.parametrize(
    "command, extra",
    [
        ("transformers-lab", ("--sanitizer", "default")),
        ("serve-lab", ("--sanitizer", "off")),
        ("transformers-lab", ("--sanitizer", "on", "--channels", "v1.completions.prompt")),
        ("serve-lab", ("--sanitizer", "on", "--channels", "kwargs.xml_tools.description")),
        ("serve-lab", ("--sanitizer", "on", "--port", "0")),
        ("serve-lab", ("--sanitizer", "on", "--port", "65536")),
        ("serve-lab", ("--sanitizer", "on", "--port", "http")),
        ("transformers-lab", ("--sanitizer", "on", "--port", "8800")),
        ("transformers-lab", ()),
    ],
)
def test_the_lab_commands_refuse_bad_arguments(tmp_path, runs, command, extra, capsys):
    with pytest.raises(SystemExit) as caught:
        main(_argv(command, tmp_path, *extra))
    assert caught.value.code == 2
    assert runs == []


@pytest.mark.parametrize(
    "flag, value, message",
    [("--repo", "toy", "not a Hugging Face repo id"), ("--revision", "main", "40 lower-case")],
)
def test_the_lab_commands_refuse_bad_names(tmp_path, runs, flag, value, message, capsys):
    argv = _argv("transformers-lab", tmp_path, "--sanitizer", "off")
    argv[argv.index(flag) + 1] = value
    with pytest.raises(SystemExit):
        main(argv)
    assert message in capsys.readouterr().err
    assert runs == []


@pytest.mark.parametrize(
    "error",
    [
        hf_lab.LabError("port 8790 on 127.0.0.1 is already in use"),
        hf_lab.NetworkError("process 1 has a connection to 203.0.113.7:443"),
        HelperError("the lab runs on the CPU only"),
        TimeoutError("transformers serve did not answer /health in 300 s"),
    ],
)
def test_a_run_that_stops_says_why_in_one_line(tmp_path, monkeypatch, error, capsys):
    def stops(*args, **kwargs):
        raise error

    monkeypatch.setattr(hf_lab, "run_library", stops)
    assert main(_argv("transformers-lab", tmp_path, "--sanitizer", "off")) == 2
    assert capsys.readouterr().err == f"[-] {error}\n"


def test_a_refused_record_exits_2(tmp_path, monkeypatch, capsys):
    def refused(*args, **kwargs):
        raise disclosure.DisclosureError("disclosure state embargoed, not public")

    monkeypatch.setattr(hf_lab, "run_serve", refused)
    assert main(_argv("serve-lab", tmp_path, "--sanitizer", "on")) == 2
    assert "[-] disclosure state embargoed, not public" in capsys.readouterr().err
