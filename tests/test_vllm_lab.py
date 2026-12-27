"""vllm_lab: lab.json, the distro's checks over a fake wsl.exe, the checks on Windows over
injected netstat tables and process lists, the launcher's channel, and whole runs.

FakeWsl answers wsl.exe's commands from a table: nothing here runs wsl.exe. In the whole runs
tests/_fake_vllm_launcher.py stands in for wsl.exe running the boot script and the launcher, and
serves _build.FakeRender; tests/_fake_hf_helper.py is the helper. The whole runs start processes
and find the ones under them as the lab does, so they run on Windows only; the rest runs
everywhere. lab.json's paths are synthetic, and test_results' LOCAL matches none of them.
"""

import base64
import contextlib
import dataclasses
import datetime
import functools
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import _fake_vllm_launcher as launcher_fake
import pytest
from test_hf_lab import (
    GIB,
    OUTWARD,
    QUIET,
    WINDOWS_ONLY,
    _free_port,
    _held,
    _outside_git,
    _own_lines,
    _said,
    _started_watches,
)
from test_report_cli import RENDER_RUN, REPO, REVISION, write_snapshot
from test_results import (
    ROOT,
    check_negative_control,
    check_no_local_detail,
    check_prompt_ids,
    check_sane,
)

from seamcheck import cli, disclosure, hf_lab, lab, vllm_lab
from seamcheck.channels import CHAT, OAI_COMPLETIONS
from seamcheck.client import Client, ServerError
from seamcheck.gate import FROM_RENDER
from seamcheck.hf_lab import LabError, NetworkError
from seamcheck.hf_vocab import read_hf_vocab
from seamcheck.vllm_backend import StartCheckError
from seamcheck.vllm_channels import RENDER_PATHS
from seamcheck.vllm_lab import WslAnswer

PYTHON = Path(sys.executable)
TESTS = Path(__file__).resolve().parent
FIXTURES = TESTS / "fixtures" / "hf"
FAKE_LAUNCHER = Path(launcher_fake.__file__)
FACTS = launcher_fake.FACTS
USER = "probe"
BOOT = "/lab/boot.py"
VENV = "/lab/vllm/venv"
RUN_ROOT = "/lab/runs"
INTEROP = "/lab/interop/cmd.exe"
LAB = {
    "distro": vllm_lab.DISTRO,
    "user": USER,
    "boot": BOOT,
    "boot_sha256": vllm_lab.BOOT_SHA256,
    "venv": VENV,
    "lock_sha256": launcher_fake.LOCK_SHA256,
    "image_sha256": "6e" * 32,
    "rootfs_sha256": "5d" * 32,
    "run_root": RUN_ROOT,
    "interop_test": INTEROP,
}
CONFIG = vllm_lab.LabConfig(**LAB)
# lab.json's keys, in the order a lab's setup writes them.
SETUP_KEYS = [
    "distro",
    "user",
    "boot",
    "venv",
    "run_root",
    "interop_test",
    "image_sha256",
    "rootfs_sha256",
    "boot_sha256",
    "lock_sha256",
]
# The process that holds the server's port on Windows as WSL forwards it: none of the run's.
# Whole runs watch the real PIDs of what they start, and Windows gives every process but the
# idle one (0) and System (4) a multiple of 4, so this PID, no multiple of 4, is no process's.
RELAY = 4242
# A launch command no refused run may get to.
NEVER = ["never-started.exe"]

# The wsl.conf vllm-lab requires, with the lab's user as its default and a made-up host name.
WSL_CONF = """\
[boot]
systemd = false

[automount]
enabled = false
mountFsTab = false

[network]
hostname = sandbox
generateResolvConf = false

[interop]
enabled = false
appendWindowsPath = false

[gpu]
enabled = false

[user]
default = probe
"""
NSSWITCH = "passwd: files\ngroup: files\nhosts: files  # nothing but /etc/hosts\n"

# wsl.exe's commands, by what FakeWsl keys them on: in the distro, the command run there.
IN_DISTRO = ["-d", vllm_lab.DISTRO, "-u", USER, "--cd", "~", "--exec"]
LIST = ("--list", "--running", "--quiet")
TERMINATE = ("--terminate", vllm_lab.DISTRO)
MARKER = ("/usr/bin/test", "-f", vllm_lab.MARKER)
BOOT_HASH = ("/usr/bin/sha256sum", "--", BOOT)
READ_WSL_CONF = ("/usr/bin/cat", "--", "/etc/wsl.conf")
DRIVES = ("/usr/bin/test", "-e", "/mnt/c")
INTEROP_THERE = ("/usr/bin/test", "-x", INTEROP)
INTEROP_RUN = (INTEROP, "/c", "exit", "7")
RESOLV = ("/usr/bin/stat", "-c", "%F", "/etc/resolv.conf")
READ_NSSWITCH = ("/usr/bin/cat", "--", "/etc/nsswitch.conf")
# check_distro's commands, in order.
DISTRO_CHECKS = [
    MARKER,
    BOOT_HASH,
    READ_WSL_CONF,
    DRIVES,
    INTEROP_THERE,
    INTEROP_RUN,
    RESOLV,
    READ_NSSWITCH,
]
# The answers of a distro set up as the lab sets it up.
ANSWERS = {
    LIST: WslAnswer(0, ""),
    TERMINATE: WslAnswer(0, ""),
    MARKER: WslAnswer(0, ""),
    BOOT_HASH: WslAnswer(0, f"{vllm_lab.BOOT_SHA256}  {BOOT}\n"),
    READ_WSL_CONF: WslAnswer(0, WSL_CONF),
    DRIVES: WslAnswer(1, ""),
    INTEROP_THERE: WslAnswer(0, ""),
    INTEROP_RUN: WslAnswer(1, "exec format error\n"),
    RESOLV: WslAnswer(0, "regular empty file\n"),
    READ_NSSWITCH: WslAnswer(0, NSSWITCH),
}


class FakeWsl:
    """Stands in for wsl.exe: answers a command run in the distro by that command, any other by
    its arguments, from ANSWERS with `changes`, and keeps each call's key in `calls`. A command
    in the distro must come as in_distro builds it."""

    def __init__(self, changes=None):
        self.answers = {**ANSWERS, **(changes or {})}
        self.calls = []

    def __call__(self, args):
        args = list(args)
        if "--exec" in args:
            assert args[: len(IN_DISTRO)] == IN_DISTRO, args
            key = tuple(args[len(IN_DISTRO) :])
        else:
            key = tuple(args)
        self.calls.append(key)
        return self.answers.get(key, WslAnswer(127, "no such command"))


def _lab_file(tmp_path, **changes):
    path = tmp_path / "lab.json"
    path.write_text(json.dumps({**LAB, **changes}), encoding="utf-8")
    return path


def _snapshot(tmp_path, config=None):
    """write_snapshot's toy model, with the config.json the render server loads."""
    snapshot = write_snapshot(tmp_path / "snapshot", config=config)
    (snapshot / "config.json").write_text(json.dumps({"model_type": "toy"}), encoding="utf-8")
    return snapshot


def _row(local, pid=RELAY, state="LISTENING", remote="0.0.0.0:0"):
    """One TCP row of `netstat -ano`."""
    return f"  TCP    {local}    {remote}    {state}    {pid}\n"


def _until(condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "the condition never held"
        time.sleep(0.02)


# --- the boot script -----------------------------------------------------------------------

# A launcher source that says how it was run and passes on what stdin holds after it.
ECHO = b"import sys\nsys.stdout.buffer.write(__name__.encode() + b' ' + sys.stdin.buffer.read())\n"
ECHO_SHA256 = hashlib.sha256(ECHO).hexdigest()
USAGE = "boot.py: usage: boot.py SHA256 LENGTH"
NOT_THE_LAUNCHER = "boot.py: the launcher's sha256 is not SHA256"


def _boot(tmp_path, stdin, *args):
    """BOOT_SOURCE as the lab installs it, run as the launch command runs it."""
    boot = tmp_path / "boot.py"
    boot.write_bytes(vllm_lab.BOOT_SOURCE.encode("ascii"))
    return subprocess.run(  # noqa: S603 - this test's own Python and file
        [sys.executable, "-I", "-S", str(boot), *args],
        input=stdin,
        capture_output=True,
        timeout=60,
        check=False,
    )


def test_the_boot_script_is_the_one_the_labs_setup_installs():
    # The setup's boot.py, whose length and hash the setup pins as well: change both or neither.
    source = vllm_lab.BOOT_SOURCE.encode("ascii")
    assert len(source) == 1680
    assert vllm_lab.BOOT_SHA256 == hashlib.sha256(source).hexdigest()
    assert vllm_lab.BOOT_SHA256 == (
        "22ae59fa5d5d1411e3b93eed013bf69720eb5a92a5088c6d5c75637de726e354"
    )


def test_the_boot_script_runs_the_source_its_hash_names_and_leaves_it_the_rest(tmp_path):
    done = _boot(tmp_path, ECHO + b"the rest", ECHO_SHA256, str(len(ECHO)))
    assert (done.returncode, done.stdout) == (0, b"__main__ the rest")
    assert hashlib.sha256((tmp_path / "boot.py").read_bytes()).hexdigest() == vllm_lab.BOOT_SHA256


@pytest.mark.parametrize(
    "args, status, message",
    [
        (["0" * 64, str(len(ECHO))], 3, NOT_THE_LAUNCHER),
        ([ECHO_SHA256, str(len(ECHO) - 1)], 3, NOT_THE_LAUNCHER),
        ([ECHO_SHA256, str(len(ECHO) + 1)], 3, "boot.py: stdin ended before LENGTH bytes"),
        ([ECHO_SHA256], 2, USAGE),
        ([ECHO_SHA256, str(len(ECHO)), "x"], 2, USAGE),
        ([ECHO_SHA256.upper(), str(len(ECHO))], 2, USAGE),
        ([ECHO_SHA256[:-1], str(len(ECHO))], 2, USAGE),
        ([ECHO_SHA256, "0"], 2, USAGE),
        ([ECHO_SHA256, "-1"], 2, USAGE),
        ([ECHO_SHA256, "1e3"], 2, USAGE),
        ([ECHO_SHA256, "1234567890"], 2, USAGE),
        ([ECHO_SHA256, chr(0x661) + chr(0x662)], 2, USAGE),
    ],
    ids=[
        "other-hash",
        "short-length",
        "short-source",
        "no-length",
        "extra-argument",
        "upper-case-hash",
        "short-hash",
        "zero-length",
        "negative-length",
        "not-a-whole-number",
        "ten-digits",
        "digits-outside-ascii",
    ],
)
def test_the_boot_script_runs_nothing_else(tmp_path, args, status, message):
    done = _boot(tmp_path, ECHO, *args)
    assert (done.returncode, done.stdout) == (status, b"")
    assert done.stderr.decode().strip() == message


# --- lab.json ------------------------------------------------------------------------------


def test_lab_json_names_the_labs_distro_user_paths_and_hashes(tmp_path):
    assert vllm_lab.read_lab(_lab_file(tmp_path)) == CONFIG


def test_a_lab_json_as_the_labs_setup_writes_it_is_read(tmp_path):
    # lab.json's keys in the setup's order, each filled in as the setup fills it.
    path = tmp_path / "lab.json"
    lab_json = json.dumps({key: LAB[key] for key in SETUP_KEYS}, indent=4) + "\n"
    path.write_text(lab_json, encoding="utf-8")
    assert vllm_lab.read_lab(path) == CONFIG
    assert sorted(SETUP_KEYS) == sorted(field.name for field in dataclasses.fields(CONFIG))


def test_a_missing_lab_json_is_refused(tmp_path):
    with pytest.raises(LabError, match=r"lab.json is not there: pass the lab's lab.json \(--lab\)"):
        vllm_lab.read_lab(tmp_path / "lab.json")


@pytest.mark.parametrize(
    "data, message",
    [
        ("{", "lab.json cannot be read: JSONDecodeError"),
        ("[]", "lab.json is not a JSON object"),
        (
            {k: v for k, v in LAB.items() if k != "venv"},
            "lab.json's keys are not vllm-lab's: venv missing",
        ),
        ({**LAB, "port": "8791"}, "lab.json's keys are not vllm-lab's: port unknown"),
        (
            {
                **{k: v for k, v in LAB.items() if k != "interop_test"},
                "interop_probe": INTEROP,
                "lock": "/lab/vllm/requirements.lock",
            },
            "lab.json's keys are not vllm-lab's: interop_test missing; interop_probe, lock unknown",
        ),
        ({**LAB, "user": None}, "every value in lab.json is a string"),
        ({**LAB, "image_sha256": None}, "every value in lab.json is a string"),
        (
            {**LAB, "distro": "Toy-Distro"},
            "lab.json names the distro 'Toy-Distro'; vllm-lab runs in seamcheck-vllm only",
        ),
        ({**LAB, "user": "root"}, "lab.json's user must be a Linux user name other than root"),
        (
            {**LAB, "user": "Probe User"},
            "lab.json's user must be a Linux user name other than root",
        ),
        (
            {**LAB, "venv": "lab/vllm/venv"},
            "lab.json's venv must be an absolute, normalized path in the distro",
        ),
        (
            {**LAB, "venv": "/lab/vllm/venv/"},
            "lab.json's venv must be an absolute, normalized path in the distro",
        ),
        (
            {**LAB, "run_root": "/lab/../runs"},
            "lab.json's run_root must be an absolute, normalized path in the distro",
        ),
        (
            {**LAB, "boot": "/"},
            "lab.json's boot must be an absolute, normalized path in the distro",
        ),
        (
            {**LAB, "interop_test": "/lab/cmd.exe\n/lab/x"},
            "lab.json's interop_test must be an absolute, normalized path in the distro",
        ),
        ({**LAB, "lock_sha256": "4C" * 32}, "lab.json's lock_sha256 must be 64 lower-case hex"),
        ({**LAB, "image_sha256": "6e" * 33}, "lab.json's image_sha256 must be 64 lower-case hex"),
        ({**LAB, "rootfs_sha256": "5d"}, "lab.json's rootfs_sha256 must be 64 lower-case hex"),
        ({**LAB, "boot_sha256": "0" * 64}, "lab.json's boot hash is not BOOT_SOURCE's"),
    ],
    ids=[
        "not-json",
        "not-an-object",
        "key-missing",
        "key-unknown",
        "other-keys",
        "not-a-string",
        "image-not-logged",
        "another-distro",
        "root",
        "not-a-user-name",
        "relative-path",
        "trailing-slash",
        "dot-dot",
        "the-root-folder",
        "newline",
        "upper-case-hash",
        "long-hash",
        "short-hash",
        "another-boot-script",
    ],
)
def test_a_lab_json_vllm_lab_cannot_trust_is_refused(tmp_path, data, message):
    path = tmp_path / "lab.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    with pytest.raises(LabError) as caught:
        vllm_lab.read_lab(path)
    assert str(caught.value).startswith(message)


# --- wsl.exe and the distro's checks ---------------------------------------------------------


def test_a_command_in_the_distro_runs_as_the_labs_user_from_its_home():
    assert vllm_lab.in_distro(CONFIG, "/usr/bin/true") == [*IN_DISTRO, "/usr/bin/true"]


# A letter outside ASCII, which the distro writes in UTF-8.
UMLAUT = chr(0xFC)


def test_wsl_exe_runs_with_utf_8_messages_and_hands_no_variable_down(monkeypatch):
    monkeypatch.setenv("WSLENV", "HF_TOKEN/u")
    seen = {}

    def fake_run(args, **options):
        seen.update(options, args=args)
        # wsl.exe's own messages, as UTF-16 with a byte-order mark, then the distro's UTF-8.
        out = "\ufeffseamcheck-vllm\r\n".encode("utf-16-le")
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr=UMLAUT.encode() + b"\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    answer = vllm_lab.run_wsl(["--list", "--running", "--quiet"])
    assert answer == WslAnswer(0, f"seamcheck-vllm\r\n{UMLAUT}\n")
    assert seen["args"] == [vllm_lab.wsl_exe(), "--list", "--running", "--quiet"]
    assert seen["env"]["WSL_UTF8"] == "1"
    assert not {key.upper() for key in seen["env"]} & {"WSLENV"}
    assert (seen["stdin"], seen["timeout"]) == (subprocess.DEVNULL, vllm_lab.WSL_TIMEOUT)


def test_wsl_exe_that_cannot_run_refuses_the_run(monkeypatch):
    def missing(args, **options):
        raise FileNotFoundError(args[0])

    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(LabError, match="wsl.exe --terminate seamcheck-vllm could not run"):
        vllm_lab.terminate(vllm_lab.run_wsl)


def test_the_running_distros_are_read_in_lower_case():
    wsl = FakeWsl({LIST: WslAnswer(0, "seamcheck-vllm\r\nToy-Distro\r\n\r\n")})
    assert vllm_lab.running_distros(wsl) == {"seamcheck-vllm", "toy-distro"}


def test_the_distros_checks_read_wsl_conf_and_run_in_order():
    wsl = FakeWsl()
    assert vllm_lab.check_distro(CONFIG, wsl) == {"wsl_conf": WSL_CONF}
    assert wsl.calls == DISTRO_CHECKS


def test_the_wsl_conf_vllm_lab_requires_passes():
    vllm_lab.check_wsl_conf(WSL_CONF, USER)


@pytest.mark.parametrize(
    "old, new, message",
    [
        (
            "[gpu]\nenabled = false\n\n",
            "",
            "its sections are automount, boot, interop, network, user",
        ),
        ("[user]", "[wsl2]\nmemory = 6GB\n\n[user]", "its sections are"),
        ("systemd = false", "systemd = true", "[boot] systemd is true"),
        ("systemd = false", "systemd = false\ncommand = /lab/x", "[boot] sets command, systemd"),
        ("[interop]\nenabled = false", "[interop]\nenabled = true", "[interop] enabled is true"),
        ("mountFsTab = false", "mountFsTab = true", "[automount] mountfstab is true"),
        ("default = probe", "default = root", "[user] default is not lab.json's user"),
        ("hostname = sandbox\n", "", "[network] names no hostname"),
        ("[gpu]", "[boot]", "cannot be read: DuplicateSectionError"),
    ],
    ids=[
        "section-missing",
        "section-added",
        "value-changed",
        "key-added",
        "interop-on",
        "fstab-on",
        "another-user",
        "no-hostname",
        "unreadable",
    ],
)
def test_a_wsl_conf_other_than_the_one_vllm_lab_requires_is_refused(old, new, message):
    assert old in WSL_CONF
    with pytest.raises(LabError) as caught:
        vllm_lab.check_wsl_conf(WSL_CONF.replace(old, new), USER)
    assert message in str(caught.value)


def test_nsswitch_hosts_lines_are_read_without_comments():
    text = "# hosts: dns\nhosts: files mdns4_minimal # ok\npasswd: files\n"
    assert vllm_lab.nsswitch_hosts(text) == [["hosts:", "files", "mdns4_minimal"]]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({MARKER: WslAnswer(1, "")}, "the distro seamcheck-vllm has no /etc/seamcheck-lab"),
        (
            {BOOT_HASH: WslAnswer(0, f"{'0' * 64}  {BOOT}\n")},
            "the distro's boot script is not the one lab.json names",
        ),
        ({BOOT_HASH: WslAnswer(1, "")}, "the distro's boot script is not the one lab.json names"),
        ({READ_WSL_CONF: WslAnswer(1, "")}, "the distro's /etc/wsl.conf cannot be read"),
        (
            {READ_WSL_CONF: WslAnswer(0, WSL_CONF.replace("enabled = false", "enabled = true"))},
            "the distro's wsl.conf is not the one vllm-lab requires (vllm_lab.STAGE_2)",
        ),
        ({DRIVES: WslAnswer(0, "")}, "the distro has /mnt/c: Windows' drives are mounted"),
        ({DRIVES: WslAnswer(126, "")}, "the distro's /mnt/c cannot be checked"),
        ({INTEROP_THERE: WslAnswer(1, "")}, "the interop test's copy of cmd.exe is not there"),
        ({INTEROP_RUN: WslAnswer(7, "")}, "the distro ran a Windows program: interop is on"),
        ({RESOLV: WslAnswer(0, "regular file\n")}, "/etc/resolv.conf is not an empty file"),
        ({RESOLV: WslAnswer(0, "symbolic link\n")}, "/etc/resolv.conf is not an empty file"),
        (
            {READ_NSSWITCH: WslAnswer(0, "hosts: files dns\n")},
            "/etc/nsswitch.conf does not say `hosts: files` alone",
        ),
        (
            {READ_NSSWITCH: WslAnswer(0, "hosts: files\nhosts: dns\n")},
            "/etc/nsswitch.conf does not say `hosts: files` alone",
        ),
    ],
    ids=[
        "no-marker",
        "another-boot-script",
        "boot-script-unreadable",
        "wsl-conf-unreadable",
        "wsl-conf-not-the-required-one",
        "drives-mounted",
        "drives-unknown",
        "interop-test-missing",
        "interop-on",
        "resolv-conf-not-empty",
        "resolv-conf-a-link",
        "dns-in-nsswitch",
        "two-hosts-lines",
    ],
)
def test_a_distro_not_isolated_as_the_lab_sets_it_up_is_refused(changes, message):
    with pytest.raises(LabError) as caught:
        vllm_lab.check_distro(CONFIG, FakeWsl(changes))
    assert message in str(caught.value)


def _render_run(tmp_path, wsl):
    _outside_git(tmp_path)
    snapshot = _snapshot(tmp_path)
    run_dir = hf_lab.make_run_dir(tmp_path / "run")
    vocab = read_hf_vocab(snapshot)
    return vllm_lab._RenderRun(CONFIG, wsl, vllm_lab.PORT, PYTHON, snapshot, vocab, run_dir, [])


def test_without_the_marker_vllm_lab_terminates_nothing(tmp_path):
    wsl = FakeWsl({MARKER: WslAnswer(1, "")})
    lab_run = _render_run(tmp_path, wsl)
    with pytest.raises(LabError, match="terminates nothing and starts no server in it"):
        lab_run.prepare_distro()
    assert lab_run.shut_down() == []
    assert wsl.calls == [MARKER]


def test_the_distro_is_terminated_once_its_marker_answered_and_again_at_stop(tmp_path):
    wsl = FakeWsl()
    lab_run = _render_run(tmp_path, wsl)
    lab_run.prepare_distro()
    assert lab_run.labfacts == {"lab": LAB, "wsl_conf": WSL_CONF}
    assert lab_run.shut_down() == []
    assert wsl.calls == [MARKER, TERMINATE, *DISTRO_CHECKS, TERMINATE]


def test_a_terminate_that_fails_at_stop_is_reported(tmp_path):
    wsl = FakeWsl({TERMINATE: WslAnswer(1, "")})
    lab_run = _render_run(tmp_path, wsl)
    with pytest.raises(LabError, match="exited with code 1"):
        lab_run.prepare_distro()
    assert lab_run.shut_down() == ["`wsl.exe --terminate seamcheck-vllm` exited with code 1"]
    assert wsl.calls == [MARKER, TERMINATE, TERMINATE]


# --- Windows: one engine at a time, memory ------------------------------------------------------


def test_vllm_lab_runs_on_windows_only():
    for platform in ("linux", "darwin"):
        with pytest.raises(LabError, match="vllm-lab runs on Windows only: it drives wsl.exe"):
            vllm_lab.check_os(platform)
    vllm_lab.check_os("win32")


@pytest.mark.skipif(sys.platform == "win32", reason="the refusal everywhere but Windows")
def test_vllm_lab_refuses_to_start_off_windows(tmp_path):
    wsl = FakeWsl()
    with pytest.raises(LabError, match="Windows only"):
        vllm_lab.run(
            tmp_path / "snapshot",
            tmp_path / "venv",
            tmp_path / "lab.json",
            REPO,
            REVISION,
            "off",
            tmp_path / "render.json",
            wsl=wsl,
        )
    assert wsl.calls == []


def test_the_engine_ports_are_the_four_labs_defaults():
    assert vllm_lab.ENGINE_PORTS == (8790, 8791, 9931, 11500)


@pytest.mark.parametrize("port", [8790, 8791, 9931, 11500])
@pytest.mark.parametrize("local", ["127.0.0.1:{}", "0.0.0.0:{}", "[::]:{}", "[::1]:{}"])
def test_a_listener_on_an_engine_port_refuses_the_run(port, local):
    address = local.format(port)
    with pytest.raises(LabError) as caught:
        vllm_lab.check_one_engine(
            QUIET + _row(address, pid=777), set(), set(), vllm_lab.ENGINE_PORTS
        )
    assert str(caught.value) == f"one engine at a time: something listens on {address}"


def test_a_connection_on_an_engine_port_is_no_engine():
    table = QUIET + _row("127.0.0.1:50000", state="ESTABLISHED", remote="127.0.0.1:8790")
    table += _row("127.0.0.1:8791", state="TIME_WAIT", remote="127.0.0.1:50001", pid=0)
    vllm_lab.check_one_engine(table, {"python.exe"}, {"seamcheck-vllm"}, vllm_lab.ENGINE_PORTS)


@pytest.mark.parametrize("name", ["llama-server.exe", "ollama.exe"])
def test_another_engines_process_refuses_the_run(name):
    with pytest.raises(LabError, match=f"^one engine at a time: {name} runs$"):
        vllm_lab.check_one_engine(QUIET, {name, "python.exe"}, set(), vllm_lab.ENGINE_PORTS)


def test_docker_desktops_distro_refuses_the_run():
    with pytest.raises(LabError, match="^one engine at a time: the docker-desktop distro runs$"):
        vllm_lab.check_one_engine(QUIET, set(), {"docker-desktop"}, vllm_lab.ENGINE_PORTS)


def test_every_other_engine_found_is_named():
    table = QUIET + _row("127.0.0.1:11500", pid=777)
    with pytest.raises(LabError) as caught:
        vllm_lab.check_one_engine(table, {"ollama.exe"}, {"docker-desktop"}, vllm_lab.ENGINE_PORTS)
    assert str(caught.value) == (
        "one engine at a time: something listens on 127.0.0.1:11500; ollama.exe runs; the "
        "docker-desktop distro runs"
    )


def test_too_little_free_memory_on_windows_refuses_the_run():
    with pytest.raises(LabError, match="3.0 GiB of memory is free on Windows"):
        vllm_lab.check_free_memory(3 * GIB)
    vllm_lab.check_free_memory(int(3.5 * GIB))


# --- the Windows port check -----------------------------------------------------------------

FORWARDED = QUIET + _row("127.0.0.1:8791")


def test_the_relay_has_a_pid_no_process_of_a_run_could_have():
    # Its rows join the tables a whole run's watch reads, as _row's default PID.
    assert RELAY % 4 != 0
    assert _row("127.0.0.1:8791").split()[-1] == str(RELAY)


@pytest.mark.parametrize(
    "table, found",
    [
        (FORWARDED, []),
        (
            FORWARDED
            + _row("[::1]:8791")
            + _row("127.0.0.1:8791", state="ESTABLISHED", remote="127.0.0.1:50000")
            + _row("127.0.0.1:50000", state="ESTABLISHED", remote="127.0.0.1:8791"),
            [],
        ),
        (FORWARDED + _row("0.0.0.0:8791"), ["a socket on 0.0.0.0:8791, off loopback"]),
        (FORWARDED + _row("[::]:8791"), ["a socket on [::]:8791, off loopback"]),
        (
            FORWARDED + _row("10.0.0.5:8791", state="ESTABLISHED", remote="10.0.0.9:50000"),
            ["a socket on 10.0.0.5:8791, off loopback"],
        ),
        (
            FORWARDED + "  UDP    0.0.0.0:8791    *:*    4242\n",
            ["a socket on 0.0.0.0:8791, off loopback"],
        ),
        (QUIET, ["nothing listens on 127.0.0.1:8791"]),
        (QUIET + _row("[::1]:8791"), ["nothing listens on 127.0.0.1:8791"]),
    ],
    ids=[
        "forwarded",
        "loopback-only",
        "any-ipv4",
        "any-ipv6",
        "lan-connection",
        "udp",
        "not-forwarded",
        "ipv6-loopback-only",
    ],
)
def test_the_port_check_looks_at_every_socket_on_the_port(table, found):
    assert vllm_lab.port_check(table, 8791) == found


def test_the_port_check_runs_in_every_look_once_armed(monkeypatch):
    monkeypatch.setattr(hf_lab, "_netstat", lambda: FORWARDED + _row("0.0.0.0:8791"))
    watch = vllm_lab.RenderWatch(set, port=8791)
    watch.poll()
    watch.check()  # not armed: no process of the run holds a socket
    watch.armed = True
    watch.poll()
    watch.poll()
    assert (watch.polls, watch.port_polls) == (3, 2)
    assert watch.port_problems == ["a socket on 0.0.0.0:8791, off loopback"]
    with pytest.raises(NetworkError, match="a socket on 0.0.0.0:8791, off loopback"):
        watch.check()


def test_a_look_under_way_as_the_watch_is_armed_or_disarmed_skips_the_port(monkeypatch):
    watch = vllm_lab.RenderWatch(set, port=8791)

    def netstat():
        # The main thread arms the watch during the first look, whose table is from before
        # the port showed, and disarms it during the second, as the server stops.
        watch.armed = not watch.armed
        return QUIET

    monkeypatch.setattr(hf_lab, "_netstat", netstat)
    watch.poll()
    watch.poll()
    watch.check()
    assert (watch.polls, watch.port_polls) == (2, 0)


def test_a_look_goes_by_the_flag_its_own_thread_read(monkeypatch):
    watch = vllm_lab.RenderWatch(set, port=8791)
    tables = [QUIET, FORWARDED]

    def netstat():
        table = tables.pop(0)
        if table == QUIET:
            # While this look is under way, another thread arms the watch and looks itself, as
            # the main thread does at ready.
            watch.armed = True
            other = threading.Thread(target=watch.poll)
            other.start()
            other.join()
        return table

    monkeypatch.setattr(hf_lab, "_netstat", netstat)
    watch.poll()
    watch.check()
    assert (watch.polls, watch.port_polls) == (2, 1)


def test_a_netstat_that_fails_trips_the_port_check(monkeypatch):
    def failing():
        raise subprocess.CalledProcessError(1, "netstat")

    monkeypatch.setattr(hf_lab, "_netstat", failing)
    watch = vllm_lab.RenderWatch(set, port=8791)
    watch.armed = True
    watch.poll()
    with pytest.raises(NetworkError, match="the network watch could not look: CalledProcessError"):
        watch.check()
    with pytest.raises(NetworkError, match="netstat failed"):
        vllm_lab.wait_forwarded(8791, 60, _still_up)


def test_the_watch_stops_the_run_once_the_launcher_has():
    class Ended:
        def check(self):
            raise LabError("the launcher ended during the run (exit)")

    watch = vllm_lab.RenderWatch(set, port=8791)
    watch.launcher = Ended()
    with pytest.raises(LabError, match="ended during the run"):
        watch.check()


class Stopping:
    """Stands in for a LauncherClient whose server stopped by itself: its end line, `error` as
    check() raises it, comes once a run waits for it, or came before if `told`. With no error it
    never comes. `waits` keeps how long each wait would have been."""

    trouble = ()

    def __init__(self, error=None, *, told=False):
        self.ended, self.error, self.told, self.waits = self, error, told, []

    def wait(self, timeout):
        self.waits.append(timeout)

    def check(self):
        if (self.told or self.waits) and self.error is not None:
            raise self.error


def test_a_port_that_is_gone_waits_for_the_launcher_to_say_why(monkeypatch):
    watch = _watched(monkeypatch, QUIET)
    watch.launcher = Stopping(LabError("the render server exited with code 1"))
    with pytest.raises(LabError, match="the render server exited with code 1"):
        watch.check()
    # A launcher that has nothing to say leaves it to the port check.
    watch.launcher = Stopping()
    with pytest.raises(NetworkError, match="^nothing listens on 127.0.0.1:8791$"):
        watch.check()
    assert watch.launcher.waits == [vllm_lab.END_TIMEOUT]


def test_a_port_that_goes_while_the_run_checks_waits_for_the_launcher_too(monkeypatch):
    watch = _watched(monkeypatch, FORWARDED)

    class Closing(Stopping):
        def check(self):
            # The watch's thread sees the port gone while the run asks the launcher.
            monkeypatch.setattr(hf_lab, "_netstat", lambda: QUIET)
            watch.poll()
            super().check()

    watch.launcher = Closing(LabError("the render server exited with code 1"))
    watch.check()  # the port was there as the check began: the next one meets its loss
    assert watch.launcher.waits == []
    with pytest.raises(LabError, match="the render server exited with code 1"):
        watch.check()
    assert watch.launcher.waits == [vllm_lab.END_TIMEOUT]


def test_a_socket_off_loopback_seen_during_the_wait_comes_before_the_launchers_reason(monkeypatch):
    watch = _watched(monkeypatch, QUIET)

    class Exposing(Stopping):
        def wait(self, timeout):
            super().wait(timeout)
            monkeypatch.setattr(hf_lab, "_netstat", lambda: QUIET + _row("0.0.0.0:8791"))
            watch.poll()

    watch.launcher = Exposing(LabError("the render server exited with code 1"))
    both = "^nothing listens on 127.0.0.1:8791; a socket on 0.0.0.0:8791, off loopback$"
    with pytest.raises(NetworkError, match=both):
        watch.check()


def test_a_port_that_is_there_waits_for_nothing(monkeypatch):
    watch = _watched(monkeypatch, FORWARDED)
    watch.launcher = Stopping(LabError("the render server exited with code 1"))
    watch.check()
    assert watch.launcher.waits == []


@pytest.mark.parametrize("told", [False, True], ids=["launcher-silent", "launcher-ended"])
@pytest.mark.parametrize("table", [FORWARDED, QUIET], ids=["port-there", "port-gone"])
@pytest.mark.parametrize(
    "seen, problem",
    [
        (_row("0.0.0.0:8791"), "a socket on 0.0.0.0:8791, off loopback"),
        (
            _row("10.0.0.5:50000", 4343, state="ESTABLISHED", remote="192.0.2.7:443"),
            "process 4343 has a connection to 192.0.2.7:443",
        ),
    ],
    ids=["port", "helper"],
)
def test_a_socket_off_loopback_stops_the_run_at_once_whatever_the_launcher_says(
    monkeypatch, seen, problem, table, told
):
    # Before there is a record, what check() raises is what the command prints.
    watch = _watched(monkeypatch, table + seen, pids=(4343,))
    watch.launcher = Stopping(LabError("the render server exited with code 1"), told=told)
    with pytest.raises(NetworkError, match=problem):
        watch.check()
    assert watch.launcher.waits == []


# What vllm-lab says of a memory event below VM_FLOOR.
LOW_MEMORY = "the VM has 100 MiB available, below 512 MiB: the run stops"


def _memory(*readings):
    """The launcher's memory event for each of `readings`, in MiB."""
    return [{"event": "memory", "available": mib * 2**20} for mib in readings]


@pytest.mark.parametrize("table", [FORWARDED, QUIET], ids=["port-there", "port-gone"])
def test_a_socket_off_loopback_hides_no_trouble_the_launcher_reported(monkeypatch, table):
    # The run stops here: no later check comes to say it.
    exposed = [f"10.0.0.{host}:8791" for host in range(1, 7)]
    watch = _watched(monkeypatch, table + "".join(map(_row, exposed)))
    watch.launcher = Stopping()
    watch.launcher.trouble = [LOW_MEMORY, "the launcher sent a line that is not a JSON object"]
    with pytest.raises(NetworkError) as caught:
        watch.check()
    # The error names five of the problems, and all the trouble.
    problems = [f"a socket on {local}, off loopback" for local in exposed[:5]]
    assert str(caught.value) == "; ".join([*problems, *watch.launcher.trouble])


def _still_up():
    """The launcher's check() while its server runs."""


def test_the_server_counts_as_up_once_windows_shows_its_port_forwarded(monkeypatch):
    monkeypatch.setattr(hf_lab, "_netstat", lambda: FORWARDED)
    assert vllm_lab.wait_forwarded(8791, 60, _still_up) == FORWARDED
    monkeypatch.setattr(hf_lab, "_netstat", lambda: QUIET)
    with pytest.raises(NetworkError, match="WSL did not forward the server's port"):
        vllm_lab.wait_forwarded(8791, 0, _still_up)
    # A socket off loopback refuses the run at once, however long the wait.
    monkeypatch.setattr(hf_lab, "_netstat", lambda: QUIET + _row("0.0.0.0:8791"))
    with pytest.raises(NetworkError, match="at ready, a socket on port 8791 is off loopback"):
        vllm_lab.wait_forwarded(8791, 60, _still_up)


@pytest.mark.parametrize("timeout", [0, 60])
def test_a_server_that_stops_before_its_port_shows_says_why_at_once(monkeypatch, timeout):
    tables = iter([QUIET])
    monkeypatch.setattr(hf_lab, "_netstat", lambda: next(tables))

    def stopped():
        raise LabError("the render server exited with code 1")

    with pytest.raises(LabError, match="the render server exited with code 1"):
        vllm_lab.wait_forwarded(8791, timeout, stopped)


def test_the_port_counts_as_free_once_no_process_holds_it(monkeypatch):
    closing = QUIET + _row("127.0.0.1:8791", state="TIME_WAIT", remote="127.0.0.1:50000", pid=0)
    monkeypatch.setattr(hf_lab, "_netstat", lambda: closing)
    assert vllm_lab.wait_port_released(8791, 0)
    monkeypatch.setattr(hf_lab, "_netstat", lambda: FORWARDED)
    assert not vllm_lab.wait_port_released(8791, 0)


# --- refusals before the server starts ---------------------------------------------------------


def _snapshot_of(tmp_path, kind):
    """A snapshot vllm-lab refuses, of `kind`."""
    if kind == "tool-use":
        return FIXTURES / "named-templates"
    if kind == "no-config":
        return write_snapshot(tmp_path / "snapshot")
    if kind == "processor":
        snapshot = _snapshot(tmp_path)
        (snapshot / "processor_config.json").write_text("{}", encoding="utf-8")
        return snapshot
    configs = {
        "processor-class": {"processor_class": "ToyProcessor"},
        "sanitize-default": {"sanitize_control_tokens": True},
    }
    return _snapshot(tmp_path, configs[kind])


SNAPSHOT_REFUSALS = [
    ("tool-use", cli.TOOL_USE_REFUSAL),
    ("processor", cli.RENDER_PROCESSOR_REFUSAL),
    ("processor-class", cli.RENDER_PROCESSOR_REFUSAL),
    ("sanitize-default", cli.RENDER_DEFAULT_ON_REFUSAL),
    ("no-config", "the snapshot lacks config.json, which the render server loads"),
]


@pytest.mark.parametrize("kind, message", SNAPSHOT_REFUSALS, ids=[k for k, _ in SNAPSHOT_REFUSALS])
def test_a_snapshot_the_render_server_would_read_wrong_or_not_load_is_refused(
    tmp_path, kind, message
):
    snapshot = _snapshot_of(tmp_path, kind)
    with pytest.raises(LabError) as caught:
        vllm_lab.check_snapshot(read_hf_vocab(snapshot), snapshot)
    assert str(caught.value) == message


@pytest.mark.parametrize("name", hf_lab.PROCESSOR_FILES)
def test_every_processor_file_refuses_the_snapshot(tmp_path, name):
    snapshot = _snapshot(tmp_path)
    (snapshot / name).write_text("{}", encoding="utf-8")
    with pytest.raises(LabError, match=cli.RENDER_PROCESSOR_REFUSAL):
        vllm_lab.check_snapshot(read_hf_vocab(snapshot), snapshot)


def test_the_launcher_takes_the_snapshot_files_vllm_lab_sends():
    assert set(vllm_lab.SNAPSHOT_FILES) == launcher_fake.load_launcher().SNAPSHOT_FILES
    assert set(vllm_lab.REQUIRED_FILES) <= set(vllm_lab.SNAPSHOT_FILES)


def test_unknown_render_channels_are_refused():
    vllm_lab.check_channel_ids(None)
    vllm_lab.check_channel_ids(["chat.user", "v1.completions.prompt"])
    with pytest.raises(LabError, match=r"^unknown render channel\(s\): chat.nowhere, x$"):
        vllm_lab.check_channel_ids(["x", "chat.user", "chat.nowhere"])


def test_the_distros_lock_must_be_lab_jsons():
    vllm_lab.check_lock(FACTS, CONFIG)
    with pytest.raises(LabError, match="the distro's requirements.lock is not the one lab.json"):
        vllm_lab.check_lock({**FACTS, "lock_sha256": "5e" * 32}, CONFIG)
    with pytest.raises(LabError, match="requirements.lock"):
        vllm_lab.check_lock({**FACTS, "lock_sha256": None}, CONFIG)


def test_the_render_server_runs_on_the_cpu_with_vllms_own_entry_points():
    vllm_lab.check_device(FACTS)
    vllm_lab.check_device({**FACTS, "entry_points": {"vLLM": {"vllm.general_plugins": ["x"]}}})


@pytest.mark.parametrize(
    "changes, found",
    [
        ({"device": "cuda"}, "vLLM's platform is 'cuda'"),
        ({"device": None}, "vLLM's platform is None"),
        ({"torch_cuda": "12.8"}, "torch is built for CUDA 12.8"),
        ({"torch_hip": "6.4"}, "torch is built for ROCm 6.4"),
        ({"cuda_available": True}, "torch may see a CUDA device"),
        ({"xpu_available": None}, "torch may see an XPU device"),
        ({"zentorch": True}, "zentorch is importable"),
        (
            {"entry_points": {"toy-plugin": {"vllm.general_plugins": ["toy"]}}},
            "toy-plugin declare vllm.* entry points",
        ),
        ({"entry_points": None}, "the facts name no entry points"),
    ],
    ids=[
        "platform",
        "no-platform",
        "cuda-build",
        "rocm-build",
        "cuda-device",
        "xpu-device",
        "zentorch",
        "plugin",
        "no-entry-points",
    ],
)
def test_a_server_that_would_not_run_on_the_cpu_alone_is_refused(changes, found):
    with pytest.raises(LabError) as caught:
        vllm_lab.check_device({**FACTS, **changes})
    assert str(caught.value) == f"the render server would not run on the CPU alone: {found}"


HELPER_VERSIONS = {
    "python": "3.14.0",
    "transformers": hf_lab.VERIFIED_TRANSFORMERS,
    "tokenizers": "0.0.0",
    "jinja2": "0.0.0",
    "torch": "0.0.0",
    "huggingface_hub": "0.0.0",
}


def test_the_versions_of_both_sides_are_returned(capsys):
    server, helper = vllm_lab.check_versions(FACTS, {"versions": HELPER_VERSIONS})
    assert (server, helper) == (FACTS["versions"], HELPER_VERSIONS)
    assert capsys.readouterr().err == ""


# The CPU wheel's version as importlib.metadata reports it, and the release's.
@pytest.mark.parametrize("version", ["0.35.0+cpu", "0.35.0"])
def test_the_release_and_its_cpu_wheel_run_and_keep_their_whole_version(version):
    facts = {**FACTS, "versions": {**FACTS["versions"], "vllm": version}}
    server, _ = vllm_lab.check_versions(facts, {"versions": HELPER_VERSIONS})
    assert server["vllm"] == version


@pytest.mark.parametrize(
    "server, helper, message",
    [
        (
            {"vllm": "0.36.0"},
            {},
            "the distro has vllm 0.36.0; vllm-lab runs 0.35.0 or 0.35.0+cpu only: the release "
            "its tables were checked against, or its CPU wheel",
        ),
        ({"vllm": "0.35.0+cu128"}, {}, "the distro has vllm 0.35.0+cu128; vllm-lab runs"),
        ({"vllm": "0.35.1"}, {}, "the distro has vllm 0.35.1; vllm-lab runs"),
        ({"vllm": "0.35.0+cpu.dev1"}, {}, "the distro has vllm 0.35.0+cpu.dev1; vllm-lab runs"),
        ({"vllm": None}, {}, "the distro has vllm None"),
        ({}, {"transformers": "5.26.0"}, "the helper has transformers 5.26.0; vllm-lab runs it"),
        ({}, {"transformers": None}, "the helper has transformers None"),
        (
            {"transformers": "5.26.0"},
            {},
            "the server and the helper render with other libraries: transformers 5.26.0 in the "
            "distro, 5.25.1 in the helper",
        ),
        ({"tokenizers": "0.23.4"}, {}, "tokenizers 0.23.4 in the distro, 0.0.0 in the helper"),
        ({}, {"jinja2": "3.1.6"}, "jinja2 0.0.0 in the distro, 3.1.6 in the helper"),
        ({"jinja2": None}, {"jinja2": None}, "jinja2 None in the distro, None in the helper"),
    ],
    ids=[
        "vllm",
        "cuda-wheel",
        "next-release",
        "cpu-dev-build",
        "no-vllm",
        "helper-transformers",
        "no-helper-transformers",
        "server-transformers",
        "tokenizers",
        "jinja2",
        "no-jinja2",
    ],
)
def test_versions_vllm_lab_does_not_run_with_are_refused(capsys, server, helper, message):
    facts = {**FACTS, "versions": {**FACTS["versions"], **server}}
    hello = {"versions": {**HELPER_VERSIONS, **helper}}
    with pytest.raises(LabError) as caught:
        vllm_lab.check_versions(facts, hello)
    assert message in str(caught.value)
    # A refused transformers is said once, not also warned of.
    assert capsys.readouterr().err == ""


def test_facts_without_versions_are_refused():
    with pytest.raises(LabError, match="the facts script names no library versions"):
        vllm_lab.check_versions({**FACTS, "versions": None}, {"versions": HELPER_VERSIONS})


def test_the_copies_in_the_distro_must_be_the_snapshots():
    sent = {"config.json": b"{}", "tokenizer.json": b"[]"}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in sent.items()}
    assert vllm_lab.check_copies(sent, hashes) == hashes
    for answered, named in [
        ({**hashes, "config.json": "0" * 64}, "config.json"),
        ({"config.json": hashes["config.json"]}, "tokenizer.json"),
        ({**hashes, "vocab.json": "0" * 64}, "vocab.json"),
        (None, "config.json, tokenizer.json"),
    ]:
        with pytest.raises(LabError) as caught:
            vllm_lab.check_copies(sent, answered)
        assert str(caught.value) == f"the distro's copy of {named} is not the snapshot's"


def _format_log(name):
    return f"INFO Detected the chat template content format to be '{name}'. You can set it."


@pytest.mark.parametrize("mode", ["off", "request", "server"])
def test_a_content_format_must_be_logged_by_ready_in_every_mode(mode):
    with pytest.raises(LabError, match="no content format by ready: the replay check needs it"):
        vllm_lab.check_content_format(["INFO Started the render server"], mode)
    with pytest.raises(LabError, match="content format 'markdown', unknown to the replay check"):
        vllm_lab.check_content_format([_format_log("markdown")], mode)
    assert vllm_lab.check_content_format([_format_log("string")], mode) == "string"


def test_an_off_run_takes_the_string_format_only_and_the_others_record_theirs():
    with pytest.raises(LabError) as caught:
        vllm_lab.check_content_format([_format_log("openai")], "off")
    assert str(caught.value).endswith(cli.RENDER_FORMAT_REFUSAL)
    for mode in ("request", "server"):
        assert vllm_lab.check_content_format([_format_log("openai")], mode) == "openai"
    # The last line logged counts.
    lines = [_format_log("openai"), _format_log("string")]
    assert vllm_lab.detected_format(lines) == "string"


DATED = "{{ strftime_now('%d %B %Y') }}{% for m in messages %}{{ m.content }}{% endfor %}"


def _moment(hour, minute, offset_minutes=0):
    zone = datetime.timezone(datetime.timedelta(minutes=offset_minutes))
    return datetime.datetime(2026, 3, 10, hour, minute, tzinfo=zone)


def _server_facts(moment):
    utc = moment.astimezone(datetime.UTC)
    return {"date": utc.strftime("%d %B %Y"), "now": utc.isoformat(timespec="seconds")}


def test_a_template_without_the_date_needs_no_date_check():
    vllm_lab.check_date("{{ messages }}", {}, _moment(23, 59))
    vllm_lab.check_date(None, {}, _moment(23, 59))


def test_both_sides_render_one_date_far_from_midnight():
    now = _moment(12, 0, offset_minutes=60)
    vllm_lab.check_date(DATED, _server_facts(now), now)


@pytest.mark.parametrize(
    "now, facts, message",
    [
        (
            _moment(12, 0),
            {"date": "11 March 2026", "now": "2026-03-11T12:00:00+00:00"},
            "the server's date is '11 March 2026' and the helper's '10 March 2026'",
        ),
        (_moment(23, 50), None, "midnight is less than 30 minutes away on one side"),
        (_moment(0, 20), None, "midnight is less than 30 minutes away on one side"),
        # 00:50 for the helper and 00:10 for the server, on the same day.
        (_moment(0, 50, offset_minutes=40), None, "midnight is less than 30 minutes away"),
        (_moment(12, 0), {"date": "10 March 2026", "now": "noon"}, "time cannot be read"),
        (
            _moment(12, 0),
            {"date": "10 March 2026", "now": "2026-03-10T12:00:00"},
            "the facts script's time has no offset",
        ),
    ],
    ids=[
        "other-date",
        "before-midnight",
        "after-midnight",
        "near-midnight-for-the-server",
        "unreadable-time",
        "no-offset",
    ],
)
def test_a_date_the_two_sides_may_render_apart_is_refused(now, facts, message):
    with pytest.raises(LabError, match=message):
        vllm_lab.check_date(DATED, _server_facts(now) if facts is None else facts, now)


def test_the_servers_log_says_what_it_merged_and_converted():
    lines = [
        _format_log("string"),
        "WARNING The chat template requires system-first ordering, so inline system messages",
        "WARNING Chat template rejected the request: no",
        "INFO Chat template does not support the 'developer' message role. Converting.",
        "ERROR something else",
    ]
    assert vllm_lab.server_log_flags(lines) == {
        "merge_inline_system": True,
        "developer_converted": True,
    }
    assert vllm_lab.server_log_flags(lines[:1]) == {
        "merge_inline_system": False,
        "developer_converted": False,
    }
    # The lines the run expects are not flagged for triage.
    assert vllm_lab.flagged_lines(lines) == ["ERROR something else"]


def _access(client, request="GET /health", status="200 OK"):
    """An access line as uvicorn writes one by default."""
    return f'INFO:     {client} - "{request} HTTP/1.1" {status}'


# A run's requests as the render server logs them, each from 127.0.0.1.
FROM_LOOPBACK = [
    _access("127.0.0.1:40001"),
    _access("127.0.0.1:40002", "POST /v1/chat/completions/render", "404 Not Found"),
    _access("127.0.0.1:40003", "POST /tokenize"),
]
# The server's other lines, some naming another host: uvicorn's own, vLLM's, a traceback's.
NOT_ACCESS = [
    "INFO:     Started server process [7]",
    "INFO:     Waiting for application startup.",
    "INFO:     Application startup complete.",
    "INFO:     Uvicorn running on http://10.0.0.5:8791 (Press CTRL+C to quit)",
    "(APIServer pid=7) INFO 01-02 03:04:05 [api_server.py:1] Serving on http://10.0.0.5:8791",
    f"(APIServer pid=7) INFO 01-02 03:04:06 [launcher.py:2] {_access('10.0.0.5:40004')}",
    "(APIServer pid=7) ERROR 01-02 03:04:07 [serving.py:3] Error with model error=ErrorInfo()",
    "Traceback (most recent call last):",
    f'  File "{VENV}/lib/python3.12/site-packages/uvicorn/main.py", line 4, in run',
    f"RuntimeError: {_access('10.0.0.5:40005')}",
    "INFO:     Shutting down",
]
NO_ACCESS_LINE = "the render server's log holds no access line"


def test_an_access_log_whose_every_request_came_from_127_0_0_1_says_nothing_against_the_run():
    assert vllm_lab.access_problem([*NOT_ACCESS[:3], *FROM_LOOPBACK, *NOT_ACCESS[3:]]) is None


def test_a_log_without_an_access_line_counts_against_the_run():
    # The lines that name 10.0.0.5 are none of them an access line.
    assert vllm_lab.access_problem(NOT_ACCESS) == NO_ACCESS_LINE
    assert vllm_lab.access_problem([]) == NO_ACCESS_LINE


@pytest.mark.parametrize(
    "client",
    [
        "10.0.0.5:40009",
        "::1:40009",
        "0.0.0.0:40009",
        "localhost:40009",
        "127.0.0.2:40009",
        "::ffff:127.0.0.1:40009",
        "127.0.0.1",
        "",
        "127.0.0.1:0",
        "127.0.0.1:65536",
        "127.0.0.1:08791",
        "127.0.0.1:40009 10.0.0.5",
    ],
    ids=[
        "lan",
        "ipv6-loopback",
        "any-address",
        "localhost",
        "other-loopback",
        "ipv4-mapped",
        "no-port",
        "no-client",
        "port-0",
        "port-out-of-range",
        "leading-zero",
        "trailing-text",
    ],
)
def test_an_access_line_from_any_client_but_127_0_0_1_counts_against_the_run(client):
    lines = [*FROM_LOOPBACK, _access(client), *FROM_LOOPBACK]
    assert vllm_lab.access_problem(lines) == (
        "the render server's log holds 1 access line(s) from a client other than 127.0.0.1, "
        f"the first from {client!r}"
    )


@pytest.mark.parametrize(
    "line",
    [
        'INFO:     10.0.0.5:40010 - "get /x?a="b" HTTP/1.0" 599 ',
        'INFO:     10.0.0.5:40010 - "PRI * HTTP/2" 200 OK',
        'INFO:     10.0.0.5:40010 - "M-SEARCH /\xa0 HTTP/1.1" 405 Method Not Allowed',
        # uvicorn logs a WebSocket handshake by the same prefix, not by its access logger.
        'INFO:     10.0.0.5:40010 - "WebSocket /v1/realtime" [accepted]',
        'INFO:     10.0.0.5:40010 - "WebSocket /x?a=%22" 403',
    ],
    ids=[
        "lower-case-method-quote-in-query",
        "http-2",
        "odd-method-and-path",
        "websocket-accepted",
        "websocket-refused",
    ],
)
def test_an_odd_request_from_another_client_still_counts(line):
    problem = vllm_lab.access_problem([*FROM_LOOPBACK, line])
    assert problem is not None and problem.endswith("the first from '10.0.0.5:40010'")


def test_the_problem_counts_the_access_lines_from_other_clients_and_names_the_first():
    lines = [_access("::1:40011"), *FROM_LOOPBACK, _access("10.0.0.5:40012")]
    assert vllm_lab.access_problem(lines) == (
        "the render server's log holds 2 access line(s) from a client other than 127.0.0.1, "
        "the first from '::1:40011'"
    )


# --- the record ------------------------------------------------------------------------------

RUN = f"{RUN_ROOT}/20261216T000000Z-0a1b2c3d"


def test_placeholders_scrub_lab_jsons_values():
    roots = vllm_lab.distro_roots(CONFIG, RUN)
    args = [f"{VENV}/bin/vllm", "launch", "render", f"{RUN}/snapshot", "--port", "8791"]
    assert hf_lab.record_args(args, roots) == [
        "<server-venv>/bin/vllm",
        "launch",
        "render",
        "<server-snapshot>",
        "--port",
        "8791",
    ]
    record = {
        "message": f"cannot read {RUN}/snapshot/tokenizer.json",
        "boot": f"ran {BOOT} once",
        f"{RUN}/temp": [f"{VENV}/lib/libiomp5.so"],
    }
    assert hf_lab.scrub(record, roots) == {
        "message": "cannot read <server-snapshot>/tokenizer.json",
        "boot": "ran <boot> once",
        "<server-run>/temp": ["<server-venv>/lib/libiomp5.so"],
    }


def test_the_servers_environment_names_its_paths_by_placeholders():
    roots = vllm_lab.distro_roots(CONFIG, RUN)
    env = {
        "PATH": f"{VENV}/bin:/usr/bin:/bin",
        "HOME": f"{RUN}/home",
        "TZ": "UTC",
        "VLLM_PLUGINS": "",
        "LD_PRELOAD": f"{VENV}/lib/libiomp5.so",
    }
    assert vllm_lab.server_env_record(env, roots) == {
        "PATH": "<server-venv>/bin:<path>:<path>",
        "HOME": "<server-run>/home",
        "TZ": "UTC",
        "VLLM_PLUGINS": "",
        "LD_PRELOAD": "<server-venv>/lib/libiomp5.so",
    }


def _watched(monkeypatch, table, *, armed=True, pids=()):
    """A RenderWatch over the processes `pids` that looked twice at `table`."""
    monkeypatch.setattr(hf_lab, "_netstat", lambda: table)
    watch = vllm_lab.RenderWatch(lambda: set(pids), port=8791)
    watch.armed = armed
    watch.poll()
    watch.poll()
    return watch


END = {"event": "end", "why": "eof", "code": None, "polls": 5, "problems": [], "left": []}


def test_a_run_whose_three_sides_looked_and_found_nothing_carries_the_claim(monkeypatch):
    watch = _watched(monkeypatch, FORWARDED)
    watch.armed = False
    watch.poll()  # a look that makes no port check
    network, found = vllm_lab.network_block(watch, END)
    assert network == {
        "claim": hf_lab.NETWORK_CLAIM,
        "sides": {
            "server": {"polls": 5, "violations": 0},
            "helper": {"polls": 3, "violations": 0},
            "windows_port": {"polls": 2, "violations": 0},
        },
    }
    assert found == []


@pytest.mark.parametrize(
    "table, end, armed, sides, found",
    [
        (FORWARDED, None, True, {"server": 0}, ["the launcher sent no end line"]),
        (
            FORWARDED,
            {**END, "problems": [launcher_fake.NET_PROBLEM]},
            True,
            {"server": 1},
            [launcher_fake.NET_PROBLEM],
        ),
        (
            FORWARDED + _row("0.0.0.0:8791"),
            END,
            True,
            {"windows_port": 1},
            ["a socket on 0.0.0.0:8791, off loopback"],
        ),
        (QUIET, END, True, {"windows_port": 1}, ["nothing listens on 127.0.0.1:8791"]),
        (QUIET, None, True, {"windows_port": 1}, ["nothing listens on 127.0.0.1:8791"]),
        (FORWARDED, {**END, "polls": 0}, True, {}, []),
        (FORWARDED, END, False, {}, []),
    ],
    ids=[
        "no-end-line",
        "server-side",
        "windows-port",
        "port-gone",
        "port-gone-and-no-end-line",
        "server-never-looked",
        "port-unchecked",
    ],
)
def test_a_side_that_tripped_or_never_looked_trips_the_run(
    monkeypatch, table, end, armed, sides, found
):
    network, problems = vllm_lab.network_block(_watched(monkeypatch, table, armed=armed), end)
    assert network["claim"] == hf_lab.NETWORK_TRIPPED
    violations = {side: counts["violations"] for side, counts in network["sides"].items()}
    assert violations == {"server": 0, "helper": 0, "windows_port": 0, **sides}
    assert all(any(text in problem for problem in problems) for text in found)


def test_a_launcher_that_ended_by_itself_had_closed_the_port(monkeypatch):
    end = {**END, "why": "exit", "code": 1}
    network, problems = vllm_lab.network_block(_watched(monkeypatch, QUIET), end)
    assert (network["claim"], problems) == (hf_lab.NETWORK_CLAIM, [])
    # Whatever else the port check found still counts.
    table = QUIET + _row("0.0.0.0:8791")
    network, problems = vllm_lab.network_block(_watched(monkeypatch, table), end)
    assert (network["claim"], problems) == (
        hf_lab.NETWORK_TRIPPED,
        ["a socket on 0.0.0.0:8791, off loopback"],
    )


@pytest.mark.parametrize(
    "why, aborted",
    [
        ("eof", None),
        ("stop", None),
        ("exit", "the render server exited with code 3"),
        ("heartbeat", "the launcher lost vllm-lab's heartbeat and stopped the server"),
        ("signal", "the launcher ended during the run (signal)"),
        ("error", "the launcher ended during the run (error)"),
    ],
)
def test_a_record_says_that_the_launcher_ended_by_itself(
    tmp_path, monkeypatch, capsys, why, aborted
):
    # As late as after the last channel, where no check of the run can meet the end line.
    lab_run = _render_run(tmp_path, FakeWsl())
    assert lab_run.shut_down() == []
    lab_run.watch = _watched(monkeypatch, FORWARDED)
    lab_run.end = {**END, "why": why, "code": 3 if why == "exit" else None}
    lab_run.ready_log = [_access("127.0.0.1:50000")]
    out = tmp_path / "records" / "render.json"
    record = vllm_lab._finish(lab_run, {"run": {}, "engine": {}}, out, [])
    assert record["run"].get("aborted") == aborted
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("[-]")]
    assert lines == ([f"[-] {aborted}: the record is marked aborted"] if aborted else [])
    assert record["engine"]["network"]["claim"] == hf_lab.NETWORK_CLAIM
    assert json.loads(out.read_text(encoding="utf-8")) == record


def test_labfacts_go_beside_the_record_and_never_into_a_git_work_tree(tmp_path):
    _outside_git(tmp_path)
    out = tmp_path / "records" / "render.json"
    run_dir = tmp_path / "run"
    assert vllm_lab.labfacts_path(out, run_dir) == tmp_path / "records" / "render.labfacts.json"
    digest = vllm_lab.write_labfacts({"lab": LAB}, vllm_lab.labfacts_path(out, run_dir))
    written = (tmp_path / "records" / "render.labfacts.json").read_bytes()
    assert digest == hashlib.sha256(written).hexdigest()
    assert json.loads(written) == {"lab": LAB}
    inside = ROOT / "results" / "render.json"
    if not disclosure.inside_git_worktree(inside):
        pytest.skip("not a git checkout")
    assert vllm_lab.labfacts_path(inside, run_dir) == run_dir / vllm_lab.LABFACTS_NAME


# --- the launcher's channel --------------------------------------------------------------------


def _launched(tmp_path, *flags):
    """The fake launcher, started as vllm-lab starts wsl.exe but outside a job, and a client that
    sent it the launcher's source; and the port it serves on."""
    port = _free_port()
    source = vllm_lab.source_bytes(vllm_lab.launcher_path())
    digest = hashlib.sha256(source).hexdigest()
    args = [sys.executable, "-I", str(FAKE_LAUNCHER), "--port", str(port), *flags]
    log = tmp_path / vllm_lab.LAUNCHER_LOG_NAME
    with open(log, "wb") as err:
        proc = subprocess.Popen(  # noqa: S603 - this test's own Python and fake
            [*args, digest, str(len(source))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        )
    client = vllm_lab.LauncherClient(proc, log)
    client.begin(source)
    return client, port


def _check_error(client):
    """What client.check() raises, or None."""
    try:
        client.check()
    except LabError as err:
        return err
    return None


SANITIZED = {
    "model": "seamcheck",
    "messages": [{"role": "user", "content": "hi"}],
    "chat_template_kwargs": {"sanitize_control_tokens": True},
}


def test_the_launcher_client_speaks_the_launchers_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(vllm_lab, "PING_INTERVAL", 0.05)
    send, ops = vllm_lab.LauncherClient._send, []

    def kept(client, message):
        send(client, message)
        ops.append(message["op"])

    monkeypatch.setattr(vllm_lab.LauncherClient, "_send", kept)
    client, port = _launched(tmp_path, "--memory-interval", "0.05")
    try:
        hello = client.call("hello", 30, venv=VENV, run_root=RUN_ROOT, run_id="r1")
        assert hello["run"] == f"{RUN_ROOT}/r1"
        sent = {"config.json": b"{}"}
        files = {name: base64.b64encode(data).decode("ascii") for name, data in sent.items()}
        copied = client.call("files", 30, files=files)["sha256"]
        assert vllm_lab.check_copies(sent, copied) == {
            "config.json": hashlib.sha256(b"{}").hexdigest()
        }
        assert client.call("facts", 30)["facts"]["lock_sha256"] == launcher_fake.LOCK_SHA256
        ready = client.call("start", 30, mode="request", min_available=vllm_lab.VM_MIN_AVAILABLE)
        assert ready["listeners"] == [f"127.0.0.1:{port}"]
        assert ready["args"][:4] == [
            f"{VENV}/bin/vllm",
            "launch",
            "render",
            f"{RUN_ROOT}/r1/snapshot",
        ]
        assert vllm_lab.detected_format(ready["log"]) == "string"
        # A request the template rejects makes the server log a line, which comes as an event.
        with pytest.raises(ServerError):
            Client(f"http://127.0.0.1:{port}").post(RENDER_PATHS[CHAT], SANITIZED)
        _until(lambda: client.seen()[0] and client.seen()[1]["events"] > 1)
        _until(lambda: "ping" in ops)
        client.check()
    finally:
        end = client.close()
    assert (end["why"], end["problems"], end["left"]) == ("eof", [], [])
    lines, memory = client.seen()
    assert lines[0].startswith("WARNING Chat template rejected the request: ")
    assert (memory["lowest_available"], memory["peak_processes"]) == (4 * GIB, 1)
    with pytest.raises(LabError, match=r"the launcher ended during the run \(eof\)"):
        client.check()
    said = (tmp_path / vllm_lab.LAUNCHER_LOG_NAME).read_text(encoding="utf-8").splitlines()
    assert said[:2] == [launcher_fake.SERVING, launcher_fake.STOPPED]
    assert said[-1].startswith("pings: ") and int(said[-1].split()[1]) > 0


@pytest.mark.parametrize(
    "kind, error, message",
    [
        ("net", NetworkError, "the launcher's watch tripped in the distro: process 4243 has"),
        ("exit", LabError, "the render server exited with code 1"),
        ("heartbeat", LabError, "the launcher lost vllm-lab's heartbeat and stopped the server"),
        ("memory", LabError, LOW_MEMORY),
    ],
    ids=["net", "exit", "heartbeat", "memory"],
)
def test_what_the_launcher_reports_mid_run_stops_the_run(tmp_path, kind, error, message):
    client, port = _launched(tmp_path, "--inject", kind)
    try:
        client.call("hello", 30, venv=VENV, run_root=RUN_ROOT, run_id="r1")
        client.call("start", 30, mode="off", min_available=0)
        body = {"model": "seamcheck", "prompt": "hi"}
        Client(f"http://127.0.0.1:{port}").post(RENDER_PATHS[OAI_COMPLETIONS], body)
        _until(lambda: _check_error(client) is not None)
        caught = _check_error(client)
        assert type(caught) is error and str(caught).startswith(message)
    finally:
        end = client.close()
    assert end["why"] == ("eof" if kind == "memory" else kind)


# What vllm-lab says of a launcher the boot script refused: the call that met the closed
# channel, then the boot script's last line.
REFUSED_BOOT = f"its channel closed: {launcher_fake.BOOT_REFUSAL}"


def test_a_launcher_the_boot_script_refused_says_why(tmp_path):
    client, _ = _launched(tmp_path, "--refuse-boot")
    try:
        # The request meets a closed pipe or the end of the channel, as the boot script's exit
        # and the request race.
        with pytest.raises(LabError) as caught:
            client.call("hello", 30, venv=VENV, run_root=RUN_ROOT, run_id="r1")
        assert str(caught.value).endswith(REFUSED_BOOT)
        # Every later call ends at once, and the run stops at its next check.
        with pytest.raises(LabError) as caught:
            client.call("facts", 30)
        assert str(caught.value).endswith(REFUSED_BOOT)
        _until(client.ended.is_set)
        with pytest.raises(LabError) as caught:
            client.check()
        assert str(caught.value) == f"the launcher's channel closed during the run: {REFUSED_BOOT}"
    finally:
        assert client.close() is None


# A launcher that reads one byte of source, writes the lines its arguments give, and waits for
# the end of its stdin.
SCRIPTED = (
    "import sys\n"
    "sys.stdin.buffer.read(1)\n"
    "for line in sys.argv[1:]:\n"
    "    sys.stdout.write(line + '\\n')\n"
    "    sys.stdout.flush()\n"
    "sys.stdin.buffer.read()\n"
)
# One that reads nothing, as a wsl.exe that hangs.
DEAF = "import time\ntime.sleep(600)\n"


def _scripted(tmp_path, *lines, script=SCRIPTED):
    log = tmp_path / vllm_lab.LAUNCHER_LOG_NAME
    with open(log, "wb") as err:
        proc = subprocess.Popen(  # noqa: S603 - this test's own Python and script
            [sys.executable, "-I", "-c", script, *lines],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        )
    client = vllm_lab.LauncherClient(proc, log)
    client.begin(b"x")
    return client


@pytest.mark.parametrize(
    "line, message",
    [
        ('{"id": 2, "ok": {}}', "the launcher answered another request than hello"),
        (
            '{"id": null, "error": "a request must be a JSON object"}',
            "the launcher answered another request than hello: a request must be a JSON object",
        ),
        (
            '{"id": 1, "error": "bad hello request: venv"}',
            "the launcher refused hello: bad hello request: venv",
        ),
        ('{"id": 1, "ok": []}', "the launcher's answer to hello is not an object"),
    ],
    ids=["another-id", "unreadable-request", "refused", "not-an-object"],
)
def test_an_answer_outside_the_protocol_stops_the_call(tmp_path, line, message):
    client = _scripted(tmp_path, line)
    try:
        with pytest.raises(LabError) as caught:
            client.call("hello", 30)
        assert str(caught.value) == message
    finally:
        client.close()


@pytest.mark.parametrize(
    "line, message",
    [
        ("not json", "the launcher's channel carried a line that is not JSON"),
        ("[1, 2]", "the launcher sent a line that is not a JSON object"),
        ('{"event": "surprise"}', "the launcher sent an event vllm-lab does not know: 'surprise'"),
        (
            '{"event": "memory", "available": null}',
            "the VM's available memory could not be read: the run stops",
        ),
    ],
    ids=["not-json", "not-an-object", "unknown-event", "memory-unread"],
)
def test_trouble_on_the_launchers_channel_stops_the_run(tmp_path, line, message):
    client = _scripted(tmp_path, line)
    try:
        _until(lambda: _check_error(client) is not None)
        assert str(_check_error(client)) == message
    finally:
        client.close()


@pytest.mark.parametrize(
    "readings",
    [(100, 97, 103), (4096, 100, 97, 103)],
    ids=["low-from-the-start", "low-later"],
)
def test_too_little_memory_in_the_vm_is_said_once(tmp_path, readings):
    client = _scripted(tmp_path, *map(json.dumps, _memory(*readings)))
    try:
        _until(lambda: client.seen()[1]["events"] == len(readings))
        assert client.trouble == [LOW_MEMORY]
        assert client.seen()[1]["lowest_available"] == 97 * 2**20
    finally:
        client.close()


def test_an_end_line_that_comes_while_the_run_checks_still_says_why(tmp_path, monkeypatch):
    client = _scripted(tmp_path)
    is_set = client.ended.is_set

    def meanwhile():
        client._take({"event": "end", "why": "net", "problems": [launcher_fake.NET_PROBLEM]})
        return is_set()

    monkeypatch.setattr(client.ended, "is_set", meanwhile)
    try:
        with pytest.raises(NetworkError, match="the launcher's watch tripped in the distro"):
            client.check()
    finally:
        client.close()


def test_a_launcher_that_does_not_answer_is_timed_out(tmp_path):
    client = _scripted(tmp_path)
    try:
        with pytest.raises(TimeoutError, match="the launcher did not answer facts in 0 s"):
            client.call("facts", 0.2)
    finally:
        assert client.close() is None


def test_closing_the_channel_waits_for_no_write_that_never_ends(tmp_path, monkeypatch):
    monkeypatch.setattr(vllm_lab, "PING_INTERVAL", 600)
    client = _scripted(tmp_path, script=DEAF)

    def ping():
        # More than a pipe holds: the one write waits for a reader.
        with contextlib.suppress(OSError):
            client._send({"op": "ping", "fill": "x" * 2**20})

    closer = threading.Thread(target=client.close, args=(0.2,), daemon=True)
    try:
        threading.Thread(target=ping, daemon=True).start()
        _until(client._send_lock.locked)
        closer.start()
        closer.join(30)
        assert not closer.is_alive()
    finally:
        client.proc.kill()
        client.close()


def test_a_refused_run_says_all_its_launcher_sent_without_an_end_line(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_lab, "_netstat", lambda: QUIET)
    lab_run = _render_run(tmp_path, FakeWsl())
    lab_run.launcher = _scripted(tmp_path, "not json", "[1, 2]")
    lab_run.ready_log = [_access("10.0.0.5:40010")]
    assert lab_run.shut_down() == ["the launcher sent no end line"]
    assert lab_run.problems_found() == [
        "the launcher's channel carried a line that is not JSON",
        "the launcher sent a line that is not a JSON object",
        vllm_lab.access_problem(lab_run.ready_log),
    ]


# --- runs refused before the launcher starts ---------------------------------------------------


def _refused(
    tmp_path,
    monkeypatch,
    *,
    snapshot=None,
    lab_file=None,
    wsl=None,
    netstat=QUIET,
    processes=(),
    free=8 * GIB,
    mode="off",
    channels=None,
    port=vllm_lab.PORT,
    launch=NEVER,
):
    """A run refused before its launcher starts: what it raised. Nothing is written. The OS
    check passes everywhere, and wsl.exe, netstat, the process list and free memory are
    fakes."""
    _outside_git(tmp_path)
    monkeypatch.setattr(vllm_lab, "check_os", lambda: None)
    monkeypatch.setattr(hf_lab, "_netstat", lambda: netstat)
    monkeypatch.setattr(vllm_lab, "process_names", lambda: set(processes))
    monkeypatch.setattr(hf_lab, "free_memory_bytes", lambda: free)
    with pytest.raises((LabError, ValueError)) as caught:
        vllm_lab.run(
            _snapshot(tmp_path) if snapshot is None else snapshot,
            tmp_path / "venv",
            _lab_file(tmp_path) if lab_file is None else lab_file,
            REPO,
            REVISION,
            mode,
            tmp_path / "records" / "render.json",
            channels=channels,
            work=tmp_path / "run",
            python=PYTHON,
            launch=launch,
            wsl=FakeWsl() if wsl is None else wsl,
            port=port,
        )
    assert not (tmp_path / "records").exists()
    return caught.value


def test_a_mode_the_render_server_does_not_run_in_is_refused_first(tmp_path, monkeypatch):
    wsl = FakeWsl()
    error = _refused(tmp_path, monkeypatch, mode="on", wsl=wsl)
    assert str(error) == "the render server runs in mode off, request or server, not 'on'"
    assert wsl.calls == [] and not (tmp_path / "run").exists()


def test_a_port_out_of_range_is_refused(tmp_path, monkeypatch):
    error = _refused(tmp_path, monkeypatch, port=65536)
    assert (type(error), str(error)) == (ValueError, "port 65536 is out of range")


def test_another_distro_is_refused_before_any_wsl_exe_call(tmp_path, monkeypatch):
    wsl = FakeWsl()
    lab_file = _lab_file(tmp_path, distro="Toy-Distro")
    error = _refused(tmp_path, monkeypatch, lab_file=lab_file, wsl=wsl)
    assert "lab.json names the distro 'Toy-Distro'" in str(error)
    assert wsl.calls == [] and not (tmp_path / "run").exists()


def test_a_run_without_lab_json_is_refused(tmp_path, monkeypatch):
    error = _refused(tmp_path, monkeypatch, lab_file=tmp_path / "nowhere.json")
    assert str(error).startswith("lab.json is not there")


@pytest.mark.parametrize("kind, message", SNAPSHOT_REFUSALS, ids=[k for k, _ in SNAPSHOT_REFUSALS])
def test_a_snapshot_is_refused_before_any_wsl_exe_call(tmp_path, monkeypatch, kind, message):
    wsl = FakeWsl()
    error = _refused(tmp_path, monkeypatch, snapshot=_snapshot_of(tmp_path, kind), wsl=wsl)
    assert str(error) == message
    assert wsl.calls == [] and not (tmp_path / "run").exists()


def test_unknown_channels_are_refused_before_any_wsl_exe_call(tmp_path, monkeypatch):
    wsl = FakeWsl()
    error = _refused(tmp_path, monkeypatch, channels=["chat.nowhere"], wsl=wsl)
    assert str(error) == "unknown render channel(s): chat.nowhere"
    assert wsl.calls == []


def _listening(address):
    return {"netstat": QUIET + _row(address, pid=777)}


@pytest.mark.parametrize(
    "options, distros, found",
    [
        (_listening("127.0.0.1:8790"), "", "something listens on 127.0.0.1:8790"),
        (_listening("127.0.0.1:8791"), "", "something listens on 127.0.0.1:8791"),
        (_listening("[::]:9931"), "", "something listens on [::]:9931"),
        (_listening("0.0.0.0:11500"), "", "something listens on 0.0.0.0:11500"),
        (
            {**_listening("127.0.0.1:8792"), "port": 8792},
            "",
            "something listens on 127.0.0.1:8792",
        ),
        ({"processes": ("llama-server.exe",)}, "", "llama-server.exe runs"),
        ({"processes": ("ollama.exe",)}, "", "ollama.exe runs"),
        ({}, "seamcheck-vllm\r\nDocker-Desktop\r\n", "the docker-desktop distro runs"),
    ],
    ids=[
        "transformers-lab-port",
        "this-labs-port",
        "llama-cpp-lab-port",
        "ollama-lab-port",
        "the-runs-own-port",
        "llama-server",
        "ollama",
        "docker-desktop",
    ],
)
def test_another_engine_refuses_the_run_before_the_distro_is_touched(
    tmp_path, monkeypatch, options, distros, found
):
    wsl = FakeWsl({LIST: WslAnswer(0, distros)})
    error = _refused(tmp_path, monkeypatch, wsl=wsl, **options)
    assert str(error) == f"one engine at a time: {found}"
    assert wsl.calls == [LIST] and not (tmp_path / "run").exists()


def test_a_failed_list_of_running_distros_refuses_the_run(tmp_path, monkeypatch):
    wsl = FakeWsl({LIST: WslAnswer(1, "")})
    error = _refused(tmp_path, monkeypatch, wsl=wsl)
    assert "which distros run is unknown, so the one-engine check fails" in str(error)


def test_too_little_free_memory_refuses_the_run_before_the_distro_is_touched(tmp_path, monkeypatch):
    wsl = FakeWsl()
    error = _refused(tmp_path, monkeypatch, free=3 * GIB, wsl=wsl)
    assert str(error) == (
        "3.0 GiB of memory is free on Windows; vllm-lab starts with 3.5 GiB free only"
    )
    assert wsl.calls == [LIST]


def test_a_distro_without_the_marker_is_neither_terminated_nor_used(tmp_path, monkeypatch):
    wsl = FakeWsl({MARKER: WslAnswer(1, "")})
    error = _refused(tmp_path, monkeypatch, wsl=wsl)
    assert "has no /etc/seamcheck-lab" in str(error)
    assert wsl.calls == [LIST, MARKER]


@pytest.mark.parametrize(
    "changes, failing",
    [
        ({BOOT_HASH: WslAnswer(0, f"{'0' * 64}  {BOOT}\n")}, BOOT_HASH),
        ({READ_WSL_CONF: WslAnswer(0, WSL_CONF.replace("= probe", "= root"))}, READ_WSL_CONF),
        ({DRIVES: WslAnswer(0, "")}, DRIVES),
        ({INTEROP_RUN: WslAnswer(7, "")}, INTEROP_RUN),
        ({READ_NSSWITCH: WslAnswer(0, "hosts: dns files\n")}, READ_NSSWITCH),
    ],
    ids=["boot-script", "wsl-conf", "drives", "interop", "dns"],
)
def test_a_distro_not_isolated_is_refused_and_terminated_again(
    tmp_path, monkeypatch, capsys, changes, failing
):
    wsl = FakeWsl(changes)
    _refused(tmp_path, monkeypatch, wsl=wsl)
    checked = DISTRO_CHECKS[: DISTRO_CHECKS.index(failing) + 1]
    assert wsl.calls == [LIST, MARKER, TERMINATE, *checked, TERMINATE]
    # No launcher started, so there is nothing to say of its end.
    assert "[-]" not in capsys.readouterr().err


def test_a_refused_run_says_what_its_shut_down_could_not_do(tmp_path, monkeypatch, capsys):
    class Stuck(FakeWsl):
        """The distro is terminated before the run, and not after it."""

        def __call__(self, args):
            answer = super().__call__(args)
            return WslAnswer(1, "") if self.calls.count(TERMINATE) == 2 else answer

    error = _refused(tmp_path, monkeypatch, wsl=Stuck({DRIVES: WslAnswer(0, "")}))
    said = "`wsl.exe --terminate seamcheck-vllm` exited with code 1"
    assert said not in str(error)
    assert f"[-] {said}\n" in capsys.readouterr().err


def test_an_interrupted_run_terminates_the_distro_too(tmp_path, monkeypatch):
    def interrupted(*args):
        raise KeyboardInterrupt

    wsl = FakeWsl()
    monkeypatch.setattr(vllm_lab, "check_distro", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _refused(tmp_path, monkeypatch, wsl=wsl)
    assert wsl.calls == [LIST, MARKER, TERMINATE, TERMINATE]


def test_the_launcher_starts_through_wsl_exe_as_lab_json_says(tmp_path, monkeypatch):
    seen = {}

    def probe(self, **options):
        seen.update(options)
        raise LabError("stopped before the launcher")

    monkeypatch.setattr(vllm_lab._RenderRun, "probe", probe)
    error = _refused(tmp_path, monkeypatch, launch=None)
    assert str(error) == "stopped before the launcher"
    python = ["/usr/bin/python3", "-I", "-S", BOOT]
    assert seen["launch"] == [vllm_lab.wsl_exe(), *IN_DISTRO, *python]


# --- whole runs -----------------------------------------------------------------------------

# The fake helper with a transformers version of its own; the fake's hello names 0.0.0.
HELPER_SCRIPT = """
import sys

sys.path[:0] = {paths!r}
import _fake_hf_helper as fake

hello = fake.FakeHelper.hello


def versioned(self, request):
    answer = hello(self, request)
    answer["versions"]["transformers"] = {version!r}
    return answer


fake.FakeHelper.hello = versioned
sys.exit(fake.main())
"""


def _helper(tmp_path, version):
    path = tmp_path / "fake_helper.py"
    path.write_text(HELPER_SCRIPT.format(paths=[str(TESTS)], version=version), encoding="utf-8")
    return path


def _netstat(run_dir, port, watches, *, rows="", forwarded=True):
    """netstat as Windows shows a vllm-lab run: another process's listener and each started
    watch's own; while the fake launcher serves, 127.0.0.1:port as WSL forwards it (unless not
    `forwarded`), held by RELAY, and `rows`; once the fake said EXPOSED, 0.0.0.0:port too."""
    log = run_dir / vllm_lab.LAUNCHER_LOG_NAME

    def netstat():
        quiet = QUIET + _own_lines(watches)
        try:
            said = log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return quiet  # the launcher has not started
        if launcher_fake.SERVING not in said or launcher_fake.STOPPED in said:
            return quiet
        table = quiet + (_row(f"127.0.0.1:{port}") if forwarded else "") + rows
        if launcher_fake.EXPOSED in said:
            table += _row(f"0.0.0.0:{port}")
        return table

    return netstat


def _render(
    tmp_path,
    monkeypatch,
    *,
    mode="off",
    channels=RENDER_RUN,
    flags=(),
    lab=None,
    wsl=None,
    helper_args=(),
    version=hf_lab.VERIFIED_TRANSFORMERS,
    rows="",
    forwarded=True,
    lock=None,
):
    """A vllm-lab run over the fake launcher and the fake helper, every look at Windows
    injected: its record, and the port the fake served on. `lab` changes lab.json, `rows`
    (formatted with the port) joins netstat's table while the fake serves."""
    _outside_git(tmp_path)
    port = _free_port()
    watches = _started_watches(monkeypatch)
    netstat = _netstat(
        tmp_path / "run", port, watches, rows=rows.format(port=port), forwarded=forwarded
    )
    monkeypatch.setattr(hf_lab, "_netstat", netstat)
    monkeypatch.setattr(hf_lab, "free_memory_bytes", lambda: 8 * GIB)
    monkeypatch.setattr(vllm_lab, "process_names", lambda: set())
    record = vllm_lab.run(
        _snapshot(tmp_path),
        tmp_path / "venv",
        _lab_file(tmp_path, **(lab or {})),
        REPO,
        REVISION,
        mode,
        tmp_path / "records" / "render.json",
        channels=list(channels),
        lock=lock,
        work=tmp_path / "run",
        python=PYTHON,
        helper=_helper(tmp_path, version),
        helper_args=helper_args,
        launch=[sys.executable, "-I", str(FAKE_LAUNCHER), "--port", str(port), *flags],
        wsl=FakeWsl() if wsl is None else wsl,
        port=port,
    )
    return record, port


ENGINE_KEYS = {
    "name",
    "started_by",
    "version",
    "libraries",
    "helper_libraries",
    "device",
    "weights_loaded",
    "runtime",
    "transport",
    "isolation",
    "args",
    "helper_args",
    "env",
    "wrapper_sha256",
    "boot_sha256",
    "facts_sha256",
    "helper_sha256",
    "lock_sha256",
    "helper_lock_sha256",
    "snapshot_sha256",
    "content_format",
    "server_log",
    "start_checks",
    "network",
    "mode",
    "tokenizer_class",
    "chat_template_sha256",
    "chat_template_is_models",
    "prompt_ids",
    "sanitizer",
    "labfacts_sha256",
}


@WINDOWS_ONLY
def test_an_off_run_makes_a_complete_record_and_stops_everything(tmp_path, monkeypatch):
    held = _held(monkeypatch)
    wsl = FakeWsl()
    lock = tmp_path / "requirements.lock"
    lock.write_bytes(b"pins\n")
    record, port = _render(tmp_path, monkeypatch, wsl=wsl, lock=lock)
    # wsl.exe ran in the run's job, before the helper.
    assert held == ["wsl.exe for the launcher", "the helper"]
    assert wsl.calls == [LIST, MARKER, TERMINATE, *DISTRO_CHECKS, TERMINATE]
    assert not lab.port_in_use(port)
    check_no_local_detail(record)
    check_sane(record)
    assert check_prompt_ids(record) > 0
    check_negative_control(record)
    assert disclosure.publish_refusal(record) is None
    assert record["run"]["base_url"] == f"http://127.0.0.1:{port}"
    engine = record["engine"]
    assert set(engine) == ENGINE_KEYS
    assert (engine["name"], engine["started_by"], engine["version"], engine["mode"]) == (
        "vllm-render",
        "seamcheck vllm-lab",
        "0.35.0+cpu",
        "sanitizer:off",
    )
    assert (engine["libraries"], engine["helper_libraries"]["transformers"]) == (
        FACTS["versions"],
        hf_lab.VERIFIED_TRANSFORMERS,
    )
    assert (engine["device"], engine["weights_loaded"], engine["content_format"]) == (
        "cpu",
        False,
        "string",
    )
    assert (engine["runtime"], engine["transport"]) == (
        "linux, WSL2 distro",
        "wsl-localhost-forwarding",
    )
    assert engine["isolation"] == {
        "windows_drives": False,
        "interop": False,
        "gpu_libraries": False,
    }
    assert engine["args"] == [
        "<server-venv>/bin/vllm",
        "launch",
        "render",
        "<server-snapshot>",
        "--host",
        "127.0.0.1",
        "--port",
        "8791",
        "--served-model-name",
        "seamcheck",
    ]
    assert engine["helper_args"] == ["<python>", "-I", "<helper>", "--snapshot", "<snapshot>"]
    env = engine["env"]
    assert (env["PATH"], env["HOME"], env["TZ"]) == (
        "<server-venv>/bin:<path>:<path>",
        "<server-run>/home",
        "UTC",
    )
    assert engine["wrapper_sha256"] == hf_lab.text_sha256(vllm_lab.launcher_path())
    assert engine["facts_sha256"] == hf_lab.text_sha256(vllm_lab.facts_path())
    assert engine["helper_sha256"] == hf_lab.text_sha256(tmp_path / "fake_helper.py")
    assert (engine["boot_sha256"], engine["lock_sha256"]) == (
        vllm_lab.BOOT_SHA256,
        launcher_fake.LOCK_SHA256,
    )
    assert engine["helper_lock_sha256"] == hashlib.sha256(b"pins\n").hexdigest()
    snapshot = tmp_path / "snapshot"
    assert engine["snapshot_sha256"] == {
        name: hashlib.sha256((snapshot / name).read_bytes()).hexdigest()
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json")
    }
    assert engine["server_log"] == {"merge_inline_system": False, "developer_converted": False}
    assert engine["start_checks"] == {
        "served_models": ["seamcheck"],
        "other_model_status": 404,
        "special_tokens_added": False,
        "tokenizer": "agree",
        "tokenizer_skipped": [],
    }
    network = engine["network"]
    assert network["claim"] == hf_lab.NETWORK_CLAIM
    assert all(side["polls"] > 0 and side["violations"] == 0 for side in network["sides"].values())
    endpoints = {channel["endpoint"] for channel in record["channels"]}
    assert engine["prompt_ids"] == {
        "source": FROM_RENDER,
        "cross_check": {endpoint: ["replay"] for endpoint in endpoints},
        "count": None,
    }
    # lab.json's paths and the distro's own facts stay in labfacts.json.
    text = json.dumps(record)
    assert not [value for value in LAB.values() if value.startswith("/") and value in text]
    assert FACTS["kernel"] not in text and "avx512f" not in text
    kept = tmp_path / "records" / "render.labfacts.json"
    assert engine["labfacts_sha256"] == hashlib.sha256(kept.read_bytes()).hexdigest()
    facts = json.loads(kept.read_text(encoding="utf-8"))
    assert set(facts) == {
        "lab",
        "wsl_conf",
        "hello",
        "distro",
        "date",
        "facts_log",
        "server",
        "netstat_at_ready",
        "memory",
        "end",
        "server_log",
        "flagged",
        "preconditions",
        "limits",
    }
    assert (facts["lab"], facts["wsl_conf"]) == (LAB, WSL_CONF)
    assert facts["hello"]["run"].startswith(f"{RUN_ROOT}/")
    assert facts["distro"] == {key: FACTS[key] for key in vllm_lab.LAB_ONLY_FACTS}
    assert facts["server"] == {"pid": launcher_fake.PID, "listeners": [f"127.0.0.1:{port}"]}
    assert facts["netstat_at_ready"] == [f"TCP 127.0.0.1:{port} 0.0.0.0:0 LISTENING {RELAY}"]
    assert (facts["end"]["why"], facts["flagged"]) == ("eof", [])
    assert vllm_lab.detected_format(facts["server_log"]) == "string"
    assert facts["preconditions"] == list(vllm_lab.PRECONDITIONS)
    assert facts["limits"] == [vllm_lab.SHARED_NAMESPACE]


@WINDOWS_ONLY
@pytest.mark.parametrize(
    "facts, libraries",
    [
        ({"dxg": True}, False),
        ({"dxg": True, "wsl_lib": []}, False),
        ({"wsl_lib": ["libdxcore.so"]}, True),
    ],
    ids=["device-node-only", "empty-library-folder", "libraries"],
)
def test_gpu_libraries_are_wsls_libraries_in_the_distro_never_its_device_node(
    tmp_path, monkeypatch, facts, libraries
):
    # WSL keeps /dev/dxg even with [gpu] enabled=false; the off run above has neither.
    record, _ = _render(tmp_path, monkeypatch, flags=("--facts", json.dumps(facts)))
    assert record["engine"]["isolation"]["gpu_libraries"] is libraries
    assert "aborted" not in record["run"]


@WINDOWS_ONLY
@pytest.mark.parametrize("mode", ["request", "server"])
def test_a_request_or_server_run_ends_before_channel_1_as_the_sanitizer_is_refused(
    tmp_path, monkeypatch, mode
):
    record, _ = _render(tmp_path, monkeypatch, mode=mode)
    assert record["run"]["aborted"] == "SanitizerRefusedError before channel 1 of 4"
    check_no_local_detail(record)
    engine = record["engine"]
    assert engine["mode"] == f"sanitizer:{mode}"
    sanitizer = engine["sanitizer"]
    assert (sanitizer["requested"], sanitizer["switch"], sanitizer["refused"]) == (
        True,
        cli.RENDER_SWITCH[mode],
        True,
    )
    kwargs = ["--default-chat-template-kwargs", '{"sanitize_control_tokens": true}']
    assert (engine["args"][-2:] == kwargs) is (mode == "server")
    assert engine["network"]["claim"] == hf_lab.NETWORK_CLAIM


@WINDOWS_ONLY
def test_a_request_run_records_the_content_format_the_server_detected(tmp_path, monkeypatch):
    flags = ("--render", json.dumps({"content_format": "openai"}))
    record, _ = _render(tmp_path, monkeypatch, mode="request", flags=flags)
    assert record["engine"]["content_format"] == "openai"
    assert record["run"]["aborted"] == "SanitizerRefusedError before channel 1 of 4"


# What a record says of a launcher that ended by itself, for --inject's exit, crash and
# heartbeat.
EXITED = "the render server exited with code 1"
UNHEARD = "the launcher lost vllm-lab's heartbeat and stopped the server"


@WINDOWS_ONLY
@pytest.mark.parametrize(
    "kind, aborted, claim",
    [
        ("net", f"NetworkError in channel 1 of 4; {vllm_lab.TRIPPED}", hf_lab.NETWORK_TRIPPED),
        ("exit", f"LabError in channel 1 of 4; {EXITED}", hf_lab.NETWORK_CLAIM),
        ("crash", f"RenderError in channel 1 of 4; {EXITED}", hf_lab.NETWORK_CLAIM),
        ("heartbeat", f"LabError in channel 1 of 4; {UNHEARD}", hf_lab.NETWORK_CLAIM),
        ("memory", "LabError in channel 1 of 4", hf_lab.NETWORK_CLAIM),
    ],
    ids=["net", "exit", "crash", "heartbeat", "memory"],
)
def test_trouble_the_launcher_reports_mid_run_aborts_the_record(
    tmp_path, monkeypatch, kind, aborted, claim
):
    # The watch looks often enough to see the port of a stopped server gone before the run
    # goes on.
    often = functools.partial(vllm_lab.RenderWatch, interval=0.05)
    monkeypatch.setattr(vllm_lab, "RenderWatch", often)
    record, port = _render(tmp_path, monkeypatch, flags=("--inject", kind))
    assert record["run"]["aborted"] == aborted
    network = record["engine"]["network"]
    assert network["claim"] == claim
    assert {side: counts["violations"] for side, counts in network["sides"].items()} == {
        "server": int(kind == "net"),
        "helper": 0,
        "windows_port": 0,
    }
    assert (tmp_path / "records" / "render.json").is_file()
    assert not lab.port_in_use(port)
    check_no_local_detail(record)


@WINDOWS_ONLY
def test_a_port_off_loopback_on_windows_mid_run_trips_the_record(tmp_path, monkeypatch):
    record, _ = _render(tmp_path, monkeypatch, flags=("--inject", "port"))
    network = record["engine"]["network"]
    assert network["claim"] == hf_lab.NETWORK_TRIPPED
    assert {side: counts["violations"] for side, counts in network["sides"].items()} == {
        "server": 0,
        "helper": 0,
        "windows_port": 1,
    }
    # The run stops at its next step, or, where the watch's next look came after the last
    # channel, is marked aborted at the end.
    assert record["run"]["aborted"].endswith(vllm_lab.TRIPPED)
    check_no_local_detail(record)


@WINDOWS_ONLY
@pytest.mark.parametrize(
    "render, said",
    [
        (
            {"access_host": "10.0.0.5"},
            "access line(s) from a client other than 127.0.0.1, the first from '10.0.0.5:",
        ),
        ({"access_log": False}, f"[-] {NO_ACCESS_LINE}: the record is marked aborted"),
    ],
    ids=["client-off-loopback", "no-access-line"],
)
def test_an_access_log_that_shows_no_request_from_loopback_aborts_the_record(
    tmp_path, monkeypatch, capsys, render, said
):
    record, port = _render(tmp_path, monkeypatch, flags=("--render", json.dumps(render)))
    assert record["run"]["aborted"] == vllm_lab.ACCESS_TRIPPED
    assert said in capsys.readouterr().err
    # Neither watch saw a thing: the access log alone tells.
    assert record["engine"]["network"]["claim"] == hf_lab.NETWORK_CLAIM
    assert (tmp_path / "records" / "render.json").is_file()
    assert not lab.port_in_use(port)
    check_no_local_detail(record)


@WINDOWS_ONLY
@pytest.mark.parametrize(
    "sent", [(), ("--log-interval", "3600")], ids=["as-logged", "with-the-end-line"]
)
def test_requests_after_ready_from_another_client_abort_the_record(
    tmp_path, monkeypatch, capsys, sent
):
    # The launcher's own GET /health, before ready, came from 127.0.0.1; every request after it
    # names 10.0.0.5, as one forwarded from another host would. A line may come as late as just
    # before the end line.
    flags = ("--render", json.dumps({"forwarded_host": "10.0.0.5"}), *sent)
    record, _ = _render(tmp_path, monkeypatch, flags=flags)
    assert record["run"]["aborted"] == vllm_lab.ACCESS_TRIPPED
    said = "access line(s) from a client other than 127.0.0.1, the first from '10.0.0.5:"
    assert said in capsys.readouterr().err
    assert record["engine"]["network"]["claim"] == hf_lab.NETWORK_CLAIM
    kept = tmp_path / "records" / "render.labfacts.json"
    log = json.loads(kept.read_text(encoding="utf-8"))["server_log"]
    clients = [found["client"] for line in log if (found := vllm_lab.ACCESS_LOG.fullmatch(line))]
    assert clients[0].startswith("127.0.0.1:") and len(clients) > 1
    assert all(client.startswith("10.0.0.5:") for client in clients[1:])


@WINDOWS_ONLY
def test_a_tripped_run_whose_access_log_names_another_client_keeps_both_reasons(
    tmp_path, monkeypatch
):
    flags = ("--inject", "net", "--render", json.dumps({"access_host": "10.0.0.5"}))
    record, _ = _render(tmp_path, monkeypatch, flags=flags)
    assert record["run"]["aborted"] == (
        f"NetworkError in channel 1 of 4; {vllm_lab.TRIPPED}; {vllm_lab.ACCESS_TRIPPED}"
    )
    assert record["engine"]["network"]["claim"] == hf_lab.NETWORK_TRIPPED


def _stopped(tmp_path, monkeypatch, **options):
    """A run over the fakes refused before any channel: what it raised. Nothing is written,
    and the distro, whose marker answered, is terminated at stop."""
    wsl = FakeWsl()
    with pytest.raises(vllm_lab.ERRORS) as caught:
        _render(tmp_path, monkeypatch, wsl=wsl, **options)
    assert not (tmp_path / "records").exists()
    assert wsl.calls[-1] == TERMINATE
    return caught.value


def _versions(**changes):
    return json.dumps({"versions": {**FACTS["versions"], **changes}})


@WINDOWS_ONLY
@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"flags": ("--refuse-boot",)}, LabError, REFUSED_BOOT),
        (
            {"flags": ("--copy-differs", "tokenizer.json")},
            LabError,
            "the distro's copy of tokenizer.json is not the snapshot's",
        ),
        (
            {"lab": {"lock_sha256": "5e" * 32}},
            LabError,
            "the distro's requirements.lock is not the one lab.json names",
        ),
        (
            {"flags": ("--facts", json.dumps({"device": "cuda"}))},
            LabError,
            "the render server would not run on the CPU alone: vLLM's platform is 'cuda'",
        ),
        (
            {"flags": ("--facts", _versions(vllm="0.36.0"))},
            LabError,
            "the distro has vllm 0.36.0",
        ),
        ({"version": "5.26.0"}, LabError, "the helper has transformers 5.26.0"),
        (
            {"flags": ("--facts", _versions(tokenizers="0.23.4"))},
            LabError,
            "the server and the helper render with other libraries: tokenizers 0.23.4",
        ),
        (
            {"helper_args": ("--sanitize-default",)},
            LabError,
            cli.RENDER_DEFAULT_ON_REFUSAL,
        ),
        (
            {"helper_args": ("--no-marks-kwargs",), "channels": ["kwargs.xml_tools.description"]},
            LabError,
            "channel(s) kwargs.xml_tools.description left out",
        ),
        (
            {"flags": ("--start-error", "port 8791 is busy in the distro: 127.0.0.1:8791")},
            LabError,
            "the launcher refused start: port 8791 is busy in the distro",
        ),
        (
            {"flags": ("--available", str(2 * GIB))},
            LabError,
            f"the launcher refused start: the VM has {2 * GIB} bytes available, below "
            f"{vllm_lab.VM_MIN_AVAILABLE}",
        ),
        (
            {"flags": ("--no-content-format",)},
            LabError,
            "the render server logged no content format by ready",
        ),
        (
            {"flags": ("--render", json.dumps({"content_format": "openai"}))},
            LabError,
            cli.RENDER_FORMAT_REFUSAL,
        ),
        (
            {"rows": _row("0.0.0.0:{port}")},
            NetworkError,
            "at ready, a socket on port",
        ),
        (
            {"flags": ("--render", json.dumps({"served": ["seamcheck", "other"]}))},
            StartCheckError,
            "the render server serves ['seamcheck', 'other'], not ['seamcheck']",
        ),
        (
            {"flags": ("--render", json.dumps({"status": 500}))},
            StartCheckError,
            "a chat render for the model 'not-seamcheck' answered HTTP 500, not 404",
        ),
        (
            {"flags": ("--render", json.dumps({"add_special": True}))},
            StartCheckError,
            "the render server's tokenizer adds special tokens",
        ),
        (
            {"flags": ("--render", json.dumps({"drift_on": "<think>"}))},
            StartCheckError,
            "the render server tokenizes",
        ),
    ],
    ids=[
        "boot-refused",
        "copy-differs",
        "lock",
        "device",
        "vllm-version",
        "helper-transformers",
        "shared-library",
        "sanitize-default",
        "channel-left-out",
        "port-busy-in-the-distro",
        "vm-memory",
        "no-content-format",
        "openai-format-off",
        "exposed-at-ready",
        "served-model",
        "other-model",
        "special-tokens",
        "tokenizer",
    ],
)
def test_a_run_over_the_fakes_is_refused_before_any_channel(
    tmp_path, monkeypatch, options, error, message
):
    caught = _stopped(tmp_path, monkeypatch, **options)
    assert type(caught) is error
    assert message in str(caught)


@WINDOWS_ONLY
def test_a_server_port_windows_never_shows_is_refused_at_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(vllm_lab, "FORWARD_TIMEOUT", 0.5)
    caught = _stopped(tmp_path, monkeypatch, forwarded=False)
    assert type(caught) is NetworkError
    assert "WSL did not forward the server's port" in str(caught)


@WINDOWS_ONLY
def test_a_server_that_exits_before_windows_shows_its_port_says_why(tmp_path, monkeypatch):
    call = vllm_lab.LauncherClient.call

    def then_exits(client, op, timeout, **args):
        answer = call(client, op, timeout, **args)
        if op == "start":
            client._take({**END, "why": "exit", "code": 1})
        return answer

    monkeypatch.setattr(vllm_lab.LauncherClient, "call", then_exits)
    monkeypatch.setattr(vllm_lab, "FORWARD_TIMEOUT", 0.5)
    caught = _stopped(tmp_path, monkeypatch, forwarded=False)
    assert (type(caught), str(caught)) == (LabError, EXITED)


NOT_READY = "/health did not answer 200 within 300 s"


@WINDOWS_ONLY
@pytest.mark.parametrize(
    "refusal, events, end, said",
    [
        (NOT_READY, [], {}, [OUTWARD]),
        (
            NOT_READY,
            [],
            {"why": "net", "problems": [launcher_fake.NET_PROBLEM]},
            [launcher_fake.NET_PROBLEM, OUTWARD],
        ),
        (NOT_READY, _memory(100), {"why": "exit", "code": 1}, [EXITED, LOW_MEMORY, OUTWARD]),
        # The launcher refuses start with the reason its end line gives.
        (EXITED, [], {"why": "exit", "code": 1}, [OUTWARD]),
        (NOT_READY, _memory(100, 97, 103), {}, [LOW_MEMORY, OUTWARD]),
        (
            NOT_READY,
            [{"event": "log", "line": _access("10.0.0.5:40010")}],
            {},
            [
                OUTWARD,
                "the render server's log holds 1 access line(s) from a client other than "
                "127.0.0.1, the first from '10.0.0.5:40010'",
            ],
        ),
        # The run's own watch refuses it, and says what it found.
        (None, [], {}, []),
    ],
    ids=[
        "helper",
        "both-watches",
        "exit",
        "exit-at-start",
        "memory",
        "another-client",
        "nothing-twice",
    ],
)
def test_a_run_refused_before_its_record_says_what_the_record_would_have(
    tmp_path, monkeypatch, capsys, refusal, events, end, said
):
    new_watch, close = vllm_lab._RenderRun.new_watch, vllm_lab.LauncherClient.close

    def looked(lab_run):
        watch = new_watch(lab_run)
        watch.poll()  # before the launcher starts, so that every later step finds it tripped
        return watch

    def closing(client):
        for event in events:
            client._take(event)
        return {**close(client), **end}

    monkeypatch.setattr(hf_lab, "net_problems", lambda text, pids: [OUTWARD])
    monkeypatch.setattr(vllm_lab._RenderRun, "new_watch", looked)
    monkeypatch.setattr(vllm_lab.LauncherClient, "close", closing)
    flags = ("--start-error", refusal) if refusal else ()
    caught = _stopped(tmp_path, monkeypatch, flags=flags)
    # The command prints this reason itself, after the lines below.
    assert str(caught) == (f"the launcher refused start: {refusal}" if refusal else OUTWARD)
    assert _said(capsys) == said


@WINDOWS_ONLY
def test_a_refused_run_says_what_its_watch_finds_as_it_shuts_down(tmp_path, monkeypatch, capsys):
    stop = vllm_lab._RenderRun.shut_down

    def stopping(lab_run):
        monkeypatch.setattr(hf_lab, "net_problems", lambda text, pids: [OUTWARD])
        lab_run.watch.poll()
        return stop(lab_run)

    monkeypatch.setattr(vllm_lab._RenderRun, "shut_down", stopping)
    _stopped(tmp_path, monkeypatch, flags=("--start-error", NOT_READY))
    assert _said(capsys) == [OUTWARD]


@WINDOWS_ONLY
def test_a_refused_run_blames_no_port_its_server_closed_but_names_a_socket_off_loopback(
    tmp_path, monkeypatch, capsys
):
    watches, close = _started_watches(monkeypatch), vllm_lab.LauncherClient.close
    end = {"why": "exit", "code": 1}

    def refused(backend, texts, *, forbidden):
        # After the last check of the watch the server exits, and one look finds another socket
        # on its port, which is gone again as the run stops.
        quiet = QUIET + _own_lines(watches)
        exposed = quiet + _row(f"0.0.0.0:{watches[0].port}")
        monkeypatch.setattr(hf_lab, "_netstat", lambda: exposed)
        watches[0].poll()
        monkeypatch.setattr(hf_lab, "_netstat", lambda: quiet)
        raise StartCheckError("a start check failed")

    monkeypatch.setattr(vllm_lab.RenderBackend, "start_checks", refused)
    monkeypatch.setattr(vllm_lab.LauncherClient, "close", lambda client: {**close(client), **end})
    assert str(_stopped(tmp_path, monkeypatch)) == "a start check failed"
    assert _said(capsys) == [EXITED, f"a socket on 0.0.0.0:{watches[0].port}, off loopback"]
