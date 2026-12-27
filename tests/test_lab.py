import http.client
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from seamcheck import lab


@pytest.fixture(autouse=True)
def no_config_file(tmp_path_factory, monkeypatch):
    """Whatever this machine holds, llama-server would find no config file."""
    empty = str(tmp_path_factory.mktemp("settings"))
    for name in ("PROGRAMDATA", "APPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, empty)
    monkeypatch.setattr(lab, "_SYSTEM_CONFIG", empty)


def test_port_in_use():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        assert lab.port_in_use(port) is True
    assert lab.port_in_use(port) is False


def test_a_socket_that_connects_to_itself_finds_no_port_in_use_and_leaves_it_free(monkeypatch):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        # The check's socket has the very port it connects to, as the system may give it any
        # free port of its own range.
        with monkeypatch.context() as patched:
            patched.setattr(socket, "socket", lambda *args: sock)
            assert lab.port_in_use(port) is False
    # A server can bind the port at once. Closed without a reset, the connection would hold it
    # for a minute on Linux.
    socket.create_server(("127.0.0.1", port)).close()


class _Health:
    """A client whose GET /health gives each of `answers` in turn, the last for good."""

    def __init__(self, *answers):
        self.answers = list(answers)

    def get(self, path):
        assert path == "/health"
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.mark.parametrize(
    "answer, said",
    [
        (http.client.BadStatusLine("GET /health HTTP/1.1\r\n"), "BadStatusLine"),
        (http.client.IncompleteRead(b""), "IncompleteRead"),
        (ValueError("Expecting value"), "Expecting value"),
        (ConnectionRefusedError("refused"), "refused"),
        ({"status": "loading"}, "loading"),
    ],
    ids=["its-own-request", "cut-short", "not-json", "refused", "loading"],
)
def test_a_server_not_ready_is_asked_again_until_the_deadline(monkeypatch, answer, said):
    now = [0.0]
    clock = SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda seconds: now.append(now.pop() + seconds)
    )
    monkeypatch.setattr(lab, "time", clock)
    running = SimpleNamespace(poll=lambda: None)
    lab.wait_ready(_Health(answer, {"status": "ok"}), running, timeout=60)
    assert now == [0.5]
    with pytest.raises(TimeoutError, match=f"llama-server not ready after 60s .*{said}"):
        lab.wait_ready(_Health(answer), running, timeout=60)


class _Props:
    def __init__(self, model_path):
        self.model_path = model_path

    def get(self, path):
        assert path == "/props"
        return {"model_path": self.model_path}


def test_check_identity(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    lab.check_identity(_Props(str(model)), model)
    with pytest.raises(RuntimeError, match="not the one seamcheck started"):
        lab.check_identity(_Props(str(tmp_path / "other.gguf")), model)
    with pytest.raises(RuntimeError, match="not the one seamcheck started"):
        lab.check_identity(_Props(None), model)


def test_start_refuses_a_busy_port(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        with pytest.raises(RuntimeError, match="already in use"):
            lab.start(tmp_path / "llama-server", tmp_path / "m.gguf", tmp_path / "w", port=port)
    assert not (tmp_path / "w").exists()


def test_server_env_drops_engine_settings():
    env = {
        "PATH": "p",
        "SystemRoot": "s",
        "LLAMA_ARG_CONNECT": "1",
        "LLAMA_ARG_RPC": "host:50052",
        "llama_arg_host": "0.0.0.0",  # noqa: S104 - test data, nothing binds here
        "GGML_RPC": "x",
        "HF_TOKEN": "t",
        "HUGGING_FACE_HUB_TOKEN": "t",
    }
    assert lab.server_env(env) == {"PATH": "p", "SystemRoot": "s"}


def _config_file(root, folder="llama.cpp"):
    path = root / folder / "config.ini"
    path.parent.mkdir(parents=True)
    path.write_text("ctx-size = 8\n", encoding="utf-8")
    return str(path)


def test_config_files_are_the_ones_llama_server_reads(tmp_path, monkeypatch):
    # llama.cpp common/arg.cpp, common_params_apply_system_config: the system's, then the user's.
    system, user, home = tmp_path / "system", tmp_path / "user", tmp_path / "home"
    monkeypatch.setattr(lab, "_SYSTEM_CONFIG", str(system))
    windows = {"PROGRAMDATA": str(system), "APPDATA": str(user), "HOME": str(home)}
    posix = {"XDG_CONFIG_HOME": str(user), "HOME": str(home), "APPDATA": str(home)}
    for env, on_windows in ((windows, True), (posix, False), ({}, True)):
        assert lab.config_files(env, windows=on_windows) == []
    in_home = _config_file(home / ".config")
    assert lab.config_files({"HOME": str(home)}, windows=False) == [in_home]
    both = [
        _config_file(root, folder) for root in (system, user) for folder in ("llama.cpp", "llama")
    ]
    assert lab.config_files(windows, windows=True) == both
    assert lab.config_files(posix, windows=False) == both
    assert lab.config_files({}, windows=True) == []


def test_no_llama_server_runs_while_it_would_read_a_config_file(tmp_path, monkeypatch):
    config = _config_file(tmp_path / "user")
    monkeypatch.setenv("APPDATA", str(tmp_path / "user"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "user"))
    monkeypatch.setattr(lab, "port_in_use", lambda port: False)
    monkeypatch.setattr(lab, "subprocess", None)  # nothing may be run
    exe, model, work = tmp_path / "llama-server", tmp_path / "m.gguf", tmp_path / "work"
    for run in (lambda: lab.engine_version(exe), lambda: lab.start(exe, model, work)):
        with pytest.raises(RuntimeError, match="no record would show them") as info:
            run()
        assert config in str(info.value)
    assert not work.exists()


class _ExitedProcess:
    returncode = 1

    def poll(self):
        return 1


def _started(tmp_path, monkeypatch, **options):
    """What lab.start hands Popen: the command line and keyword arguments."""
    seen = {}

    def fake_popen(args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return _ExitedProcess()

    monkeypatch.setattr(lab, "port_in_use", lambda port: False)
    monkeypatch.setattr(lab.subprocess, "Popen", fake_popen)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="exited with code 1"):
        lab.start(Path("bin/llama-server"), Path("models/m.gguf"), Path("work"), **options)
    return seen


def test_start_hands_the_server_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_CONNECT", "1")
    seen = _started(tmp_path, monkeypatch)
    args = seen["args"]
    for flag in ("-m", "--slot-save-path", "--log-prompts-dir"):
        assert Path(args[args.index(flag) + 1]).is_absolute()
    assert Path(args[0]).is_absolute()
    assert "LLAMA_ARG_CONNECT" not in seen["kwargs"]["env"]
    assert Path(seen["kwargs"]["cwd"]).is_absolute()
    assert lab.NO_CHAT_INPUT_SPECIAL not in args


def test_start_passes_no_chat_input_special_on_only_when_asked(tmp_path, monkeypatch):
    # The variable would set the option too; the server never sees it either way.
    monkeypatch.setenv("LLAMA_ARG_CHAT_INPUT_SPECIAL", "0")
    seen = _started(tmp_path, monkeypatch, chat_input_special=False)
    assert seen["args"].count(lab.NO_CHAT_INPUT_SPECIAL) == 1
    assert "LLAMA_ARG_CHAT_INPUT_SPECIAL" not in seen["kwargs"]["env"]


def test_build_args_carry_no_chat_input_special_in_both_command_lines(tmp_path):
    exe, model, work = tmp_path / "llama-server", tmp_path / "m.gguf", tmp_path / "work"
    options = {"port": 9931, "ctx": 4096, "threads": None}
    args, redacted = lab.build_args(exe, model, work, **options)
    assert lab.NO_CHAT_INPUT_SPECIAL not in args + redacted
    args, redacted = lab.build_args(exe, model, work, chat_input_special=False, **options)
    assert args.count(lab.NO_CHAT_INPUT_SPECIAL) == redacted.count(lab.NO_CHAT_INPUT_SPECIAL) == 1
    # The redacted line is the real one with its paths replaced, the option in the same place.
    assert len(args) == len(redacted)
    assert args.index(lab.NO_CHAT_INPUT_SPECIAL) == redacted.index(lab.NO_CHAT_INPUT_SPECIAL)
