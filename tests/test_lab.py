import socket
from pathlib import Path

import pytest

from seamcheck import lab


def test_port_in_use():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        assert lab.port_in_use(port) is True
    assert lab.port_in_use(port) is False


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


class _ExitedProcess:
    returncode = 1

    def poll(self):
        return 1


def test_start_hands_the_server_absolute_paths(tmp_path, monkeypatch):
    seen = {}

    def fake_popen(args, **kwargs):
        seen["args"] = args
        seen["kwargs"] = kwargs
        return _ExitedProcess()

    monkeypatch.setattr(lab, "port_in_use", lambda port: False)
    monkeypatch.setattr(lab.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("LLAMA_ARG_CONNECT", "1")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="exited with code 1"):
        lab.start(Path("bin/llama-server"), Path("models/m.gguf"), Path("work"))
    args = seen["args"]
    for flag in ("-m", "--slot-save-path", "--log-prompts-dir"):
        assert Path(args[args.index(flag) + 1]).is_absolute()
    assert Path(args[0]).is_absolute()
    assert "LLAMA_ARG_CONNECT" not in seen["kwargs"]["env"]
    assert Path(seen["kwargs"]["cwd"]).is_absolute()
