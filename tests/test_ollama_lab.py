import dataclasses
import json
import socket
import subprocess
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest
from _build import go_quote, runner_line
from test_results import LOCAL

from seamcheck import ollama_lab
from seamcheck.ollama_lab import (
    CHAT_INPUT_SPECIAL_ENV,
    GO_TEMPLATE,
    LLAMA_CONFIG_DIRS,
    MODES,
    NATIVE,
    NATIVE_NO_CHAT_INPUT_SPECIAL,
    OPTION_REFUSED,
    OPTION_WARNING,
    PORT_PLACEHOLDER,
    RECORD_MODES,
    RENDER_MODE,
    THINK_NOTE,
    VERIFIED_VERSION,
    WORK_DIRS,
    ModelSetup,
    OllamaLab,
    RunnerError,
    RunnerWatch,
    check_cpu_only,
    check_loopback_only,
    check_option_log,
    check_runner,
    check_startup_log,
    check_template_source,
    create_statuses,
    engine_record,
    go_unquote,
    import_model,
    lab_env,
    listening_addresses,
    model_name,
    read_template,
    record_args,
    record_env,
    record_mode,
    runner_command,
    runner_port,
    show_capabilities,
    update_runner_record,
)
from seamcheck.probe import SLOT_FILE

SHA = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
DRIVE = "C:"


def _win(*parts):
    """A Windows path built from parts, so no source line spells a local path."""
    return PureWindowsPath(DRIVE + "\\", *parts)


WORK = _win("lab", "ollama-0.40.19")
OLLAMA_DIR = WORK / "bin"
ROOTS = [(str(WORK), "<work>"), (str(OLLAMA_DIR), "<ollama>")]
RUNNER_EXE = OLLAMA_DIR / "lib" / "ollama" / "llama-server.exe"
BLOB = WORK / "models" / "blobs" / f"sha256-{SHA}"
CMD = (
    f"{RUNNER_EXE} --model {BLOB} --port 60254 --host 127.0.0.1 --no-webui --offline "
    "-c 4096 -np 1 --log-verbosity 4 --no-log-prefix --no-log-timestamps --load-mode none "
    "--flash-attn auto -b 512 -ub 512 --context-shift --keep 4"
)

EXPECTED_ENV_KEYS = {
    "SystemRoot",
    "windir",
    "SystemDrive",
    "PATH",
    "USERPROFILE",
    "HOME",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "ALLUSERSPROFILE",
    "TMP",
    "TEMP",
    "OLLAMA_HOST",
    "OLLAMA_MODELS",
    "OLLAMA_NO_CLOUD",
    "OLLAMA_NOPRUNE",
    "OLLAMA_DEBUG",
    "OLLAMA_NUM_PARALLEL",
    "OLLAMA_MAX_LOADED_MODELS",
    "OLLAMA_KEEP_ALIVE",
    "OLLAMA_CONTEXT_LENGTH",
    "OLLAMA_VULKAN",
    "OLLAMA_LLM_LIBRARY",
    "LLAMA_ARG_SLOT_SAVE_PATH",
    "LLAMA_ARG_CACHE_RAM",
}

STARTUP_LOG = "\n".join(
    [
        'time=t level=INFO source=routes.go:2486 msg="Ollama cloud disabled: true"',
        'time=t level=INFO source=types.go:50 msg="inference compute" id=cpu library=cpu '
        'compute="" name=cpu description=cpu libdirs=ollama driver="" pci_id="" type="" '
        'total="8.0 GiB" available="2.0 GiB"',
        'time=t level=INFO source=routes.go:2596 msg="vram-based default context" '
        'total_vram="0 B" default_num_ctx=4096',
    ]
)


# --- the environment ------------------------------------------------------------


def test_lab_env_is_built_from_nothing(tmp_path, monkeypatch):
    for name, value in (
        ("LLAMA_ARG_RPC", "host:50052"),
        ("HTTP_PROXY", "http://proxy.invalid:3128"),
        ("OLLAMA_ORIGINS", "*"),
    ):
        monkeypatch.setenv(name, value)
    env = lab_env(tmp_path, port=11600, ctx=2048)
    assert set(env) == EXPECTED_ENV_KEYS
    assert env["OLLAMA_HOST"] == "127.0.0.1:11600"
    assert env["OLLAMA_CONTEXT_LENGTH"] == "2048"
    assert env["OLLAMA_MODELS"] == str(tmp_path / "models")
    assert env["LLAMA_ARG_SLOT_SAVE_PATH"] == str(tmp_path / "slots")
    assert env["APPDATA"] == str(tmp_path / "home" / "AppData" / "Roaming")
    for name in ("OLLAMA_NO_CLOUD", "OLLAMA_NOPRUNE", "OLLAMA_NUM_PARALLEL"):
        assert env[name] == "1"
    assert env["OLLAMA_VULKAN"] == "0" and env["OLLAMA_LLM_LIBRARY"] == "cpu"
    assert env["SystemRoot"] == str(_win("Windows"))
    assert env["PATH"] == str(_win("Windows", "System32")) + ";" + str(_win("Windows"))


def test_lab_env_with_the_option_adds_only_its_variable(tmp_path):
    default = lab_env(tmp_path, port=11600, ctx=2048)
    option = lab_env(tmp_path, port=11600, ctx=2048, chat_input_special=False)
    assert option == {**default, CHAT_INPUT_SPECIAL_ENV: "0"}
    assert CHAT_INPUT_SPECIAL_ENV == "LLAMA_ARG_CHAT_INPUT_SPECIAL"
    # llama.cpp would also read the option from its NO_ spelling, set to any value.
    for env in (default, option):
        assert "LLAMA_ARG_NO_CHAT_INPUT_SPECIAL" not in env
    # Any value llama.cpp cannot read as a boolean would stop every llama-server.
    assert option[CHAT_INPUT_SPECIAL_ENV] == "0"


class _ExitedProcess:
    returncode = 1
    pid = 4242

    def poll(self):
        return 1


def _ollama_folder(tmp_path, names=("ggml-base.dll", "ggml-cpu-x64.dll", "llama-server.exe")):
    exe = tmp_path / "bin" / "ollama.exe"
    lib = exe.parent / "lib" / "ollama"
    lib.mkdir(parents=True)
    exe.write_bytes(b"")
    for name in names:
        (lib / name).write_bytes(b"")
    return exe, lib


@pytest.mark.parametrize("chat_input_special", [True, False])
def test_start_hands_ollama_exactly_the_lab_environment(tmp_path, monkeypatch, chat_input_special):
    exe, _ = _ollama_folder(tmp_path)
    seen = {}

    def fake_popen(args, **kwargs):
        seen["args"] = args
        seen.update(kwargs)
        return _ExitedProcess()

    monkeypatch.setattr(ollama_lab, "port_in_use", lambda port: False)
    monkeypatch.setattr(ollama_lab.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("LLAMA_ARG_RPC", "host:50052")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    # The caller's own settings of the option, in either spelling, reach no runner.
    monkeypatch.setenv(CHAT_INPUT_SPECIAL_ENV, "1")
    monkeypatch.setenv("LLAMA_ARG_NO_CHAT_INPUT_SPECIAL", "1")
    work = tmp_path / "work"
    with pytest.raises(RuntimeError, match="exited with code 1"):
        ollama_lab.start(exe, tmp_path / "m.gguf", work, chat_input_special=chat_input_special)
    expected = lab_env(work.resolve(), port=11500, ctx=4096, chat_input_special=chat_input_special)
    assert seen["env"] == expected
    assert "LLAMA_ARG_RPC" not in seen["env"]
    assert "HTTP_PROXY" not in seen["env"]
    assert "LLAMA_ARG_NO_CHAT_INPUT_SPECIAL" not in seen["env"]
    assert seen["env"].get(CHAT_INPUT_SPECIAL_ENV) == (None if chat_input_special else "0")
    assert seen["args"] == [str(exe.resolve()), "serve"]
    assert seen["cwd"] == work.resolve() / "run"
    assert seen["stderr"] == subprocess.STDOUT
    assert seen["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    for parts in WORK_DIRS:
        assert work.joinpath(*parts).is_dir()
    logs = list((work / "logs").iterdir())
    assert len(logs) == 1 and logs[0].name.startswith("serve-") and logs[0].suffix == ".log"


def _refused_before_popen(tmp_path, monkeypatch, work, message, **kwargs):
    """start() must raise `message` without ever starting a process."""
    exe, _ = _ollama_folder(tmp_path)
    started = []
    monkeypatch.setattr(ollama_lab, "port_in_use", lambda port: False)
    monkeypatch.setattr(ollama_lab.subprocess, "Popen", lambda *a, **k: started.append(a))
    with pytest.raises((RuntimeError, ValueError), match=message):
        ollama_lab.start(exe, tmp_path / "m.gguf", work, **kwargs)
    assert started == []


@pytest.mark.parametrize("name", ["ggml-vulkan.dll", "notes.txt"])
def test_start_refuses_a_run_folder_that_is_not_empty(tmp_path, monkeypatch, name):
    # Every llama-server Ollama starts runs in run/ and loads ggml backends from it.
    work = tmp_path / "work"
    (work / "run").mkdir(parents=True)
    (work / "run" / name).write_bytes(b"")
    _refused_before_popen(tmp_path, monkeypatch, work, "not empty")


@pytest.mark.parametrize("parts", LLAMA_CONFIG_DIRS)
def test_start_refuses_a_llama_cpp_config_folder(tmp_path, monkeypatch, parts):
    work = tmp_path / "work"
    config = work.joinpath(*parts)
    config.mkdir(parents=True)
    (config / "config.ini").write_text("mmproj = x.gguf\n", encoding="utf-8")
    _refused_before_popen(tmp_path, monkeypatch, work, "config")


def test_the_config_folders_are_where_the_lab_points_llama_cpp(tmp_path):
    # On Windows llama.cpp reads the llama.cpp folders of PROGRAMDATA and APPDATA.
    env = lab_env(tmp_path)
    assert {tmp_path.joinpath(*parts) for parts in LLAMA_CONFIG_DIRS} == {
        Path(env["PROGRAMDATA"], "llama.cpp"),
        Path(env["APPDATA"], "llama.cpp"),
    }


@pytest.mark.parametrize("spelling", ["<|image_pad|>", "[img-0]"])
def test_start_refuses_a_template_with_a_held_back_spelling(tmp_path, monkeypatch, spelling):
    # The model's own held-back spelling, or one of Ollama's media spellings.
    template = tmp_path / "template.txt"
    template.write_text("{{ .Prompt }}" + spelling, encoding="utf-8")
    work = tmp_path / "work"
    _refused_before_popen(
        tmp_path,
        monkeypatch,
        work,
        "refusing",
        mode=GO_TEMPLATE,
        template_file=template,
        forbidden=("<|image_pad|>",),
    )
    assert not work.exists()


def test_start_refuses_the_option_in_go_template_mode(tmp_path, monkeypatch):
    # Ollama starts a go-template runner with --no-jinja, which llama-server refuses
    # together with the option.
    template = tmp_path / "template.txt"
    template.write_text("{{ .Prompt }}", encoding="utf-8")
    work = tmp_path / "work"
    _refused_before_popen(
        tmp_path,
        monkeypatch,
        work,
        "goes with native mode only",
        mode=GO_TEMPLATE,
        template_file=template,
        chat_input_special=False,
    )
    assert not work.exists()


def test_read_template_keeps_the_exact_bytes(tmp_path):
    template = tmp_path / "template.txt"
    template.write_bytes(b"{{ .System }}\r\n{{ .Prompt }}")
    assert read_template(template, ("<|image_pad|>",)) == b"{{ .System }}\r\n{{ .Prompt }}"


def test_start_refuses_a_busy_port(tmp_path):
    exe, _ = _ollama_folder(tmp_path)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        with pytest.raises(RuntimeError, match="already in use"):
            ollama_lab.start(exe, tmp_path / "m.gguf", tmp_path / "w", port=port)
    assert not (tmp_path / "w").exists()


def test_start_pairs_the_template_with_go_template_mode(tmp_path):
    exe, _ = _ollama_folder(tmp_path)
    with pytest.raises(ValueError, match="template"):
        ollama_lab.start(exe, tmp_path / "m.gguf", tmp_path / "w", GO_TEMPLATE)
    with pytest.raises(ValueError, match="template"):
        ollama_lab.start(exe, tmp_path / "m.gguf", tmp_path / "w", template_file=tmp_path / "t")
    with pytest.raises(ValueError, match="mode"):
        ollama_lab.start(exe, tmp_path / "m.gguf", tmp_path / "w", "jinja")
    assert not (tmp_path / "w").exists()


# --- the CPU-only check -----------------------------------------------------------


def test_a_cpu_only_folder_passes(tmp_path):
    exe, _ = _ollama_folder(tmp_path)
    check_cpu_only(exe)


def test_the_stock_cpu_files_pass(tmp_path):
    # The CPU-only subset of the 0.40.19 Windows zip.
    names = (
        "ggml.dll",
        "ggml-base.dll",
        "ggml-cpu-haswell.dll",
        "ggml-cpu-x64.dll",
        "ggml-cpu-zen4.dll",
        "libllama.dll",
        "libllama-server-impl.dll",
        "libmtmd.dll",
        "libomp.dll",
        "llama-quantize.exe",
        "llama-server.exe",
        "LLAMA_CPP_LICENSE",
    )
    exe, _ = _ollama_folder(tmp_path, names)
    check_cpu_only(exe)


@pytest.mark.parametrize(
    "name",
    [
        "ggml-cuda.dll",
        "GGML-VULKAN.DLL",
        "ggml-hip.dll",
        "ggml-rocm.dll",
        # Every other backend llama.cpp b12734 loads by name; rpc sends work away.
        "ggml-opencl.dll",
        "ggml-sycl.dll",
        "ggml-musa.dll",
        "ggml-cann.dll",
        "ggml-virtgpu.dll",
        "ggml-openvino.dll",
        "ggml-hexagon.dll",
        "ggml-rpc.dll",
        "ggml-blas.dll",
        "libggml-cuda.dll",
        "cublas64_12.dll",
        "cudart64_12.dll",
        "nvcuda.dll",
        "nvml.dll",
        "rocblas.dll",
        "hipblas.dll",
        "amdhip64_6.dll",
        "vulkan-1.dll",
    ],
)
def test_a_gpu_file_fails_closed(tmp_path, name):
    exe, lib = _ollama_folder(tmp_path)
    (lib / name).write_bytes(b"")
    with pytest.raises(RuntimeError, match="GPU"):
        check_cpu_only(exe)


def test_a_gpu_file_beside_ollama_fails_closed(tmp_path):
    exe, _ = _ollama_folder(tmp_path)
    (exe.parent / "nvcuda.dll").write_bytes(b"")
    with pytest.raises(RuntimeError, match="GPU"):
        check_cpu_only(exe)


def test_any_lib_subfolder_fails_closed(tmp_path):
    exe, lib = _ollama_folder(tmp_path)
    (lib / "cuda_v12").mkdir()
    with pytest.raises(RuntimeError, match="subfolders"):
        check_cpu_only(exe)


def test_a_missing_lib_or_runner_fails_closed(tmp_path):
    exe, _ = _ollama_folder(tmp_path / "a", names=("ggml-base.dll",))
    with pytest.raises(RuntimeError, match="no llama-server"):
        check_cpu_only(exe)
    # Only that exact name: without it Ollama looks for a runner elsewhere.
    exe, _ = _ollama_folder(tmp_path / "c", names=("ggml-base.dll", "llama-server-old.exe"))
    with pytest.raises(RuntimeError, match="no llama-server"):
        check_cpu_only(exe)
    bare = tmp_path / "b" / "ollama.exe"
    bare.parent.mkdir(parents=True)
    bare.write_bytes(b"")
    with pytest.raises(RuntimeError, match="lib/ollama"):
        check_cpu_only(bare)


# --- start-up checks --------------------------------------------------------------


def test_startup_log_checks_pass():
    check_startup_log(STARTUP_LOG)


@pytest.mark.parametrize(
    "change, message",
    [
        (("cloud disabled: true", "cloud disabled: false"), "cloud disabled"),
        (("library=cpu", "library=CUDA"), "other than cpu"),
        (('total_vram="0 B"', 'total_vram="8.0 GiB"'), "VRAM"),
        (('msg="inference compute"', 'msg="compute"'), "inference compute"),
    ],
)
def test_startup_log_checks_fail_closed(change, message):
    with pytest.raises(RuntimeError, match=message):
        check_startup_log(STARTUP_LOG.replace(*change))


def test_a_second_compute_line_on_a_gpu_fails():
    gpu = 'time=t level=INFO msg="inference compute" id=0 library=Vulkan name=gpu'
    with pytest.raises(RuntimeError, match="other than cpu"):
        check_startup_log(STARTUP_LOG + "\n" + gpu)


NETSTAT = """
Active Connections

  Proto  Local Address          Foreign Address        State           PID
  TCP    0.0.0.0:445            0.0.0.0:0              LISTENING       4
  TCP    127.0.0.1:11500        0.0.0.0:0              LISTENING       4242
  TCP    127.0.0.1:11500        127.0.0.1:50000        ESTABLISHED     4242
  TCP    [::]:445               [::]:0                 LISTENING       4
  UDP    0.0.0.0:500            *:*                                    4242
"""


def test_check_startup_reads_the_log_and_the_listening_sockets(tmp_path, monkeypatch):
    log = tmp_path / "serve.log"
    log.write_text(STARTUP_LOG + "\n", encoding="utf-8")
    lab = SimpleNamespace(log_path=log, proc=SimpleNamespace(pid=4242), port=11500)
    monkeypatch.setattr(ollama_lab, "_netstat", lambda: NETSTAT)
    ollama_lab.check_startup(lab)
    monkeypatch.setattr(
        ollama_lab, "_netstat", lambda: NETSTAT.replace("127.0.0.1:11500", "0.0.0.0:11500")
    )
    with pytest.raises(RuntimeError, match="does not listen"):
        ollama_lab.check_startup(lab)
    log.write_text(STARTUP_LOG.replace("library=cpu", "library=CUDA"), encoding="utf-8")
    with pytest.raises(RuntimeError, match="other than cpu"):
        ollama_lab.check_startup(lab, settle=0)


def test_listening_addresses_and_loopback_only():
    assert listening_addresses(NETSTAT, 4242) == ["127.0.0.1:11500"]
    check_loopback_only(listening_addresses(NETSTAT, 4242), 11500)
    wider = NETSTAT + "  TCPv6  [::]:11500  [::]:0  LISTENING  4242\n"
    with pytest.raises(RuntimeError, match="beyond"):
        check_loopback_only(listening_addresses(wider, 4242), 11500)
    with pytest.raises(RuntimeError, match="does not listen"):
        check_loopback_only(listening_addresses(NETSTAT, 4242), 11600)


# --- the option ---------------------------------------------------------------------

# What the runner writes, as llama.cpp b13494's server logs it with Ollama's log options
# (tools/server/server.cpp:294, 291 and 430). Spelled out, not built from the strings the
# lab matches, so that an edit to one of those cannot pass unseen.
WARNING_LINE = (
    "srv  server_setup: --no-chat-input-special is experimental and not a security feature, "
    "do not rely on it to prevent prompt injection"
)
REFUSED_LINE = "srv  server_setup: --no-chat-input-special is not compatible with --no-jinja"
LISTENING_LINE = "srv  server_on_li: listening on http://127.0.0.1:60254"


def test_the_option_strings_are_the_runners_own():
    # A shorter string would still match the runner's line, and other lines besides it.
    assert OPTION_WARNING == "--no-chat-input-special is experimental and not a security feature"
    assert OPTION_REFUSED == "--no-chat-input-special is not compatible with --no-jinja"
    assert OPTION_WARNING in WARNING_LINE and OPTION_REFUSED in REFUSED_LINE
    assert ollama_lab.RUNNER_LISTENING in LISTENING_LINE


def _option_log(*lines):
    """A serve log: Ollama's start-up lines, a runner start, then `lines`."""
    return "\n".join([STARTUP_LOG, runner_line(CMD), *lines])


def test_option_log_checks_pass():
    check_option_log(_option_log(WARNING_LINE, LISTENING_LINE), chat_input_special=False)
    check_option_log(_option_log(LISTENING_LINE), chat_input_special=True)
    # Only the current runner's output counts, in a default run too.
    restarted = _option_log(WARNING_LINE, LISTENING_LINE, runner_line(CMD), LISTENING_LINE)
    check_option_log(restarted, chat_input_special=True)


@pytest.mark.parametrize(
    "text, chat_input_special, message",
    [
        # A runner build without the option ignores the variable and says nothing.
        (_option_log(LISTENING_LINE), False, "logged no --no-chat-input-special warning"),
        # An earlier runner's warning says nothing about the current one.
        (
            _option_log(WARNING_LINE, LISTENING_LINE, runner_line(CMD), LISTENING_LINE),
            False,
            "logged no --no-chat-input-special warning",
        ),
        (_option_log(WARNING_LINE, LISTENING_LINE), True, "did not ask for the option"),
        (_option_log(REFUSED_LINE), False, "refused --no-chat-input-special"),
        (_option_log(REFUSED_LINE), True, "refused --no-chat-input-special"),
        (_option_log(REFUSED_LINE, LISTENING_LINE), True, "refused --no-chat-input-special"),
        # Its start-up lines may not all be in the log yet.
        (_option_log(WARNING_LINE), False, "has not logged the address"),
        (_option_log(), True, "has not logged the address"),
        (STARTUP_LOG + "\n" + WARNING_LINE + "\n" + LISTENING_LINE, False, "names no runner"),
        (STARTUP_LOG, True, "names no runner"),
    ],
)
def test_option_log_checks_fail_closed(text, chat_input_special, message):
    with pytest.raises(RunnerError, match=message):
        check_option_log(text, chat_input_special)


@pytest.mark.parametrize("chat_input_special", [True, False])
def test_check_option_waits_for_the_runner_to_finish_starting(
    tmp_path, monkeypatch, chat_input_special
):
    log = tmp_path / "serve.log"
    log.write_text(_option_log() + "\n", encoding="utf-8")
    lab = SimpleNamespace(log_path=log, chat_input_special=chat_input_special)
    late = [LISTENING_LINE] if chat_input_special else [WARNING_LINE, LISTENING_LINE]
    naps = []

    def nap(seconds):
        # The runner writes its start-up lines while check_option waits.
        naps.append(seconds)
        _append(log, "\n".join(late) + "\n")

    monkeypatch.setattr(ollama_lab.time, "sleep", nap)
    ollama_lab.check_option(lab, settle=60)
    assert naps == [0.5]
    # A runner that never gets there stops the run once `settle` has passed.
    log.write_text(_option_log() + "\n", encoding="utf-8")
    with pytest.raises(RunnerError, match="has not logged the address"):
        ollama_lab.check_option(lab, settle=0)
    assert naps == [0.5]


class _RunningProcess:
    returncode = None
    pid = 4242

    def poll(self):
        return None


def _start_stubbed(tmp_path, monkeypatch, *, version=VERIFIED_VERSION, check=None):
    """Stub out start()'s server, model and runner. Returns the Ollama executable and
    what check_option and stop were handed, with the order of the model load, the runner
    check and the option check."""
    exe, _ = _ollama_folder(tmp_path)
    calls = SimpleNamespace(checked=[], stopped=[], order=[])

    def step(name):
        return lambda *args: calls.order.append(name)

    def check_option(lab):
        calls.order.append("check")
        calls.checked.append(lab.chat_input_special)
        if check is not None:
            check(lab)

    model = ModelSetup("seamcheck-m-native", SHA, "gguf_chat_template")
    monkeypatch.setattr(ollama_lab, "port_in_use", lambda port: False)
    monkeypatch.setattr(ollama_lab.subprocess, "Popen", lambda *a, **k: _RunningProcess())
    monkeypatch.setattr(ollama_lab, "wait_ready", lambda client, proc, timeout: version)
    monkeypatch.setattr(ollama_lab, "check_startup", lambda lab: None)
    monkeypatch.setattr(ollama_lab, "import_model", lambda *args: model)
    monkeypatch.setattr(ollama_lab, "load_model", step("load"))
    monkeypatch.setattr(ollama_lab.RunnerWatch, "client", step("client"))
    monkeypatch.setattr(ollama_lab, "check_option", check_option)
    monkeypatch.setattr(ollama_lab, "stop", calls.stopped.append)
    return exe, calls


@pytest.mark.parametrize("chat_input_special", [True, False])
def test_start_checks_the_option_before_it_hands_the_lab_over(
    tmp_path, monkeypatch, capsys, chat_input_special
):
    exe, calls = _start_stubbed(tmp_path, monkeypatch)
    lab = ollama_lab.start(
        exe, tmp_path / "m.gguf", tmp_path / "work", chat_input_special=chat_input_special
    )
    assert calls.checked == [chat_input_special]
    assert calls.stopped == []
    # Only a loaded model has a runner whose output the option check can read.
    assert calls.order == ["load", "client", "check"]
    assert lab.chat_input_special is chat_input_special
    assert lab.env == lab_env((tmp_path / "work").resolve(), chat_input_special=chat_input_special)
    assert lab.version == VERIFIED_VERSION
    assert "[!]" not in capsys.readouterr().err


def test_start_stops_ollama_when_the_option_check_fails(tmp_path, monkeypatch):
    def fails(lab):
        raise RunnerError("the runner logged no --no-chat-input-special warning")

    exe, calls = _start_stubbed(tmp_path, monkeypatch, check=fails)
    with pytest.raises(RunnerError, match="no --no-chat-input-special warning"):
        ollama_lab.start(exe, tmp_path / "m.gguf", tmp_path / "work", chat_input_special=False)
    assert calls.checked == [False]
    assert [lab.chat_input_special for lab in calls.stopped] == [False]


def test_start_warns_on_an_ollama_release_the_table_was_not_checked_against(
    tmp_path, monkeypatch, capsys
):
    exe, calls = _start_stubbed(tmp_path, monkeypatch, version="0.40.19")
    lab = ollama_lab.start(exe, tmp_path / "m.gguf", tmp_path / "work")
    assert lab.version == "0.40.19"
    err = capsys.readouterr().err
    assert f"[!] Ollama 0.40.19: the channel table was checked against {VERIFIED_VERSION}" in err
    assert calls.checked == [True] and calls.stopped == []


# --- the model ----------------------------------------------------------------------


def test_model_names():
    gguf = _win("models", "Qwen3-0.6B-Q8_0.gguf")
    assert model_name(gguf, NATIVE) == "seamcheck-qwen3-0.6b-q8_0-native"
    assert model_name(gguf, GO_TEMPLATE) == "seamcheck-qwen3-0.6b-q8_0-gotemplate"
    assert model_name(_win("m", "My Model+v2.gguf"), NATIVE) == "seamcheck-my-model-v2-native"
    with pytest.raises(ValueError):
        model_name(_win("m", "+++.gguf"), NATIVE)


def test_create_statuses():
    good = b'{"status":"parsing GGUF"}\n{"status":"writing manifest"}\n{"status":"success"}\n'
    assert create_statuses(200, good)[-1] == "success"
    with pytest.raises(RuntimeError, match="no such blob"):
        create_statuses(200, b'{"status":"parsing GGUF"}\n{"error":"no such blob"}\n')
    with pytest.raises(RuntimeError, match="success"):
        create_statuses(200, b'{"status":"parsing GGUF"}\n')
    with pytest.raises(RuntimeError, match="HTTP 400"):
        create_statuses(400, b'{"error":"invalid model name"}')


def test_show_capabilities():
    caps = {"capabilities": ["completion", "tools", "thinking"]}
    assert show_capabilities(caps) == ("completion", "tools", "thinking")
    assert show_capabilities({"template_source": "go_template"}) is None
    assert show_capabilities({"capabilities": ["completion", 3]}) is None
    assert show_capabilities({"capabilities": "completion"}) is None
    assert show_capabilities(None) is None


class _ShowClient:
    """Answers /api/show for the lab's two models, and notes each request."""

    def __init__(self):
        self.requests = []

    def post(self, path, body):
        self.requests.append((path, body))
        assert path == "/api/show"
        go = body["model"].endswith("-gotemplate")
        source = "go_template" if go else "gguf_chat_template"
        caps = ["completion", "tools", "thinking"] if go else ["completion", "tools"]
        return {"template_source": source, "capabilities": caps}


@pytest.mark.parametrize("mode", [NATIVE, GO_TEMPLATE])
def test_import_model_keeps_the_probed_models_capabilities(tmp_path, monkeypatch, mode):
    gguf = tmp_path / "Qwen3-0.6B-Q8_0.gguf"
    gguf.write_bytes(b"GGUF")
    sent = []

    def fake_http(port, method, path, body=None, *, headers=None, timeout=900.0):
        sent.append((method, path, json.loads(body) if isinstance(body, bytes) else None))
        if method == "HEAD":
            return 404, b""
        if path == "/api/create":
            return 200, b'{"status":"parsing GGUF"}\n{"status":"success"}\n'
        return 201, b""

    monkeypatch.setattr(ollama_lab, "_http", fake_http)
    client = _ShowClient()
    template = b"{{ .Prompt }}" if mode == GO_TEMPLATE else None
    setup = import_model(client, 11500, gguf, mode, template)
    native = "seamcheck-qwen3-0.6b-q8_0-native"
    if mode == NATIVE:
        assert setup.capabilities == ("completion", "tools")
        shown = [native]
    else:
        assert setup.capabilities == ("completion", "tools", "thinking")
        shown = [native, "seamcheck-qwen3-0.6b-q8_0-gotemplate"]
    # One /api/show per model created, the same requests as ever.
    assert [body for _, body in client.requests] == [{"model": name} for name in shown]
    creates = [body for method, path, body in sent if path == "/api/create"]
    assert [body["model"] for body in creates] == shown
    # The run gets the Go template's text exactly as Ollama got it, and only in that mode.
    if mode == GO_TEMPLATE:
        assert setup.template_text == creates[-1]["template"] == "{{ .Prompt }}"
    else:
        assert setup.template_text is None


def test_template_source_check():
    check_template_source({"template_source": "gguf_chat_template"}, "gguf_chat_template")
    with pytest.raises(RuntimeError, match="go_template"):
        check_template_source({"template_source": "go_template"}, "gguf_chat_template")
    with pytest.raises(RuntimeError, match="renderer"):
        check_template_source(
            {"template_source": "go_template", "renderer": "qwen3"}, "go_template"
        )
    with pytest.raises(RuntimeError):
        check_template_source(None, "go_template")


# --- the runner ---------------------------------------------------------------------


BS = "\\"


def test_go_unquote():
    assert go_unquote(go_quote(str(RUNNER_EXE))) == str(RUNNER_EXE)
    # Escapes built from parts: quote, backslash, newline, hex byte, rune.
    quoted = '"a' + BS + '"b' + BS + BS + "c" + BS + "n" + BS + "x41" + BS + 'u0042"'
    assert go_unquote(quoted) == 'a"b' + BS + "c\nAB"
    with pytest.raises(RunnerError):
        go_unquote("unquoted")


def test_runner_command_and_port_from_a_go_quoted_line():
    line = runner_line(CMD)
    # slog doubles every backslash of the path inside the quoted cmd value.
    assert go_quote(str(RUNNER_EXE)).strip('"') in line
    assert runner_command(line) == CMD
    assert runner_port(runner_command(line)) == 60254
    with pytest.raises(RunnerError, match="no --port"):
        runner_port("llama-server --model m --host 127.0.0.1")
    with pytest.raises(RunnerError, match="no cmd"):
        runner_command('msg="starting llama-server"')


class _Props:
    def __init__(self, model_path, port=None):
        self.model_path = model_path
        self.port = port

    def get(self, path):
        assert path == "/props"
        return {"model_path": self.model_path, "total_slots": 1}


def test_check_runner_identity_and_template_mode():
    check_runner(_Props(str(BLOB)), SHA, CMD, NATIVE)
    check_runner(_Props(str(BLOB).upper()), SHA, CMD, NATIVE)  # Windows names ignore case
    with pytest.raises(RunnerError, match="does not hold"):
        check_runner(_Props(str(WORK / "models" / "blobs" / "sha256-0000")), SHA, CMD, NATIVE)
    with pytest.raises(RunnerError, match="does not hold"):
        check_runner(_Props(None), SHA, CMD, NATIVE)
    with pytest.raises(RunnerError, match="--no-jinja"):
        check_runner(_Props(str(BLOB)), SHA, CMD, GO_TEMPLATE)
    go = CMD + " --no-jinja --chat-template chatml"
    check_runner(_Props(str(BLOB)), SHA, go, GO_TEMPLATE)
    with pytest.raises(RunnerError, match="--no-jinja"):
        check_runner(_Props(str(BLOB)), SHA, go, NATIVE)
    # On the command line either flag beats the variable, so the record's mode would be
    # wrong; llama.cpp reads a long flag's underscores as dashes.
    for flag in ("--no-chat-input-special", "--chat-input-special", "--no_chat_input_special"):
        for cmd, mode in ((CMD, NATIVE), (go, GO_TEMPLATE)):
            with pytest.raises(RunnerError, match="beats LLAMA_ARG_CHAT_INPUT_SPECIAL"):
                check_runner(_Props(str(BLOB)), SHA, f"{cmd} {flag}", mode)
    # A value that merely holds the spelling is not the flag.
    check_runner(_Props(str(BLOB)), SHA, CMD + " --alias x--chat-input-special", NATIVE)


def _watch(tmp_path, mode=NATIVE, blob=BLOB):
    log = tmp_path / "serve.log"
    log.write_bytes(b"")
    connected = []

    def connect(url):
        connected.append(url)
        return _Props(str(blob))

    return log, RunnerWatch(log, model_sha256=SHA, mode=mode, connect=connect), connected


def _append(log, text):
    with open(log, "ab") as fh:
        fh.write(text.encode("utf-8"))


def test_the_newest_runner_line_wins_and_each_start_is_checked(tmp_path):
    log, watch, connected = _watch(tmp_path)
    with pytest.raises(RunnerError, match="names no runner"):
        watch.client()
    _append(log, 'time=t level=INFO msg="Listening on 127.0.0.1:11500"\n')
    _append(log, runner_line(CMD) + "\n")
    watch.client()
    assert connected == ["http://127.0.0.1:60254"]
    watch.client()
    assert len(connected) == 1  # the same runner is not checked again
    # Ollama restarted the runner: a new line, a new port. The error line does not count.
    _append(log, 'time=t level=WARN msg="failed" error="error starting llama-server: x"\n')
    _append(log, runner_line(CMD.replace("60254", "61000"))[:40])
    watch.client()
    assert len(connected) == 1  # half a line is not a start yet
    _append(log, runner_line(CMD.replace("60254", "61000"))[40:] + "\n")
    watch.client()
    assert connected[-1] == "http://127.0.0.1:61000"
    assert watch.starts == 2
    assert watch.port == 61000
    assert watch.newest_port() == 61000


def test_a_runner_on_another_blob_is_refused(tmp_path):
    log, watch, _ = _watch(tmp_path, blob=WORK / "models" / "blobs" / "sha256-other")
    _append(log, runner_line(CMD) + "\n")
    with pytest.raises(RunnerError, match="does not hold"):
        watch.client()


# --- the record -----------------------------------------------------------------------


def test_recorded_runner_args_carry_no_local_path_and_no_port():
    args = record_args(CMD + " --no-jinja --chat-template chatml", ROOTS)
    assert args[0] == "<ollama>/lib/ollama/llama-server.exe"
    assert args[args.index("--model") + 1] == f"<work>/models/blobs/sha256-{SHA}"
    # Ollama picks each runner's port; runs compare cleanly without it.
    assert args[args.index("--port") + 1] == PORT_PLACEHOLDER
    assert "60254" not in args
    assert args[args.index("--keep") + 1] == "4"  # other values stay
    assert args[-2:] == ["--chat-template", "chatml"]
    for arg in args:
        assert not LOCAL.search(arg), arg
    assert record_args("--port", ROOTS) == ["--port"]  # a flag with no value


def test_redaction_matches_any_case_and_slash_style_and_drops_the_rest():
    mixed = str(WORK).upper().replace("\\", "/") + "/models/blobs/sha256-ab"
    foreign = str(_win("elsewhere", "model.gguf"))
    assert record_args(f"--model {mixed} --mmproj {foreign}", ROOTS) == [
        "--model",
        "<work>/models/blobs/sha256-ab",
        "--mmproj",
        "<path>",
    ]
    # A root is replaced only as a whole folder name.
    longer = str(WORK) + "-old" + "\\" + "x"
    assert record_args(longer, ROOTS) == ["<path>"]


def test_scrub_replaces_local_paths_in_any_string_of_a_record():
    blob = str(BLOB)
    record = {
        "channels": [
            {
                "control": {"ok": False, "error": f"HTTP 500 from /api/chat: open {blob}: busy"},
                "tokens": [151644, 872],
                "literal": "<|im_end|>",
            }
        ],
        "note": "see " + str(_win("Users", "someone", "notes.txt")) + " and http://127.0.0.1:11500",
    }
    clean = ollama_lab.scrub(record, ROOTS)
    error = clean["channels"][0]["control"]["error"]
    assert error == f"HTTP 500 from /api/chat: open <work>/models/blobs/sha256-{SHA}: busy"
    # Nothing marks where a path ends, so the rest of the string goes with it.
    assert clean["note"] == "see <path>"
    assert clean["channels"][0]["tokens"] == [151644, 872]
    assert clean["channels"][0]["literal"] == "<|im_end|>"
    assert record["channels"][0]["control"]["error"].startswith("HTTP 500")  # a copy


def test_scrub_leaves_no_part_of_a_path_with_a_space():
    home = _win("Users", "Jane Doe")
    roots = [(str(home / "lab"), "<work>")]
    # Outside the roots: the whole path goes, not just its first word.
    outside = f"HTTP 500 from /api/chat: open {home / 'other' / 'x.gguf'}: denied"
    assert ollama_lab.scrub(outside, roots) == "HTTP 500 from /api/chat: open <path>"
    # Inside a root, as Go's %q writes it: every backslash doubled.
    quoted = f"open {go_quote(str(home / 'lab' / 'models' / 'x'))}: busy"
    assert ollama_lab.scrub(quoted, roots) == 'open "<work>/models/x": busy'
    elsewhere = f"open {go_quote(str(home / 'other' / 'x'))}: busy"
    for text in (outside, quoted, elsewhere):
        clean = ollama_lab.scrub(text, roots)
        assert "Doe" not in clean and not LOCAL.search(clean), clean


def test_recorded_env_carries_no_local_path(tmp_path):
    env = lab_env(tmp_path)
    recorded = record_env(env, [(str(tmp_path), "<work>")])
    assert set(recorded) == {k for k in env if k.startswith(("OLLAMA_", "LLAMA_ARG_"))}
    assert recorded["OLLAMA_MODELS"] == "<work>/models"
    assert recorded["LLAMA_ARG_SLOT_SAVE_PATH"] == "<work>/slots"
    assert recorded["OLLAMA_HOST"] == "127.0.0.1:11500"
    for value in recorded.values():
        assert not LOCAL.search(value), value


class _Proc:
    def __init__(self, *, running=True, hangs=False):
        self.returncode = None if running else 0
        self.pid = 4242
        self.hangs = hangs
        self.calls = []

    def poll(self):
        return self.returncode

    def terminate(self):
        self.calls.append("terminate")
        if not self.hangs:
            self.returncode = 1

    def kill(self):
        self.calls.append("kill")
        self.returncode = 1

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("ollama", timeout)
        return self.returncode


def _lab(tmp_path, proc, mode=NATIVE, *, chat_input_special=True):
    work = tmp_path / "work"
    exe = tmp_path / "ollama" / "ollama.exe"
    (work / "slots").mkdir(parents=True)
    log = work / "serve.log"
    blob = work / "models" / "blobs" / f"sha256-{SHA}"
    cmd = f"{exe.parent / 'lib' / 'ollama' / 'llama-server.exe'} --model {blob} --port 60254"
    if mode == GO_TEMPLATE:
        cmd += " --no-jinja --chat-template chatml"
    log.write_text(runner_line(cmd) + "\n", encoding="utf-8")
    watch = RunnerWatch(log, model_sha256=SHA, mode=mode, connect=lambda url: _Props(str(blob)))
    lab = OllamaLab(
        proc=proc,
        base_url="http://127.0.0.1:11500",
        port=11500,
        exe=exe,
        work_dir=work,
        log_path=log,
        mode=mode,
        env=lab_env(work, chat_input_special=chat_input_special),
        watch=watch,
        version="0.40.19",
        model=ModelSetup(
            "seamcheck-m-gotemplate" if mode == GO_TEMPLATE else "seamcheck-m-native",
            SHA,
            "go_template" if mode == GO_TEMPLATE else "gguf_chat_template",
            "ae37" * 16 if mode == GO_TEMPLATE else None,
            1723 if mode == GO_TEMPLATE else None,
            capabilities=("completion", "tools", "thinking"),
        ),
        chat_input_special=chat_input_special,
    )
    watch.client()
    return lab


@pytest.mark.parametrize(
    "mode, chat_input_special", [(NATIVE, True), (GO_TEMPLATE, True), (NATIVE, False)]
)
def test_engine_record(tmp_path, mode, chat_input_special):
    lab = _lab(tmp_path, _Proc(), mode, chat_input_special=chat_input_special)
    engine = engine_record(lab)
    assert engine["name"] == "Ollama"
    assert engine["started_by"] == "seamcheck ollama-lab"
    assert engine["version"] == "0.40.19"
    assert engine["mode"] == (mode if chat_input_special else "native no-chat-input-special")
    assert engine["runner_starts"] == 1
    assert engine["runner"]["args"][0] == "<ollama>/lib/ollama/llama-server.exe"
    assert engine["env"]["OLLAMA_MODELS"] == "<work>/models"
    if chat_input_special:
        assert CHAT_INPUT_SPECIAL_ENV not in engine["env"]
    else:
        assert engine["env"][CHAT_INPUT_SPECIAL_ENV] == "0"
        # The option reaches the runner through its environment; its arguments stay
        # those of a default native run.
        default = engine_record(_lab(tmp_path / "default", _Proc()))
        assert engine["runner"]["args"] == default["runner"]["args"]
        assert engine["env"] == {**default["env"], CHAT_INPUT_SPECIAL_ENV: "0"}
    if mode == GO_TEMPLATE:
        assert engine["template_source"] == "go_template"
        assert engine["template_bytes"] == 1723
        assert "--no-jinja" in engine["runner"]["args"]
    else:
        assert engine["template_source"] == "gguf_chat_template"
        assert "template_sha256" not in engine and "template_bytes" not in engine
        assert "--no-jinja" not in engine["runner"]["args"]
    assert engine["capabilities"] == ["completion", "tools", "thinking"]
    assert engine["think_note"] == THINK_NOTE
    args = engine["runner"]["args"]
    assert args[args.index("--port") + 1] == PORT_PLACEHOLDER
    restarted = lab.watch.cmd.replace("60254", "61000") + " --threads 2"
    _append(lab.log_path, runner_line(restarted) + "\n")
    update_runner_record(engine, lab)
    assert engine["runner_starts"] == 2
    assert engine["runner"]["args"][-2:] == ["--threads", "2"]  # the newest runner's line
    assert "61000" not in engine["runner"]["args"]
    for value in _strings(engine):
        assert str(tmp_path) not in value
        assert not LOCAL.search(value), value


def test_an_engine_block_without_capabilities_says_so(tmp_path):
    lab = _lab(tmp_path, _Proc())
    lab.model = ModelSetup("seamcheck-m-native", SHA, "gguf_chat_template")
    assert engine_record(lab)["capabilities"] is None


def test_a_lab_built_without_the_setting_is_a_default_run():
    # As in start() and lab_env: the option only where a caller asks for it.
    defaults = {field.name: field.default for field in dataclasses.fields(OllamaLab)}
    assert defaults["chat_input_special"] is True


def test_record_mode_names_the_option_beside_the_mode():
    assert record_mode(NATIVE, True) == NATIVE
    assert record_mode(GO_TEMPLATE, True) == GO_TEMPLATE
    assert record_mode(NATIVE, False) == NATIVE_NO_CHAT_INPUT_SPECIAL
    assert NATIVE_NO_CHAT_INPUT_SPECIAL == "native no-chat-input-special"
    with pytest.raises(ValueError, match="goes with native mode only"):
        record_mode(GO_TEMPLATE, False)


def test_every_record_mode_renders_in_a_mode_of_the_lab():
    assert RENDER_MODE.keys() == set(RECORD_MODES)
    assert set(RENDER_MODE.values()) == set(MODES)
    # The option changes how the runner tokenizes, not who renders the prompt.
    assert RENDER_MODE[NATIVE_NO_CHAT_INPUT_SPECIAL] == NATIVE
    assert {mode: RENDER_MODE[mode] for mode in MODES} == {mode: mode for mode in MODES}


def _strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def test_stop_ends_ollama_by_pid_and_waits_for_the_runner_port(tmp_path, monkeypatch):
    proc = _Proc()
    lab = _lab(tmp_path, proc)
    (lab.slot_dir / SLOT_FILE).write_bytes(b"kv")
    (lab.slot_dir / "someone-elses.bin").write_bytes(b"kv")
    answers = iter([True, False])
    asked = []

    def port_in_use(port):
        asked.append(port)
        return next(answers)

    monkeypatch.setattr(ollama_lab, "port_in_use", port_in_use)
    ollama_lab.stop(lab)
    assert proc.calls == ["terminate"]
    assert asked == [60254, 60254]
    assert not (lab.slot_dir / SLOT_FILE).exists()
    assert (lab.slot_dir / "someone-elses.bin").exists()


def test_stop_kills_a_server_that_ignores_terminate(tmp_path, monkeypatch):
    proc = _Proc(hangs=True)
    lab = _lab(tmp_path, proc)
    monkeypatch.setattr(ollama_lab, "port_in_use", lambda port: False)
    ollama_lab.stop(lab)
    assert proc.calls == ["terminate", "kill"]


def test_stop_reports_a_runner_that_outlives_ollama(tmp_path, monkeypatch):
    lab = _lab(tmp_path, _Proc(running=False))
    monkeypatch.setattr(ollama_lab, "port_in_use", lambda port: True)
    with pytest.raises(RuntimeError, match="still answers"):
        ollama_lab.stop(lab, runner_timeout=0)
