"""Report what vllm-lab checks about the distro's vLLM venv, as one JSON object on stdout.

seamcheck never imports this file: the launcher (_vllm_render.py) writes it into the run folder
and runs it with the venv's Python and the server's environment. It ships in the package so that
every record's source hash covers it. vllm and torch are imported inside functions through
importlib; the module itself needs only the standard library.

Usage: <venv>/bin/python -I _vllm_facts.py --lock FILE

Before anything heavy is imported, the script keeps a copy of fd 1 for its answer and points
fd 1 at fd 2: whatever a library prints, vLLM's log included, goes to stderr. The answer is one
JSON object, written with ensure_ascii=True:

  versions {python, vllm, transformers, tokenizers, jinja2, torch, huggingface_hub}: the
      installed distributions, from importlib.metadata; null when one is missing.
  device: vllm.platforms.current_platform.device_type, the platform the server would pick;
      null without vllm.
  torch_cuda, torch_hip, cuda_available, xpu_available: torch.version.cuda and .hip, and
      whether torch sees a CUDA or an XPU device, as the helper's hello reports them.
  zentorch: whether zentorch is importable; with it, vLLM would pick its Zen CPU platform.
  entry_points: {distribution: {group: [names]}} for every entry point in a vllm.* group.
  lock_sha256: the sha256 of FILE; null when it is not a file.
  date: datetime.now().strftime("%d %B %Y"), the form a chat template's strftime_now gets;
      now: the local time, to the second, with its offset; tz: the TZ variable.
  Lab-only: cpu_flags {avx2, avx512f} of the first processor (null without them in
      /proc/cpuinfo), kernel (the release), dxg (whether /dev/dxg exists), wsl_interop (the
      first line of the WSLInterop binfmt entry) and wsl_lib (the listing of /usr/lib/wsl/lib),
      each null where the file is missing.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib
import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import sys
from typing import IO, Any

LIBRARIES = ("vllm", "transformers", "tokenizers", "jinja2", "torch", "huggingface_hub")
CPU_FLAGS = ("avx2", "avx512f")
CPUINFO = "/proc/cpuinfo"
# WSL's GPU device and libraries, and its interop entry: recorded, never refused.
DXG = "/dev/dxg"
WSL_INTEROP = "/proc/sys/fs/binfmt_misc/WSLInterop"
WSL_LIB = "/usr/lib/wsl/lib"


def answer_stream() -> IO[bytes]:
    """Keep fd 1 for the answer and point fd 1 at stderr. Call it before anything heavy loads."""
    answer_fd = os.dup(1)
    os.dup2(2, 1)
    # A library's print must not fail the script, whatever the console's encoding.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    return os.fdopen(answer_fd, "wb")


def versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


def device_type(installed: bool) -> str | None:
    """The device type of the platform vLLM picks, as the server would pick it."""
    if not installed:
        return None
    platforms = importlib.import_module("vllm.platforms")
    return str(platforms.current_platform.device_type)


def torch_facts(installed: bool) -> dict[str, Any]:
    """torch's build and the devices it sees, as the helper's hello reports them."""
    facts: dict[str, Any] = {
        "torch_cuda": None,
        "torch_hip": None,
        "cuda_available": False,
        "xpu_available": False,
    }
    if installed:
        torch = importlib.import_module("torch")
        xpu = getattr(torch, "xpu", None)
        facts["torch_cuda"] = _optional_str(torch.version.cuda)
        facts["torch_hip"] = _optional_str(getattr(torch.version, "hip", None))
        facts["cuda_available"] = bool(torch.cuda.is_available())
        facts["xpu_available"] = bool(xpu is not None and xpu.is_available())
    return facts


def entry_points() -> dict[str, dict[str, list[str]]]:
    """The names of every entry point in a vllm.* group, by distribution, then by group."""
    found: dict[str, dict[str, list[str]]] = {}
    for dist in importlib.metadata.distributions():
        for point in dist.entry_points:
            if point.group.startswith("vllm."):
                groups = found.setdefault(str(dist.name), {})
                groups.setdefault(point.group, []).append(point.name)
    return {
        name: {group: sorted(names) for group, names in sorted(groups.items())}
        for name, groups in sorted(found.items())
    }


def lock_sha256(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def date_facts(now: datetime.datetime) -> dict[str, str | None]:
    """The date as strftime_now("%d %B %Y") renders it at `now`, `now` with its offset, and TZ."""
    return {
        "date": now.strftime("%d %B %Y"),
        "now": now.isoformat(timespec="seconds"),
        "tz": os.environ.get("TZ"),
    }


def cpu_flags(cpuinfo: str | None) -> dict[str, bool] | None:
    """Whether the first processor /proc/cpuinfo lists has each of CPU_FLAGS."""
    for line in (cpuinfo or "").splitlines():
        key, colon, value = line.partition(":")
        if colon and key.strip() == "flags":
            flags = set(value.split())
            return {flag: flag in flags for flag in CPU_FLAGS}
    return None


def _text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except FileNotFoundError:
        return None


def _listing(path: str) -> list[str] | None:
    try:
        return sorted(os.listdir(path))
    except FileNotFoundError:
        return None


def lab_facts() -> dict[str, Any]:
    """The distro's lab-only facts, for labfacts.json and never a record."""
    interop = _text(WSL_INTEROP)
    return {
        "cpu_flags": cpu_flags(_text(CPUINFO)),
        "kernel": platform.release(),
        "dxg": os.path.exists(DXG),
        "wsl_interop": None if interop is None else (interop.splitlines() or [""])[0],
        "wsl_lib": _listing(WSL_LIB),
    }


def collect(lock: str) -> dict[str, Any]:
    """The whole answer, in the order the module's docstring gives it."""
    found = versions()
    answer: dict[str, Any] = {"versions": found, "device": device_type(found["vllm"] is not None)}
    answer.update(torch_facts(found["torch"] is not None))
    answer["zentorch"] = importlib.util.find_spec("zentorch") is not None
    answer["entry_points"] = entry_points()
    answer["lock_sha256"] = lock_sha256(lock)
    answer.update(date_facts(datetime.datetime.now().astimezone()))
    answer.update(lab_facts())
    return answer


def main(argv: list[str] | None = None) -> int:
    answer = answer_stream()
    parser = argparse.ArgumentParser(
        prog="_vllm_facts.py", description="facts about the distro's vLLM venv, for vllm-lab"
    )
    parser.add_argument("--lock", required=True, help="the venv's hash lock")
    args = parser.parse_args(argv)
    answer.write(json.dumps(collect(args.lock), ensure_ascii=True).encode("ascii") + b"\n")
    answer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
