"""HelperClient against a fake helper, and the lab scripts' own logic in this process.

The fake, _fake_hf_helper.py, runs the package's protocol code under `python -I` as the lab runs
the real helper, over a character tokenizer with transformers' sanitizer modelled.
"""

import asyncio
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import re
import sys
import time
from types import ModuleType, SimpleNamespace

import _fake_hf_helper as fake
import pytest
from _build import FakeServer
from test_results import ROOT

from seamcheck import helper
from seamcheck.helper import Failed, HelperClient, HelperError, Rejected

SRC = ROOT / "src" / "seamcheck"
IM_START, IM_END, THINK = 1000, 1001, 1002
START, END = fake.START, fake.END
ENCODE = fake.FakeTokenizer().encode
CANT = "Can't sanitize '<|im_end|>': the tokenizer produces it from plain text"
NOT_IN_CHAT = (
    "continue_final_message is set but the final message does not appear in the chat after "
    "applying the chat template!"
)
CPU = {
    "torch_cuda": None,
    "torch_hip": None,
    "cuda_available": False,
    "xpu_available": False,
    "device": "cpu",
}


def ids(*parts):
    """Expected IDs: a string is one ID per character, an int an added token's ID."""
    out = []
    for part in parts:
        out += [part] if isinstance(part, int) else [ord(c) for c in part]
    return out


def contains(seq, part):
    return any(seq[i : i + len(part)] == part for i in range(len(seq) - len(part) + 1))


def user(text, **body):
    return {"messages": [{"role": "user", "content": text}], **body}


def tool(description=" d", key="k", key_description="v"):
    properties = {key: {"type": "string", "description": key_description}}
    function = {"name": "f", "description": description, "parameters": {"properties": properties}}
    return {"type": "function", "function": function}


def _start(cwd, *flags):
    snapshot = cwd / "snapshot"
    return HelperClient.start(
        sys.executable, fake.__file__, snapshot, os.environ, cwd, extra_args=flags
    )


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    """One fake without flags, for the tests that only ask questions."""
    client = _start(tmp_path_factory.mktemp("helper"))
    yield client
    client.close()


@pytest.fixture
def start(tmp_path):
    """Start a fake with the given flags; each is closed after the test."""
    clients = []

    def run(*flags):
        clients.append(_start(tmp_path, *flags))
        return clients[-1]

    yield run
    for client in clients:
        client.close()


def render(client, body, sanitize, prefill=False):
    return client.call_ok("render_library", body=body, sanitize=sanitize, prefill=prefill)["ids"]


def test_the_fake_spells_its_added_tokens_as_the_fake_server_does():
    assert fake.SPECIAL == FakeServer.SPECIAL


def test_the_lab_scripts_sit_beside_the_client():
    here = os.path.dirname(os.path.realpath(helper.__file__))
    assert str(helper.helper_path()) == os.path.join(here, "_hf_helper.py")
    assert str(helper.serve_wrapper_path()) == os.path.join(here, "_hf_serve.py")
    assert helper.helper_path().is_file() and helper.serve_wrapper_path().is_file()


def test_hello_reports_the_versions_and_the_cpu(shared):
    hello = shared.hello()
    versions = {"python": platform.python_version(), **dict.fromkeys(fake.LIBRARIES, "0.0.0")}
    assert hello == {"versions": versions, **CPU}


@pytest.mark.parametrize(
    ("flags", "reason"),
    [
        (("--torch-cuda", "12.4"), "torch is built for CUDA 12.4"),
        (("--torch-hip", "6.2"), "torch is built for ROCm 6.2"),
        (("--cuda-available",), "torch sees a CUDA device"),
        (("--xpu-available",), "torch sees an XPU device"),
    ],
)
def test_hello_aborts_when_torch_could_reach_a_gpu(start, flags, reason):
    with pytest.raises(HelperError, match=f"the CPU only, but {re.escape(reason)}$"):
        start(*flags).hello()


def test_check_cpu_only_passes_a_cpu_hello():
    helper.check_cpu_only(CPU)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"device": "cuda:0"}, "the helper's device is 'cuda:0'"),
        ({"torch_cuda": "12.4", "cuda_available": True}, "CUDA 12.4; torch sees a CUDA device"),
        ({"xpu_available": 1}, "no valid xpu_available"),
        ({"torch_hip": 6.2}, "no valid torch_hip"),
    ],
)
def test_check_cpu_only_refuses(change, message):
    with pytest.raises(HelperError, match=re.escape(message)):
        helper.check_cpu_only(CPU | change)


@pytest.mark.parametrize("key", sorted(CPU))
def test_check_cpu_only_needs_every_field(key):
    with pytest.raises(HelperError):
        helper.check_cpu_only({k: v for k, v in CPU.items() if k != key})


def test_facts_describe_the_tokenizer_and_its_control_set(shared):
    facts = shared.call_ok("facts")
    # <think> is neither special nor in the template's text.
    assert facts["control_set"] == [IM_START, IM_END]
    assert facts["template_sha256"] == hashlib.sha256(fake.TEMPLATE.encode()).hexdigest()
    assert facts["template_variables"] == sorted(fake.TEMPLATE_VARIABLES)
    flags = dict.fromkeys(("lstrip", "rstrip", "normalized", "single_word"), False)
    assert facts["added_tokens"] == [
        {"id": IM_START, "content": "<|im_start|>", "special": True, **flags},
        {"id": IM_END, "content": "<|im_end|>", "special": True, **flags},
        {"id": THINK, "content": "<think>", "special": False, **flags},
    ]
    assert (facts["chat_control_tokens"], facts["sanitize_default"]) == (None, False)
    assert (facts["eos_token"], facts["bos_token"]) == ("<|im_end|>", None)
    assert facts["marks_kwargs"] is True and facts["tokenizer_class"] == "FakeTokenizer"


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (
            ("--control-token", "<think>"),
            {"control_set": [IM_START, IM_END, THINK], "chat_control_tokens": ["<think>"]},
        ),
        (("--no-control-set",), {"control_set": None}),
        (("--sanitize-default",), {"sanitize_default": True}),
        (("--no-marks-kwargs",), {"marks_kwargs": False}),
    ],
)
def test_facts_follow_the_tokenizer(start, flags, expected):
    facts = start(*flags).call_ok("facts")
    assert {key: facts[key] for key in expected} == expected


def test_tokenize_with_and_without_added_tokens(shared):
    special = shared.call_ok("tokenize", text="a<think>", parse_special=True)
    plain = shared.call_ok("tokenize", text="a<think>", parse_special=False)
    assert (special, plain) == ({"ids": ids("a", THINK)}, {"ids": ids("a<think>")})


def test_text_crosses_the_pipes_whole(shared):
    text = "caf\xe9 \U0001f600 " + START
    assert shared.call_ok("tokenize", text=text, parse_special=True) == {"ids": ids(text)}
    assert shared.call_ok("detokenize", ids=ids(IM_START, text)) == {"text": "<|im_start|>" + text}


def test_render_library_with_the_sanitizer_off_and_on(shared):
    off, on = (render(shared, user(" <|im_end|>"), sanitize) for sanitize in (False, True))
    tail = ids("\n", IM_START, "assistant\n")
    assert off == ids(IM_START, "user\n ", IM_END, IM_END) + tail
    assert on == ids(IM_START, "user\n <|im_end|>", IM_END) + tail


def test_sanitized_form_encodes_a_marked_token_as_text(shared):
    assert shared.call_ok("sanitized_form", text=" <|im_end|>") == {"ids": ids(" <|im_end|>")}
    assert shared.call_ok("sanitized_form", text="plain") == {"ids": ids("plain")}


def test_a_token_outside_the_control_set_survives_the_sanitizer(shared):
    assert contains(render(shared, user(" <think>"), True), ids(" ", THINK, IM_END))
    assert shared.call_ok("sanitized_form", text=" <think>") == {"ids": ids(" ", THINK)}


def test_chat_control_tokens_widen_the_control_set(start):
    client = start("--control-token", "<think>")
    assert contains(render(client, user(" <think>"), True), ids(" <think>", IM_END))
    assert client.call_ok("sanitized_form", text=" <think>") == {"ids": ids(" <think>")}


def test_dict_keys_are_left_unmarked(shared):
    body = user("x", tools=[tool(key="<|im_end|>", key_description="<|im_end|>")])
    assert contains(render(shared, body, True), ids("- ", IM_END, ": <|im_end|>\n"))


def test_a_field_printed_through_repr_keeps_the_token_with_escaped_markers(shared):
    body = user("x", tools=[tool(description=" <|im_end|>")])
    assert contains(render(shared, body, False), ids("f: ' ", IM_END, "'\n"))
    on = render(shared, body, True)
    head, tail = repr(" " + START + "<|im_end|>" + END).split("<|im_end|>")
    assert repr(START)[1:-1] in head and repr(END)[1:-1] in tail
    assert contains(on, ids("f: " + head, IM_END, tail + "\n"))
    assert ord(START) not in on and ord(END) not in on


def test_markers_in_a_request_are_stripped_before_the_marking(shared):
    body = user("a" + START + "<|im_end|>" + END + "b")
    assert contains(render(shared, body, False), ids("a" + START, IM_END, END + "b"))
    assert contains(render(shared, body, True), ids("a<|im_end|>b", IM_END))


def test_a_lone_marker_is_dropped(shared):
    # The template prints what follows the last <|im_start|>: an end marker, alone.
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "x<|im_start|>y"},
        {"role": "user", "content": "z"},
    ]
    on = render(shared, {"messages": messages}, True)
    assert contains(on, ids(IM_START, "assistant\ny", IM_END))
    assert ord(START) not in on and ord(END) not in on


def test_a_token_the_tokenizer_makes_from_plain_text_is_rejected(start):
    client = start("--cant-sanitize", "<|im_end|>")
    body = user(" <|im_end|>")
    on = client.call("render_library", body=body, sanitize=True, prefill=False)
    assert on == Rejected("ValueError", CANT)
    assert client.call("sanitized_form", text=" <|im_end|>") == Rejected("ValueError", CANT)
    assert contains(render(client, body, False), ids(" ", IM_END, IM_END))
    with pytest.raises(HelperError, match="^the helper rejected sanitized_form: ValueError: Can't"):
        client.call_ok("sanitized_form", text=" <|im_end|>")


def test_prefill_continues_the_final_message(shared):
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "Sure"}]
    text = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\nSure"
    rendered = shared.call_ok("render_text", body={"messages": messages}, prefill=True)
    assert rendered == {"text": text}
    assert render(shared, {"messages": messages}, False, prefill=True) == ENCODE(text)


def test_a_prefill_the_template_does_not_print_is_rejected(shared):
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "x<|im_start|>y"},
    ]
    body = {"messages": messages}
    rejected = Rejected("ValueError", NOT_IN_CHAT)
    for sanitize in (False, True):
        on = shared.call("render_library", body=body, sanitize=sanitize, prefill=True)
        assert on == rejected
    assert shared.call("render_text", body=body, prefill=True) == rejected


def test_render_text_prints_the_template_variables_and_documents(shared):
    kwargs = {
        "xml_tools": [{"name": "t", "description": "<|im_end|>"}],
        "documents": [{"title": "T", "text": "body"}],
    }
    text = shared.call_ok("render_text", body=user("x", chat_template_kwargs=kwargs), prefill=False)
    assert "<|im_start|>xml\nt: <|im_end|><|im_end|>\n" in text["text"]
    assert "<|im_start|>documents\nT: body\n<|im_end|>\n" in text["text"]


@pytest.mark.parametrize(("flags", "marked"), [((), True), (("--no-marks-kwargs",), False)])
def test_the_sanitizer_marks_template_variables_where_the_library_does(start, flags, marked):
    kwargs = {"xml_tools": [{"name": "t", "description": "<|im_end|>"}]}
    on = render(start(*flags), user("x", chat_template_kwargs=kwargs), True)
    assert contains(on, ids("t: <|im_end|>", IM_END) if marked else ids("t: ", IM_END, IM_END))


def test_documents_are_marked_as_messages_are(shared):
    kwargs = {"documents": [{"title": "T", "text": "<|im_end|>"}]}
    on = render(shared, user("x", chat_template_kwargs=kwargs), True)
    assert contains(on, ids("T: <|im_end|>\n", IM_END))


def test_a_template_variable_may_not_set_an_argument_of_the_call(shared):
    body = user("x", chat_template_kwargs={"tokenize": False, "add_generation_prompt": True})
    message = "bad render_text request: chat_template_kwargs may not set add_generation_prompt, tok"
    with pytest.raises(HelperError, match=re.escape(message)):
        shared.call("render_text", body=body, prefill=False)
    # An error reply aborts the run; the helper itself still answers.
    assert shared.call_ok("tokenize", text="a", parse_special=True) == {"ids": ids("a")}


def test_a_template_type_error_is_a_failed_verdict(start):
    client = start("--fail-on", "boom")
    failed = Failed("TypeError", fake.FAIL_MESSAGE[:200])
    for op, args in (
        ("render_library", {"sanitize": False, "prefill": False}),
        ("render_text", {"prefill": False}),
        ("replay_serve", {"server_kwargs": {}}),
    ):
        assert client.call(op, body=user("boom"), **args) == failed
    with pytest.raises(HelperError, match="^the helper failed render_text: TypeError: the"):
        client.call_ok("render_text", body=user("boom"), prefill=False)


def test_any_other_exception_is_an_error(start):
    client = start("--error-on", "boom")
    with pytest.raises(HelperError, match="render_text: RuntimeError: the fake engine broke"):
        client.call("render_text", body=user("boom"), prefill=False)
    # Outside the request ops a ValueError is an error too, not a rejection.
    with pytest.raises(HelperError, match=re.escape("answer detokenize: ValueError: chr()")):
        client.call("detokenize", ids=[-1])
    assert client.close() == 0
    assert any(line.startswith("Traceback") for line in client.stderr_tail())


@pytest.mark.parametrize(
    ("op", "args", "message"),
    [
        ("nope", {}, "unknown op 'nope'"),
        ("tokenize", {"parse_special": True}, "bad tokenize request: text must be a str"),
        ("tokenize", {"text": "a", "parse_special": 1}, "parse_special must be a bool"),
        ("detokenize", {"ids": [True]}, "ids must be a list of token IDs"),
        ("render_text", {"body": {"messages": []}, "prefill": False}, "a non-empty list"),
        ("render_text", {"body": user("x"), "prefill": "no"}, "prefill must be a bool"),
        ("replay_serve", {"body": {}, "server_kwargs": {}}, "body.messages must be a list"),
    ],
)
def test_a_request_outside_the_protocol_is_an_error(shared, op, args, message):
    with pytest.raises(HelperError, match=re.escape(message)):
        shared.call(op, **args)


def test_id_is_the_protocols_own_field(shared):
    with pytest.raises(ValueError, match="id is the protocol's own field"):
        shared.call("tokenize", id=7, text="a", parse_special=True)


def test_replay_serve_builds_the_prompt_as_serve_does(shared):
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"k": "v"}'}}
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
        },
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "unsent", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "r"},
    ]
    text = (
        "<|im_start|>system\na b<|im_end|>\n<|im_start|>user\nq<|im_end|>\n"
        "<|im_start|>assistant\n\nf(k=v)<|im_end|>\n<|im_start|>tool\nr<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    replay = shared.call_ok("replay_serve", body={"messages": messages}, server_kwargs={})
    assert replay == {"ids": ENCODE(text)}


def test_replay_serve_nests_a_flat_tool_as_chat_completions_send_it(shared):
    nested = tool()
    flat = {"type": "function", **nested["function"]}
    replays = [
        shared.call_ok("replay_serve", body=user("x", tools=[t]), server_kwargs={})
        for t in (nested, flat)
    ]
    assert replays[0] == replays[1]
    assert contains(replays[0]["ids"], ids("f: ' d'\n- k: v\n"))


def test_replay_serve_puts_the_request_kwargs_over_the_servers(shared):
    on, off = {"sanitize_control_tokens": True}, {"sanitize_control_tokens": False}
    sanitized, raw = ids(" <|im_end|>", IM_END), ids(" ", IM_END, IM_END)
    body = user(" <|im_end|>")
    assert contains(shared.call_ok("replay_serve", body=body, server_kwargs=on)["ids"], sanitized)
    assert contains(shared.call_ok("replay_serve", body=body, server_kwargs={})["ids"], raw)
    body = user(" <|im_end|>", chat_template_kwargs=off)
    assert contains(shared.call_ok("replay_serve", body=body, server_kwargs=on)["ids"], raw)


def test_replay_serve_follows_the_tokenizers_default(start):
    client = start("--sanitize-default")
    replay = client.call_ok("replay_serve", body=user(" <|im_end|>"), server_kwargs={})
    assert contains(replay["ids"], ids(" <|im_end|>", IM_END))


def test_replay_serve_rejects_tool_arguments_that_are_not_json(shared):
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{"}}
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "tool_calls": [call]}]
    replay = shared.call("replay_serve", body={"messages": messages}, server_kwargs={})
    assert isinstance(replay, Rejected) and replay.kind == "JSONDecodeError"


def test_a_helper_that_does_not_answer_in_time_is_stopped(start):
    client = start("--hang-on", "facts")
    began = time.monotonic()
    with pytest.raises(HelperError, match="^no reply to facts within 1 s; the helper was stopped$"):
        client.call("facts", timeout=1)
    assert time.monotonic() - began < 30
    client.proc.wait(timeout=30)
    with pytest.raises(HelperError, match="^no reply to facts"):
        client.call("hello")


def test_a_helper_that_dies_mid_request(start):
    client = start("--die-on", "facts")
    assert client.hello()["device"] == "cpu"
    with pytest.raises(HelperError, match="^the helper exited with code 3 before it answered"):
        client.call("facts")
    with pytest.raises(HelperError, match="before it answered facts$"):
        client.call("tokenize", text="a", parse_special=True)


@pytest.mark.parametrize(
    ("flag", "message"),
    [
        ("--garbage-on", "the helper's reply to facts is not JSON"),
        ("--wrong-id-on", "the helper answered request -1, not 1"),
    ],
)
def test_a_reply_outside_the_protocol_stops_the_helper(start, flag, message):
    client = start(flag, "facts")
    with pytest.raises(HelperError, match=f"^{re.escape(message)}$"):
        client.call("facts")
    client.proc.wait(timeout=30)
    with pytest.raises(HelperError, match=f"^{re.escape(message)}$"):
        client.call("hello")


def test_what_libraries_print_goes_to_stderr_not_the_replies(start):
    client = start("--noise")
    assert client.hello()["device"] == "cpu"
    assert client.call_ok("tokenize", text="a", parse_special=True) == {"ids": ids("a")}
    assert client.close() == 0
    tail = client.stderr_tail()
    for where in ("start-up", "hello", "tokenize"):
        assert any(line.startswith(f"fake library: print in {where} ") for line in tail)
        assert f"fake library: fd 1 in {where}" in tail


def test_close_ends_the_helper_and_later_calls_fail(start):
    client = start()
    assert client.close() == 0
    assert client.close() == 0
    with pytest.raises(HelperError, match="^the helper is closed$"):
        client.hello()


def test_the_client_closes_as_a_context_manager(tmp_path):
    with _start(tmp_path) as client:
        assert client.hello()["device"] == "cpu"
    assert client.proc.returncode == 0


FACTS = {
    "tokenizer_class": "T",
    "added_tokens": [],
    "template_sha256": "0" * 64,
    "template_variables": [],
    "chat_control_tokens": None,
    "sanitize_default": None,
    "control_set": None,
    "marks_kwargs": True,
    "eos_token": None,
    "bos_token": None,
}


@pytest.mark.parametrize(
    ("op", "reply", "message"),
    [
        ("tokenize", {"ok": {"ids": [1, "2"]}}, "tokenize result holds no list of token IDs"),
        ("replay_serve", {"ok": {"ids": [True]}}, "replay_serve result holds no list"),
        ("render_text", {"ok": {"text": 3}}, "render_text result holds no text"),
        ("detokenize", {"ok": []}, "detokenize result is not an object"),
        ("facts", {"ok": {}}, "facts have no valid tokenizer_class"),
        ("facts", {"ok": FACTS | {"control_set": ["1"]}}, "control set is not a list of token"),
        ("facts", {"ok": FACTS | {"added_tokens": [{"id": 1}]}}, "a malformed added token"),
        ("hello", {"ok": {}}, "hello has no valid torch_cuda"),
        ("render_text", {"failed": {"kind": "TypeError"}}, "reply has no kind and message"),
        ("render_text", {"answer": {}}, "none of ok, rejected, failed and error"),
        ("facts", {"error": "boom\nmore"}, "the helper could not answer facts: boom"),
    ],
)
def test_a_reply_of_the_wrong_shape_aborts(op, reply, message):
    with pytest.raises(HelperError, match=re.escape(message)):
        helper._outcome(op, {"id": 1, **reply})


def test_a_long_message_is_cut_to_its_first_line():
    reply = {"id": 1, "failed": {"kind": "TypeError", "message": "x" * 300 + "\nmore"}}
    assert helper._outcome("render_text", reply) == Failed("TypeError", "x" * 200)
    assert helper._outcome("facts", {"id": 1, "ok": FACTS}) == FACTS


@pytest.mark.skipif(importlib.util.find_spec("torch") is not None, reason="torch is installed")
def test_the_real_helper_runs_isolated_on_the_standard_library(tmp_path):
    path = helper.helper_path()
    with HelperClient.start(sys.executable, path, tmp_path, os.environ, tmp_path) as client:
        hello = client.hello()
        if importlib.util.find_spec("transformers") is None:
            with pytest.raises(HelperError, match="answer facts: ModuleNotFoundError"):
                client.call("facts")
    assert hello["versions"]["torch"] is None and hello["device"] == "cpu"
    assert client.proc.returncode == 0


def _load(stem):
    spec = importlib.util.spec_from_file_location(f"lab_script{stem}", SRC / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


@pytest.fixture(scope="module")
def protocol():
    return _load("_hf_helper")


def _raises(exc):
    def op(request):
        raise exc

    return op


def test_the_protocol_answers_each_line_in_order(protocol, monkeypatch):
    class TemplateError(Exception):
        pass

    class UndefinedError(TemplateError):
        pass

    jinja2 = _module("jinja2.exceptions", TemplateError=TemplateError)
    monkeypatch.setitem(sys.modules, "jinja2.exceptions", jinja2)
    ops = {
        "detokenize": lambda request: {"text": "caf\xe9"},
        "render_text": _raises(ValueError("Can't sanitize 'x'\nsecond line")),
        "render_library": _raises(UndefinedError("'tools' is undefined")),
        "replay_serve": _raises(TypeError("t" * 300)),
        "facts": _raises(ValueError("not a verdict here")),
        "hello": _raises(KeyError("k")),
        "tokenize": lambda request: {"ids": {1}},
        "sanitized_form": _raises(protocol.BadRequest("text must be a str")),
    }
    lines = [
        b'{"id": 1, "op": "detokenize"}\n',
        b"\n",
        b'{"id": 2, "op": "render_text"}\n',
        b'{"id": 3, "op": "render_library"}\n',
        b'{"id": 4, "op": "replay_serve"}\n',
        b'{"id": 5, "op": "facts"}\n',
        b'{"id": 6, "op": "hello"}\n',
        b'{"id": 7, "op": "tokenize"}\n',
        b'{"id": 8, "op": "sanitized_form"}\n',
        b'{"id": 9, "op": "nope"}\n',
        b'{"id": true, "op": "hello"}\n',
        b"[1]\n",
        b"{\n",
        b"\xff\n",
    ]
    out = io.BytesIO()
    protocol.serve(ops, lines, out)
    assert out.getvalue().isascii()
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    not_json = "the reply is not JSON (TypeError: Object of type set is not JSON serializable)"
    assert replies[:-2] == [
        {"id": 1, "ok": {"text": "caf\xe9"}},
        {"id": 2, "rejected": {"kind": "ValueError", "message": "Can't sanitize 'x'"}},
        {"id": 3, "failed": {"kind": "UndefinedError", "message": "'tools' is undefined"}},
        {"id": 4, "failed": {"kind": "TypeError", "message": "t" * 200}},
        {"id": 5, "error": "ValueError: not a verdict here"},
        {"id": 6, "error": "KeyError: 'k'"},
        {"id": 7, "error": not_json},
        {"id": 8, "error": "bad sanitized_form request: text must be a str"},
        {"id": 9, "error": "unknown op 'nope'"},
        {"id": None, "error": "a request needs an integer id"},
        {"id": None, "error": "a request must be a JSON object"},
    ]
    assert [reply["id"] for reply in replies[-2:]] == [None, None]
    assert all(reply["error"].startswith("a request line is not JSON") for reply in replies[-2:])


def test_flat_ids_takes_one_sequence(protocol):
    tensor = SimpleNamespace(tolist=lambda: [[1, 2]])
    batch = SimpleNamespace(tolist=lambda: [[1], [2]])
    assert protocol.flat_ids(tensor) == [1, 2]
    assert protocol.flat_ids([3, 4]) == [3, 4]
    assert protocol.flat_ids([]) == []
    with pytest.raises(RuntimeError, match="one sequence of token IDs, got 2"):
        protocol.flat_ids(batch)


@pytest.mark.parametrize(
    ("torch", "fields"),
    [
        (
            {
                "version": SimpleNamespace(cuda="12.4", hip=None),
                "cuda": SimpleNamespace(is_available=lambda: True),
                "xpu": SimpleNamespace(is_available=lambda: True),
            },
            {"torch_cuda": "12.4", "cuda_available": True, "xpu_available": True},
        ),
        (
            {
                "version": SimpleNamespace(cuda=None),
                "cuda": SimpleNamespace(is_available=lambda: False),
            },
            {},
        ),
    ],
)
def test_the_real_hello_reads_its_gpu_fields_from_torch(protocol, monkeypatch, torch, fields):
    def version(name):
        if name == "jinja2":
            raise importlib.metadata.PackageNotFoundError(name)
        return "1.0"

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setitem(sys.modules, "torch", _module("torch", **torch))
    hello = protocol.Helper("snapshot").hello({})
    versions = {"python": platform.python_version(), **dict.fromkeys(protocol.LIBRARIES, "1.0")}
    assert hello == {"versions": versions | {"jinja2": None}, **CPU, **fields}


def test_the_real_hello_imports_no_torch_that_is_not_installed(protocol, monkeypatch):
    def version(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setitem(sys.modules, "torch", None)  # an import would raise
    hello = protocol.Helper("snapshot").hello({})
    versions = {"python": platform.python_version(), **dict.fromkeys(protocol.LIBRARIES)}
    assert hello == {"versions": versions, **CPU}


@pytest.mark.parametrize("arity", [1, 2, 3])
def test_sanitized_form_calls_encode_marked_chat_as_the_release_defines_it(
    protocol, monkeypatch, arity
):
    calls = []

    def encode_old(tokenizer, chat, markers_re):
        calls.append((chat, markers_re))
        return [[5, 6]]

    def encode_new(tokenizer, chat):
        calls.append((chat,))
        return [5, 6]

    def encode_odd(tokenizer):
        raise AssertionError("never called")

    encoders = {1: encode_odd, 2: encode_new, 3: encode_old}
    ctu = _module(
        "transformers.utils.chat_template_utils",
        _get_control_token_patterns=lambda control: (f"control {list(control)}", "markers"),
        mark_control_tokens=lambda text, control_re: f"{control_re}: {text}",
        encode_marked_chat=encoders[arity],
    )
    monkeypatch.setitem(sys.modules, ctu.__name__, ctu)
    worker = protocol.Helper("snapshot")
    worker._tokenizer = SimpleNamespace(
        get_chat_template=lambda: "T", _get_control_tokens=lambda template: [template + "1"]
    )
    if arity == 1:
        with pytest.raises(RuntimeError, match="takes 1 arguments, not 2 or 3"):
            worker.sanitized_form({"text": "x"})
        return
    assert worker.sanitized_form({"text": "x"}) == {"ids": [5, 6]}
    marked = "control ['T1']: x"
    assert calls == ([(marked,)] if arity == 2 else [(marked, "markers")])


@pytest.fixture
def serve(monkeypatch):
    """_hf_serve.py over a fake transformers whose EngineClient records what reaches the model."""
    seen, apps, answers = [], [], []

    class EngineClient:
        def __init__(self):
            self.managed_process = SimpleNamespace(pid=4321)

        def start(self):
            return "started"

        async def generate_non_streaming(self, inputs, *args, **kwargs):
            seen.append((inputs, args, kwargs))
            return "answer"

        def generate_streaming(self, *args, **kwargs):
            return "stream"

    def app(args):
        apps.append(args)
        engine = EngineClient()
        answers.append(engine.start())
        engine.start()  # a second start of the same process is not recorded again
        prompt = SimpleNamespace(tolist=lambda: [[5, 6]])
        answers.append(asyncio.run(engine.generate_non_streaming({"input_ids": prompt}, "x")))

    modules = [
        _module("transformers", __version__="0.0.0"),
        _module("transformers.cli.serving.model_manager", EngineClient=EngineClient),
        _module("transformers.cli.transformers", app=app),
    ]
    for module in modules:
        monkeypatch.setitem(sys.modules, module.__name__, module)
    wrapper = _load("_hf_serve")
    return SimpleNamespace(
        wrapper=wrapper, engine=EngineClient, seen=seen, apps=apps, answers=answers
    )


def _capture(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_serve_wrapper_records_each_prompt_and_runs_serve_through_its_app(serve, tmp_path):
    capture = tmp_path / "capture.jsonl"
    assert serve.wrapper.main([str(capture), "--", "model", "--device", "cpu"]) == 0
    assert serve.apps == [["serve", "model", "--device", "cpu"]]
    assert _capture(capture) == [
        {"hello": {"transformers": "0.0.0", "pid": os.getpid()}},
        {"model_pid": 4321},
        {"seq": 1, "input_ids": [5, 6]},
    ]
    # The model gets the call unchanged, and the server its answer.
    assert [(args, kwargs) for _, args, kwargs in serve.seen] == [(("x",), {})]
    assert serve.answers == ["started", "answer"]


def test_the_serve_wrapper_refuses_a_batch_and_a_stream(serve, tmp_path):
    capture = tmp_path / "capture.jsonl"
    serve.wrapper.install(str(capture))
    engine = serve.engine()
    with pytest.raises(RuntimeError, match="expected one sequence, got 2"):
        asyncio.run(engine.generate_non_streaming({"input_ids": [[1], [2]]}))
    with pytest.raises(RuntimeError, match="send stream false"):
        engine.generate_streaming({"input_ids": [1]})
    assert asyncio.run(engine.generate_non_streaming({"input_ids": [7]})) == "answer"
    assert _capture(capture) == [{"seq": 1, "input_ids": [7]}]
    assert len(serve.seen) == 1


def test_the_serve_wrapper_needs_a_separator_and_a_fresh_capture(serve, tmp_path, capsys):
    capture = tmp_path / "capture.jsonl"
    assert serve.wrapper.main([str(capture), "model"]) == 2
    assert serve.wrapper.main([]) == 2
    capture.write_text('{"seq": 1, "input_ids": []}\n', encoding="utf-8")
    assert serve.wrapper.main([str(capture), "--", "model"]) == 2
    assert "must be new or empty" in capsys.readouterr().err
    assert serve.apps == []
    assert _capture(capture) == [{"seq": 1, "input_ids": []}]
