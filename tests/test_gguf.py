import io
import struct

import pytest
from _build import ARRAY, I32, STRING, U32, gguf_bytes, tiny_model

from seamcheck.gguf import GGUFError, read_vocab, read_vocab_from

TOKENS = ["a", "<|end|>", "<think>", "b", "<0x0A>"]
TYPES = [1, 3, 4, 1, 6]


def test_reads_tokens_types_and_template():
    vocab = read_vocab_from(io.BytesIO(tiny_model(TOKENS, TYPES, template="T")))
    assert vocab.tokens == TOKENS
    assert vocab.token_types == TYPES
    assert vocab.chat_template == "T"
    assert vocab.metadata["general.architecture"] == "tiny"
    assert vocab.metadata["tokenizer.ggml.eos_token_id"] == 1
    assert vocab.metadata["gguf.version"] == 3


def test_skips_arrays_it_does_not_need():
    vocab = read_vocab_from(io.BytesIO(tiny_model(TOKENS, TYPES)))
    assert "tokenizer.ggml.merges" not in vocab.metadata
    assert "nested.example" not in vocab.metadata


def test_special_tokens_are_control_and_user_defined_only():
    vocab = read_vocab_from(io.BytesIO(tiny_model(TOKENS, TYPES)))
    special = vocab.special_tokens()
    assert [(t.id, t.text, t.type) for t in special] == [
        (1, "<|end|>", "CONTROL"),
        (2, "<think>", "USER_DEFINED"),
    ]
    assert vocab.id_of("<think>") == 2
    assert vocab.id_of("b") is None


def test_special_looking_candidates():
    tokens = ["a", "</s>", "<|im_end|>", "[EOS]", "Ġ<b>", "<x y>", "<" + "z" * 70 + ">", "<>"]
    types = [1, 1, 3, 1, 1, 1, 1, 1]
    vocab = read_vocab_from(io.BytesIO(tiny_model(tokens, types)))
    # Typed specials, byte-level BPE spellings, spaces, very long and empty names are out.
    assert vocab.special_looking() == [(1, "</s>"), (3, "[EOS]")]


def test_reads_from_a_file(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(tiny_model(TOKENS, TYPES))
    assert read_vocab(path).tokens == TOKENS


def test_version_2_is_accepted():
    data = gguf_bytes(
        [
            ("tokenizer.ggml.tokens", ARRAY, (STRING, ["x"])),
            ("tokenizer.ggml.token_type", ARRAY, (I32, [1])),
        ],
        version=2,
    )
    assert read_vocab_from(io.BytesIO(data)).tokens == ["x"]


@pytest.mark.parametrize(
    "data, message",
    [
        (gguf_bytes([], magic=b"GGUX"), "bad magic"),
        (gguf_bytes([], version=1), "version 1"),
        (gguf_bytes([("general.name", STRING, "x")]), "no tokenizer"),
        (
            gguf_bytes(
                [
                    ("tokenizer.ggml.tokens", ARRAY, (STRING, ["x", "y"])),
                    ("tokenizer.ggml.token_type", ARRAY, (I32, [1])),
                ]
            ),
            "differ in length",
        ),
        (tiny_model(TOKENS, TYPES)[:-5], "unexpected end"),
    ],
)
def test_rejects_bad_files(data, message):
    with pytest.raises(GGUFError, match=message):
        read_vocab_from(io.BytesIO(data))


def test_rejects_implausible_lengths():
    huge_string = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 40)
    with pytest.raises(GGUFError, match="implausible"):
        read_vocab_from(io.BytesIO(huge_string))
    key = struct.pack("<Q", 1) + b"k"
    huge_array = (
        b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + key + struct.pack("<IIQ", ARRAY, U32, 1 << 40)
    )
    with pytest.raises(GGUFError, match="implausible"):
        read_vocab_from(io.BytesIO(huge_array))


def test_rejects_unknown_value_type():
    key = struct.pack("<Q", 1) + b"k"
    data = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + key + struct.pack("<I", 99)
    with pytest.raises(GGUFError, match="unknown GGUF value type"):
        read_vocab_from(io.BytesIO(data))
