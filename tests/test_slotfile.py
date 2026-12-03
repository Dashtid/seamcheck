import struct

import pytest
from _build import slot_bytes

from seamcheck.slotfile import SlotFileError, parse_slot_bytes, read_slot_file


def test_packed_state_format():
    st = parse_slot_bytes(slot_bytes([151644, 872, 198], media=()))
    assert st.tokens == [151644, 872, 198]
    assert st.file_version == 4
    assert st.state_version == 1
    assert st.media_positions == []


def test_packed_state_with_media_positions():
    st = parse_slot_bytes(slot_bytes([1, 2, 3], media=(1,)))
    assert st.tokens == [1, 2, 3]
    assert st.media_positions == [1]


def test_plain_token_list_from_older_servers():
    st = parse_slot_bytes(slot_bytes([5, 6, 7], packed=False, file_version=2))
    assert st.tokens == [5, 6, 7]
    assert st.state_version is None
    assert st.file_version == 2


def test_empty_slot():
    assert parse_slot_bytes(slot_bytes([], packed=False)).tokens == []
    assert parse_slot_bytes(slot_bytes([])).tokens == []


def test_reads_only_the_token_block(tmp_path):
    path = tmp_path / "slot.bin"
    path.write_bytes(slot_bytes([9, 8, 7]) + b"\xff" * 4096)
    assert read_slot_file(path).tokens == [9, 8, 7]


@pytest.mark.parametrize(
    "data, message",
    [
        (b"\x00" * 8, "too short"),
        (slot_bytes([1], magic=0x12345678), "bad magic"),
        (slot_bytes([1, 2])[:20], "ends inside the token block"),
        (slot_bytes([1], state_version=7), "version 7"),
        (struct.pack("<III", 0x67677371, 4, 3) + struct.pack("<3i", -1, 1, 50), "more tokens"),
        (struct.pack("<III", 0x67677371, 4, 4) + struct.pack("<4i", -1, 1, 0, 2), "media index"),
        (struct.pack("<III", 0x67677371, 4, 2) + struct.pack("<2i", -1, 1), "ends early"),
        (struct.pack("<III", 0x67677371, 4, 1 << 30), "implausible"),
        (slot_bytes([1], file_version=5), "version 5 is not supported"),
        (struct.pack("<III", 0x67677371, 4, 5) + struct.pack("<5i", -1, 1, 0, 0, 99), "trailing"),
    ],
)
def test_rejects_bad_files(data, message):
    with pytest.raises(SlotFileError, match=message):
        parse_slot_bytes(data)


def test_file_reader_rejects_short_and_implausible(tmp_path):
    short = tmp_path / "short.bin"
    short.write_bytes(b"ggsq")
    with pytest.raises(SlotFileError, match="too short"):
        read_slot_file(short)
    big = tmp_path / "big.bin"
    big.write_bytes(struct.pack("<III", 0x67677371, 4, 1 << 30))
    with pytest.raises(SlotFileError, match="implausible"):
        read_slot_file(big)
