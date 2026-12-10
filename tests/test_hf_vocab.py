import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from seamcheck import hf_vocab
from seamcheck.gguf import SpecialToken
from seamcheck.hf_vocab import HfSpelling, HfVocabError, read_hf_vocab
from seamcheck.markers import (
    ADDED,
    NEGATIVE_CONTROL,
    SPECIAL,
    group_families,
    hold_back_reason,
    select_literals,
)

# Synthetic snapshots: invented tokens, a 44-character base vocabulary (IDs 0
# to 43) and seven added tokens (44 to 50) that most fixtures share.
FIXTURES = Path(__file__).parent / "fixtures" / "hf"
SHARED = [44, 45, 46, 47, 48, 49, 50]


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _put(path, value):
    path.write_bytes(json.dumps(value, indent=2).encode("utf-8"))


def _copy(name, tmp_path):
    folder = tmp_path / name
    shutil.copytree(FIXTURES / name, folder)
    return folder


def _hashes(folder, *names):
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names}


def _refused(folder, message):
    with pytest.raises(HfVocabError, match=re.escape(message)):
        read_hf_vocab(folder)


# -- templates --------------------------------------------------------------


def test_the_template_can_come_from_the_config():
    folder = FIXTURES / "config-template"
    vocab = read_hf_vocab(folder)
    assert vocab.chat_template == _json(folder / "tokenizer_config.json")["chat_template"]
    assert vocab.metadata["chat_template_files"] == {"default": "tokenizer_config.json"}
    assert vocab.files_sha256() == _hashes(folder, "tokenizer.json", "tokenizer_config.json")
    # Neither sanitizer key is set: the library's own default applies.
    assert vocab.metadata["chat_control_tokens"] is None
    assert vocab.metadata["sanitize_control_tokens"] is None


def test_a_template_file_wins_over_the_configs_template():
    folder = FIXTURES / "jinja-template"
    vocab = read_hf_vocab(folder)
    in_config = _json(folder / "tokenizer_config.json")["chat_template"]
    # Read as transformers reads it: text with universal newlines, whatever the checkout.
    assert vocab.chat_template == (folder / "chat_template.jinja").read_text(encoding="utf-8")
    assert vocab.chat_template != in_config
    assert "<step>" not in in_config
    assert vocab.in_template("<step>")
    assert vocab.metadata["chat_template_files"] == {"default": "chat_template.jinja"}
    assert vocab.files_sha256() == _hashes(
        folder, "chat_template.jinja", "tokenizer.json", "tokenizer_config.json"
    )
    assert vocab.metadata["chat_control_tokens"] == ["<step>", "</step>"]
    assert vocab.metadata["sanitize_control_tokens"] is True


def test_a_template_file_is_read_with_universal_newlines(tmp_path):
    folder = _copy("config-template", tmp_path)
    raw = b"{{- 'a' -}}\r\n{{- 'b' -}}\r{{- 'c' -}}\n"
    (folder / "chat_template.jinja").write_bytes(raw)
    vocab = read_hf_vocab(folder)
    assert vocab.chat_template == "{{- 'a' -}}\n{{- 'b' -}}\n{{- 'c' -}}\n"
    # The hash is of the file as it is, not of the text read from it.
    assert vocab.files_sha256()["chat_template.jinja"] == hashlib.sha256(raw).hexdigest()


def test_named_templates_in_the_config():
    folder = FIXTURES / "named-templates"
    vocab = read_hf_vocab(folder)
    listed = _json(folder / "tokenizer_config.json")["chat_template"]
    named = {entry["name"]: entry["template"] for entry in listed}
    assert vocab.chat_template == named["default"]
    assert vocab.metadata["tokenizer.chat_template.tool_use"] == named["tool_use"]
    assert vocab.metadata["chat_template_files"] == {
        "default": "tokenizer_config.json",
        "tool_use": "tokenizer_config.json",
    }
    # Under the keys a GGUF file uses, where run_probe collects a model's templates.
    templates = [v for k, v in vocab.metadata.items() if k.startswith("tokenizer.chat_template")]
    assert templates == [named["default"], named["tool_use"]]


def test_named_templates_as_one_object_read_the_same(tmp_path):
    folder = _copy("named-templates", tmp_path)
    config = _json(folder / "tokenizer_config.json")
    config["chat_template"] = {e["name"]: e["template"] for e in config["chat_template"]}
    _put(folder / "tokenizer_config.json", config)
    assert read_hf_vocab(folder).metadata == read_hf_vocab(FIXTURES / "named-templates").metadata


def test_template_files_replace_every_template_of_the_config(tmp_path):
    folder = _copy("named-templates", tmp_path)
    (folder / "additional_chat_templates").mkdir()
    (folder / "additional_chat_templates" / "tool_use.jinja").write_bytes(b"{{- 'tools' -}}\n")
    # The config's default goes too, as transformers drops it.
    _refused(folder, "the snapshot's chat templates ('tool_use') include no default one")
    (folder / "chat_template.jinja").write_bytes(b"{{- 'chat' -}}\n")
    vocab = read_hf_vocab(folder)
    assert vocab.chat_template == "{{- 'chat' -}}\n"
    assert vocab.metadata["tokenizer.chat_template.tool_use"] == "{{- 'tools' -}}\n"
    assert vocab.metadata["chat_template_files"] == {
        "default": "chat_template.jinja",
        "tool_use": "additional_chat_templates/tool_use.jinja",
    }
    assert vocab.files_sha256() == _hashes(
        folder,
        "additional_chat_templates/tool_use.jinja",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
    )


# -- added tokens -------------------------------------------------------------


def test_added_tokens_are_typed_special_or_added_in_id_order():
    vocab = read_hf_vocab(FIXTURES / "config-template")
    assert vocab.special_tokens() == [
        SpecialToken(44, "<|open|>", SPECIAL),
        SpecialToken(45, "<|close|>", SPECIAL),
        SpecialToken(46, "<|pad|>", SPECIAL),
        SpecialToken(47, "<step>", ADDED),
        SpecialToken(48, "</step>", ADDED),
        SpecialToken(49, "<memo>", ADDED),
        SpecialToken(50, "</memo>", ADDED),
    ]
    assert vocab.added[3] == HfSpelling(
        47, "<step>", False, lstrip=False, rstrip=False, normalized=False, single_word=False
    )
    assert vocab.id_of("<memo>") == 49
    assert vocab.id_of("a") is None  # a base-vocabulary entry is no added token
    assert vocab.special_looking() == []


def test_tokens_name_every_id_and_added_tokens_keep_id_order(tmp_path):
    folder = _copy("config-template", tmp_path)
    data = _json(folder / "tokenizer.json")
    data["added_tokens"].reverse()
    _put(folder / "tokenizer.json", data)
    vocab = read_hf_vocab(folder)
    assert [t.id for t in vocab.added] == SHARED
    assert len(vocab.tokens) == 51
    assert vocab.tokens[0] == " "
    assert vocab.tokens[1] == "a"
    assert vocab.tokens[44] == "<|open|>"


def test_flags_an_entry_omits_take_added_tokens_defaults(tmp_path):
    folder = _copy("config-template", tmp_path)
    data = _json(folder / "tokenizer.json")
    for entry in data["added_tokens"]:
        for flag in ("lstrip", "rstrip", "normalized", "single_word"):
            del entry[flag]
    data["added_tokens"][0]["lstrip"] = True
    _put(folder / "tokenizer.json", data)
    vocab = read_hf_vocab(folder)
    # normalized defaults to true for an ordinary added token, false for a special one.
    assert [(t.lstrip, t.normalized) for t in vocab.added[:4]] == [
        (True, False),
        (False, False),
        (False, False),
        (False, True),
    ]


def test_a_config_without_added_tokens_decoder_is_read(tmp_path):
    folder = _copy("config-template", tmp_path)
    config = _json(folder / "tokenizer_config.json")
    del config["added_tokens_decoder"]
    _put(folder / "tokenizer_config.json", config)
    assert [t.id for t in read_hf_vocab(folder).added] == SHARED


def test_media_and_whitespace_spellings_are_held_back():
    vocab = read_hf_vocab(FIXTURES / "media-and-whitespace")
    literals, held = select_literals(vocab.special_tokens())
    assert [(t.id, t.type, hold_back_reason(t)) for t in held] == [
        (51, SPECIAL, "name marks it as media (multimodal placeholder)"),
        (52, ADDED, "name marks it as media (multimodal placeholder)"),
        (53, ADDED, "empty or whitespace spelling"),
        (54, SPECIAL, "empty or whitespace spelling"),
    ]
    assert [lit.id for lit in literals] == [*SHARED, None]
    assert literals[-1].text == NEGATIVE_CONTROL


def test_a_numbered_family_goes_through_its_ends():
    vocab = read_hf_vocab(FIXTURES / "numbered-family")
    literals, _ = select_literals(vocab.special_tokens())
    probed, [family] = group_families(literals, templates=[vocab.chat_template])
    assert family.pattern == "<|lane_{n}|>"
    assert family.type == SPECIAL
    assert [m.id for m in family.members] == list(range(51, 61))
    assert [m.text for m in family.probed] == ["<|lane_0|>", "<|lane_9|>"]
    assert [lit.id for lit in probed] == [*SHARED, 51, 60, None]


def test_a_family_member_the_template_writes_is_sent_on_its_own(tmp_path):
    folder = _copy("numbered-family", tmp_path)
    config = _json(folder / "tokenizer_config.json")
    config["chat_template"] += "{{- '<|lane_4|>' -}}\n"
    _put(folder / "tokenizer_config.json", config)
    vocab = read_hf_vocab(folder)
    literals, _ = select_literals(vocab.special_tokens())
    probed, [family] = group_families(literals, templates=[vocab.chat_template])
    assert 55 not in [m.id for m in family.members]
    assert len(family.members) == 9
    assert [lit.id for lit in probed] == [*SHARED, 51, 55, 60, None]


# -- in_template and in_base_vocab ----------------------------------------------


def test_in_template_tests_the_default_templates_text():
    vocab = read_hf_vocab(FIXTURES / "config-template")
    found = [t.text for t in vocab.added if vocab.in_template(t.text)]
    assert found == ["<|open|>", "<|close|>", "<step>", "</step>"]


def test_in_template_searches_the_default_template_only(tmp_path):
    folder = _copy("named-templates", tmp_path)
    config = _json(folder / "tokenizer_config.json")
    config["chat_template"][1]["template"] += "{{- '<memo>' -}}\n"
    _put(folder / "tokenizer_config.json", config)
    vocab = read_hf_vocab(folder)
    assert "<memo>" in vocab.metadata["tokenizer.chat_template.tool_use"]
    assert not vocab.in_template("<memo>")


def test_in_template_is_a_substring_test_comments_included(tmp_path):
    # transformers' sanitizer reads only the template's literals; the engine's control set decides.
    folder = _copy("config-template", tmp_path)
    config = _json(folder / "tokenizer_config.json")
    config["chat_template"] += "{#- <memo> -#}\n"
    _put(folder / "tokenizer_config.json", config)
    assert read_hf_vocab(folder).in_template("<memo>")


def test_in_base_vocab_finds_a_control_token_the_base_vocabulary_also_holds():
    vocab = read_hf_vocab(FIXTURES / "base-vocab-collision")
    assert [t.text for t in vocab.added if vocab.in_base_vocab(t.text)] == ["<|stop|>"]
    assert vocab.id_of("<|stop|>") == vocab.base_vocab["<|stop|>"] == 51
    assert vocab.special_tokens()[-1] == SpecialToken(51, "<|stop|>", SPECIAL)
    assert vocab.in_base_vocab("a")
    assert not vocab.in_base_vocab("ab")


def test_a_unigram_vocabulary_is_a_list_of_pieces(tmp_path):
    folder = _copy("config-template", tmp_path)
    data = _json(folder / "tokenizer.json")
    pieces = sorted(data["model"]["vocab"], key=data["model"]["vocab"].get)
    data["model"] = {"type": "Unigram", "unk_id": 0, "vocab": [[p, -1.5] for p in pieces]}
    _put(folder / "tokenizer.json", data)
    vocab = read_hf_vocab(folder)
    assert (
        vocab.base_vocab == _json(FIXTURES / "config-template" / "tokenizer.json")["model"]["vocab"]
    )
    assert vocab.in_base_vocab("z")
    assert vocab.tokens == read_hf_vocab(FIXTURES / "config-template").tokens


# -- refusals -----------------------------------------------------------------


def test_refuses_files_that_disagree_on_a_special_flag():
    _refused(
        FIXTURES / "files-disagree",
        "added token 49 ('<memo>') has special=false in tokenizer.json and special=true in "
        "tokenizer_config.json",
    )


def test_refuses_a_spelling_listed_twice():
    _refused(
        FIXTURES / "duplicate-spelling",
        "tokenizer.json lists the added token '<memo>' twice, as 49 and 51",
    )


def test_refuses_the_negative_control_as_an_added_token():
    _refused(
        FIXTURES / "negative-control",
        f"the vocabulary holds seamcheck's negative control {NEGATIVE_CONTROL} as an added token",
    )


def _decoder(config):
    return config["added_tokens_decoder"]


def _first(data):
    return data["added_tokens"][0]


# One change to one file of the config-template snapshot, and what the refusal says.
CHANGES = [
    pytest.param(
        "tokenizer_config.json",
        lambda c: _decoder(c)["49"].update(content="<note>"),
        "added token 49 is '<memo>' in tokenizer.json and '<note>' in tokenizer_config.json",
        id="content-differs",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: _decoder(c).update({"51": _decoder(c).pop("50")}),
        "added token 50 ('</memo>') is in tokenizer.json but not in tokenizer_config.json",
        id="id-only-in-tokenizer-json",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: _decoder(c).update({"60": {"content": "<extra>", "special": True}}),
        "added token 60 ('<extra>') is in tokenizer_config.json but not in tokenizer.json",
        id="id-only-in-config",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: _decoder(c)["44"].pop("special"),
        "added token 44 ('<|open|>') has special=true in tokenizer.json and special=false in "
        "tokenizer_config.json",
        id="config-special-defaults-to-false",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: t["added_tokens"].append(dict(t["added_tokens"][6])),
        "tokenizer.json lists added token ID 50 twice",
        id="id-twice-in-tokenizer-json",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: _decoder(c).update({"049": _decoder(c)["49"]}),
        "tokenizer_config.json lists added token ID 49 twice",
        id="id-twice-in-config",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: t["model"]["vocab"].update({NEGATIVE_CONTROL: 51}),
        f"negative control {NEGATIVE_CONTROL} as a model.vocab key",
        id="negative-control-in-base-vocab",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.pop("chat_template"),
        "the snapshot has no chat template: neither chat_template.jinja nor "
        "tokenizer_config.json holds one",
        id="no-template",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.update(chat_template=None),
        "the snapshot has no chat template",
        id="null-template",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.update(chat_template=[]),
        "the snapshot has no chat template",
        id="empty-template-list",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.update(chat_template=" \n"),
        "the snapshot's default chat template is empty",
        id="blank-template",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.update(chat_template=[{"name": "rag", "template": "x"}]),
        "the snapshot's chat templates ('rag') include no default one",
        id="no-default-template",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.update(chat_template=[{"name": "default"}]),
        "tokenizer_config.json: chat_template[0] is not a name and a template string",
        id="template-entry-without-text",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.update(chat_template={"default": 7}),
        "tokenizer_config.json: chat_template['default'] is not a string",
        id="template-object-value",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.update(chat_template=7),
        "tokenizer_config.json: chat_template is neither a string nor a list",
        id="template-type",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.update(chat_control_tokens="<step>"),
        "tokenizer_config.json: chat_control_tokens is not a list of strings",
        id="control-tokens-string",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.update(chat_control_tokens=["<step>", 3]),
        "tokenizer_config.json: chat_control_tokens is not a list of strings",
        id="control-tokens-item",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.update(sanitize_control_tokens=1),
        "tokenizer_config.json: sanitize_control_tokens is 1, not true or false",
        id="sanitize-number",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: _first(t).update(id=True),
        "tokenizer.json: added_tokens[0]: True is not a token ID from 0 to 16777215",
        id="id-bool",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: _first(t).update(id="44"),
        "tokenizer.json: added_tokens[0]: '44' is not a token ID",
        id="id-string",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: _first(t).update(id=-1),
        "tokenizer.json: added_tokens[0]: -1 is not a token ID",
        id="id-negative",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: _first(t).update(id=16 * 1024 * 1024),
        "tokenizer.json: added_tokens[0]: 16777216 is not a token ID",
        id="id-implausible",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: _first(t).pop("content"),
        "tokenizer.json: added_tokens[0] has no content string",
        id="no-content",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: _first(t).pop("special"),
        "tokenizer.json: added_tokens[0] does not say whether it is special",
        id="no-special-flag",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: _first(t).update(lstrip="no"),
        "tokenizer.json: added_tokens[0]: lstrip is 'no', not true or false",
        id="flag-type",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: t.update(added_tokens={}),
        "tokenizer.json: added_tokens is not a list",
        id="added-tokens-type",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: t["added_tokens"].append("<x>"),
        "tokenizer.json: added_tokens[7] is not an object",
        id="added-token-type",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: t["model"].pop("vocab"),
        "tokenizer.json has no model.vocab map or [piece, score] list",
        id="no-base-vocab",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: t["model"]["vocab"].update(a=-1),
        "tokenizer.json: model.vocab['a']: -1 is not a token ID",
        id="base-vocab-id",
    ),
    pytest.param(
        "tokenizer.json",
        lambda t: t["model"].update(vocab=[["a", 0.0], ["b"]]),
        "tokenizer.json: model.vocab[1] is not a [piece, score] pair",
        id="unigram-pair",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: c.update(added_tokens_decoder=[]),
        "tokenizer_config.json: added_tokens_decoder is not an object",
        id="decoder-type",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: _decoder(c).update({"+44": _decoder(c).pop("44")}),
        "tokenizer_config.json: added_tokens_decoder['+44']: the key is not a token ID",
        id="decoder-key",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: _decoder(c).update({"44": "<|open|>"}),
        "tokenizer_config.json: added_tokens_decoder['44'] is not an object",
        id="decoder-entry-type",
    ),
    pytest.param(
        "tokenizer_config.json",
        lambda c: _decoder(c)["44"].update(special="true"),
        "tokenizer_config.json: added_tokens_decoder['44']: special is 'true', not true or false",
        id="decoder-flag-type",
    ),
]


@pytest.mark.parametrize("name, change, message", CHANGES)
def test_refuses_a_snapshot_it_could_misread(tmp_path, name, change, message):
    folder = _copy("config-template", tmp_path)
    data = _json(folder / name)
    change(data)
    _put(folder / name, data)
    _refused(folder, message)


@pytest.mark.parametrize(
    "raw, message",
    [
        (b'{"a": 1, "a": 2}', "tokenizer_config.json names the key 'a' twice in one object"),
        (b"\xff{}", "tokenizer_config.json is not UTF-8"),
        (b"{", "tokenizer_config.json is not valid JSON"),
        (b"\xef\xbb\xbf{}", "tokenizer_config.json is not valid JSON: Unexpected UTF-8 BOM"),
        (b"[]", "tokenizer_config.json does not hold a JSON object"),
    ],
)
def test_refuses_a_file_that_is_not_one_json_object(tmp_path, raw, message):
    folder = _copy("config-template", tmp_path)
    (folder / "tokenizer_config.json").write_bytes(raw)
    _refused(folder, message)


def test_refuses_a_template_file_that_is_not_utf8(tmp_path):
    folder = _copy("config-template", tmp_path)
    (folder / "chat_template.jinja").write_bytes(b"{{- '\xff' -}}")
    _refused(folder, "chat_template.jinja is not UTF-8")


def test_refuses_what_is_not_a_snapshot(tmp_path):
    _refused(tmp_path / "absent", "not a folder")
    _refused(FIXTURES / "config-template" / "tokenizer.json", "not a folder")
    folder = tmp_path / "half"
    folder.mkdir()
    shutil.copy(FIXTURES / "config-template" / "tokenizer.json", folder)
    _refused(folder, "the snapshot has no tokenizer_config.json")
    other = tmp_path / "other-half"
    other.mkdir()
    shutil.copy(FIXTURES / "config-template" / "tokenizer_config.json", other)
    _refused(other, "the snapshot has no tokenizer.json")


def test_refuses_an_implausibly_large_file(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_vocab, "_MAX_FILE", 1000)
    size = (FIXTURES / "config-template" / "tokenizer.json").stat().st_size
    _refused(FIXTURES / "config-template", f"tokenizer.json is {size} bytes, which is implausible")


def test_a_refusal_shows_an_untrusted_spelling_escaped(tmp_path):
    folder = _copy("config-template", tmp_path)
    data = _json(folder / "tokenizer.json")
    data["added_tokens"][6]["content"] = "</memo>\x1b[2J"
    _put(folder / "tokenizer.json", data)
    with pytest.raises(HfVocabError) as caught:
        read_hf_vocab(folder)
    assert "\x1b" not in str(caught.value)
    assert "'</memo>\\x1b[2J' in tokenizer.json" in str(caught.value)
