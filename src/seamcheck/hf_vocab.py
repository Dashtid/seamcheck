"""Read the tokenizer files of a Hugging Face model snapshot, standard library only.

A snapshot folder holds tokenizer.json (the tokenizers library's file: the
added tokens and the model's base vocabulary), tokenizer_config.json
(transformers' settings: the added tokens again, the chat template and the
sanitizer's settings) and often chat_template.jinja. seamcheck needs the added
tokens, the spellings a tokenizer matches as whole tokens in text, their types
and the chat template.

The files are taken as transformers 5.25.1 takes them: a template file wins
over the config's template and is read with universal newlines. Where the files
could be read two ways the reader refuses rather than guess: the two JSON files
disagreeing on an added token, one spelling listed twice, the negative control
in the vocabulary, or no chat template. Tokens an engine adds at load (a special
token the config names that tokenizer.json lacks) are not modelled here; a run
compares this list with the engine's own.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path

from .gguf import SpecialToken
from .markers import ADDED, NEGATIVE_CONTROL, SPECIAL

TOKENIZER_FILE = "tokenizer.json"
CONFIG_FILE = "tokenizer_config.json"
TEMPLATE_FILE = "chat_template.jinja"
TEMPLATE_DIR = "additional_chat_templates"

# The name of chat_template.jinja's template, and of the one a request that
# names no template is rendered with.
DEFAULT_TEMPLATE = "default"

# These bounds stop a damaged or foreign file from asking for gigabytes; the
# largest tokenizer.json files are a few tens of megabytes.
_MAX_FILE = 128 * 1024 * 1024
_MAX_TOKENS = 16 * 1024 * 1024


class HfVocabError(ValueError):
    """The snapshot's tokenizer files are missing, malformed or contradict each other."""


class _RepeatedKey(ValueError):
    """A JSON object names one key twice."""


@dataclass(frozen=True)
class HfSpelling:
    """An added token: a spelling the tokenizer matches as one ID, with its flags."""

    id: int
    text: str
    special: bool
    lstrip: bool
    rstrip: bool
    normalized: bool
    single_word: bool


@dataclass(frozen=True)
class HfVocab:
    """The tokenizer half of a Hugging Face snapshot."""

    tokens: list[str]  # every token's spelling by ID; "" for an ID nothing names
    added: tuple[HfSpelling, ...]  # in ID order
    base_vocab: dict[str, int] = field(default_factory=dict)  # tokenizer.json's model.vocab
    metadata: dict[str, object] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)  # sha256 by path in the snapshot

    @property
    def chat_template(self) -> str | None:
        value = self.metadata.get("tokenizer.chat_template")
        return value if isinstance(value, str) else None

    def special_tokens(self) -> list[SpecialToken]:
        """The added tokens, typed SPECIAL or ADDED, in ID order."""
        return [SpecialToken(t.id, t.text, SPECIAL if t.special else ADDED) for t in self.added]

    def id_of(self, text: str) -> int | None:
        """The ID of the added token spelled exactly `text`, if there is one."""
        for tok in self.added:
            if tok.text == text:
                return tok.id
        return None

    def special_looking(self) -> list[tuple[int, str]]:
        """Always empty: a Hugging Face tokenizer matches only its added tokens as whole tokens.

        A token transformers adds at load (a special token only the config
        names) is found by comparing these with the engine's own list.
        """
        return []

    def in_template(self, text: str) -> bool:
        """Whether `text` occurs in the default chat template's text.

        A stand-in for the template literals transformers' sanitizer searches:
        a spelling in a Jinja comment counts here and not there. The engine's
        own control set decides.
        """
        template = self.chat_template
        return template is not None and text in template

    def in_base_vocab(self, text: str) -> bool:
        """Whether `text` is a key of tokenizer.json's model.vocab, as stored there.

        Plain-text encoding may then yield the token's own ID, and the
        sanitizer refuses such a request ("Can't sanitize").
        """
        return text in self.base_vocab

    def files_sha256(self) -> dict[str, str]:
        """SHA-256 of the bytes of each file read, by its path in the snapshot."""
        return dict(sorted(self.files.items()))


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """A JSON object as a dict; a repeated key raises, as parsers differ on which wins."""
    out = dict(pairs)
    if len(out) != len(pairs):
        seen: set[str] = set()
        for key, _ in pairs:
            if key in seen:
                raise _RepeatedKey(key)
            seen.add(key)
    return out


def _read(root: Path, name: str, hashes: dict[str, str]) -> bytes:
    """A file's bytes, its hash recorded under its path in the snapshot."""
    path = root / name
    try:
        size = path.stat().st_size
        if size > _MAX_FILE:
            raise HfVocabError(f"{name} is {size} bytes, which is implausible")
        raw = path.read_bytes()
    except OSError as err:
        raise HfVocabError(f"cannot read {name}: {err.strerror or type(err).__name__}") from err
    hashes[name] = hashlib.sha256(raw).hexdigest()
    return raw


def _load_json(root: Path, name: str, hashes: dict[str, str]) -> dict[str, object]:
    """A JSON file as transformers reads it: UTF-8, holding one object."""
    raw = _read(root, name, hashes)
    try:
        value: object = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
    except UnicodeDecodeError as err:
        raise HfVocabError(f"{name} is not UTF-8") from err
    except _RepeatedKey as err:
        raise HfVocabError(f"{name} names the key {err.args[0]!r} twice in one object") from err
    except (ValueError, RecursionError) as err:
        raise HfVocabError(f"{name} is not valid JSON: {err}") from err
    if not isinstance(value, dict):
        raise HfVocabError(f"{name} does not hold a JSON object")
    return value


def _read_text(root: Path, name: str, hashes: dict[str, str]) -> str:
    """A template file as transformers reads it: UTF-8, with universal newlines."""
    raw = _read(root, name, hashes)
    try:
        return io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8").read()
    except UnicodeDecodeError as err:
        raise HfVocabError(f"{name} is not UTF-8") from err


def _is_id(value: object) -> bool:
    # bool is an int to Python, not to JSON
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < _MAX_TOKENS


def _token_id(value: object, where: str) -> int:
    if not isinstance(value, int) or not _is_id(value):
        raise HfVocabError(f"{where}: {value!r} is not a token ID from 0 to {_MAX_TOKENS - 1}")
    return value


def _flag(entry: dict[str, object], key: str, default: bool, where: str) -> bool:
    value = entry.get(key)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise HfVocabError(f"{where}: {key} is {value!r}, not true or false")
    return value


def _spelling(entry: object, token_id: object, where: str, *, needs_special: bool) -> HfSpelling:
    """One added token; a flag it omits takes the default of transformers' AddedToken."""
    if not isinstance(entry, dict):
        raise HfVocabError(f"{where} is not an object")
    checked_id = _token_id(token_id, where)
    text = entry.get("content")
    if not isinstance(text, str):
        raise HfVocabError(f"{where} has no content string")
    if needs_special and entry.get("special") is None:
        raise HfVocabError(f"{where} does not say whether it is special")
    special = _flag(entry, "special", False, where)
    return HfSpelling(
        checked_id,
        text,
        special,
        lstrip=_flag(entry, "lstrip", False, where),
        rstrip=_flag(entry, "rstrip", False, where),
        normalized=_flag(entry, "normalized", not special, where),
        single_word=_flag(entry, "single_word", False, where),
    )


def _added_from_tokenizer_json(data: dict[str, object]) -> list[HfSpelling]:
    entries = data.get("added_tokens")
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise HfVocabError(f"{TOKENIZER_FILE}: added_tokens is not a list")
    out = []
    for n, entry in enumerate(entries):
        token_id = entry.get("id") if isinstance(entry, dict) else None
        out.append(
            _spelling(entry, token_id, f"{TOKENIZER_FILE}: added_tokens[{n}]", needs_special=True)
        )
    return out


def _added_from_config(config: dict[str, object]) -> list[HfSpelling] | None:
    """tokenizer_config.json's added_tokens_decoder, or None when it has none."""
    decoder = config.get("added_tokens_decoder")
    if decoder is None:
        return None
    if not isinstance(decoder, dict):
        raise HfVocabError(f"{CONFIG_FILE}: added_tokens_decoder is not an object")
    out = []
    for key, entry in decoder.items():
        where = f"{CONFIG_FILE}: added_tokens_decoder[{key!r}]"
        # transformers takes int(key), which also reads " 7" and "+7"
        if not (key.isascii() and key.isdigit()):
            raise HfVocabError(f"{where}: the key is not a token ID")
        out.append(_spelling(entry, int(key), where, needs_special=False))
    return out


def _base_vocab(data: dict[str, object]) -> dict[str, int]:
    """model.vocab as spelling to ID: a map (BPE, WordPiece, WordLevel), or a list of
    [piece, score] pairs whose positions are the IDs (Unigram).
    """
    model = data.get("model")
    vocab = model.get("vocab") if isinstance(model, dict) else None
    where = f"{TOKENIZER_FILE}: model.vocab"
    if isinstance(vocab, dict):
        for text, token_id in vocab.items():
            if not _is_id(token_id):
                raise HfVocabError(
                    f"{where}[{text!r}]: {token_id!r} is not a token ID from 0 to {_MAX_TOKENS - 1}"
                )
        return dict(vocab)
    if isinstance(vocab, list):
        if len(vocab) > _MAX_TOKENS:
            raise HfVocabError(f"{where} has {len(vocab)} entries, which is implausible")
        out: dict[str, int] = {}
        for n, item in enumerate(vocab):
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
                raise HfVocabError(f"{where}[{n}] is not a [piece, score] pair")
            out[item[0]] = n
        return out
    raise HfVocabError(f"{TOKENIZER_FILE} has no model.vocab map or [piece, score] list")


def _by_id(spellings: list[HfSpelling], name: str) -> dict[int, HfSpelling]:
    out: dict[int, HfSpelling] = {}
    for tok in spellings:
        if tok.id in out:
            raise HfVocabError(f"{name} lists added token ID {tok.id} twice")
        out[tok.id] = tok
    return out


def _agree(added: list[HfSpelling], decoder: list[HfSpelling] | None, base: dict[str, int]) -> None:
    """Refuse what could be read two ways, and the negative control in the vocabulary.

    tokenizer_config.json's added_tokens_decoder, when there is one, must name
    the same IDs as tokenizer.json, with the same spelling and special flag:
    which of two answers an engine takes depends on its loading code.
    """
    ours = _by_id(added, TOKENIZER_FILE)
    first: dict[str, int] = {}
    for tok in sorted(added, key=lambda t: t.id):
        if tok.text in first:
            raise HfVocabError(
                f"{TOKENIZER_FILE} lists the added token {tok.text!r} twice, as {first[tok.text]} "
                f"and {tok.id}"
            )
        first[tok.text] = tok.id
    for where, found in (("an added token", first), ("a model.vocab key", base)):
        if NEGATIVE_CONTROL in found:
            raise HfVocabError(
                f"the vocabulary holds seamcheck's negative control {NEGATIVE_CONTROL} as {where}; "
                "it must be in no vocabulary"
            )
    if decoder is None:
        return
    theirs = _by_id(decoder, CONFIG_FILE)
    for one, other, has, lacks in (
        (ours, theirs, TOKENIZER_FILE, CONFIG_FILE),
        (theirs, ours, CONFIG_FILE, TOKENIZER_FILE),
    ):
        missing = sorted(one.keys() - other.keys())
        if missing:
            tok = one[missing[0]]
            raise HfVocabError(
                f"added token {tok.id} ({tok.text!r}) is in {has} but not in {lacks}"
            )
    for token_id, a in sorted(ours.items()):
        b = theirs[token_id]
        if a.text != b.text:
            raise HfVocabError(
                f"added token {token_id} is {a.text!r} in {TOKENIZER_FILE} and {b.text!r} in "
                f"{CONFIG_FILE}"
            )
        if a.special != b.special:
            raise HfVocabError(
                f"added token {token_id} ({a.text!r}) has special={str(a.special).lower()} in "
                f"{TOKENIZER_FILE} and special={str(b.special).lower()} in {CONFIG_FILE}"
            )


def _config_templates(value: object) -> dict[str, str]:
    """tokenizer_config.json's chat_template: a string, or named templates in a list of
    {name, template} objects (or, read the same way by transformers, one object).
    """
    if value is None:
        return {}
    if isinstance(value, str):
        return {DEFAULT_TEMPLATE: value}
    named: dict[str, str] = {}
    if isinstance(value, list):
        for n, item in enumerate(value):
            name = item.get("name") if isinstance(item, dict) else None
            text = item.get("template") if isinstance(item, dict) else None
            if not isinstance(name, str) or not isinstance(text, str):
                raise HfVocabError(
                    f"{CONFIG_FILE}: chat_template[{n}] is not a name and a template string"
                )
            named[name] = text
        return named
    if isinstance(value, dict):
        for key, template in value.items():
            if not isinstance(template, str):
                raise HfVocabError(f"{CONFIG_FILE}: chat_template[{key!r}] is not a string")
            named[key] = template
        return named
    raise HfVocabError(
        f"{CONFIG_FILE}: chat_template is neither a string nor a list of named templates"
    )


def _templates(
    root: Path, config: dict[str, object], hashes: dict[str, str]
) -> tuple[dict[str, str], dict[str, str]]:
    """The chat templates by name, and the file each came from.

    As transformers loads them (tokenization_utils_base.py:1093-1097 and
    1824-1841 at v5.25.1): any template file replaces the config's templates.
    """
    templates: dict[str, str] = {}
    files: dict[str, str] = {}
    if (root / TEMPLATE_FILE).is_file():
        templates[DEFAULT_TEMPLATE] = _read_text(root, TEMPLATE_FILE, hashes)
        files[DEFAULT_TEMPLATE] = TEMPLATE_FILE
    if (root / TEMPLATE_DIR).is_dir():
        for path in sorted((root / TEMPLATE_DIR).glob("*.jinja")):
            key = path.name.removesuffix(".jinja")
            files[key] = f"{TEMPLATE_DIR}/{path.name}"
            templates[key] = _read_text(root, files[key], hashes)
    if templates:
        return templates, files
    templates = _config_templates(config.get("chat_template"))
    return templates, dict.fromkeys(templates, CONFIG_FILE)


def _sanitizer_settings(config: dict[str, object]) -> tuple[list[str] | None, bool | None]:
    """chat_control_tokens and sanitize_control_tokens; None for a key the config does not set."""
    control = config.get("chat_control_tokens")
    tokens: list[str] | None = None
    if control is not None:
        if not isinstance(control, list) or not all(isinstance(t, str) for t in control):
            raise HfVocabError(f"{CONFIG_FILE}: chat_control_tokens is not a list of strings")
        tokens = list(control)
    sanitize = config.get("sanitize_control_tokens")
    if sanitize is not None and not isinstance(sanitize, bool):
        raise HfVocabError(
            f"{CONFIG_FILE}: sanitize_control_tokens is {sanitize!r}, not true or false"
        )
    return tokens, sanitize


def _tokens(base: dict[str, int], added: list[HfSpelling]) -> list[str]:
    """Every token's spelling by ID: model.vocab's, with the added tokens' over them."""
    size = max(chain(base.values(), (t.id for t in added)), default=-1) + 1
    tokens = [""] * size
    for text, token_id in base.items():
        tokens[token_id] = text
    for tok in added:
        tokens[tok.id] = tok.text
    return tokens


def read_hf_vocab(folder: str | Path) -> HfVocab:
    """Read the tokenizer files of the Hugging Face snapshot in `folder`."""
    root = Path(folder)
    if not root.is_dir():
        raise HfVocabError("not a folder: a Hugging Face snapshot is a folder of tokenizer files")
    for name in (TOKENIZER_FILE, CONFIG_FILE):
        if not (root / name).is_file():
            raise HfVocabError(f"the snapshot has no {name}")
    hashes: dict[str, str] = {}
    data = _load_json(root, TOKENIZER_FILE, hashes)
    added = _added_from_tokenizer_json(data)
    base = _base_vocab(data)
    config = _load_json(root, CONFIG_FILE, hashes)
    _agree(added, _added_from_config(config), base)

    templates, files = _templates(root, config, hashes)
    if not templates:
        raise HfVocabError(
            f"the snapshot has no chat template: neither {TEMPLATE_FILE} nor {CONFIG_FILE} "
            "holds one"
        )
    default = templates.get(DEFAULT_TEMPLATE)
    if default is None:
        names = ", ".join(repr(name) for name in sorted(templates))
        raise HfVocabError(f"the snapshot's chat templates ({names}) include no default one")
    if not default.strip():
        raise HfVocabError("the snapshot's default chat template is empty")
    control, sanitize = _sanitizer_settings(config)

    # The keys a GGUF file gives its templates, so that code reading either finds them.
    metadata: dict[str, object] = {"tokenizer.chat_template": default}
    for name in sorted(templates):
        if name != DEFAULT_TEMPLATE:
            metadata[f"tokenizer.chat_template.{name}"] = templates[name]
    metadata["chat_template_files"] = dict(sorted(files.items()))
    metadata["chat_control_tokens"] = control
    metadata["sanitize_control_tokens"] = sanitize
    return HfVocab(
        tokens=_tokens(base, added),
        added=tuple(sorted(added, key=lambda t: t.id)),
        base_vocab=base,
        metadata=metadata,
        files=hashes,
    )
