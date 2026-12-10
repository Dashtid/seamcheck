"""Labels that explain a control-token verdict where the sanitizer was in effect.

transformers can encode control-token spellings in chat input as ordinary text
(apply_chat_template's sanitize_control_tokens). When a run measured that
sanitizer at work and a spelling still arrived as its control token, the label
says why; the first rule that matches wins:

    limit:dict-key             the spelling sat in a dict key that the request
                               itself carries as an object, and the library
                               documents that it does not sanitize dict keys
    limit:outside-control-set  the spelling is not in the library's control
                               set for the tokenizer and template, which the
                               library documents it leaves alone
    leak                       anything else: a value the library says it
                               sanitizes arrived as a control token

A key inside a JSON string that the server parses into a dict (tool-call
arguments over HTTP) is no dict key of the request, so a control token there
is labelled leak. No label applies without the sanitizer, on a raw prompt API,
which takes special tokens by design, or to any other verdict. A label explains
a verdict and never changes it.

A record keeps each observation's evidence beside its label, and
implied_label gives the label back from that evidence alone: the embargo
(disclosure.py) rests on the evidence, not on the label field.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

LEAK = "leak"
DICT_KEY = "limit:dict-key"
OUTSIDE_CONTROL_SET = "limit:outside-control-set"
LABELS = (LEAK, DICT_KEY, OUTSIDE_CONTROL_SET)

# Where a channel puts its marker: a string value; a dict key the request itself
# carries as an object (library dict arguments, tool parameter property names);
# a key inside a JSON string the server parses (tool-call arguments over HTTP);
# a template variable passed as a keyword argument.
VALUE = "value"
KEY_OBJECT = "key-object"
KEY_STRING = "key-string"
KWARG = "kwarg"
PLACEMENTS = (VALUE, KEY_OBJECT, KEY_STRING, KWARG)

_SOURCE = "https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/"

# Where transformers v5.25.1 documents each limit, in its own source.
DOCUMENTED: dict[str, tuple[str, ...]] = {
    # apply_chat_template, sanitize_control_tokens: "Dict keys aren't sanitized either."
    DICT_KEY: (f"{_SOURCE}tokenization_utils_base.py#L3107-L3107",),
    # The same docs on which tokens are control tokens, and _get_control_tokens,
    # which builds that set from the tokenizer and the template.
    OUTSIDE_CONTROL_SET: (
        f"{_SOURCE}tokenization_utils_base.py#L3102-L3105",
        f"{_SOURCE}tokenization_utils_base.py#L3267-L3282",
    ),
}


def label_for(
    verdict: str,
    *,
    sanitizer_effective: bool,
    raw_prompt: bool,
    placement: str,
    in_control_set: bool | None,
) -> str | None:
    """The label for one observation's verdict, or None where no label applies.

    `sanitizer_effective` says the run measured the sanitizer at work, and
    `in_control_set` whether the literal is in the library's own control set;
    whenever the sanitizer is in effect that must be known, and None is a
    programming error. So is a verdict or placement seamcheck does not have.
    """
    # probe imports this module to label its observations, so the verdict
    # names are read here, at call time, not when the module loads.
    from .probe import CONTROL_TOKEN, VERDICTS

    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict {verdict!r}")
    if placement not in PLACEMENTS:
        raise ValueError(f"unknown placement {placement!r}")
    if sanitizer_effective and in_control_set is None:
        raise ValueError("in_control_set must be known while the sanitizer is in effect")
    if verdict != CONTROL_TOKEN or not sanitizer_effective or raw_prompt:
        return None
    if placement == KEY_OBJECT:
        return DICT_KEY
    if not in_control_set:
        return OUTSIDE_CONTROL_SET
    return LEAK


# The type markers.select_literals gives the negative control, which no label explains.
_NEGATIVE_CONTROL_TYPE = "NEGATIVE_CONTROL"


def implied_label(observation: Mapping[str, Any], raw_prompt: object) -> str | None:
    """The label an observation's own evidence gives it, as a record holds them.

    label_for over the verdict the observation had before any drift
    (verdict_before_drift, else verdict), its evidence (placement,
    in_control_set, sanitizer_effective) and its channel's `raw_prompt`. None
    for an observation without evidence, as a run that labels nothing writes
    it, and for the negative control. Raises ValueError where the verdict, the
    evidence or raw_prompt is not as seamcheck writes it.
    """
    if observation.get("type") == _NEGATIVE_CONTROL_TYPE or "evidence" not in observation:
        return None
    evidence = observation["evidence"]
    if not isinstance(evidence, Mapping):
        raise ValueError("an observation's evidence is not an object")
    verdict = observation.get("verdict_before_drift", observation.get("verdict"))
    placement = evidence.get("placement")
    in_control_set = evidence.get("in_control_set")
    effective = evidence.get("sanitizer_effective")
    if not isinstance(verdict, str) or not isinstance(placement, str):
        raise ValueError("an observation needs a verdict and a placement")
    if type(effective) is not bool or type(raw_prompt) is not bool:
        raise ValueError("sanitizer_effective and raw_prompt are true or false")
    if in_control_set is not None and type(in_control_set) is not bool:
        raise ValueError("in_control_set is true, false or unknown")
    return label_for(
        verdict,
        sanitizer_effective=effective,
        raw_prompt=raw_prompt,
        placement=placement,
        in_control_set=in_control_set,
    )
