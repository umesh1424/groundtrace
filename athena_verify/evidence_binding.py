"""Conservative role alignment for the opt-in bound evidence verifier."""

from __future__ import annotations

import re
from dataclasses import dataclass

from athena_verify.claim_consistency import _NAME, _normalized

_VERBS = {
    "wrote": "author",
    "written by": "author",
    "directed": "director",
    "directed by": "director",
    "founded": "founder",
    "founded by": "founder",
    "born in": "birthplace",
    "capital of": "capital",
}
_PREDICATES = {
    "author": r"wrote|written|author(?:ed)?",
    "director": r"directed|director",
    "founder": r"founded|founder|established",
    "birthplace": r"born|birthplace",
    "capital": r"capital",
}
_ACTIVE = re.compile(r"^(.+?) (wrote|directed|founded) (.+)$", re.I)
_PASSIVE = re.compile(r"^(.+?) (?:is|was) (written by|directed by|founded by|born in) (.+)$", re.I)
_CAPITAL = re.compile(r"^(.+?) is the capital of (.+)$", re.I)
_NAME_TOKEN = re.compile(_NAME)
_SCOPE = re.compile(r"\b(?:if|unless|may|might|could|reportedly|allegedly|not|formerly)\b", re.I)
_NAMED_ATTRIBUTE = re.compile(
    rf"^.+? (?i:is|was) (?:(?i:named|called|known as) )?(?P<value>{_NAME})[.!?]?$"
)
_CONTENT = re.compile(r"\b[a-z0-9]+\b")


@dataclass(frozen=True)
class Frame:
    subject: str
    relation: str
    value: str


def frame(text: str) -> Frame | None:
    text = text.strip(" .!?")
    if _SCOPE.search(text):
        return None
    match = _PASSIVE.fullmatch(text)
    if match:
        subject, verb, value = match.groups()
    elif (match := _ACTIVE.fullmatch(text)) is not None:
        value, verb, subject = match.groups()
    elif (match := _CAPITAL.fullmatch(text)) is not None:
        value, subject = match.groups()
        verb = "capital of"
    else:
        return None
    subject, value = subject.removeprefix("The "), value.removeprefix("the ")
    if not all(_NAME_TOKEN.fullmatch(role) for role in (subject, value)):
        return None
    return Frame(_normalized(subject), _VERBS[verb.casefold()], _normalized(value))


@dataclass(frozen=True)
class Binding:
    support: bool
    contradiction: bool
    equivalent: bool = False


def _contains(source: str, phrase: str) -> bool:
    return f" {phrase} " in f" {source} "


def bind(claim: str, evidence: str) -> Binding:
    """Require local identity and relation before accepting model judgments."""
    wanted, found = frame(claim), frame(evidence)
    if wanted and found:
        if wanted == found:
            return Binding(True, True, equivalent=True)
        # Multiple authors, nested places and scoped facts may coexist.
        return Binding(False, False)

    source = _normalized(evidence)
    support = True
    named_attribute = _NAMED_ATTRIBUTE.fullmatch(claim.strip())
    if wanted:
        support = (
            _contains(source, wanted.subject)
            and _contains(source, wanted.value)
            and not _SCOPE.search(evidence)
            and bool(re.search(r"\b(?:" + _PREDICATES[wanted.relation] + r")\b", source))
        )
    elif named_attribute:
        support = _contains(source, _normalized(named_attribute["value"]))
    # Permit explicit, aligned negation through deterministic consistency rules.
    # Raw NLI requires anchors beyond a shared name or isolated topic word.
    stop = {"the", "a", "an", "is", "was", "were", "of", "in", "by", "and", "on", "to", "not"}
    anchors = set(_CONTENT.findall(_normalized(claim))) - stop
    shared = anchors & set(source.split())
    return Binding(support, support and len(shared) >= 3 and not _SCOPE.search(evidence))
