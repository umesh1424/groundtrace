"""Conservative, local extraction of answer propositions with source offsets."""

from __future__ import annotations

import re
from dataclasses import dataclass

from athena_verify.parser import split_sentences

_AUX = r"is|are|was|were|has|have|had|does|do|did|can|could|will|would|should|may|must"
_VERB = re.compile(
    rf"\b(?:{_AUX}|[a-z]+(?:ed|es)|won|lost|born|died|costs?|weighs?|owns?"
    r"|became|founded|began|started|signed|paid|lives?|worked|contains?|requires?)\b"
)
_COORD = re.compile(r"\s*(?:;|,\s*(?:and|but|yet)\b|\s+(?:and|but|yet)\b)\s*")
_SCOPED = re.compile(
    r"\b(?:if|unless|provided that|assuming that|not (?:true|known|clear) that)\b"
    r"|^(?:although|when)\b",
    re.I,
)
_META = re.compile(
    r"^(?:based on|according to)\s+(?:the\s+)?(?:given\s+|provided\s+)?"
    r"(?:context|passages?|sources?|information|documents?|evidence)\s*,\s*",
    re.I,
)
_NON_FACTUAL = re.compile(
    r"(?:sure|yes,? i can help(?: you)?|sure,? i can help(?: you)?(?: with that)?"
    r"|thanks(?: for asking)?|thank you|please clarify|i (?:do not know|don't know)"
    r"|i (?:cannot|can't|am unable to) answer(?: .*?)?"
    r"|(?:there is )?(?:insufficient|not enough) (?:information|evidence|context)(?: .*?)?"
    r"|(?:the |provided |given )*(?:passages?|context|sources?|documents?) "
    r"(?:do|does) not (?:mention|provide|state|say|include|specify|contain) .+)",
    re.I,
)
_IRREGULAR_PAST = {
    "become": "became",
    "begin": "began",
    "go": "went",
    "have": "had",
    "make": "made",
    "pay": "paid",
    "take": "took",
    "win": "won",
    "write": "wrote",
    "leave": "left",
}


@dataclass(frozen=True)
class DraftClaim:
    text: str
    proposition: str
    start: int
    end: int
    non_factual: bool = False


@dataclass(frozen=True)
class AnswerSentence:
    text: str
    start: int
    end: int
    claims: list[DraftClaim]


def _past(verb: str) -> str:
    if verb in _IRREGULAR_PAST:
        return _IRREGULAR_PAST[verb]
    if verb.endswith("e"):
        return verb + "d"
    if verb.endswith("y") and len(verb) > 1 and verb[-2] not in "aeiou":
        return verb[:-1] + "ied"
    return verb + "ed"


def _positive_predicate(aux: str, predicate: str) -> str:
    verb, _, rest = predicate.partition(" ")
    if aux == "did":
        return f"{_past(verb)} {rest}".strip()
    if aux == "does":
        suffix = "es" if verb.endswith(("s", "sh", "ch", "x", "o")) else "s"
        return f"{verb}{suffix} {rest}".strip()
    if aux == "do":
        return predicate
    return f"{aux} {predicate}"


def _polar_question(question: str, answer: str) -> str | None:
    match = re.fullmatch(rf"({_AUX})\s+(.+)", question, re.I)
    if not match:
        return None
    aux, remainder = match.group(1).lower(), match.group(2)
    if aux in {"do", "does", "did"}:
        boundary = re.search(r"\s+(?:both\s+)?[a-z]+\b", remainder)
        # Do-support questions commonly have a title-cased subject or a noun phrase.
        boundary = (
            re.search(
                r"\s+(?=(?:both\s+)?(?:win|lose|live|perform|release|found|sign|"
                r"own|contain|have|include|cost|work|serve|join|use|make|take|"
                r"begin|start|end|die|pass|approve|publish|write|visit|open)\b)",
                remainder,
                re.I,
            )
            or boundary
        )
        if not boundary:
            return None
        subject = remainder[: boundary.start()]
        predicate = remainder[boundary.end() :]
    else:
        boundary = re.search(
            r"\s+(?=(?:not |both |[a-z]+ed\b|[a-z]+ing\b|older\b|younger\b|"
            r"more\b|less\b|a\b|an\b|in\b|from\b|the (?:same|first|last)\b))",
            remainder,
        ) or re.search(r"\s+(?=[a-z]+$)", remainder)
        if not boundary:
            return None
        subject, predicate = remainder[: boundary.start()], remainder[boundary.end() :]
    if answer == "no":
        if predicate.startswith(("both ", "either ")):
            return f"It is not the case that {subject} {aux} {predicate}"
        if predicate.startswith("not "):
            return f"{subject} {_positive_predicate(aux, predicate[4:])}"
        return f"{subject} {aux} not {predicate}"
    if predicate.startswith("both ") and aux in {"do", "does", "did"}:
        return f"{subject} both {_positive_predicate(aux, predicate[5:])}"
    return f"{subject} {_positive_predicate(aux, predicate)}"


def reconstruct(question: str, fragment: str) -> str:
    """Complete common short-answer forms while retaining the original text separately."""
    question = question.strip().rstrip(" ?.")
    value = fragment.strip().rstrip(".!?")
    if not question or not value or question.casefold() == value.casefold():
        return fragment
    normalized = value.casefold()
    if normalized in {"yes", "no"}:
        return _polar_question(question, normalized) or (
            f"The proposition asked by '{question}' is "
            f"{'true' if normalized == 'yes' else 'false'}."
        )
    if len(value.split()) > 12 or _VERB.search(value):
        return fragment

    match = re.fullmatch(r"(.+?)\b(?:what|which|whom)\s*(?:[a-z ]*)", question)
    if match and re.search(r"\b(?:of|by|in|from|with|to|as)\s+$", match[1]):
        return f"{match[1]}{value}."

    match = re.fullmatch(
        r"(?:who|which (?:one|person))\s+(?:is|was)\s+"
        r"(older|younger|earlier|later|larger|smaller)\s+(.+?)\s+or\s+(.+)",
        question,
        re.I,
    )
    if match:
        comparison, first, second = match.groups()
        other = {first.strip().casefold(): second, second.strip().casefold(): first}.get(normalized)
        if other:
            return f"{value} is {comparison} than {other}."

    match = re.fullmatch(
        r"(where|when|why|how)\s+(is|are|was|were|did|does|do)\s+(.+)", question, re.I
    )
    if match:
        wh, aux, rest = match.groups()
        wh, aux = wh.lower(), aux.lower()
        subject, predicate = _split_question_predicate(rest, aux)
        prefix = f"{subject} {_positive_predicate(aux, predicate)}".strip()
        if wh == "why":
            return f"{prefix} because {value}."
        if wh == "how":
            return f"{prefix} by {value}."
        connector = "on" if wh == "when" and re.search(r"\d+\s|[A-Za-z]+\s+\d+", value) else "in"
        tail = (
            value
            if re.match(r"^(?:in|on|at|from|by|during)\s", value, re.I)
            else f"{connector} {value}"
        )
        return f"{prefix} {tail}."

    match = re.fullmatch(r"how many\s+(.+?)\s+(?:are|were|does|did|do)\s+(.+)", question, re.I)
    if match:
        item, remainder = match.groups()
        if re.match(r"^in\b", remainder, re.I):
            return f"There are {value} {item} {remainder}."
        return f"{remainder} has {value} {item}."

    match = re.fullmatch(
        r"(?:what|which)\s+(?:year|date)\s+(?:was|were|did)\s+(.+)", question, re.I
    )
    if match:
        rest = match[1]
        subject, predicate = _split_question_predicate(rest, "was")
        return f"{subject} was {predicate} in {value}.".replace("  ", " ")

    match = re.fullmatch(
        r"(?:who|what|which(?:\s+\w+)?)\s+(is|are|was|were)\s+(.+)", question, re.I
    )
    if match:
        return f"{match[2]} {match[1]} {value}."

    match = re.fullmatch(
        r"(?:who|what|which(?:\s+\w+){0,4})\s+"
        r"(wrote|won|founded|invented|directed|created|discovered|published|owns|"
        r"played|signed|released|leads|built|made|stated|said)\s+(.+)",
        question,
        re.I,
    )
    if match:
        return f"{value} {match[1]} {match[2]}."
    return f"The answer to '{question}?' is {value}."


def _split_question_predicate(rest: str, aux: str) -> tuple[str, str]:
    if aux in {"did", "does", "do"}:
        pattern = (
            r"\s+(?=(?:die|live|begin|start|end|open|close|release|happen|occur|take|"
            r"go|work|move|perform|finish)\b)"
        )
    else:
        pattern = (
            r"\s+(?=(?:based|born|founded|released|published|located|established|"
            r"created|built|held|introduced|completed|formed|opened)\b)"
        )
    candidates = list(re.finditer(pattern, rest, re.I))
    if candidates:
        match = candidates[-1]
        return rest[: match.start()], rest[match.end() :]
    return rest, ""


def extract_sentences(
    question: str, answer: str, *, question_aware: bool, split_compounds: bool
) -> list[AnswerSentence]:
    sentences = []
    cursor = 0
    for sentence in split_sentences(answer):
        position = answer.index(sentence, cursor)
        cursor = position + len(sentence)
        start, end = 0, len(sentence)
        # Keep the original sentence for compatibility, but exclude a framing prefix
        # from the span of the factual claim.
        prefix = _META.match(sentence)
        if prefix:
            start = prefix.end()
        claims: list[tuple[int, int, str]] = []
        shared_subject = ""
        if split_compounds:
            for boundary in _COORD.finditer(sentence, start):
                left, right = sentence[start : boundary.start()], sentence[boundary.end() :]
                left_verb, right_verb = _VERB.search(left), _VERB.search(right)
                if not left_verb or not right_verb or _SCOPED.search(left):
                    continue
                if right_verb.start() == 0:
                    if not re.match(rf"(?:{_AUX})\b", right):
                        continue
                    subject = left[: left_verb.start()].strip() or shared_subject
                    if not subject:
                        continue
                else:
                    subject = ""
                claims.append((start, boundary.start(), shared_subject))
                start, shared_subject = boundary.end(), subject
        claims.append((start, end, shared_subject))

        drafts = []
        for start, end, shared_subject in claims:
            raw = sentence[start:end]
            value = raw.strip()
            if not value:
                continue
            start += len(raw) - len(raw.lstrip())
            end = start + len(value)
            non_factual = bool(value.endswith("?") or _NON_FACTUAL.fullmatch(value.rstrip(".!? ")))
            proposition = f"{shared_subject} {value}" if shared_subject else value
            if question_aware and not non_factual:
                proposition = reconstruct(question, proposition)
            drafts.append(
                DraftClaim(value, proposition, position + start, position + end, non_factual)
            )
        sentences.append(AnswerSentence(sentence, position, cursor, drafts))
    return sentences
