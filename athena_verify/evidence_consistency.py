"""Source-backed aliases and conservative temporal and relational matching."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from datetime import date

from athena_verify.claim_consistency import _numbers, compare_statement
from athena_verify.claim_extraction import AnswerSentence, reconstruct
from athena_verify.evidence_retrieval import Premise
from athena_verify.models import SupportingSpan

_ACRONYM = re.compile(
    r"(?P<long>(?:[A-Z][\w'-]+(?:\s+(?:of|the|and|for))?\s+){1,7}"
    r"[A-Z][\w'-]+)\s*\((?P<short>[A-Z]{2,10})\)"
)
_NAMED = re.compile(
    r"\b([A-Z][\w'-]+(?: [A-Z][\w'-]+){0,5})\s*"
    r"[,\(]?\s*(?:also known as|a\.?k\.?a\.?)\s+[\"']?"
    r"([A-Z][\w'-]+(?: [A-Z][\w'-]+){0,5})"
)
_MONTHS = {
    name.lower(): idx
    for idx, name in enumerate(
        [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ],
        1,
    )
}
_MONTH_WORD = "|".join(_MONTHS)
_DATE = re.compile(
    rf"\b(?:(?:(?P<mon>{_MONTH_WORD}) (?P<day>\d{{1,2}})(?:st|nd|rd|th)?[,]? |"
    rf"(?P<day2>\d{{1,2}})(?:st|nd|rd|th)? (?P<mon2>{_MONTH_WORD}) )(?P<year>\d{{4}})|"
    r"(?P<iso_year>\d{4})-(?P<iso_month>\d{2})-(?P<iso_day>\d{2}))\b",
    re.I,
)
_ORDER = re.compile(r"^(.+?)\s+(before|after|earlier than|later than)\s+(.+?)\s*[.!?]?$", re.I)
_RELATION = re.compile(
    r"^(.+?)\s+(weighs|costs|earns|pays|contains|holds)\s+(more|less|fewer)\s+than\s+"
    r"(.+?)\s*[.!?]?$",
    re.I,
)
_AMOUNT = re.compile(r"\b(?:equals|is equal to|amounts to|totals|stands at)\b", re.I)
_SUBJECT = re.compile(
    r"^([A-Z][\w'-]+(?: [A-Z][\w'-]+){0,4})\s+"
    r"(?:is|was|has|had|wrote|formed|opened|founded|released|signed|died)\b"
)
_SCOPE = re.compile(
    r"\b(?:about|around|approximately|circa|before|after|by|between|from|until)\b", re.I
)


class AliasIndex:
    """Resolve only aliases explicitly defined without a competing expansion."""

    def __init__(self, evidence: list[Premise]) -> None:
        candidates: dict[str, dict[str, SupportingSpan]] = defaultdict(dict)
        for premise in evidence:
            for match in _ACRONYM.finditer(premise.text):
                words = match["long"].split()
                short = match["short"]
                while words and "".join(word[0] for word in words if word[0].isupper()) != short:
                    words.pop(0)
                if len(words) > 1:
                    candidates[short].setdefault(" ".join(words), premise.spans[0])
            for match in _NAMED.finditer(premise.text):
                candidates[match[2]].setdefault(match[1], premise.spans[0])
        self.aliases = {
            key: next(iter(values.items()))
            for key, values in candidates.items()
            if len(values) == 1
        }
        self.pattern = (
            re.compile(
                r"(?<!\w)(?:"
                + "|".join(re.escape(key) for key in sorted(self.aliases, key=len, reverse=True))
                + r")(?!\w)"
            )
            if self.aliases
            else None
        )

    def resolve(self, text: str) -> tuple[str, tuple[SupportingSpan, ...]]:
        if self.pattern is None:
            return text, ()
        citations = []

        def replace_alias(match: re.Match[str]) -> str:
            name, citation = self.aliases[match[0]]
            if citation not in citations:
                citations.append(citation)
            return name

        return self.pattern.sub(replace_alias, text), tuple(citations)


def contextualize(
    question: str, sentences: list[AnswerSentence], previous: str = ""
) -> list[AnswerSentence]:
    """Add context to compositional questions and unambiguous follow-up claims."""
    outputs = []
    for sentence in sentences:
        claims = []
        for draft in sentence.claims:
            proposition = draft.proposition
            if not draft.non_factual and proposition.startswith("The answer to '"):
                rewritten = _complex_question(question, draft.text)
                if rewritten is not None:
                    proposition = rewritten
            if not draft.non_factual and previous:
                anchor = _SUBJECT.match(previous)
                pronoun = re.match(r"^(?:It|He|She)\b", proposition)
                if (
                    anchor
                    and pronoun
                    and not re.search(r"\b[A-Z][a-z]+\b", previous[anchor.end() :])
                ):
                    proposition = anchor[1] + proposition[pronoun.end() :]
            claims.append(replace(draft, proposition=proposition))
            if not draft.non_factual:
                previous = proposition
        outputs.append(replace(sentence, claims=claims))
    return outputs


def _complex_question(question: str, answer: str) -> str | None:
    question = question.strip(" ?.!")
    answer = answer.strip(" ?.!")
    match = re.fullmatch(
        r"(?:in )?which (?:city|country|state|place)\s+"
        r"(?:is|was)\s+(.+?)\s+(based|located|headquartered|born)",
        question,
        re.I,
    )
    if match:
        return f"{match[1]} is {match[2]} in {answer}."
    match = re.fullmatch(
        r"(?:what|which) (?:team|group|organization|company|school)\s+"
        r"did (.+?) (join|found|create|attend|own|lead)(?: (.+))?",
        question,
        re.I,
    )
    if match:
        subject, verb, qualifier = match.groups()
        stem = {
            "join": "joined",
            "found": "founded",
            "create": "created",
            "attend": "attended",
            "own": "owned",
            "lead": "led",
        }[verb.casefold()]
        tail = f" {qualifier}" if qualifier else ""
        return f"{subject} {stem} {answer}{tail}."
    match = re.fullmatch(r"(?:what|which) (?:city|country|state) was (.+?) born in", question, re.I)
    if match:
        return reconstruct(f"Where was {match[1]} born?", answer)
    return None


def extended_support(claim: str, source: str) -> bool:
    """Recognize aligned propositions with equivalent date or quantity formats."""
    left, dates = _date_frame(claim)
    right, source_dates = _date_frame(source)
    if dates:
        return left == right and dates == source_dates
    left, values = _numbers(_AMOUNT.sub("is", claim).strip(" .!?"))
    right, source_values = _numbers(_AMOUNT.sub("is", source).strip(" .!?"))
    return (
        bool(values)
        and left == right
        and [value[:2] for value in values] == [value[:2] for value in source_values]
    )


def _date_frame(text: str) -> tuple[str, list[date]]:
    dates = []

    def collect(year: int, month: int, day: int, raw: str) -> str:
        try:
            dates.append(date(year, month, day))
        except ValueError:
            return raw
        return " DATE "

    def replace_date(match: re.Match[str]) -> str:
        if match["iso_year"]:
            return collect(
                int(match["iso_year"]), int(match["iso_month"]), int(match["iso_day"]), match[0]
            )
        return collect(
            int(match["year"]),
            _MONTHS[(match["mon"] or match["mon2"]).lower()],
            int(match["day"] or match["day2"]),
            match[0],
        )

    text = _DATE.sub(replace_date, text)
    return " ".join(re.findall(r"\w+", text.casefold())), dates


def extended_contradiction(claim: str, source: str) -> str | None:
    """Check aligned exact dates and directed temporal relations."""
    if _AMOUNT.search(claim) or _AMOUNT.search(source):
        reason = compare_statement(_AMOUNT.sub("is", claim), _AMOUNT.sub("is", source))
        if reason in {"numerical_mismatch", "currency_mismatch"}:
            return reason
    claim_frame, claim_dates = _date_frame(claim)
    source_frame, source_dates = _date_frame(source)
    if (
        claim_frame == source_frame
        and claim_dates
        and source_dates
        and claim_dates != source_dates
        and not _SCOPE.search(claim)
    ):
        return "temporal_date_mismatch"
    left, right = _ORDER.fullmatch(claim.strip()), _ORDER.fullmatch(source.strip())

    def relation(match: re.Match[str]) -> tuple[str, str]:
        first, operator, second = (part.casefold().strip() for part in match.groups())
        return (first, second) if operator in {"before", "earlier than"} else (second, first)

    if left and right:
        first, second = relation(left)
        if first != second and relation(right) == (second, first):
            return "reversed_temporal_relation"

    left, right = _RELATION.fullmatch(claim.strip()), _RELATION.fullmatch(source.strip())
    if left and right and left[2].casefold() == right[2].casefold():

        def ascending(match: re.Match[str]) -> tuple[str, str]:
            first, second = match[1].casefold(), match[4].casefold()
            return (second, first) if match[3].casefold() == "more" else (first, second)

        first, second = ascending(left)
        if first != second and ascending(right) == (second, first):
            return "reversed_quantitative_relation"
    return None
