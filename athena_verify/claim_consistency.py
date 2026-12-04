"""High-precision consistency checks for comparable evidence statements."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal

_NUMBER = re.compile(
    r"(?<![\w.])(?P<currency>[$€£])?\s*(?P<value>[+-]?\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?:\s*(?P<scale>million|billion|thousand|[kmb](?!\w)))?"
    r"(?:\s*(?P<unit>%|percent\b|met(?:er|re)s?\b|kilomet(?:er|re)s?\b|"
    r"feet\b|foot\b|miles?\b|days?\b|hours?\b|years?\b|dollars?\b))?(?![\w.])",
    re.I,
)
_SCALES = {"k": 1000, "thousand": 1000, "m": 10**6, "million": 10**6, "b": 10**9, "billion": 10**9}
_UNITS = {
    "$": "usd",
    "€": "eur",
    "£": "gbp",
    "dollar": "usd",
    "dollars": "usd",
    "percent": "%",
    "metre": "meter",
    "metres": "meter",
    "meters": "meter",
    "kilometre": "kilometer",
    "kilometres": "kilometer",
    "kilometers": "kilometer",
    "feet": "foot",
}
_LENGTH_IN_METERS = {
    "meter": Decimal("1"),
    "kilometer": Decimal("1000"),
    "foot": Decimal("0.3048"),
    "mile": Decimal("1609.344"),
}
_QUANTITY_QUALIFIER = re.compile(
    r"\b(?:about|around|approximately|roughly|nearly|estimated|at (?:least|most)|"
    r"(?:less|more|fewer|greater) than|up to|between|no (?:more|less) than|"
    r"minimum|maximum|under|over)\b|±",
    re.I,
)
_COMPARISON = re.compile(
    r"^(.+?) (?:is|was) (older|younger|earlier|later|larger|smaller|higher|lower) than (.+?)$",
    re.I,
)
_OPPOSITES = {
    "older": "younger",
    "younger": "older",
    "earlier": "later",
    "later": "earlier",
    "larger": "smaller",
    "smaller": "larger",
    "higher": "lower",
    "lower": "higher",
}
_NAME = r"[A-Z][\w’'-]*(?:\s+(?:(?:of|the|and|de|van)\s+)?[A-Z][\w’'-]*)*"
_ENTITY = re.compile(
    rf"^(?P<anchor>.+?)\s+(?P<relation>(?i:is\s+(?:named|called|known\s+as)|"
    rf"was\s+(?:named|called|written\s+by|directed\s+by|founded\s+by)|"
    rf"(?:is|was)\s+born\s+in))\s+(?P<object>{_NAME})$"
)
_BIRTH = re.compile(
    r"\b(?:born\s+(?:on\s+|in\s+)?|(?:is|was)\s+born\s+)([^;()\n]+?)"
    r"\b((?:18|19|20)\d{2})\b",
    re.I,
)
_MONTHS = {
    name: idx
    for idx, name in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ],
        1,
    )
}


def _normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def _numbers(text: str) -> tuple[str, list[tuple[Decimal, str, str]]]:
    quantities: list[tuple[Decimal, str, str]] = []

    def replace(match: re.Match[str]) -> str:
        scale = _SCALES.get((match["scale"] or "").lower(), 1)
        unit = (match["currency"] or match["unit"] or "").lower()
        unit = _UNITS.get(unit, unit.rstrip("s"))
        value = Decimal(match["value"].replace(",", "")) * scale
        original_unit = unit
        if unit in _LENGTH_IN_METERS:
            value *= _LENGTH_IN_METERS[unit]
            unit = "meter"
        quantities.append((value, unit, original_unit))
        return " NUMBER "

    return _normalized(_NUMBER.sub(replace, text)), quantities


def compare_statement(claim: str, evidence: str) -> str | None:
    """Return a contradiction reason only for directly aligned statements."""
    first, second = claim.strip(" .!?"), evidence.strip(" .!?")
    frame, wanted = _numbers(first)
    evidence_frame, found = _numbers(second)
    if (
        wanted
        and frame == evidence_frame
        and len(wanted) == len(found)
        and not _QUANTITY_QUALIFIER.search(first)
        and not _QUANTITY_QUALIFIER.search(second)
    ):
        for (value, unit, original), (other_value, other_unit, other_original) in zip(
            wanted, found, strict=True
        ):
            # Counts/years may have no explicit unit. Explicit dimension changes
            # require a shared dimension or a known quantity family.
            tolerance = Decimal(0)
            if unit == other_unit == "meter" and original != other_original:
                # Documents often round a unit conversion to two significant figures.
                tolerance = max(abs(value), abs(other_value)) * Decimal("0.01")
            if unit == other_unit and abs(value - other_value) > tolerance:
                return "numerical_mismatch"
            if unit != other_unit and {unit, other_unit} <= {"usd", "eur", "gbp"}:
                return "currency_mismatch"

    # Only flag a polarity flip where the remainder of the statement is identical.
    # Conditional and "not only" expressions require broader scope handling.
    def polarity(statement: str) -> tuple[str, bool]:
        normalized = " ".join(statement.casefold().split())
        stripped, count = re.subn(
            r"\b(is|are|was|were|can|could|will|would|should|may|must|has|have|had) "
            r"not (?!only\b)",
            r"\1 ",
            normalized,
            count=1,
        )
        return stripped, bool(count)

    first_base, first_negative = polarity(first)
    second_base, second_negative = polarity(second)
    if first_base == second_base and first_negative != second_negative:
        return "negation_mismatch"

    left, right = _COMPARISON.fullmatch(first), _COMPARISON.fullmatch(second)
    if left and right:
        a, relation, b = (_normalized(part) for part in left.groups())
        c, other_relation, d = (_normalized(part) for part in right.groups())
        if (a, b) == (c, d) and _OPPOSITES[relation] == other_relation:
            return "reversed_comparison"
        if (a, b) == (d, c) and relation == other_relation:
            return "reversed_comparison"

    subject, source = _ENTITY.fullmatch(first), _ENTITY.fullmatch(second)
    if (
        subject
        and source
        and all(
            _normalized(subject[key]) == _normalized(source[key]) for key in ("anchor", "relation")
        )
    ):
        claimed = set(_normalized(subject["object"]).split())
        supplied = set(_normalized(source["object"]).split())
        if not (claimed <= supplied or supplied <= claimed):
            return "entity_substitution"
    return None


def _birth_date(text: str, name: str) -> tuple[int, int, int] | None:
    match = re.match(re.escape(name) + r"\s*(?:\([^)]*\)\s*)?", text, re.I)
    if not match:
        return None
    born = _BIRTH.search(text, len(name))
    if not born or born.start() - len(name) > 100:
        return None
    year = int(born[2])
    month_match = re.search(r"\b(" + "|".join(_MONTHS) + r")\b", born[1], re.I)
    if not month_match:
        return year, 0, 0
    month = _MONTHS[month_match[0].lower()]
    day_match = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", born[1])
    if not day_match:
        return year, month, 0
    day = int(day_match[1])
    try:
        date(year, month, day)
    except ValueError:
        return None
    return year, month, day


def birth_comparison(claim: str, passages: list[str]) -> tuple[bool, tuple[int, int]] | None:
    """Use uniquely dated births for older/younger comparisons."""
    match = _COMPARISON.fullmatch(claim.strip(" .!?"))
    if not match or match[2].lower() not in {"older", "younger"}:
        return None
    dates: list[dict[tuple[int, int, int], int]] = []
    for name in (match[1], match[3]):
        dated: dict[tuple[int, int, int], int] = {}
        for idx, passage in enumerate(passages):
            birth = _birth_date(passage, name)
            if birth:
                dated.setdefault(birth, idx)
        dates.append(dated)
    if any(len(dated) != 1 for dated in dates):
        return None
    (first, first_idx), (second, second_idx) = [next(iter(dated.items())) for dated in dates]
    for left, right in zip(first, second, strict=True):
        if not left or not right:
            return None
        if left != right:
            supported = (left < right) == (match[2].lower() == "older")
            return supported, (first_idx, second_idx)
    return None
