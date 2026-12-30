"""Checks on a finished answer. Plain code: nothing here asks a model for its opinion."""

import re
from decimal import Decimal

from agentic_rag.evidence import Evidence
from agentic_rag.models import Answer

DIGITS = r"\d+(?:,\d{3})*(?:\.\d+)?"
NUMBER = re.compile(DIGITS)
AMOUNT = re.compile(rf"(?:\$|\bUSD)\s?({DIGITS})(?:\s(thousand|million|billion)\b)?", re.IGNORECASE)
PERCENT = re.compile(rf"({DIGITS})\s?(?:%|percent\b)()", re.IGNORECASE)
SCALE = {"": 1, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}


def to_decimal(digits: str) -> Decimal:
    return Decimal(digits.replace(",", ""))


def numbers_read(evidence: Evidence) -> set[Decimal]:
    """Every number in what was read. Sums and questions don't count: the model wrote those."""
    texts = [t for key, t in evidence.shown.items() if not key.startswith(("user:", "calc:"))]
    return {to_decimal(digits) for text in texts for digits in NUMBER.findall(text)}


def parse(found: re.Match[str]) -> tuple[Decimal, int]:
    """The number as written, and what to multiply it by: "$1.5 million" is 1.5 and 1,000,000."""
    return to_decimal(found[1]), SCALE[(found[2] or "").lower()]


def is_rounded(exact: Decimal, written: Decimal) -> bool:
    """True when the written number is the exact one, rounded to the digits it shows."""
    last_digit = Decimal(1).scaleb(int(written.as_tuple().exponent))
    return abs(exact - written) * 2 <= last_digit


def find_problems(answer: Answer, evidence: Evidence) -> list[str]:
    """Everything that can't be traced, in words the model can act on."""
    problems = [
        f"You cited {cited}, which you never read."
        for cited in answer.citations
        if cited not in evidence.shown
    ]
    if not evidence.shown:
        problems.append("You haven't looked anything up yet.")
    elif not answer.citations and not answer.not_in_documents:
        problems.append("The answer cites nothing.")

    cited = {key: evidence.shown[key] for key in answer.citations if key in evidence.shown}
    sources = [text for key, text in cited.items() if not key.startswith("user:")]
    worked_out = [
        abs(Decimal(text.rpartition("=")[2].strip()))
        for key, text in cited.items()
        if key.startswith("calc:")
    ]
    for kind in (AMOUNT, PERCENT):  # so that "Section 6.14" can't vouch for "$6.14"
        read = {n * scale for text in sources for n, scale in map(parse, kind.finditer(text))}
        for found in kind.finditer(answer.text):
            number, scale = parse(found)
            if number * scale in read or any(is_rounded(n / scale, number) for n in worked_out):
                continue
            problems.append(
                f"{found[0]} is in none of the passages you cited. Cite its source, or work it out "
                "with the calculate tool."
            )
    return list(dict.fromkeys(problems))
