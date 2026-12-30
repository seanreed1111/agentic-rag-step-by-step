"""The ten facts a complete answer holds, and the text that proves each one.

A fact counts as proven only when every piece of its proof has been shown to the model. The steps
are scored with this list, and the free stand-in for the model may only state facts from it.
"""

from typing import NamedTuple

QUESTION = (
    "How has the minimum liquidity requirement changed since the loan was signed, and by how much?"
)


class Fact(NamedTuple):
    name: str
    says: str
    proof: tuple[str, ...]


FACTS = (
    Fact(
        "signed at $12,000,000",
        "When the loan was signed, Section 6.5(d) required Liquidity of at least $12,000,000 at "
        "the end of each fiscal quarter.",
        ("last day of each fiscal quarter, Liquidity of not less than $12,000,000",),
    ),
    Fact(
        "cut to $9,500,000",
        "The Second Amendment cut the amount to $9,500,000.",
        ("replacing “$12,000,000” with “$9,500,000”",),
    ),
    Fact(
        "quarterly test became monthly",
        "The Third Amendment changed the test from every quarter to every month, without "
        "saying so.",
        ("fiscal [-quarter,-] {+month,+} Liquidity",),
    ),
    Fact(
        "replaced by Section 7.19",
        "The Fourth Amendment replaced it with Section 7.19, a floor on Qualified Cash that "
        "applies at all times.",
        ("will not at any time permit Qualified Cash",),
    ),
    Fact(
        "$7,000,000, then $6,000,000",
        "That floor was $7,000,000, and $6,000,000 from April 2025.",
        ("March 31, 2025: $7,000,000", "after: $6,000,000"),
    ),
    Fact(
        "$4,750,000 now",
        "The Fifth Amendment set it to $4,750,000 from October 2025.",
        ("the amount for every period is $4,750,000",),
    ),
    Fact(
        "$1,500,000 lower in season",
        "Every one of these amounts is $1,500,000 lower from November through January.",
        ("During each Seasonal Period, every amount", "lowered by $1,500,000"),
    ),
    Fact(
        "what counts got narrower",
        "The two amounts don't count the same money: Liquidity included cash equivalents and "
        "unused borrowing, and Qualified Cash is only cash in certain bank accounts.",
        ("“Liquidity” means, at any time", "“Qualified Cash” means unrestricted cash"),
    ),
    Fact(
        "which requirement is meant",
        "This is the covenant, as you confirmed, and not the separate test for paying dividends.",
        ("Reply: The covenant",),
    ),
    Fact(
        "down $7,250,000, or 60.4%",
        "In total the amount is down $7,250,000, or 60.4%.",
        ("12000000 - 4750000 = 7250000", "/ 12000000 * 100 = 60.41"),
    ),
)

# What a reader who had seen only this much would call today's requirement. The last match wins.
TODAY = (
    ("Liquidity of at least $18,000,000", "I can only find a one-time closing test: $18,000,000."),
    ("Liquidity of not less than $12,000,000", "Today's requirement is $12,000,000."),
    ("Liquidity of not less than $9,500,000", "Today's requirement is $9,500,000."),
    (
        "replaced by the new Section 7.19",
        "Section 7.19 sets today's amount, and I haven't read it.",
    ),
    ("than the amount shown below", "Section 7.19 sets it now, but the amount is cut off."),
    ("April 1, 2025 and after: $6,000,000", "Today's requirement is $6,000,000."),
    ("the amount for every period is $4,750,000", "Today's requirement is $4,750,000."),
)


def proven(read: str) -> list[Fact]:
    return [fact for fact in FACTS if all(piece in read for piece in fact.proof)]


def todays_amount(read: str) -> str:
    seen = [says for sign, says in TODAY if sign in read]
    return seen[-1] if seen else "I can't find today's requirement."
