"""How often do sensible searches find the passages the tools go straight to? `uv run sweep`"""

import asyncio
from typing import NamedTuple

from agentic_rag.answer_key import QUESTION
from agentic_rag.settings import Settings
from agentic_rag.steps import Library, open_library


class Gap(NamedTuple):
    name: str
    proof: str
    filing_id: str | None  # the filing to search, when the agent already knows it
    queries: tuple[str, ...]


GAPS = (
    Gap(
        "the amounts in Section 7.19",
        "after: $6,000,000",
        "amendment-4",
        (
            "Section 7.19",
            "Section 7.19 amounts",
            "Cash Floor amounts",
            "minimum Qualified Cash",
            "Qualified Cash amount for each period",
            "Qualified Cash not less than",
            "Fourth Amendment minimum cash",
            "amount shown below for the period",
        ),
    ),
    Gap(
        "the text of Section 6.14(b)",
        "During each Seasonal Period, every amount",
        "amendment-3",
        (
            "Section 6.14(b)",
            "Section 6.14",
            "6.14",
            "text of Section 6.14(b)",
            "exception in Section 6.14(b)",
            "what does Section 6.14(b) say",
            "Section 6.14(b) minimum liquidity",
            "reduction of the minimum liquidity amount",
        ),
    ),
    Gap(
        "the definition of Liquidity",
        "“Liquidity” means",
        "agreement",
        (
            "definition of Liquidity",
            "Liquidity definition",
            "“Liquidity” means",
            "Liquidity means",
            "what counts as Liquidity",
            "what does Liquidity include",
            "how is Liquidity calculated",
            "Liquidity cash and cash equivalents",
        ),
    ),
    Gap(
        "the definition of Qualified Cash",
        "“Qualified Cash” means",
        "amendment-4",
        (
            "definition of Qualified Cash",
            "Qualified Cash definition",
            "“Qualified Cash” means",
            "Qualified Cash means",
            "what counts as Qualified Cash",
            "what does Qualified Cash include",
            "how is Qualified Cash calculated",
            "Qualified Cash unrestricted cash",
        ),
    ),
    Gap(
        "the Fifth Amendment's new amount",
        "every period is $4,750,000",
        None,
        (
            "amendment to Section 7.19",
            "changes to Section 7.19",
            "Section 7.19 amended",
            "current minimum Qualified Cash",
            "latest minimum cash amount",
            "Cash Floor reduced",
            "minimum cash requirement today",
            "amendments after the Fourth Amendment",
        ),
    ),
)


PASSAGES = (
    ("agreement", "Liquidity of not less than $12,000,000"),
    ("amendment-2", "with “$9,500,000”"),
    ("amendment-4", "will not at any time permit Qualified Cash"),
    ("amendment-4", "after: $6,000,000"),
    ("amendment-5", "every period is $4,750,000"),
    ("amendment-3", "During each Seasonal Period, every amount"),
)


def show_ranks(library: Library) -> None:
    """How far down the list each needed passage is, when the search is the question itself."""
    print(f"Place in the results for the question itself, out of {len(library.corpus.chunks)}")
    results = [search.rank(QUESTION) for search in (library.vector, library.hybrid)]
    for filing_id, proof in PASSAGES:
        vector, hybrid = (
            1 + next(i for i, c in enumerate(r) if c.filing_id == filing_id and proof in c.text)
            for r in results
        )
        print(f"  {filing_id:12} {proof:42} vector {vector:3}, hybrid {hybrid:3}")
    print()


def sweep(library: Library, settings: Settings) -> list[tuple[Gap, int, int | None]]:
    """For each gap: how many of its queries find it, in every filing and in the right one."""

    def hits(gap: Gap, filing_ids: list[str] | None) -> int:
        results = (library.hybrid.rank(q, filing_ids)[: settings.top_k] for q in gap.queries)
        return sum(any(gap.proof in chunk.text for chunk in found) for found in results)

    return [
        (gap, hits(gap, None), hits(gap, [gap.filing_id]) if gap.filing_id else None)
        for gap in GAPS
    ]


async def run_and_show(settings: Settings) -> None:
    library = await open_library(settings)
    show_ranks(library)
    print("Searches that find the passage in the top results, out of 8 phrasings")
    for gap, everywhere, in_filing in sweep(library, settings):
        known = "filing not known yet" if in_filing is None else f"{in_filing} in the right filing"
        print(f"  {gap.name:34} {everywhere} in all filings, {known}")


def main() -> None:
    asyncio.run(run_and_show(Settings()))


if __name__ == "__main__":
    main()
