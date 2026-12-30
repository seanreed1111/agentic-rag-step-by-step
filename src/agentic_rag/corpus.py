"""Loads the filings and cuts them into chunks."""

import re
import tomllib
from datetime import date
from functools import cached_property
from pathlib import Path

from pydantic import BaseModel

WINDOW_WORDS = 120
OVERLAP_WORDS = 20


class Filing(BaseModel, frozen=True):
    id: str
    title: str
    date: date
    has_full_text: bool = False  # carries the whole agreement, not only the changes to it


class Chunk(BaseModel, frozen=True):
    id: str  # for example "agreement:041"
    filing_id: str
    heading: str
    text: str


def section_number(text: str) -> str:
    """6.14, from "6.14", "Section 6.14(b)" or "6.14 Seasonal Operations". Otherwise empty."""
    found = re.match(r"(?:Section )?(\d+\.\d+)", text.strip())
    return found.group(1) if found else ""


class Section(BaseModel, frozen=True):
    filing_id: str
    heading: str
    text: str
    chunk_ids: tuple[str, ...]

    @property
    def number(self) -> str:
        """Its number in the agreement, such as "6.5", or "" for an amendment's own parts."""
        return section_number(self.heading)


class Corpus:
    """The filings, oldest first, with their sections and chunks in reading order."""

    def __init__(self, filings: list[Filing], sections: list[Section], chunks: list[Chunk]) -> None:
        self.filings = sorted(filings, key=lambda f: f.date)
        self.sections = sections
        self.chunks = chunks

    @cached_property
    def by_id(self) -> dict[str, Chunk]:
        return {chunk.id: chunk for chunk in self.chunks}

    @cached_property
    def filing_by_id(self) -> dict[str, Filing]:
        return {filing.id: filing for filing in self.filings}

    def sections_of(self, filing_id: str) -> list[Section]:
        return [section for section in self.sections if section.filing_id == filing_id]

    def find_section(self, filing_id: str, number: str) -> Section | None:
        return next((s for s in self.sections_of(filing_id) if s.number == number), None)


def cut(text: str) -> list[str]:
    """Windows of 120 words, each starting with the last 20 words of the one before."""
    words = re.findall(r"\S+\s*", text)
    step = WINDOW_WORDS - OVERLAP_WORDS
    starts = range(0, max(len(words) - OVERLAP_WORDS, 1), step)
    return ["".join(words[start : start + WINDOW_WORDS]).strip() for start in starts]


def load_corpus(folder: Path) -> Corpus:
    catalog = tomllib.loads((folder / "filings.toml").read_text(encoding="utf-8"))
    filings = [Filing.model_validate(entry) for entry in catalog["filings"]]
    sections: list[Section] = []
    chunks: list[Chunk] = []
    for filing in filings:
        text = (folder / "filings" / f"{filing.id}.md").read_text(encoding="utf-8")
        position = 0
        for part in text.split("## ")[1:]:
            heading, _, body = part.partition("\n")
            cuts = []
            for window in cut(body.strip()):
                position += 1
                cuts.append(
                    Chunk(
                        id=f"{filing.id}:{position:03}",
                        filing_id=filing.id,
                        heading=heading.strip(),
                        text=window,
                    )
                )
            chunks += cuts
            sections.append(
                Section(
                    filing_id=filing.id,
                    heading=heading.strip(),
                    text=body.strip(),
                    chunk_ids=tuple(chunk.id for chunk in cuts),
                )
            )
    return Corpus(filings, sections, chunks)
