"""Three ways to search the chunks, behind one protocol."""

import re
from collections.abc import Collection
from typing import Protocol

import bm25s
import numpy as np

from agentic_rag.corpus import Chunk, Corpus
from agentic_rag.embedder import Embedder

# A section number such as "6.5(d)" is a word here, and so is the "6.5" inside it. A tokenizer that
# keeps only runs of two or more letters and digits throws both away.
WORD = re.compile(r"(\d+\.\d+)(\([a-z]\))?|\w\w+")
STOP_WORDS = frozenset(bm25s.stopwords.STOPWORDS_EN)
RRF_K = 60


def words(text: str) -> list[str]:
    found: list[str] = []
    for match in WORD.finditer(text.lower()):
        found.append(match.group())
        if match.group(2):  # "6.5(d)" also counts as "6.5"
            found.append(match.group(1))
    return [word for word in found if word not in STOP_WORDS]


class Search(Protocol):
    def rank(self, query: str, filing_ids: Collection[str] | None = None) -> list[Chunk]:
        """Every matching chunk, best first, from the filings asked for (or from all of them)."""
        ...


def indexed_text(chunk: Chunk, with_headings: bool) -> str:
    return f"{chunk.heading}\n{chunk.text}" if with_headings else chunk.text


def allowed(chunk: Chunk, filing_ids: Collection[str] | None) -> bool:
    return filing_ids is None or chunk.filing_id in filing_ids


class VectorSearch:
    """Finds chunks that mean something similar."""

    def __init__(self, corpus: Corpus, embedder: Embedder, with_headings: bool = False) -> None:
        self.chunks = corpus.chunks
        self.embedder = embedder
        self.vectors = embedder.embed([indexed_text(c, with_headings) for c in self.chunks])

    def rank(self, query: str, filing_ids: Collection[str] | None = None) -> list[Chunk]:
        scores = self.vectors @ self.embedder.embed([query])[0]
        order = np.argsort(-scores, kind="stable")
        return [self.chunks[i] for i in order if allowed(self.chunks[i], filing_ids)]


class KeywordSearch:
    """Finds chunks that share the query's exact words (BM25)."""

    def __init__(self, corpus: Corpus, with_headings: bool = False) -> None:
        self.chunks = corpus.chunks
        self.index = bm25s.BM25()
        texts = [words(indexed_text(chunk, with_headings)) for chunk in self.chunks]
        self.index.index(texts, show_progress=False)

    def rank(self, query: str, filing_ids: Collection[str] | None = None) -> list[Chunk]:
        known = [w for w in words(query) if w in self.index.vocab_dict]
        if not known:
            return []
        scores = self.index.get_scores(known)
        order = np.argsort(-scores, kind="stable")
        return [
            self.chunks[i] for i in order if scores[i] > 0 and allowed(self.chunks[i], filing_ids)
        ]


class HybridSearch:
    """Merges several rankings by position (reciprocal rank fusion)."""

    def __init__(self, *searches: Search) -> None:
        self.searches = searches

    def rank(self, query: str, filing_ids: Collection[str] | None = None) -> list[Chunk]:
        points: dict[str, float] = {}
        found: dict[str, Chunk] = {}
        for search in self.searches:
            for position, chunk in enumerate(search.rank(query, filing_ids), start=1):
                points[chunk.id] = points.get(chunk.id, 0.0) + 1 / (RRF_K + position)
                found[chunk.id] = chunk
        return sorted(found.values(), key=lambda chunk: -points[chunk.id])
