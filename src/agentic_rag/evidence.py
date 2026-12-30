"""What the model has been shown for one question. Tools write to it, and the checks read it."""

import re
from xml.sax.saxutils import quoteattr

from agentic_rag.corpus import Chunk, Corpus

# What a filing says can't end its own tag and pass for something the program wrote.
CLOSING_TAG = re.compile(r"</(?=chunk|result)", re.IGNORECASE)


class Evidence:
    def __init__(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self.shown: dict[str, str] = {}

    def show(self, chunk: Chunk, text: str | None = None) -> str:
        """Record a passage as read, and return it the way the model sees it."""
        filing = self.corpus.filing_by_id[chunk.filing_id]
        body = chunk.text if text is None else text
        self._record(chunk.id, body)
        attributes = {
            "id": chunk.id,
            "filing": filing.title,
            "date": filing.date.isoformat(),
            "section": chunk.heading,
        }
        return self._tag("chunk", attributes, body)

    def show_result(self, kind: str, body: str) -> str:
        """Record something a tool worked out, so that the answer can cite it too."""
        number = 1 + sum(key.startswith(f"{kind}:") for key in self.shown)
        self._record(f"{kind}:{number}", body)
        return self._tag("result", {"id": f"{kind}:{number}"}, body)

    def _record(self, key: str, body: str) -> None:
        self.shown[key] = f"{self.shown[key]}\n{body}" if key in self.shown else body

    @staticmethod
    def _tag(name: str, attributes: dict[str, str], body: str) -> str:
        written = " ".join(f"{key}={quoteattr(value)}" for key, value in attributes.items())
        return f"<{name} {written}>\n{CLOSING_TAG.sub('&lt;/', body)}\n</{name}>"
