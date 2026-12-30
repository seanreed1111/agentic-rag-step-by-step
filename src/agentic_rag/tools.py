"""The eight tools. Every one of them only reads."""

import ast
import difflib
import operator
import re
from collections.abc import Awaitable, Callable, Sequence
from decimal import Decimal, DivisionByZero, InvalidOperation
from typing import Any, NamedTuple, Protocol

import anthropic
from anthropic.types import ToolParam, ToolResultBlockParam, ToolUseBlock
from pydantic import Field, ValidationError

from agentic_rag.checks import NUMBER, numbers_read, to_decimal
from agentic_rag.corpus import Chunk, Corpus, Filing, Section, section_number
from agentic_rag.evidence import Evidence
from agentic_rag.models import Strict
from agentic_rag.search import Search

MAX_RESULT_CHARS = 8_000


class ToolError(ValueError):
    """The call can't be carried out. The message tells the model how to fix it."""


class Tool(NamedTuple):
    name: str
    description: str
    takes: type[Strict]
    run: Callable[[Any], Awaitable[str]]


class Toolbox:
    """The tools one agent may use."""

    def __init__(self, tools: Sequence[Tool]) -> None:
        self.tools = {tool.name: tool for tool in tools}

    def definitions(self) -> list[ToolParam]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": anthropic.transform_schema(tool.takes),
                "strict": True,
            }
            for tool in self.tools.values()
        ]

    async def call(self, request: ToolUseBlock) -> ToolResultBlockParam:
        """Run one call. A mistake goes back to the model as a result it can read and correct."""
        failed = True
        try:
            tool = self.tools.get(request.name)
            if tool is None:
                raise ToolError(f"There is no tool named {request.name}.")
            text = await tool.run(tool.takes.model_validate(request.input))
            failed = False
        except ValidationError as error:
            text = "; ".join(f"{e['loc']}: {e['msg']}" for e in error.errors())
        except ToolError as error:
            text = str(error)
        if len(text) > MAX_RESULT_CHARS:
            text, failed = "That result is too long. Ask for something narrower.", True
        return {
            "type": "tool_result",
            "tool_use_id": request.id,
            "content": text,
            "is_error": failed,
        }


def find_filing(corpus: Corpus, filing_id: str) -> Filing:
    if filing_id not in corpus.filing_by_id:
        raise ToolError(f"No filing {filing_id!r}. The ids are: {', '.join(corpus.filing_by_id)}.")
    return corpus.filing_by_id[filing_id]


def find_chunk(corpus: Corpus, chunk_id: str) -> Chunk:
    if chunk_id not in corpus.by_id:
        raise ToolError(f"No passage {chunk_id!r}. Copy an id from a result.")
    return corpus.by_id[chunk_id]


# --- 1. Search -------------------------------------------------------------------------------


class SearchChunks(Strict):
    query: str = Field(description="Words the passage itself would use.")
    filing_ids: list[str] | None = Field(
        default=None, description="Search only these filings. Leave out to search all of them."
    )


def search_chunks(corpus: Corpus, evidence: Evidence, search: Search, top_k: int) -> Tool:
    async def run(args: SearchChunks) -> str:
        for filing_id in args.filing_ids or []:
            find_filing(corpus, filing_id)
        hits = search.rank(args.query, args.filing_ids)[:top_k]
        if not hits:
            return "Nothing found. Try other words."
        return "\n".join(evidence.show(chunk) for chunk in hits)

    return Tool(
        "search_chunks",
        "Search the loan agreement and its amendments. Returns the best-matching passages. "
        "Search again with words you learn from a result, or in one filing only.",
        SearchChunks,
        run,
    )


# --- 2. Read around a passage ----------------------------------------------------------------


class ReadChunk(Strict):
    chunk_id: str
    before: int = Field(default=0, ge=0, le=2, description="Passages to add before it, 0 to 2.")
    after: int = Field(default=1, ge=0, le=2, description="Passages to add after it, 0 to 2.")


def read_chunk(corpus: Corpus, evidence: Evidence) -> Tool:
    async def run(args: ReadChunk) -> str:
        chunk = find_chunk(corpus, args.chunk_id)
        same_filing = [c for c in corpus.chunks if c.filing_id == chunk.filing_id]
        at = same_filing.index(chunk)
        nearby = same_filing[max(at - args.before, 0) : at + args.after + 1]
        return "\n".join(evidence.show(c) for c in nearby)

    return Tool(
        "read_chunk",
        "Read a passage together with the ones just before or after it in the same filing. Use it "
        "when a passage starts or stops in the middle of something.",
        ReadChunk,
        run,
    )


# --- 3. Follow a reference -------------------------------------------------------------------


class FollowReference(Strict):
    chunk_id: str = Field(description="The passage that contains the reference.")
    section: str = Field(description='The section it points to, such as "6.14" or "6.14(b)".')


def in_force(corpus: Corpus, number: str, on: Filing) -> Section | None:
    """The newest text of a section, looking no further than the given filing."""
    for filing in reversed(corpus.filings):
        if filing.date <= on.date and (section := corpus.find_section(filing.id, number)):
            return section
    return None


def follow_reference(corpus: Corpus, evidence: Evidence) -> Tool:
    async def run(args: FollowReference) -> str:
        source = find_chunk(corpus, args.chunk_id)
        number = section_number(args.section)
        if not number:
            raise ToolError('Give a section number, such as "6.14".')
        section = in_force(corpus, number, corpus.filing_by_id[source.filing_id])
        if section is None:
            raise ToolError(f"No filing up to that date has the text of Section {number}.")
        newer = [
            filing.id
            for filing in corpus.filings
            if filing.date > corpus.filing_by_id[section.filing_id].date
            and any(f"Section {number}" in s.text for s in corpus.sections_of(filing.id))
        ]
        passages = [evidence.show(corpus.by_id[chunk_id]) for chunk_id in section.chunk_ids]
        note = f"Later filings that mention Section {number}: {', '.join(newer) or 'none'}."
        return "\n".join([*passages, note])

    return Tool(
        "follow_reference",
        "Open the section that a passage points to, for example when it says 'subject to Section "
        "6.14(b)'. Returns the text that was in force when that passage was written.",
        FollowReference,
        run,
    )


# --- 4. Look up a definition -----------------------------------------------------------------


class GetDefinition(Strict):
    term: str = Field(description="The capitalized term, without quotation marks.")
    filing_id: str | None = Field(
        default=None, description="Read the definition in this filing. Leave out for the newest."
    )


def get_definition(corpus: Corpus, evidence: Evidence) -> Tool:
    async def run(args: GetDefinition) -> str:
        if args.filing_id is not None:
            find_filing(corpus, args.filing_id)
        opening = f"“{args.term}” means"
        found = [s for f in corpus.filings for s in corpus.sections_of(f.id) if opening in s.text]
        wanted = [s for s in found if args.filing_id in (None, s.filing_id)]
        if not wanted:
            raise ToolError(f"No definition of {args.term!r} there. Check the exact wording.")
        section = wanted[-1]
        line = next(line for line in section.text.splitlines() if line.startswith(opening))
        chunk = next(corpus.by_id[i] for i in section.chunk_ids if opening in corpus.by_id[i].text)
        others = [s.filing_id for s in found if s is not section]
        note = f"Other filings that define it: {', '.join(others) or 'none'}."
        return f"{evidence.show(chunk, line)}\n{note}"

    return Tool(
        "get_definition",
        "Get the exact definition of a capitalized term, and the other filings that define it.",
        GetDefinition,
        run,
    )


# --- 5. List the filings ---------------------------------------------------------------------


class ListDocuments(Strict):
    pass


def list_documents(corpus: Corpus, evidence: Evidence) -> Tool:
    async def run(args: ListDocuments) -> str:
        rows = [
            f"{f.date} | {f.id} | {f.title}{' | full text' if f.has_full_text else ''}"
            for f in corpus.filings
        ]
        return evidence.show_result("filings", "\n".join(rows))

    return Tool(
        "list_documents",
        "List every filing, oldest first, and say which ones carry the full text of the agreement. "
        "Use it to see what you haven't read yet.",
        ListDocuments,
        run,
    )


# --- 6. Compare two versions -----------------------------------------------------------------


class CompareVersions(Strict):
    old_filing_id: str
    new_filing_id: str
    section: str | None = Field(
        default=None,
        description='A section number such as "6.5". Leave out to list the sections that differ.',
    )


def word_changes(old: str, new: str) -> str:
    """The paragraphs that differ, with removed words in [-...-] and added words in {+...+}."""
    before, after = re.findall(r"\S+|\n", old), re.findall(r"\S+|\n", new)
    parts: list[str] = []
    for kind, a, b, c, d in difflib.SequenceMatcher(None, before, after, False).get_opcodes():
        if kind == "equal":
            parts += before[a:b]
            continue
        if b > a:
            parts.append(f"[-{' '.join(before[a:b])}-]")
        if d > c:
            parts.append(f"{{+{' '.join(after[c:d])}+}}")
    lines = " ".join(parts).splitlines()
    return "\n".join(line.strip() for line in lines if "[-" in line or "{+" in line)


def compare_versions(corpus: Corpus, evidence: Evidence) -> Tool:
    async def run(args: CompareVersions) -> str:
        filings = [find_filing(corpus, i) for i in (args.old_filing_id, args.new_filing_id)]
        if not all(filing.has_full_text for filing in filings):
            full = ", ".join(f.id for f in corpus.filings if f.has_full_text)
            raise ToolError(f"Only filings with the full text can be compared: {full}.")
        old, new = ({s.number: s for s in corpus.sections_of(f.id) if s.number} for f in filings)
        title = f"{filings[0].id} to {filings[1].id}"
        if args.section is None:
            texts = {n: [s[n].text if n in s else None for s in (old, new)] for n in old | new}
            differ = [number for number, (before, after) in texts.items() if before != after]
            return evidence.show_result(
                "compare",
                f"{title}: these sections differ: {', '.join(differ)}. "
                f"The other {len(texts) - len(differ)} are identical.",
            )
        number = section_number(args.section)
        if number not in old or number not in new:
            raise ToolError(f"Section {number} isn't in both filings.")
        changes = word_changes(old[number].text, new[number].text) or "no differences"
        return evidence.show_result("compare", f"{title}, Section {number}:\n{changes}")

    return Tool(
        "compare_versions",
        "Compare two filings that carry the full text of the agreement. Without a section, lists "
        "the sections that differ. With one, shows its removed words in [-...-] and its added "
        "words in {+...+}.",
        CompareVersions,
        run,
    )


# --- 7. Ask the user -------------------------------------------------------------------------


class AskUser(Strict):
    question: str = Field(description="One short question, in plain words.")
    options: list[str] = Field(description="The two or three meanings to choose from.")


class User(Protocol):
    async def answer(self, question: str, options: list[str]) -> str | None:
        """Their reply, or None when nobody answers."""
        ...


def ask_user(evidence: Evidence, user: User) -> Tool:
    has_asked = False

    async def run(args: AskUser) -> str:
        nonlocal has_asked
        if has_asked:
            raise ToolError("You have asked once already. Go on with what you know.")
        has_asked = True  # before the wait, because calls in one turn run side by side
        reply = await user.answer(args.question, args.options)
        if reply is None:
            reply = "Nobody answered. Choose the likeliest meaning, and say in the answer which."
        return evidence.show_result("user", f"Question: {args.question}\nReply: {reply}")

    return Tool(
        "ask_user",
        "Ask the person one question. Only use it when the filings show that their question has "
        "two meanings with different answers. Never ask for something you could look up.",
        AskUser,
        run,
    )


# --- 8. Calculate ----------------------------------------------------------------------------


class Calculate(Strict):
    expression: str = Field(
        description="Plain numbers with + - * / and parentheses. No commas, $ or %."
    )


OPERATORS: dict[type[ast.operator], Callable[[Decimal, Decimal], Decimal]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def evaluate(expression: str) -> Decimal:
    """Work out plain arithmetic in exact decimals. Anything else in the expression is refused."""

    def value(node: ast.expr) -> Decimal:
        match node:
            case ast.Constant():
                written = ast.get_source_segment(expression, node) or ""
                if NUMBER.fullmatch(written):  # so no text, no True and no 1e999999
                    return Decimal(written)
            case ast.UnaryOp(op=ast.USub(), operand=inner):
                return -value(inner)
            case ast.BinOp(left=left, op=op, right=right) if type(op) in OPERATORS:
                return OPERATORS[type(op)](value(left), value(right))
        raise ToolError("Use only plain numbers, + - * / and parentheses.")

    if not re.fullmatch(r"[\d.\s()+*/-]+", expression):
        raise ToolError("Use only plain numbers, + - * / and parentheses.")
    if len(expression) > 200:
        raise ToolError("That expression is too long.")
    try:
        result = value(ast.parse(expression, mode="eval").body)
    except (SyntaxError, InvalidOperation) as error:
        raise ToolError("Use only plain numbers, + - * / and parentheses.") from error
    except DivisionByZero as error:
        raise ToolError("That divides by zero.") from error
    if abs(result) >= 10**15:
        raise ToolError("That result is too large.")
    return result


def calculate(evidence: Evidence) -> Tool:
    async def run(args: Calculate) -> str:
        expression = args.expression.strip()
        result = evaluate(expression)
        used = [to_decimal(digits) for digits in NUMBER.findall(expression)]
        if 100 in used:
            used.remove(Decimal(100))  # one 100 is free, to turn a fraction into a percentage
        if unread := set(used) - numbers_read(evidence):
            unknown = ", ".join(str(number) for number in sorted(unread))
            raise ToolError(f"Nothing you have read contains {unknown}. Find its source first.")
        return evidence.show_result("calc", f"{expression} = {result:f}")

    return Tool(
        "calculate",
        "Do exact arithmetic on numbers you have read. Use it for every number in the answer that "
        "isn't in a passage.",
        Calculate,
        run,
    )
