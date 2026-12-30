"""Runs one step of the post: `uv run steps 4`."""

import asyncio
import os
import sys
import threading
from typing import NamedTuple

import anthropic
from pydantic_settings import CliApp

from agentic_rag.answer_key import FACTS, QUESTION, proven
from agentic_rag.budget import QuestionBudget
from agentic_rag.claude import Claude
from agentic_rag.corpus import Corpus, load_corpus
from agentic_rag.embedder import Embedder, MiniLmEmbedder, fetch_model
from agentic_rag.evidence import Evidence
from agentic_rag.loop import ask
from agentic_rag.models import Run
from agentic_rag.pipelines import plan_then_answer, search_then_answer
from agentic_rag.search import HybridSearch, KeywordSearch, VectorSearch
from agentic_rag.settings import Settings, StepSettings
from agentic_rag.standin import StandIn, StandInUser
from agentic_rag.tools import (
    Tool,
    Toolbox,
    User,
    ask_user,
    calculate,
    compare_versions,
    follow_reference,
    get_definition,
    list_documents,
    read_chunk,
    search_chunks,
)

TITLES = {
    1: "plain RAG",
    2: "keyword search added",
    3: "queries planned first",
    4: "the loop, with search_chunks",
    5: "+ read_chunk",
    6: "+ follow_reference",
    7: "+ get_definition",
    8: "+ list_documents",
    9: "+ compare_versions",
    10: "+ ask_user",
    11: "+ calculate, and the checks",
}


class Library(NamedTuple):
    """What every question shares: the filings and the two ways to search them."""

    corpus: Corpus
    vector: VectorSearch
    hybrid: HybridSearch


async def open_library(settings: Settings, embedder: Embedder | None = None) -> Library:
    if embedder is None:
        embedder = MiniLmEmbedder(await fetch_model(settings.cache_dir))
    corpus = load_corpus(settings.corpus_dir)
    with_headings = settings.chunks_include_headings
    vector = VectorSearch(corpus, embedder, with_headings)
    return Library(corpus, vector, HybridSearch(vector, KeywordSearch(corpus, with_headings)))


def tools_for(
    step: int, library: Library, evidence: Evidence, user: User, top_k: int
) -> list[Tool]:
    """Step 4 has one tool, and every step after it adds one more."""
    corpus = library.corpus
    in_order = [
        search_chunks(corpus, evidence, library.hybrid, top_k),
        read_chunk(corpus, evidence),
        follow_reference(corpus, evidence),
        get_definition(corpus, evidence),
        list_documents(corpus, evidence),
        compare_versions(corpus, evidence),
        ask_user(evidence, user),
        calculate(evidence),
    ]
    return in_order[: step - 3]


async def read_line() -> str:
    """One line from the terminal, or "" when there is none. A thread reads it, and that thread
    can't keep the program open after nobody answered."""
    loop = asyncio.get_running_loop()
    line: asyncio.Future[str] = loop.create_future()

    def read() -> None:
        text = os.read(sys.stdin.fileno(), 4_096).decode(errors="replace")
        loop.call_soon_threadsafe(lambda: line.done() or line.set_result(text))

    threading.Thread(target=read, daemon=True).start()
    return await line


class ConsoleUser:
    """Asks in the terminal, and gives up after two minutes."""

    async def answer(self, question: str, options: list[str]) -> str | None:
        print(f"\n{question}")
        for number, option in enumerate(options, start=1):
            print(f"  {number}. {option}")
        print("Your answer: ", end="", flush=True)
        try:
            async with asyncio.timeout(120):
                choice = (await read_line()).strip()
        except TimeoutError:
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice) - 1]
        return choice or None


async def run_step(
    step: int, question: str, settings: Settings, library: Library, evidence: Evidence
) -> Run:
    budget = QuestionBudget(settings.limits, settings.prices)
    if settings.uses_real_model:
        key = settings.anthropic_api_key
        client = anthropic.AsyncAnthropic(api_key=key.get_secret_value() if key else None)
        model: Claude | StandIn = Claude(
            client, settings.model, settings.effort, settings.max_output_tokens
        )
        user: User = ConsoleUser()
    else:
        model, user = StandIn(), StandInUser()

    shared = {"model": model, "evidence": evidence, "budget": budget}
    if step <= 2:
        search = library.vector if step == 1 else library.hybrid
        return await search_then_answer(question, search=search, top_k=settings.top_k, **shared)
    if step == 3:
        return await plan_then_answer(
            question, planner=model, search=library.hybrid, top_k=settings.top_k, **shared
        )
    toolbox = Toolbox(tools_for(step, library, evidence, user, settings.top_k))
    return await ask(question, toolbox=toolbox, enforces_checks=step >= 11, **shared)


def show(step: int, run: Run, evidence: Evidence, settings: Settings) -> None:
    print(f"Step {step}: {TITLES[step]}\n")
    for turn in run.turns:
        for call in turn.calls:
            print(f"  {call}")
    print(f"\nRead: {', '.join(evidence.shown)}")
    ending = f"{run.status}, stopped by the {run.stopped_by}" if run.stopped_by else run.status
    print(f"\nAnswer ({ending}): {run.answer.text}")
    for problem in run.problems:
        print(f"  can't be traced: {problem}")
    names = [fact.name for fact in proven("\n".join(evidence.shown.values()))]
    print(f"\nFacts proven by what it read: {len(names)} of {len(FACTS)}")
    for fact in FACTS:
        print(f"  [{'x' if fact.name in names else ' '}] {fact.name}")
    sent = sum(turn.input_tokens for turn in run.turns)
    label = "" if settings.uses_real_model else "Estimated: "
    print(f"\nModel calls: {len(run.turns)}. {label}{sent:,} tokens in, ${run.cost / 1e6:.3f}")


async def run_and_show(settings: StepSettings) -> None:
    if settings.question != QUESTION and not settings.uses_real_model:
        raise SystemExit("The free stand-in only knows the question in the post.")
    library = await open_library(settings)
    evidence = Evidence(library.corpus)
    run = await run_step(settings.step, settings.question, settings, library, evidence)
    show(settings.step, run, evidence, settings)


def main() -> None:
    asyncio.run(run_and_show(CliApp.run(StepSettings)))


if __name__ == "__main__":
    main()
