"""The figures in the post's cost sections: `uv run drills`. Free, and made with the stand-in."""

import asyncio

from anthropic.types import Message

from agentic_rag.answer_key import QUESTION, proven
from agentic_rag.budget import QuestionBudget
from agentic_rag.evidence import Evidence
from agentic_rag.loop import ask
from agentic_rag.models import Answer, Run
from agentic_rag.pipelines import search_then_answer
from agentic_rag.settings import Settings
from agentic_rag.standin import Move, StandIn, StandInUser
from agentic_rag.steps import Library, open_library, tools_for
from agentic_rag.tools import Toolbox
from agentic_rag.wallet import MemoryWallet, answer_for

LOOKUP = "How often may the agent inspect the company's premises?"
LOOKUP_ANSWER = Answer(
    text="No more than twice in a fiscal year, unless an Event of Default exists.",
    citations=["agreement:018"],
    not_in_documents=False,
)
DOLLAR = 1_000_000


class SlowStandIn(StandIn):
    """Takes a moment to reply, so that questions overlap the way real ones do."""

    async def reply(self, **request) -> Message:
        await asyncio.sleep(0.001)
        return await super().reply(**request)


async def agent_run(
    library: Library, settings: Settings, model: StandIn, question: str = QUESTION
) -> tuple[Run, Evidence]:
    evidence = Evidence(library.corpus)
    toolbox = Toolbox(tools_for(11, library, evidence, StandInUser(), settings.top_k))
    budget = QuestionBudget(settings.limits, settings.prices)
    run = await ask(question, model=model, toolbox=toolbox, evidence=evidence, budget=budget)
    return run, evidence


async def growth(library: Library, settings: Settings) -> None:
    run, _ = await agent_run(library, settings, StandIn())
    sent = sum(turn.input_tokens for turn in run.turns)
    written = sum(turn.output_tokens for turn in run.turns)
    uncached = sent * settings.price_input + written * settings.price_output
    print("1. Every call sends the whole conversation again (estimated tokens)")
    print("   ", *(f"{turn.input_tokens:,}" for turn in run.turns))
    last = run.turns[-1].input_tokens
    print(f"    {len(run.turns)} calls, {sent:,} tokens in, though the last one sends all {last:,}")
    print(f"    ${run.cost / DOLLAR:.3f} with prompt caching, ${uncached / DOLLAR:.3f} without\n")


async def caps(library: Library, settings: Settings) -> None:
    print("2. The same question under smaller and smaller caps")
    for cap in (0.50, 0.40, 0.35, 0.30, 0.25, 0.20, 0.10):
        capped = settings.model_copy(update={"max_usd_per_question": cap})
        run, evidence = await agent_run(library, capped, StandIn())
        facts = len(proven("\n".join(evidence.shown.values())))
        print(
            f"    ${cap:.2f} cap: {run.status:8} {facts:2} of 10 facts, {len(run.turns):2} calls, "
            f"${run.cost / DOLLAR:.3f} spent"
        )
    print()


async def crowd(library: Library, settings: Settings) -> None:
    settings = settings.model_copy(update={"max_usd_per_user_per_day": 2.00})
    limit = round(settings.max_usd_per_user_per_day * DOLLAR)
    everyone = round(settings.max_usd_per_day * DOLLAR)
    most = settings.limits.max_cost

    async def one() -> Run:
        run, _ = await agent_run(library, settings, SlowStandIn())
        return run

    spent = 0

    async def look_first() -> Run | None:
        nonlocal spent
        if spent >= limit:  # looks fine to everyone, because nobody has paid yet
            return None
        run = await one()
        spent += run.cost
        return run

    print("3. One user sends 40 questions at once, with $2.00 for the day")
    runs = await asyncio.gather(*(look_first() for _ in range(40)))
    answered = sum(run is not None for run in runs)
    print(f"    look first, add up later: {answered} answered, ${spent / DOLLAR:.2f} spent")
    for name, wait in (("reserve first", 0.0), ("reserve first, and wait", 30.0)):
        wallet = MemoryWallet(per_user=limit, everyone=everyone)
        asks = (answer_for("ana", wallet, most, one, wait) for _ in range(40))
        finished = await asyncio.gather(*asks)
        answered = sum(run.status != "refused" for run in finished)
        total = sum(run.cost for run in finished)
        print(f"    {name}: {answered} answered, ${total / DOLLAR:.2f} spent")
    print()


async def lookup(library: Library, settings: Settings) -> None:
    print(f"4. A simple lookup: {LOOKUP}")
    evidence = Evidence(library.corpus)
    budget = QuestionBudget(settings.limits, settings.prices)
    plain = await search_then_answer(
        LOOKUP,
        search=library.hybrid,
        top_k=settings.top_k,
        model=StandIn(answer=LOOKUP_ANSWER),
        evidence=evidence,
        budget=budget,
    )
    is_first = "two Business Days' notice" in next(iter(evidence.shown.values()))
    print(f"    the right passage is {'first' if is_first else 'not first'} in the results")
    one_search = StandIn((Move("search_chunks", {"query": LOOKUP}),), LOOKUP_ANSWER)
    agent, _ = await agent_run(library, settings, one_search, LOOKUP)
    for name, run in (("plain RAG", plain), ("agent, one search", agent)):
        sent = sum(turn.input_tokens for turn in run.turns)
        print(f"    {name}: {len(run.turns)} calls, {sent:,} tokens in, ${run.cost / DOLLAR:.4f}")


async def run_all(settings: Settings) -> None:
    library = await open_library(settings)
    for drill in (growth, caps, crowd, lookup):
        await drill(library, settings)


def main() -> None:
    asyncio.run(run_all(Settings()))


if __name__ == "__main__":
    main()
