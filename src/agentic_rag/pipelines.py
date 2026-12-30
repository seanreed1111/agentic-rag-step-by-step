"""Steps 1 to 3: retrieval that code decides, followed by one call that writes the answer."""

from typing import Protocol

from anthropic.types import Usage

from agentic_rag.budget import QuestionBudget, context_size
from agentic_rag.corpus import Chunk
from agentic_rag.evidence import Evidence
from agentic_rag.loop import NO_MONEY, ChatModel, read_answer, refuse
from agentic_rag.models import Plan, Run, Turn
from agentic_rag.prompts import ANSWER_ONCE, PLAN
from agentic_rag.search import Search


class Planner(Protocol):
    async def plan(self, question: str) -> tuple[Plan, Usage]: ...


async def answer_once(
    question: str,
    chunks: list[Chunk],
    *,
    model: ChatModel,
    evidence: Evidence,
    budget: QuestionBudget,
) -> Run:
    """Put the chunks in the prompt and ask once."""
    passages = "\n".join(evidence.show(chunk) for chunk in chunks)
    prompt = f"{passages}\n\nQuestion: {question}"
    if not budget.can_afford(len(ANSWER_ONCE) + len(prompt)):
        return Run(status="refused", answer=refuse(NO_MONEY), stopped_by="cost limit")
    message = await model.reply(
        system=ANSWER_ONCE,
        messages=[{"role": "user", "content": prompt}],
        tools=[],
        may_use_tools=False,
    )
    turn = Turn(
        found=[chunk.id for chunk in chunks],
        input_tokens=context_size(message.usage) - message.usage.output_tokens,
        output_tokens=message.usage.output_tokens,
        cost=budget.record(message.usage),
    )
    answer = read_answer(message)
    if message.stop_reason != "end_turn" or answer is None:
        why = f"The model gave no usable answer ({message.stop_reason})."
        return Run(status="refused", answer=refuse(why), turns=[turn])
    return Run(status="complete", answer=answer, turns=[turn])


async def search_then_answer(
    question: str,
    *,
    search: Search,
    top_k: int,
    model: ChatModel,
    evidence: Evidence,
    budget: QuestionBudget,
) -> Run:
    """Steps 1 and 2: search with the question itself, once."""
    chunks = search.rank(question)[:top_k]
    return await answer_once(question, chunks, model=model, evidence=evidence, budget=budget)


async def plan_then_answer(
    question: str,
    *,
    planner: Planner,
    search: Search,
    top_k: int,
    model: ChatModel,
    evidence: Evidence,
    budget: QuestionBudget,
) -> Run:
    """Step 3: write several queries first, run them all, then answer."""
    if not budget.can_afford(len(PLAN) + len(question)):
        return Run(status="refused", answer=refuse(NO_MONEY), stopped_by="cost limit")
    plan, usage = await planner.plan(question)
    planning = Turn(
        calls=[f"plan: {query}" for query in plan.queries],
        input_tokens=context_size(usage) - usage.output_tokens,
        output_tokens=usage.output_tokens,
        cost=budget.record(usage),
    )
    found = [chunk for query in plan.queries for chunk in search.rank(query)[:top_k]]
    chunks = list({chunk.id: chunk for chunk in found}.values())
    run = await answer_once(question, chunks, model=model, evidence=evidence, budget=budget)
    return run.model_copy(update={"turns": [planning, *run.turns]})
