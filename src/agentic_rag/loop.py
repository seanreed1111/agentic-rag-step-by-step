"""The agent loop: ask the model, run the tools it asks for, and repeat until it answers."""

import asyncio
import json
from collections.abc import Sequence
from typing import Protocol

import anthropic
from anthropic.types import Message, MessageParam, ToolParam, ToolUseBlock
from pydantic import ValidationError

from agentic_rag.budget import QuestionBudget
from agentic_rag.checks import find_problems
from agentic_rag.evidence import Evidence
from agentic_rag.models import Answer, Run, Turn
from agentic_rag.prompts import AGENT, FIX, LAND
from agentic_rag.tools import Toolbox

NO_MONEY = "This question's budget can't cover an answer."
UNREADABLE = "It wasn't in the agreed form."


class ChatModel(Protocol):
    async def reply(
        self,
        *,
        system: str,
        messages: list[MessageParam],
        tools: list[ToolParam],
        may_use_tools: bool,
    ) -> Message: ...


def read_answer(message: Message) -> Answer | None:
    """The answer in a reply, or None when it isn't in the agreed form."""
    text = [block.text for block in message.content if block.type == "text"]
    try:
        return Answer.model_validate_json(text[-1] if text else "")
    except ValidationError:
        return None


def refuse(why: str) -> Answer:
    return Answer(text=why, citations=[], not_in_documents=False)


async def ask(
    question: str,
    *,
    model: ChatModel,
    toolbox: Toolbox,
    evidence: Evidence,
    budget: QuestionBudget,
    enforces_checks: bool = True,
) -> Run:
    tools = toolbox.definitions()
    messages: list[MessageParam] = [{"role": "user", "content": question}]
    new_chars = len(AGENT) + len(json.dumps(tools)) + len(question)
    turns: list[Turn] = []
    stopped_by: str | None = None
    is_landing = False  # the next answer is the last thing it may do
    has_retried = False

    def refused(why: str, problems: Sequence[str] = ()) -> Run:
        return Run(
            status="refused",
            answer=refuse(why),
            stopped_by=stopped_by,
            problems=list(problems),
            turns=turns,
        )

    while True:
        # 1. May the agent go on? Decide before the call, while there is still money to answer with.
        if not is_landing and (stopped_by := stopped_by or budget.reason_to_stop(new_chars)):
            if not evidence.shown:
                # There is nothing to answer from. Don't pay to hear that.
                is_money = stopped_by == "cost limit"
                return refused(NO_MONEY if is_money else f"Nothing found before the {stopped_by}.")
            is_landing = True
            notice = LAND.format(reason=stopped_by)
            messages.append({"role": "user", "content": notice})
            new_chars += len(notice)
        if not budget.can_afford(new_chars):
            stopped_by = "cost limit"
            return refused(NO_MONEY)

        # 2. Ask the model.
        try:
            message = await model.reply(
                system=AGENT, messages=messages, tools=tools, may_use_tools=not is_landing
            )
        except anthropic.APIError as error:
            cost = budget.record_failure(new_chars)
            turns.append(Turn(input_tokens=0, output_tokens=0, cost=cost))
            return refused(f"The model couldn't be reached ({type(error).__name__}).")
        turn = Turn(
            input_tokens=message.usage.input_tokens
            + (message.usage.cache_creation_input_tokens or 0)
            + (message.usage.cache_read_input_tokens or 0),
            output_tokens=message.usage.output_tokens,
            cost=budget.record(message.usage),
        )
        turns.append(turn)

        # 3. It was cut off. Half a reply is no use, but what it has read may be enough to answer.
        if message.stop_reason == "max_tokens" and not is_landing:
            stopped_by = "output limit"
            new_chars = 0
            continue
        messages.append({"role": "assistant", "content": message.content})

        # 4. It wants tools: run them, and send every result back in one message.
        requests = [block for block in message.content if block.type == "tool_use"]
        if message.stop_reason == "tool_use" and requests:
            results = await run_tools(requests, toolbox, budget.limits.max_calls_per_turn)
            turn.calls = [f"{r.name}({json.dumps(r.input, ensure_ascii=False)})" for r in requests]
            turn.found = [str(result.get("content")) for result in results]
            messages.append({"role": "user", "content": results})
            new_chars = sum(len(text) for text in turn.found)
            continue

        # 5. Anything but a normal ending is not an answer.
        if message.stop_reason != "end_turn":
            return refused(f"The model stopped early ({message.stop_reason}).")

        # 6. It has answered: check the answer before anyone sees it.
        answer = read_answer(message)
        problems = find_problems(answer, evidence) if answer else [UNREADABLE]
        if answer and not (problems and enforces_checks):
            return Run(
                status="partial" if stopped_by else "complete",
                answer=answer,
                stopped_by=stopped_by,
                problems=problems,
                turns=turns,
            )
        if has_retried or budget.turns >= budget.limits.max_turns:
            return refused("The answer didn't pass the checks, so it isn't shown.", problems)
        has_retried = True
        request = FIX.format(problems="\n".join(f"- {problem}" for problem in problems))
        messages.append({"role": "user", "content": request})
        new_chars = len(request)


async def run_tools(requests: list[ToolUseBlock], toolbox: Toolbox, at_most: int) -> list:
    """Run the calls side by side. Any over the limit get an error: every call needs a result."""
    results = await asyncio.gather(*(toolbox.call(request) for request in requests[:at_most]))
    over = [
        {
            "type": "tool_result",
            "tool_use_id": request.id,
            "content": f"Not run: at most {at_most} calls at a time.",
            "is_error": True,
        }
        for request in requests[at_most:]
    ]
    return [*results, *over]
