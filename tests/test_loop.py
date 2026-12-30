"""Limits, retries and odd endings, with a model that does exactly what each test needs."""

import json

import anthropic
import httpx2
import pytest
from anthropic.types import Message

from agentic_rag.answer_key import QUESTION, proven
from agentic_rag.budget import Limits, Prices, QuestionBudget
from agentic_rag.evidence import Evidence
from agentic_rag.loop import ask
from agentic_rag.models import Answer
from agentic_rag.standin import StandIn, StandInUser
from agentic_rag.steps import tools_for
from agentic_rag.tools import Toolbox

GOOD = Answer(text="It was $12,000,000.", citations=["agreement:026"], not_in_documents=False)
GOOD_READ = Answer(text="It is defined.", citations=["agreement:004"], not_in_documents=False)
INVENTED = Answer(text="It was $12,000,000.", citations=["agreement:999"], not_in_documents=False)


def message(content: list[dict], stop_reason: str, tokens: int = 1_000) -> Message:
    usage = {"input_tokens": tokens, "output_tokens": tokens}
    return Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "script",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": usage,
        }
    )


def calls(*names_and_args: tuple[str, dict], tokens: int = 1_000) -> Message:
    blocks = [
        {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": args}
        for i, (name, args) in enumerate(names_and_args)
    ]
    return message(blocks, "tool_use", tokens)


def says(answer: Answer) -> Message:
    return message([{"type": "text", "text": answer.model_dump_json()}], "end_turn")


class Script:
    """Replies with the given messages in order. When told not to use tools, it answers."""

    def __init__(self, *replies: Message, landing: Answer = GOOD) -> None:
        self.replies = list(replies)
        self.landing = landing
        self.requests: list[dict] = []

    async def reply(self, **request) -> Message:
        self.requests.append(json.loads(json.dumps(request, default=repr)))
        if not request["may_use_tools"]:
            return says(self.landing)
        return self.replies.pop(0)


class Greedy:
    """Uses every token it is allowed, and asks for three long passages every time."""

    def __init__(self) -> None:
        self.output = 0

    async def reply(self, *, system, messages, tools, may_use_tools) -> Message:
        long = [("follow_reference", {"chunk_id": "agreement:026", "section": "1.2"})] * 3
        reply = calls(*long) if may_use_tools else says(GOOD_READ)
        sent = len(system) + len(json.dumps(tools))
        sent += sum(len(json.dumps(m["content"])) for m in messages if m["role"] == "user")
        reply.usage.input_tokens = 0
        reply.usage.cache_creation_input_tokens = sent // 2 + self.output
        reply.usage.output_tokens = 3_000
        self.output += 3_000
        return reply


@pytest.fixture
def run(library, settings):
    async def go(model, **changes):
        limits = settings.limits.model_copy(update=changes)
        evidence = Evidence(library.corpus)
        toolbox = Toolbox(tools_for(11, library, evidence, StandInUser(), settings.top_k))
        budget = QuestionBudget(limits, settings.prices)
        result = await ask(QUESTION, model=model, toolbox=toolbox, evidence=evidence, budget=budget)
        assert result.cost == budget.spent  # however it ends, all the money is reported
        return result, evidence, budget

    return go


READ = ("read_chunk", {"chunk_id": "agreement:026", "after": 0})


async def test_the_turn_limit_leaves_one_call_for_the_answer(run):
    script = Script(*[calls(READ)] * 10)
    result, _, _ = await run(script, max_turns=4)
    assert result.status == "partial"
    assert result.stopped_by == "turn limit"
    assert len(result.turns) == 4
    assert [request["may_use_tools"] for request in script.requests] == [True, True, True, False]


@pytest.mark.parametrize("cap", [0.25, 0.30, 0.35, 0.40, 0.50])
async def test_the_cost_limit_is_never_passed(run, cap):
    """Every reply is as long as it may be, nothing is cached, and all text costs 2 characters a
    token. That is as bad as the estimate allows for."""
    limit = round(cap * 1_000_000)
    model = Greedy()
    result, _, budget = await run(model, max_cost=limit)
    assert result.stopped_by == "cost limit"
    assert result.status == "partial"
    assert budget.spent <= limit


async def test_a_smaller_cap_gives_a_partial_answer(run):
    result, evidence, _ = await run(StandIn(), max_cost=300_000)
    assert result.status == "partial"
    assert 0 < len(proven("\n".join(evidence.shown.values()))) < 10


async def test_a_cap_that_cannot_cover_a_search_refuses_without_spending(run):
    result, _, budget = await run(StandIn(), max_cost=200_000)
    assert result.status == "refused"
    assert budget.spent == 0


async def test_an_invented_citation_gets_one_more_try(run):
    script = Script(calls(READ), says(INVENTED), says(GOOD))
    result, _, _ = await run(script)
    assert result.status == "complete"
    assert "which you never read" in json.dumps(script.requests[-1]["messages"])


async def test_two_bad_answers_are_not_shown(run):
    result, _, _ = await run(Script(calls(READ), says(INVENTED), says(INVENTED)))
    assert result.status == "refused"
    assert "$12,000,000" not in result.answer.text


async def test_every_call_gets_a_result_even_over_the_limit(run):
    script = Script(calls(READ, READ, READ, READ, READ), says(GOOD))
    await run(script)
    results = script.requests[1]["messages"][-1]["content"]
    assert [r["is_error"] for r in results] == [False, False, False, True, True]
    assert [r["tool_use_id"] for r in results] == [f"toolu_{i}" for i in range(5)]


@pytest.mark.parametrize("reason", ["refusal", "schema_enforcement_failed"])
async def test_a_reply_that_broke_off_is_not_an_answer(run, reason):
    broken = message([{"type": "text", "text": '{"text": "It was $12,0'}], reason)
    result, _, _ = await run(Script(broken))
    assert result.status == "refused"
    assert reason in result.answer.text


async def test_calls_in_a_reply_that_broke_off_are_not_run(run):
    cut_off = message(
        [{"type": "tool_use", "id": "toolu_1", "name": "list_documents", "input": {}}], "max_tokens"
    )
    _, evidence, _ = await run(Script(cut_off))
    assert evidence.shown == {}


async def test_a_reply_cut_off_after_reading_still_gets_an_answer(run):
    cut_off = message([{"type": "text", "text": '{"text": "It was $12,0'}], "max_tokens")
    script = Script(calls(READ), cut_off)
    result, _, _ = await run(script)
    assert (result.status, result.stopped_by) == ("partial", "output limit")
    assert "$12,0" not in json.dumps(script.requests[-1]["messages"][-1])


@pytest.mark.parametrize("content", [[], [{"type": "text", "text": "It was $12,000,000."}]])
async def test_an_answer_in_the_wrong_form_gets_one_more_try(run, content):
    wrong = message(content, "end_turn")
    result, _, _ = await run(Script(calls(READ), wrong, says(GOOD)))
    assert result.status == "complete"
    result, _, _ = await run(Script(calls(READ), wrong, wrong))
    assert result.status == "refused"


async def test_asking_for_tools_without_naming_one_ends_the_run(run):
    result, _, _ = await run(Script(message([], "tool_use")))
    assert result.status == "refused"


async def test_a_lost_connection_ends_the_run_and_counts_in_full(run):
    class Offline(Script):
        async def reply(self, **request) -> Message:
            if self.replies:
                return await super().reply(**request)
            raise anthropic.APITimeoutError(request=httpx2.Request("POST", "https://example.com"))

    result, evidence, _ = await run(Offline(calls(READ)))
    assert result.status == "refused"
    assert "APITimeoutError" in result.answer.text
    assert result.turns[-1].cost >= 3_000 * 20
    assert evidence.shown


async def test_failed_calls_are_paid_for_and_reported(run):
    result, _, budget = await run(Script(*[calls(("no_such_tool", {}))] * 9), max_turns=5)
    assert result.status == "refused"
    assert "turn limit" in result.answer.text
    assert budget.spent > 0


async def test_a_retry_does_not_go_past_the_turn_limit(run):
    script = Script(calls(READ), calls(READ), landing=INVENTED)
    result, _, _ = await run(script, max_turns=3)
    assert result.status == "refused"
    assert len(result.turns) == 3


async def test_the_time_limit_lands_too(run):
    result, _, _ = await run(Script(calls(READ)), max_seconds=0)
    assert result.stopped_by == "time limit"


async def test_an_answer_needs_a_search_first(run):
    made_up = Answer(text="It was abolished.", citations=[], not_in_documents=True)
    result, _, _ = await run(Script(says(made_up), says(made_up)))
    assert result.status == "refused"


def test_cost_counts_all_four_kinds_of_token():
    from anthropic.types import Usage

    prices = Prices(input=4, cache_write=5, cache_read=0.2, output=20)
    usage = Usage(
        input_tokens=10,
        cache_creation_input_tokens=100,
        cache_read_input_tokens=1_000,
        output_tokens=50,
    )
    assert prices.cost(usage) == 40 + 500 + 200 + 1_000


def test_landing_leaves_room_for_the_last_turns_growth():
    limits = Limits(
        max_cost=300_000,
        max_turns=99,
        max_seconds=60,
        max_output_tokens=3_000,
        max_calls_per_turn=3,
        max_result_tokens=4_000,
    )
    budget = QuestionBudget(limits, Prices(input=4, cache_write=5, cache_read=0.2, output=20))
    budget.context = 10_000
    # This call: 10,000 x $5 + 3,000 x $20 = $0.11. The answer after it reads 25,000: $0.185.
    assert budget.reason_to_stop(0) is None
    budget.spent = 5_001
    assert budget.reason_to_stop(0) == "cost limit"
