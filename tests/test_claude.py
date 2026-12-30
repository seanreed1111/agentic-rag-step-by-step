"""The real client, talking to a pretend API. This checks the requests, not the model."""

import json

import anthropic
import httpx2

from agentic_rag.answer_key import QUESTION
from agentic_rag.budget import QuestionBudget
from agentic_rag.claude import Claude
from agentic_rag.evidence import Evidence
from agentic_rag.loop import ask
from agentic_rag.models import Answer, Plan
from agentic_rag.standin import StandInUser
from agentic_rag.steps import tools_for
from agentic_rag.tools import Toolbox

THINKING = {"type": "thinking", "thinking": "", "signature": "c2lnbmVk"}


def pretend_api(*replies: dict) -> tuple[anthropic.AsyncAnthropic, list[dict]]:
    waiting, requests = list(replies), []

    def answer(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "stop_sequence": None,
            "usage": {"input_tokens": 900, "output_tokens": 80},
        }
        return httpx2.Response(200, json=body | waiting.pop(0))

    transport = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(answer))
    client = anthropic.AsyncAnthropic(api_key="FAKEFAKEFAKE", http_client=transport)
    return client, requests


def text(shape: Answer | Plan) -> dict:
    return {
        "content": [{"type": "text", "text": shape.model_dump_json()}],
        "stop_reason": "end_turn",
    }


async def test_a_question_goes_through_the_real_client(library, settings):
    asks_for_tool = {
        "content": [
            THINKING,
            {"type": "tool_use", "id": "toolu_1", "name": "list_documents", "input": {}},
        ],
        "stop_reason": "tool_use",
    }
    final = Answer(text="There are eight filings.", citations=["filings:1"], not_in_documents=False)
    client, requests = pretend_api(asks_for_tool, text(final))
    evidence = Evidence(library.corpus)
    run = await ask(
        QUESTION,
        model=Claude(client, settings.model, settings.effort, settings.max_output_tokens),
        toolbox=Toolbox(tools_for(11, library, evidence, StandInUser(), settings.top_k)),
        evidence=evidence,
        budget=QuestionBudget(settings.limits, settings.prices),
    )
    assert run.status == "complete"
    assert run.cost == 2 * (900 * 4 + 80 * 20)

    first, second = requests
    assert first["model"] == "claude-opus-5-5"
    assert first["tool_choice"] == {"type": "auto"}
    assert first["cache_control"] == {"type": "ephemeral"}
    assert first["output_config"]["effort"] == "medium"
    assert first["output_config"]["format"]["type"] == "json_schema"
    assert len(first["tools"]) == 8
    # The model's own turn goes back unchanged, thinking block included, then every tool result.
    assert second["messages"][1]["content"][0] == THINKING
    assert second["messages"][2]["content"][0]["tool_use_id"] == "toolu_1"
    assert second["messages"][:1] == first["messages"]


async def test_planning_goes_through_the_real_client(settings):
    client, requests = pretend_api(text(Plan(queries=["minimum liquidity"])))
    claude = Claude(client, settings.model, settings.effort, settings.max_output_tokens)
    plan, usage = await claude.plan(QUESTION)
    assert plan.queries == ["minimum liquidity"]
    assert usage.input_tokens == 900
    assert "tools" not in requests[0]
