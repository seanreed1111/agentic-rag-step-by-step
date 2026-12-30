"""A free stand-in for the model. It follows a short list of moves, and it knows nothing else.

Two rules keep it honest. It may make a move only after it has read the text that would lead a
person to it, and it may state a fact only after it has read the proof. The list is the same at
every step of the post, so what changes from one step to the next is the tools and nothing else.

It shows what the tools can reach and that the loop, the checks and the limits work. It can't show
that a real model would make these moves.
"""

import json
import re
from itertools import count
from typing import Any, NamedTuple

from anthropic.types import Message, MessageParam, ToolParam, Usage

from agentic_rag.answer_key import FACTS, proven, todays_amount
from agentic_rag.models import Answer, Plan

TAG = re.compile(r'<(?:chunk|result) id="([^"]+)"[^>]*>\n(.*?)\n</(?:chunk|result)>', re.DOTALL)
CHARS_PER_TOKEN = 3  # a guess at the average, for the estimates in the post


class Move(NamedTuple):
    tool: str
    args: dict[str, Any]
    after: tuple[str, ...] = ()  # text it must have read first


MOVES = (
    Move("list_documents", {}),
    Move("search_chunks", {"query": "minimum liquidity requirement"}),
    Move(
        "ask_user",
        {
            "question": "Two rules here are about minimum liquidity. Which one do you mean?",
            "options": ["The covenant the company must always meet", "The test for dividends"],
        },
        ("(d) Minimum Liquidity.", "minimum liquidity requirement for distributions"),
    ),
    Move("search_chunks", {"query": "Section 6.5(d)"}, ("(d) Minimum Liquidity.",)),
    Move(
        "search_chunks",
        {"query": "Section 7.19 minimum cash", "filing_ids": ["amendment-4"]},
        ("replaced by the new Section 7.19",),
    ),
    Move(
        "read_chunk",
        {"chunk_id": "amendment-4:004", "after": 1},
        ("less than the amount shown below",),
    ),
    Move(
        "follow_reference",
        {"chunk_id": "amendment-4:004", "section": "6.14(b)"},
        ("Subject to Section 6.14(b), the Loan Parties",),
    ),
    Move("get_definition", {"term": "Liquidity"}, ("Liquidity of not less than",)),
    Move("get_definition", {"term": "Qualified Cash"}, ("permit Qualified Cash to be less than",)),
    Move(
        "search_chunks",
        {"query": "minimum cash amount", "filing_ids": ["amendment-5"]},
        ("| amendment-5 |",),
    ),
    Move(
        "compare_versions",
        {"old_filing_id": "agreement", "new_filing_id": "amendment-3"},
        ("| amendment-3 | Third Amendment (restates the whole agreement) | full text",),
    ),
    Move(
        "compare_versions",
        {"old_filing_id": "agreement", "new_filing_id": "amendment-3", "section": "6.5"},
        ("these sections differ",),
    ),
    Move(
        "calculate",
        {"expression": "12000000 - 4750000"},
        ("not less than $12,000,000", "every period is $4,750,000"),
    ),
    Move(
        "calculate",
        {"expression": "(12000000 - 4750000) / 12000000 * 100"},
        ("12000000 - 4750000 = 7250000",),
    ),
)
IN_ITS_HEAD = FACTS[-1]  # the total, which it will state without a source if it has no calculator


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    blocks = [b if isinstance(b, dict) else b.model_dump() for b in content]
    return "\n".join(str(b["content"]) for b in blocks if b["type"] == "tool_result")


def write_answer(read: str, was_corrected: bool) -> Answer:
    passages = [(m.group(1), m.group(2)) for m in TAG.finditer(read)]
    facts = proven(read)
    sentences = [todays_amount(read), *(fact.says for fact in facts)]
    knows_both_amounts = "$12,000,000." in read and "every period is $4,750,000" in read
    if knows_both_amounts and IN_ITS_HEAD not in facts and not was_corrected:
        sentences.append(IN_ITS_HEAD.says)
    citations = [
        key
        for key, text in passages
        if any(piece in text for fact in facts for piece in fact.proof)
    ]
    return Answer(
        text=" ".join(sentences),
        citations=list(dict.fromkeys(citations)),
        not_in_documents=False,
    )


class StandIn:
    """Plays the next move it is allowed to make, and answers when there is none left."""

    def __init__(self, moves: tuple[Move, ...] = MOVES, answer: Answer | None = None) -> None:
        self.moves = list(moves)
        self.answer = answer  # given only for a question the answer key doesn't cover
        self.numbers = count(1)
        self.could_use_tools = True
        self.sent = 0  # characters it has been sent before, which a real API would have cached

    async def reply(
        self,
        *,
        system: str,
        messages: list[MessageParam],
        tools: list[ToolParam],
        may_use_tools: bool,
    ) -> Message:
        read = "\n".join(text_of(m["content"]) for m in messages if m["role"] == "user")
        offered = {tool["name"] for tool in tools} if may_use_tools else set()
        move = next(
            (m for m in self.moves if m.tool in offered and all(text in read for text in m.after)),
            None,
        )
        if move is None:
            was_corrected = any("didn't pass these checks" in str(m["content"]) for m in messages)
            answer = self.answer or write_answer(read, was_corrected)
            content: dict[str, Any] = {"type": "text", "text": answer.model_dump_json()}
        else:
            self.moves.remove(move)
            content = {
                "type": "tool_use",
                "id": f"toolu_{next(self.numbers):02}",
                "name": move.tool,
                "input": move.args,
            }
        return self._message(content, system, messages, tools, may_use_tools)

    async def plan(self, question: str) -> tuple[Plan, Usage]:
        plan = Plan(
            queries=[
                "original minimum liquidity covenant",
                "amendments to the minimum liquidity covenant",
                "current minimum liquidity covenant",
            ]
        )
        usage = Usage(
            input_tokens=len(question) // CHARS_PER_TOKEN,
            output_tokens=len(plan.model_dump_json()) // CHARS_PER_TOKEN,
        )
        return plan, usage

    def _message(
        self,
        content: dict[str, Any],
        system: str,
        messages: list[MessageParam],
        tools: list[ToolParam],
        may_use_tools: bool,
    ) -> Message:
        """Token counts are estimates. They follow the cache rules: the conversation is read back
        from the cache, unless this call changes whether tools may be used."""
        fixed = len(system) + len(json.dumps(tools))
        whole = fixed + sum(len(json.dumps(m["content"], default=repr)) for m in messages)
        is_same_choice = may_use_tools == self.could_use_tools
        cached = self.sent if is_same_choice else min(self.sent, fixed)
        self.could_use_tools = may_use_tools
        written = json.dumps(content)
        self.sent = whole + len(written)
        return Message.model_validate(
            {
                "id": "msg_standin",
                "type": "message",
                "role": "assistant",
                "model": "stand-in",
                "content": [content],
                "stop_reason": "tool_use" if content["type"] == "tool_use" else "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 0,
                    "cache_read_input_tokens": min(cached, whole) // CHARS_PER_TOKEN,
                    "cache_creation_input_tokens": max(whole - cached, 0) // CHARS_PER_TOKEN,
                    "output_tokens": len(written) // CHARS_PER_TOKEN,
                },
            }
        )


class StandInUser:
    async def answer(self, question: str, options: list[str]) -> str | None:
        return options[0]
