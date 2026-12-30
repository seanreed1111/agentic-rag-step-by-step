"""The real model, behind the same protocol as the stand-in. Using it costs money."""

from typing import Literal

import anthropic
from anthropic.types import Message, MessageParam, OutputConfigParam, ToolParam, Usage

from agentic_rag.models import Answer, Plan
from agentic_rag.prompts import PLAN

SECONDS_PER_CALL = 120


class Claude:
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        model: str,
        effort: Literal["low", "medium", "high", "xhigh", "max"],
        max_output_tokens: int,
    ) -> None:
        # No hidden retries: a request that times out may still be billed, and the budget would
        # never hear about it.
        self.client = client.with_options(max_retries=0, timeout=SECONDS_PER_CALL)
        self.model = model
        self.effort = effort
        self.max_output_tokens = max_output_tokens

    def _output(self, shape: type[Answer] | type[Plan]) -> OutputConfigParam:
        schema = anthropic.transform_schema(shape)
        return {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}}

    async def reply(
        self,
        *,
        system: str,
        messages: list[MessageParam],
        tools: list[ToolParam],
        may_use_tools: bool,
    ) -> Message:
        return await self.client.messages.create(
            model=self.model,
            max_tokens=self.max_output_tokens,
            system=system,
            messages=messages,
            tools=tools,
            tool_choice={"type": "auto"} if may_use_tools else {"type": "none"},
            output_config=self._output(Answer),
            cache_control={"type": "ephemeral"},  # the conversation so far is read from the cache
        )

    async def plan(self, question: str) -> tuple[Plan, Usage]:
        message = await self.client.messages.create(
            model=self.model,
            max_tokens=self.max_output_tokens,
            system=PLAN,
            messages=[{"role": "user", "content": question}],
            output_config=self._output(Plan),
        )
        if message.stop_reason != "end_turn":
            raise RuntimeError(f"no plan: {message.stop_reason}")
        text = [block.text for block in message.content if block.type == "text"]
        return Plan.model_validate_json(text[-1]), message.usage
