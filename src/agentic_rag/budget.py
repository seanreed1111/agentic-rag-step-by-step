"""The budget for one question. Every amount is a whole number of micro-dollars."""

import time
from collections.abc import Callable

from anthropic.types import Usage
from pydantic import BaseModel

CHARS_PER_TOKEN = 2  # low on purpose, so that an estimate of new text comes out high


class Prices(BaseModel, frozen=True):
    """US dollars per million tokens, which is the same as micro-dollars per token."""

    input: float
    cache_write: float
    cache_read: float
    output: float

    def cost(self, usage: Usage) -> int:
        """What one finished call cost, from the token counts the API returned with it."""
        return round(
            usage.input_tokens * self.input
            + (usage.cache_creation_input_tokens or 0) * self.cache_write
            + (usage.cache_read_input_tokens or 0) * self.cache_read
            + usage.output_tokens * self.output
        )


def context_size(usage: Usage) -> int:
    """Everything the next call has to send again: what went in, and what came out."""
    written, read = usage.cache_creation_input_tokens or 0, usage.cache_read_input_tokens or 0
    return usage.input_tokens + written + read + usage.output_tokens


class Limits(BaseModel, frozen=True):
    max_cost: int  # micro-dollars for one question
    max_turns: int
    max_seconds: float  # after this, no more searching
    max_output_tokens: int  # per model call, thinking included
    max_calls_per_turn: int
    max_result_tokens: int  # per tool call


class QuestionBudget:
    """Decides, before each model call, whether the agent may go on searching."""

    def __init__(
        self, limits: Limits, prices: Prices, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.limits = limits
        self.prices = prices
        self.clock = clock
        self.started = clock()
        self.spent = 0
        self.turns = 0
        self.context = 0  # tokens in the conversation so far, as the API counted them

    def record(self, usage: Usage) -> int:
        cost = self.prices.cost(usage)
        self.spent += cost
        self.turns += 1
        self.context = context_size(usage)
        return cost

    def record_failure(self, new_chars: int) -> int:
        """A call that broke off may still be billed, so count the most it could have cost."""
        cost = self.most_a_call_could_cost(self.context + new_chars // CHARS_PER_TOKEN)
        self.spent += cost
        self.turns += 1
        return cost

    def most_a_call_could_cost(self, input_tokens: int) -> int:
        # As if nothing were cached: a write to the cache costs more than plain input.
        return round(
            input_tokens * max(self.prices.input, self.prices.cache_write)
            + self.limits.max_output_tokens * self.prices.output
        )

    def reason_to_stop(self, new_chars: int) -> str | None:
        """Why this call has to be the last one, or None if there is room for another after it."""
        if self.turns + 1 >= self.limits.max_turns:
            return "turn limit"
        if self.clock() - self.started > self.limits.max_seconds:
            return "time limit"
        now = self.context + new_chars // CHARS_PER_TOKEN
        growth = self.limits.max_output_tokens + (
            self.limits.max_calls_per_turn * self.limits.max_result_tokens
        )
        this_call = self.most_a_call_could_cost(now)
        answering_after_it = self.most_a_call_could_cost(now + growth)
        if self.spent + this_call + answering_after_it > self.limits.max_cost:
            return "cost limit"
        return None

    def can_afford(self, new_chars: int) -> bool:
        now = self.context + new_chars // CHARS_PER_TOKEN
        return self.spent + self.most_a_call_could_cost(now) <= self.limits.max_cost
