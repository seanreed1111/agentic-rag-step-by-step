"""The shapes that pass between the model and the program."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Answer(Strict):
    """What the model must return when it has finished."""

    text: str = Field(description="The answer, in plain sentences.")
    citations: list[str] = Field(
        description="The id of every passage or result the answer relies on, copied exactly."
    )
    not_in_documents: bool = Field(
        description="True when you searched properly and the filings don't hold the answer."
    )


class Plan(Strict):
    """Search queries written before anything has been read."""

    queries: list[str] = Field(description="Two to four short search queries.")


class Turn(BaseModel):
    """One model call, for the trace."""

    calls: list[str] = []
    found: list[str] = []
    input_tokens: int
    output_tokens: int
    cost: int  # micro-dollars


class Run(BaseModel):
    """One question, from start to finish."""

    status: Literal["complete", "partial", "refused"]
    answer: Answer
    stopped_by: str | None = None  # which limit ended the search, if one did
    problems: list[str] = []
    turns: list[Turn] = []

    @property
    def cost(self) -> int:
        return sum(turn.cost for turn in self.turns)
