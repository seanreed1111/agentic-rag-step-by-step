"""All configuration, read once at startup."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, CliImplicitFlag, CliPositionalArg, SettingsConfigDict

from agentic_rag.answer_key import QUESTION
from agentic_rag.budget import CHARS_PER_TOKEN, Limits, Prices
from agentic_rag.tools import MAX_RESULT_CHARS

ROOT = Path(__file__).parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=ROOT / ".env",
        extra="ignore",
        populate_by_name=True,
        cli_kebab_case=True,
    )

    corpus_dir: Path = ROOT / "corpus"
    cache_dir: Path = ROOT / ".cache" / "model"
    top_k: int = 5
    chunks_include_headings: CliImplicitFlag[bool] = False

    uses_real_model: CliImplicitFlag[bool] = False  # true costs money
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"

    # US dollars per million tokens for claude-opus-5-5. Change them together with the model.
    price_input: float = 4.00
    price_cache_write: float = 5.00
    price_cache_read: float = 0.20
    price_output: float = 20.00

    max_usd_per_question: float = 0.50
    max_usd_per_user_per_day: float = 5.00  # the two daily limits are used in drills.py only
    max_usd_per_day: float = 50.00
    max_turns: int = 20
    max_seconds: float = 300
    max_output_tokens: int = 3_000
    max_calls_per_turn: int = 3

    @property
    def prices(self) -> Prices:
        return Prices(
            input=self.price_input,
            cache_write=self.price_cache_write,
            cache_read=self.price_cache_read,
            output=self.price_output,
        )

    @property
    def limits(self) -> Limits:
        return Limits(
            max_cost=round(self.max_usd_per_question * 1_000_000),
            max_turns=self.max_turns,
            max_seconds=self.max_seconds,
            max_output_tokens=self.max_output_tokens,
            max_calls_per_turn=self.max_calls_per_turn,
            max_result_tokens=MAX_RESULT_CHARS // CHARS_PER_TOKEN,
        )


class StepSettings(Settings):
    """The same settings, plus what to run: `uv run steps 4`."""

    step: CliPositionalArg[int] = Field(default=11, ge=1, le=11)
    question: str = QUESTION
