import pytest

from agentic_rag.settings import Settings
from agentic_rag.steps import Library, open_library


@pytest.fixture(scope="session")
def settings() -> Settings:
    # Ignore any .env file, so that a key or a changed setting never reaches the tests.
    return Settings(_env_file=None, uses_real_model=False)


@pytest.fixture(scope="session")
async def library(settings: Settings) -> Library:
    return await open_library(settings)
