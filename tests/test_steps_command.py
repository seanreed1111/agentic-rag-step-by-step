"""The command line, as the post tells you to type it."""

import asyncio
import subprocess
import sys

from pydantic_settings import CliApp

from agentic_rag.settings import StepSettings


def test_the_flags_in_the_post_work():
    given = CliApp.run(StepSettings, cli_args=["4", "--uses-real-model"])
    assert (given.step, given.uses_real_model) == (4, True)


async def test_an_unanswered_question_does_not_keep_the_program_open():
    program = (
        "import asyncio; from agentic_rag.steps import read_line\n"
        "async def go():\n    async with asyncio.timeout(0.2): await read_line()\n"
        "try: asyncio.run(go())\nexcept TimeoutError: print('gave up')"
    )
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", program, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    async with asyncio.timeout(20):
        assert child.stdout is not None
        assert await child.stdout.read() == b"gave up\n"  # its stdin is still open
        assert await child.wait() == 0
