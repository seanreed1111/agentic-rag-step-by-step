import asyncio

import pytest

from agentic_rag.models import Answer, Run, Turn
from agentic_rag.wallet import MemoryWallet, answer_for

ANSWER = Answer(text="Done.", citations=[], not_in_documents=False)


def costing(cost: int):
    async def run() -> Run:
        await asyncio.sleep(0)
        return Run(
            status="complete",
            answer=ANSWER,
            turns=[Turn(input_tokens=1, output_tokens=1, cost=cost)],
        )

    return run


async def test_many_questions_at_once_stay_under_the_limit():
    wallet = MemoryWallet(per_user=1_000, everyone=10_000)
    runs = await asyncio.gather(*(answer_for("ana", wallet, 100, costing(90)) for _ in range(50)))
    assert sum(run.cost for run in runs) <= 1_000
    assert sum(run.status == "refused" for run in runs) == 40


async def test_waiting_uses_money_that_comes_back():
    wallet = MemoryWallet(per_user=1_000, everyone=10_000)
    runs = await asyncio.gather(
        *(answer_for("ana", wallet, 500, costing(100), wait_seconds=5) for _ in range(20))
    )
    # The last question to fit starts with 500 still free, so the sixth is the last one.
    assert sum(run.status == "complete" for run in runs) == 6
    assert wallet.spent_on(wallet.today(), "ana") == 600


async def test_one_user_cannot_use_up_anothers_money_but_everyone_shares_a_ceiling():
    wallet = MemoryWallet(per_user=100, everyone=150)
    assert await wallet.reserve("ana", 100)
    assert await wallet.reserve("ana", 1) is None
    assert await wallet.reserve("ben", 51) is None
    assert await wallet.reserve("ben", 50)


async def test_a_run_that_breaks_off_counts_in_full():
    async def broken() -> Run:
        raise ConnectionError("the API went away")

    wallet = MemoryWallet(per_user=1_000, everyone=1_000)
    with pytest.raises(ConnectionError):
        await answer_for("ana", wallet, 300, broken)
    assert wallet.spent_on(wallet.today()) == 300
    assert wallet.holds == {}


async def test_a_run_that_hangs_is_stopped_and_counts_in_full():
    async def stuck() -> Run:
        await asyncio.sleep(60)
        raise AssertionError

    wallet = MemoryWallet(per_user=1_000, everyone=1_000)
    run = await answer_for("ana", wallet, 300, stuck, max_seconds=0.01)
    assert (run.status, run.stopped_by) == ("refused", "time limit")
    assert wallet.spent_on(wallet.today()) == 300


async def test_a_hold_that_is_never_settled_expires():
    now = 1_000_000.0
    wallet = MemoryWallet(per_user=100, everyone=100, hold_seconds=60, clock=lambda: now)
    await wallet.reserve("ana", 100)
    assert await wallet.reserve("ana", 100) is None
    now += 61
    assert await wallet.reserve("ana", 100)


async def test_the_cost_lands_on_the_day_it_was_reserved():
    now = 86_400.0 * 100 - 1  # a second before midnight, UTC
    wallet = MemoryWallet(per_user=100, everyone=100, clock=lambda: now)
    hold = await wallet.reserve("ana", 100)
    assert hold is not None
    now += 2
    await wallet.settle(hold, 80)
    assert wallet.spent_on(hold.day) == 80
    assert await wallet.reserve("ana", 100)
