"""The budget that many questions share: so much per user per day, and so much for everyone."""

import asyncio
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime
from itertools import count
from typing import Protocol

from pydantic import BaseModel

from agentic_rag.loop import refuse
from agentic_rag.models import Run


class Hold(BaseModel, frozen=True):
    number: int
    user: str
    day: date
    amount: int
    expires: float


class Wallet(Protocol):
    """Money shared by many questions."""

    async def reserve(self, user: str, amount: int) -> Hold | None:
        """Set money aside, or return None when it doesn't fit."""
        ...

    async def may_fit_later(self, user: str, amount: int) -> bool:
        """True when only money on hold is in the way, because some of that will come back."""
        ...

    async def settle(self, hold: Hold, cost: int) -> None:
        """Swap the hold for what was really spent."""
        ...


class MemoryWallet:
    """Good for one process. Several copies of a service need one shared database instead."""

    def __init__(
        self,
        per_user: int,
        everyone: int,
        hold_seconds: float = 900,  # longer than answer_for lets a question run
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.per_user = per_user
        self.everyone = everyone
        self.hold_seconds = hold_seconds
        self.clock = clock
        self.numbers = count(1)
        self.spent: dict[tuple[date, str], int] = defaultdict(int)
        self.holds: dict[int, Hold] = {}

    def today(self) -> date:
        return datetime.fromtimestamp(self.clock(), UTC).date()

    def spent_on(self, day: date, user: str | None = None) -> int:
        """By one user, or by everyone."""
        return sum(cost for (d, u), cost in self.spent.items() if d == day and user in (None, u))

    def held_on(self, day: date, user: str | None = None) -> int:
        holds = [h for h in self.holds.values() if h.day == day and h.expires > self.clock()]
        return sum(hold.amount for hold in holds if user in (None, hold.user))

    async def reserve(self, user: str, amount: int) -> Hold | None:
        # No await between the check and the write, so no other question can slip in between.
        day = self.today()
        for who, limit in ((user, self.per_user), (None, self.everyone)):
            if self.spent_on(day, who) + self.held_on(day, who) + amount > limit:
                return None
        hold = Hold(
            number=next(self.numbers),
            user=user,
            day=day,
            amount=amount,
            expires=self.clock() + self.hold_seconds,
        )
        self.holds[hold.number] = hold
        return hold

    async def may_fit_later(self, user: str, amount: int) -> bool:
        day = self.today()
        return (
            self.spent_on(day, user) + amount <= self.per_user
            and self.spent_on(day) + amount <= self.everyone
        )

    async def settle(self, hold: Hold, cost: int) -> None:
        self.holds.pop(hold.number, None)
        self.spent[(hold.day, hold.user)] += cost  # on the day it was set aside


async def answer_for(
    user: str,
    wallet: Wallet,
    most: int,
    run: Callable[[], Awaitable[Run]],
    wait_seconds: float = 0,
    max_seconds: float = 800,  # must be shorter than a hold lasts
) -> Run:
    """Set aside the most a question may cost, answer it, and give back what it didn't use."""
    give_up_at = time.monotonic() + wait_seconds
    while (hold := await wallet.reserve(user, most)) is None:
        if time.monotonic() >= give_up_at or not await wallet.may_fit_later(user, most):
            why = "The budget for today is used up. Nothing was searched."
            return Run(status="refused", answer=refuse(why), stopped_by="daily limit")
        await asyncio.sleep(0.01)
    cost = most  # if the run breaks off, nobody knows what it cost, so count all of it
    try:
        async with asyncio.timeout(max_seconds):
            finished = await run()
        cost = finished.cost
        return finished
    except TimeoutError:
        why = "This took too long, so it was stopped."
        return Run(status="refused", answer=refuse(why), stopped_by="time limit")
    finally:
        await wallet.settle(hold, cost)
