"""Each step proves its own facts, and the step before it didn't."""

import pytest

from agentic_rag.answer_key import FACTS, QUESTION, proven
from agentic_rag.evidence import Evidence
from agentic_rag.models import Run
from agentic_rag.settings import Settings
from agentic_rag.steps import Library, open_library, run_step

ADDS = {
    3: {"signed at $12,000,000"},
    4: {"cut to $9,500,000", "replaced by Section 7.19"},
    5: {"$7,000,000, then $6,000,000"},
    6: {"$1,500,000 lower in season"},
    7: {"what counts got narrower"},
    8: {"$4,750,000 now"},
    9: {"quarterly test became monthly"},
    10: {"which requirement is meant"},
    11: {"down $7,250,000, or 60.4%"},
}


async def take(step: int, settings: Settings, library: Library) -> tuple[Run, set[str]]:
    evidence = Evidence(library.corpus)
    run = await run_step(step, QUESTION, settings, library, evidence)
    return run, {fact.name for fact in proven("\n".join(evidence.shown.values()))}


@pytest.mark.parametrize("step", range(2, 12))
async def test_a_step_adds_its_facts_and_loses_none(step, settings, library):
    _, before = await take(step - 1, settings, library)
    _, after = await take(step, settings, library)
    assert after == before | ADDS.get(step, set())
    assert not before & ADDS.get(step, set())


async def test_the_last_step_proves_everything_and_passes_the_checks(settings, library):
    run, facts = await take(11, settings, library)
    assert facts == {fact.name for fact in FACTS}
    assert run.status == "complete"
    assert not run.problems


@pytest.mark.parametrize(
    ("step", "says"),
    [
        (1, "one-time closing test"),
        (2, "Today's requirement is $9,500,000."),
        (3, "Section 7.19 sets today's amount, and I haven't read it."),
        (4, "the amount is cut off"),
        (5, "Today's requirement is $6,000,000."),
        (8, "Today's requirement is $4,750,000."),
    ],
)
async def test_what_each_step_calls_todays_requirement(step, says, settings, library):
    run, _ = await take(step, settings, library)
    assert says in run.answer.text


async def test_a_number_from_the_models_head_is_noticed_before_calculate_exists(settings, library):
    run, _ = await take(10, settings, library)
    assert [problem.split()[0] for problem in run.problems] == ["$7,250,000", "60.4%"]


@pytest.mark.parametrize("step", [1, 2, 3, 4, 11])
async def test_no_step_starts_without_the_money(step, settings, library):
    run, _ = await take(step, settings.model_copy(update={"max_usd_per_question": 0.01}), library)
    assert (run.status, run.cost) == ("refused", 0)


async def test_no_reranker_could_rescue_the_single_search(settings, library):
    """Even one that always picked the best passages from the top 50."""
    reach = "\n".join(chunk.text for chunk in library.hybrid.rank(QUESTION)[:50])
    names = [fact.name for fact in proven(reach)]
    assert names == ["signed at $12,000,000", "replaced by Section 7.19"]


async def test_headings_in_the_index_close_one_gap(settings, library):
    with_headings = await open_library(
        settings.model_copy(update={"chunks_include_headings": True})
    )
    _, facts = await take(4, settings, with_headings)
    assert "$7,000,000, then $6,000,000" in facts
    _, facts = await take(7, settings, with_headings)
    assert "$4,750,000 now" not in facts
