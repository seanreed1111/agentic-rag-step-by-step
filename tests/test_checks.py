import pytest

from agentic_rag.checks import find_problems
from agentic_rag.evidence import Evidence
from agentic_rag.models import Answer


@pytest.fixture
def evidence(library) -> Evidence:
    evidence = Evidence(library.corpus)
    evidence.show(library.corpus.by_id["agreement:026"])  # holds $12,000,000
    evidence.show(library.corpus.by_id["amendment-5:003"])  # holds $4,750,000
    evidence.show_result("calc", "(12000000 - 4750000) / 12000000 * 100 = 60.41666666666667")
    return evidence


def answer(text: str, *citations: str) -> Answer:
    return Answer(text=text, citations=list(citations), not_in_documents=False)


def test_a_traceable_answer_passes(evidence):
    good = answer(
        "It fell from $12,000,000 to $4,750,000, or 60.4%.",
        "agreement:026",
        "amendment-5:003",
        "calc:1",
    )
    assert find_problems(good, evidence) == []


@pytest.mark.parametrize(
    ("given", "says"),
    [
        (answer("It is $4,750,000.", "amendment-5:004"), "you never read"),
        (answer("It is $4,750,000.", "agreement:026"), "$4,750,000 is in none"),
        (answer("It fell by $7,250,000.", "agreement:026", "amendment-5:003"), "$7,250,000 is in"),
        (answer("It fell by 60.5%.", "calc:1"), "60.5% is in none"),
        (answer("It is lower now."), "cites nothing"),
        (answer("It is $3 million.", "amendment-5:003"), "$3 million is in none"),
        (answer("It is USD 3,333,333.", "amendment-5:003"), "USD 3,333,333 is in none"),
        (answer("It fell 47 percent.", "amendment-5:003"), "47 percent is in none"),
        # The passage names Section 6.5, which is not an amount.
        (answer("It is $6.5 million.", "amendment-2:003"), "$6.5 million is in none"),
    ],
)
def test_an_untraceable_answer_is_caught(evidence, given, says):
    assert any(says in problem for problem in find_problems(given, evidence))


def test_an_amount_can_be_written_in_millions(evidence):
    good = answer("It went from $12 million to $4.75 million.", "agreement:026", "amendment-5:003")
    assert find_problems(good, evidence) == []


def test_a_question_to_the_user_is_no_source_for_an_amount(evidence):
    evidence.show_result("user", "Question: Is it $9,999,999?\nReply: yes")
    given = answer("It is $9,999,999.", "user:1")
    assert "$9,999,999 is in none" in find_problems(given, evidence)[0]


def test_not_in_the_documents_needs_no_citation(evidence):
    given = Answer(text="The filings don't say.", citations=[], not_in_documents=True)
    assert find_problems(given, evidence) == []


def test_what_the_check_cannot_see(evidence):
    """A real number in a false sentence gets through. The checks trace; they don't understand."""
    false = answer("The requirement rose to $4,750,000.", "amendment-5:003")
    assert find_problems(false, evidence) == []
