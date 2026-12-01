from pathlib import Path

import pytest

from skillgraph.assistments import read_assistments
from skillgraph.events import Event

HEADER = "order_id,user_id,problem_id,skill_id,correct,original,answer_text\n"


def test_read_assistments_projects_and_orders_eligible_events(tmp_path: Path) -> None:
    path = tmp_path / "assistments.csv"
    path.write_text(
        HEADER
        + "20,b,item-2,NA,1,1,ignored \u2013 Windows-1252\n"
        + "10,a,item-1,8,0,1,ignored\n"
        + "2,,unrelated,99,invalid,0,scaffold sharing an order ID\n"
        + "2,a,item-1,4_3_4,1,1,ignored\n"
        + "2,a,item-1,3_7,1,1,other answer text\n"
        + "2,a,item-1,3_7,1,1,other answer text\n"
        + "bad,scaffold,,,invalid,0,irrelevant fields\n"
        + "21,b,item-3,,0,1,ignored\n",
        encoding="cp1252",
    )

    events, audit = read_assistments(path)

    assert events == (
        Event(
            learner_id="a",
            event_id="2",
            item_id="item-1",
            skill_ids=("4", "3", "7"),
            order=2,
            correct=1,
        ),
        Event(
            learner_id="a", event_id="10", item_id="item-1", skill_ids=("8",), order=10, correct=0
        ),
        Event(learner_id="b", event_id="20", item_id="item-2", skill_ids=(), order=20, correct=1),
        Event(learner_id="b", event_id="21", item_id="item-3", skill_ids=(), order=21, correct=0),
    )
    assert audit == {
        "source_rows": 8,
        "scaffold_rows": 2,
        "eligible_rows": 6,
        "duplicate_rows": 2,
        "events": 4,
        "learners": 2,
        "items": 3,
        "skills": 4,
        "skillless_events": 2,
        "multi_skill_events": 1,
        "correct_events": 2,
        "incorrect_events": 2,
    }


@pytest.mark.parametrize(
    "second_row",
    [
        "2,private-learner-b,item-1,3,1,1,text\n",
        "2,private-learner-a,item-2,3,1,1,text\n",
        "2,private-learner-a,item-1,3,0,1,text\n",
    ],
)
def test_read_assistments_rejects_eligible_conflicts_without_leaking_user_id(
    tmp_path: Path, second_row: str
) -> None:
    path = tmp_path / "assistments.csv"
    path.write_text(
        HEADER + "2,private-learner-a,item-1,1,1,1,text\n" + second_row, encoding="ascii"
    )

    with pytest.raises(ValueError, match="Line 3: contradictory eligible rows") as error:
        read_assistments(path)

    assert "private-learner" not in str(error.value)


@pytest.mark.parametrize(
    ("data", "error"),
    [
        ("order_id,user_id,problem_id,skill_id,correct\n", "CSV header"),
        (HEADER + "2,private-learner,item-1,1,1,1\n", "expected 7 columns"),
        (HEADER + "2,private-learner,item-1,1,1,2,text\n", "original must be 0 or 1"),
        (HEADER + "2,private-learner,item-1,1,,1,text\n", "correct must be 0 or 1"),
        (HEADER + "2,,item-1,1,1,1,text\n", "user_id and problem_id must be nonempty"),
        (HEADER + "2.1,private-learner,item-1,1,1,1,text\n", "order_id must be a decimal integer"),
        (HEADER + '2,private-learner,item-1,1,1,1,"unclosed\n', "Invalid Windows-1252 CSV"),
    ],
)
def test_read_assistments_rejects_malformed_csv(tmp_path: Path, data: str, error: str) -> None:
    path = tmp_path / "assistments.csv"
    path.write_text(data, encoding="ascii")

    with pytest.raises(ValueError, match=error) as exc:
        read_assistments(path)

    assert "private-learner" not in str(exc.value)
