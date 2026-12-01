from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from skillgraph.events import Event, read_events

HEADER = "learner_id,event_id,item_id,skill_id,order,correct\n"


def test_read_events_aggregates_skills_and_sorts_attempts(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    path.write_text(
        HEADER
        + "b,e3,i3,,2,0\n"
        + "a,e2,i2,s3,10,0\n"
        + "a,e1,i1,s2,2,1\n"
        + "a,e1,i1,,2,1\n"
        + "a,e1,i1,s1,2,1\n"
        + "a,e1,i1,s2,2,1\n",
        encoding="utf-8",
    )

    assert read_events(path) == (
        Event(
            learner_id="a",
            event_id="e1",
            item_id="i1",
            skill_ids=("s2", "s1"),
            order=2,
            correct=1,
        ),
        Event(learner_id="a", event_id="e2", item_id="i2", skill_ids=("s3",), order=10, correct=0),
        Event(learner_id="b", event_id="e3", item_id="i3", skill_ids=(), order=2, correct=0),
    )


def test_event_is_frozen_and_slotted() -> None:
    event = Event(learner_id="a", event_id="e", item_id="i", skill_ids=(), order=1, correct=0)

    assert not hasattr(event, "__dict__")
    with pytest.raises(FrozenInstanceError):
        event.correct = 1


@pytest.mark.parametrize(
    "header",
    [
        "",
        "learner_id,event_id,item_id,skill_id,order\n",
        "learner_id,event_id,item_id,skill_id,order,correct,extra\n",
        "learner_id,event_id,item_id,skill_id,order,order\n",
    ],
)
def test_read_events_rejects_invalid_header(tmp_path: Path, header: str) -> None:
    path = tmp_path / "events.csv"
    path.write_text(header, encoding="utf-8")

    with pytest.raises(ValueError, match="CSV header"):
        read_events(path)


@pytest.mark.parametrize(
    ("row", "error"),
    [
        ("a,e1,i1,s1,1", "expected 6 columns"),
        ("a,e1,i1,s1,1,0,extra", "expected 6 columns"),
        ("a,e1,i1,s1,1.5,0", "order must be an integer"),
        ("a,e1,i1,s1,1,2", "correct must be 0 or 1"),
        ("a,e1,i1,s1,1,", "correct must be 0 or 1"),
        ("a,,i1,s1,1,0", "event_id must not be blank"),
        ('a,e1,i1,"s1,1,0', "Line 2: invalid CSV"),
    ],
)
def test_read_events_rejects_malformed_rows(tmp_path: Path, row: str, error: str) -> None:
    path = tmp_path / "events.csv"
    path.write_text(HEADER + row + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        read_events(path)


@pytest.mark.parametrize(
    "duplicate",
    ["b,e1,i1,s2,1,0", "a,e1,i2,s2,1,0", "a,e1,i1,s2,2,0", "a,e1,i1,s2,1,1"],
)
def test_read_events_rejects_contradictory_duplicates(tmp_path: Path, duplicate: str) -> None:
    path = tmp_path / "events.csv"
    path.write_text(HEADER + "a,e1,i1,s1,1,0\n" + duplicate + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="contradictory rows for event_id 'e1'"):
        read_events(path)


def test_read_events_rejects_order_ties_within_a_learner(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    path.write_text(HEADER + "a,e1,i1,s1,1,0\na,e2,i2,s1,1,1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Ambiguous order 1 for learner_id 'a'"):
        read_events(path)
