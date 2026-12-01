from dataclasses import replace

import pytest

from skillgraph.events import Event
from skillgraph.splits import split_by_learner


def make_events(learner_count: int) -> tuple[Event, ...]:
    return tuple(
        Event(
            learner_id=f"learner-{learner:02d}",
            event_id=f"event-{learner}-{order}",
            item_id=f"item-{order}",
            skill_ids=("skill",),
            order=order,
            correct=(learner + order) % 2,
        )
        for learner in range(learner_count)
        for order in range(1 + learner % 3)
    )


def learner_membership(partitions: dict[str, tuple[Event, ...]]) -> dict[str, set[str]]:
    return {name: {event.learner_id for event in events} for name, events in partitions.items()}


@pytest.mark.parametrize(
    ("learner_count", "expected_counts"),
    [(3, (1, 1, 1)), (4, (2, 1, 1)), (10, (7, 2, 1)), (20, (14, 3, 3))],
)
def test_split_by_learner_keeps_all_events_for_each_learner(
    learner_count: int, expected_counts: tuple[int, int, int]
) -> None:
    events = make_events(learner_count)

    partitions = split_by_learner(events, seed=42)

    assert set(partitions) == {"train", "validation", "test"}
    members = learner_membership(partitions)
    assert tuple(len(members[name]) for name in ("train", "validation", "test")) == expected_counts
    assert members["train"].isdisjoint(members["validation"])
    assert members["train"].isdisjoint(members["test"])
    assert members["validation"].isdisjoint(members["test"])
    for name, partition in partitions.items():
        assert partition == tuple(event for event in events if event.learner_id in members[name])
    assert set().union(*members.values()) == {event.learner_id for event in events}


@pytest.mark.parametrize("learner_count", [0, 1, 2])
def test_split_by_learner_requires_three_distinct_learners(learner_count: int) -> None:
    with pytest.raises(ValueError, match="At least 3 distinct learners"):
        split_by_learner(make_events(learner_count), seed=42)


def test_split_by_learner_is_seeded_and_independent_of_input_order() -> None:
    events = make_events(20)

    original = split_by_learner(events, seed=42)

    assert split_by_learner(events[::-1], seed=42) == original
    assert learner_membership(split_by_learner(events, seed=43)) != learner_membership(original)


def test_split_by_learner_membership_is_independent_of_labels() -> None:
    events = make_events(20)
    flipped = tuple(replace(event, correct=1 - event.correct) for event in events)

    original = learner_membership(split_by_learner(events, seed=42))

    assert learner_membership(split_by_learner(flipped, seed=42)) == original
