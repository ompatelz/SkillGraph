"""Seeded learner-disjoint data splits."""

from collections import defaultdict
from collections.abc import Sequence
from random import Random

from skillgraph.events import Event


def split_by_learner(events: Sequence[Event], *, seed: int) -> dict[str, tuple[Event, ...]]:
    """Split learners 70/15/15 and return events in learner and attempt order.

    Round the training count to the nearest integer, with halves rounded up,
    and reserve at least two learners for evaluation. Divide the remaining
    learners evenly, giving validation the extra learner if the count is odd.
    """
    by_learner: dict[str, list[Event]] = defaultdict(list)
    for event in events:
        by_learner[event.learner_id].append(event)

    learners = sorted(by_learner)
    count = len(learners)
    if count < 3:
        raise ValueError("At least 3 distinct learners are required")

    Random(seed).shuffle(learners)
    train_end = min((7 * count + 5) // 10, count - 2)
    validation_end = train_end + (count - train_end + 1) // 2
    partitions = {
        "train": learners[:train_end],
        "validation": learners[train_end:validation_end],
        "test": learners[validation_end:],
    }

    return {
        name: tuple(
            event
            for learner_id in sorted(learner_ids)
            for event in sorted(by_learner[learner_id], key=lambda event: event.order)
        )
        for name, learner_ids in partitions.items()
    }
