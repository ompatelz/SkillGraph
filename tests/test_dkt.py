from dataclasses import replace

import numpy as np
import pytest

from skillgraph.dkt import DeepKnowledgeTracer
from skillgraph.events import Event


def _events(learner: str, count: int) -> tuple[Event, ...]:
    tags = (("algebra",), ("fractions", "algebra"), (), ("fractions",))
    return tuple(
        Event(
            learner_id=learner,
            event_id=f"{learner}-{step}",
            item_id=f"item-{step % len(tags)}",
            skill_ids=tags[step % len(tags)],
            order=3 * step,
            correct=int(step % 8 < 4),
        )
        for step in range(count)
    )


@pytest.fixture(scope="module")
def training() -> tuple[Event, ...]:
    pytest.importorskip("torch")
    return tuple(
        event
        for learner, length in enumerate((13, 23, 19, 70, 7, 25))
        for event in _events(f"train-{learner}", length)
    )


@pytest.fixture(scope="module")
def tracer(training: tuple[Event, ...]) -> DeepKnowledgeTracer:
    return DeepKnowledgeTracer.fit(training, seed=31)


@pytest.mark.parametrize("changed_step", [0, 5, 63, 64])
def test_response_only_affects_later_predictions(
    tracer: DeepKnowledgeTracer, changed_step: int
) -> None:
    events = _events("held-out", 70)
    changed = list(events)
    changed[changed_step] = replace(
        changed[changed_step], correct=1 - changed[changed_step].correct
    )
    original_scores = tracer.predict(events)
    changed_scores = tracer.predict(changed)
    np.testing.assert_array_equal(
        changed_scores[: changed_step + 1], original_scores[: changed_step + 1]
    )
    assert abs(changed_scores[changed_step + 1] - original_scores[changed_step + 1]) > 1e-6


def test_prefix_predictions_match_full_history(tracer: DeepKnowledgeTracer) -> None:
    events = _events("held-out", 150)
    np.testing.assert_allclose(tracer.predict(events[:67]), tracer.predict(events)[:67], atol=1e-7)


def test_state_resets_for_each_learner_and_prediction_split(tracer: DeepKnowledgeTracer) -> None:
    before = _events("held-out-a", 70)
    after = _events("held-out-b", 37)
    expected = tracer.predict(after)
    np.testing.assert_allclose(tracer.predict(before + after)[len(before) :], expected, atol=1e-7)

    # Reusing a learner ID in a later call must still start the split with empty history.
    other_split = tuple(replace(event, learner_id=after[0].learner_id) for event in before)
    tracer.predict(other_split)
    np.testing.assert_array_equal(tracer.predict(after), expected)


def test_fitting_is_repeatable(tracer: DeepKnowledgeTracer, training: tuple[Event, ...]) -> None:
    events = _events("held-out", 74)
    same_seed = DeepKnowledgeTracer.fit(training, seed=31)
    np.testing.assert_array_equal(same_seed.predict(events), tracer.predict(events))


def test_unknown_and_missing_tags_keep_the_same_cohort(tracer: DeepKnowledgeTracer) -> None:
    a, b, c, d, e, f = _events("held-out", 6)
    events = (
        replace(a, skill_ids=("unseen-a",)),
        replace(b, skill_ids=("fractions", "algebra", "unseen-b")),
        c,
        d,
        replace(e, skill_ids=("unseen-c", "unseen-d")),
        f,
    )
    known_only = (
        replace(a, skill_ids=()),
        replace(b, skill_ids=("algebra", "fractions")),
        c,
        d,
        replace(e, skill_ids=()),
        f,
    )
    scores = tracer.predict(events)
    assert scores.shape == (len(events),)
    assert scores.dtype == np.float64
    assert np.all((0 <= scores) & (scores <= 1))
    np.testing.assert_array_equal(scores, tracer.predict(known_only))
    assert abs(scores[1] - tracer.predict((events[0], replace(b, skill_ids=())))[1]) > 1e-6


def test_empty_prediction_and_untagged_training() -> None:
    pytest.importorskip("torch")
    events = tuple(replace(event, skill_ids=()) for event in _events("train", 3))
    tracer = DeepKnowledgeTracer.fit(events, seed=10)
    assert tracer.predict(()).shape == (0,)
    assert np.isfinite(tracer.predict(events)).all()
    with pytest.raises(ValueError, match="at least one"):
        DeepKnowledgeTracer.fit((), seed=10)
