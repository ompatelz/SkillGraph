"""Checks for held-out calibration and label isolation."""

from dataclasses import replace

import numpy as np
import pytest

from skillgraph.calibration import SigmoidCalibrator, calibration_subset
from skillgraph.experiment import evaluate
from skillgraph.splits import split_by_learner
from skillgraph.synthetic import generate_events


def test_reservation_uses_whole_validation_learners() -> None:
    events = generate_events(42, learners=60)
    partitions = split_by_learner(events, seed=42)
    validation = partitions["validation"]
    reserved = calibration_subset(validation, 42)
    learners = {event.learner_id for event in reserved}
    assert len(learners) == len({event.learner_id for event in validation}) // 3
    assert reserved == tuple(event for event in validation if event.learner_id in learners)
    assert {event.learner_id for event in calibration_subset(validation[::-1], 42)} == learners
    assert not learners.intersection(event.learner_id for event in partitions["test"])


def test_calibration_can_correct_biased_probabilities_and_handles_single_class() -> None:
    scores = np.array([0.1] * 100)
    labels = [0, 1] * 50
    mapping = SigmoidCalibrator.fit(scores, labels)
    assert mapping is not None
    assert mapping.predict(np.array([0.1])).item() == pytest.approx(0.5)
    assert SigmoidCalibrator.fit(scores, [0] * len(labels)) is None


def test_held_out_responses_do_not_fit_the_sigmoid() -> None:
    events = generate_events(42, learners=60)
    test_learners = {event.learner_id for event in split_by_learner(events, seed=42)["test"]}
    changed = tuple(
        replace(event, correct=1 - event.correct) if event.learner_id in test_learners else event
        for event in events
    )
    kwargs = dict(seed=42, synthetic=True, cohort="test", calibrate=True)
    before, after = evaluate(events, **kwargs), evaluate(changed, **kwargs)
    assert before["calibration_fit"] == after["calibration_fit"]
    assert before["calibration_fit"]["available"] is True
    for original, perturbed in zip(before["models"], after["models"], strict=True):
        for key in ("intercept", "slope"):
            assert original["sigmoid_calibration"][key] == perturbed["sigmoid_calibration"][key]
        assert original["sigmoid_calibration"]["metrics"]["log_loss"] != pytest.approx(
            perturbed["sigmoid_calibration"]["metrics"]["log_loss"]
        )


def test_cannot_score_a_calibrator_on_its_own_cohort() -> None:
    events = generate_events(42, learners=5)
    with pytest.raises(ValueError, match="separate test cohort"):
        evaluate(events, seed=42, synthetic=True, cohort="validation", calibrate=True)
