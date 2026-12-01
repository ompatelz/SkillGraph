"""Fit a probability recalibration map on a reserved group of validation learners."""

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from skillgraph.events import Event
from skillgraph.metrics import EPSILON, FloatArray


def calibration_subset(events: Sequence[Event], seed: int) -> tuple[Event, ...]:
    """Select the first third of validation learners by a stable salted ordering."""
    learners = {event.learner_id for event in events}
    ordered = sorted(
        learners,
        key=lambda learner: (
            sha256(f"skillgraph-v1:validation:{seed}:{learner}".encode()).digest(),
            learner,
        ),
    )
    reserved = set(ordered[: len(ordered) // 3])
    return tuple(event for event in events if event.learner_id in reserved)


def _logits(scores: FloatArray) -> FloatArray:
    safe = np.clip(scores, EPSILON, 1 - EPSILON)
    return np.log(safe) - np.log1p(-safe)


@dataclass(frozen=True, slots=True)
class SigmoidCalibrator:
    intercept: float
    slope: float

    @classmethod
    def fit(cls, scores: FloatArray, labels: list[int]) -> "SigmoidCalibrator | None":
        if len(set(labels)) < 2:
            return None
        model = LogisticRegression(C=1.0)
        model.fit(_logits(scores).reshape(-1, 1), labels)
        return cls(float(model.intercept_[0]), float(model.coef_[0, 0]))

    def predict(self, scores: FloatArray) -> FloatArray:
        return expit(self.intercept + self.slope * _logits(scores))
