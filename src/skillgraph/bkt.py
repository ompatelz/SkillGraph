"""Shared-parameter Bayesian Knowledge Tracing with per-learner skill state."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from skillgraph.events import Event
from skillgraph.metrics import event_losses

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(slots=True)
class Batch:
    events: IntArray
    skill_rows: IntArray
    slots: IntArray
    counts: IntArray


def _plan(events: Sequence[Event], known: frozenset[str]) -> tuple[list[Batch], int]:
    """Batch equal history positions across learners so updates cannot interact."""
    steps = defaultdict(list)
    slot_by_key: dict[tuple[str, str], int] = {}
    positions: dict[str, int] = defaultdict(int)
    for index, event in enumerate(events):
        position = positions[event.learner_id]
        positions[event.learner_id] += 1
        # Unknown or missing tags are stateless. Each declared tag still has a vote.
        tag_slots = [
            slot_by_key.setdefault((event.learner_id, tag), len(slot_by_key))
            if tag in known
            else -1
            for tag in event.skill_ids
        ]
        steps[position].append((index, tag_slots))

    batches = []
    for step in steps.values():
        skill_rows, slots, counts = [], [], []
        for row, (_, tag_slots) in enumerate(step):
            counts.append(max(1, len(tag_slots)))
            for slot in tag_slots:
                if slot >= 0:
                    skill_rows.append(row)
                    slots.append(slot)
        batches.append(
            Batch(
                np.array([index for index, _ in step], dtype=np.int64),
                np.array(skill_rows, dtype=np.int64),
                np.array(slots, dtype=np.int64),
                np.array(counts, dtype=np.int64),
            )
        )
    return batches, len(slot_by_key)


def _replay(
    batches: list[Batch], size: int, labels: IntArray, parameters: FloatArray
) -> FloatArray:
    initial, learn, guess, slip = parameters
    baseline = guess + (1 - slip - guess) * initial
    state = np.full(size, initial)
    scores = np.empty(labels.size)
    for batch in batches:
        prior = state[batch.slots]
        probability = guess + (1 - slip - guess) * prior
        delta = np.bincount(
            batch.skill_rows, weights=probability - baseline, minlength=batch.events.size
        )
        scores[batch.events] = baseline + delta / batch.counts

        correct = labels[batch.events[batch.skill_rows]] == 1
        mastered = np.where(correct, 1 - slip, slip)
        evidence = np.where(correct, probability, 1 - probability)
        posterior = prior * mastered / evidence
        state[batch.slots] = posterior + (1 - posterior) * learn
    return scores


@dataclass(slots=True)
class BayesianKnowledgeTracer:
    parameters: FloatArray
    known: frozenset[str]

    @classmethod
    def fit(cls, events: Sequence[Event]) -> "BayesianKnowledgeTracer":
        known = frozenset(tag for event in events for tag in event.skill_ids)
        batches, size = _plan(events, known)
        labels = np.array([event.correct for event in events], dtype=np.int64)
        initial = np.array([0.25, 0.1, 0.2, 0.15])
        if not known:
            prevalence = (labels.sum() + 1) / (labels.size + 2)
            initial[2] = initial[3] = min(0.1, prevalence / 2, (1 - prevalence) / 2)
            initial[0] = (prevalence - initial[2]) / (1 - initial[2] - initial[3])
            return cls(initial, known)

        def loss(params: FloatArray) -> float:
            scores = _replay(batches, size, labels, params)
            return float(
                event_losses(labels, scores).mean() + 0.001 * np.square(params - initial).sum()
            )

        fitted = minimize(
            loss,
            initial,
            method="L-BFGS-B",
            bounds=[(0.01, 0.99), (0.001, 0.5), (0.01, 0.49), (0.01, 0.49)],
            options={"maxiter": 35},
        )
        # A capped run can return a usable iterate without meeting the tolerance.
        if not np.isfinite(fitted.fun) or fitted.fun > loss(initial):
            raise RuntimeError("BKT fitting failed to improve the initial training objective.")
        return cls(fitted.x, known)

    def predict(self, events: Sequence[Event]) -> FloatArray:
        batches, size = _plan(events, self.known)
        labels = np.array([event.correct for event in events], dtype=np.int64)
        return _replay(batches, size, labels, self.parameters)
