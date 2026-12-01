"""Train-only response priors and causal logistic history features."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from skillgraph.events import Event

Feature = dict[str, float]


def history_features(events: Sequence[Event]) -> tuple[list[Feature], list[int]]:
    """Use one row per event and apply its label only after emitting that row."""
    rows = []
    history_sizes = []
    previous_learner = None
    attempts = successes = 0
    skill_attempts: Counter[str] = Counter()
    skill_successes: Counter[str] = Counter()
    for event in events:
        if event.learner_id != previous_learner:
            previous_learner = event.learner_id
            attempts = successes = 0
            skill_attempts.clear()
            skill_successes.clear()

        history_sizes.append(attempts)
        rows.append(
            {
                f"item={event.item_id}": 1.0,
                "learner_prior_correct": np.log1p(successes),
                "learner_prior_incorrect": np.log1p(attempts - successes),
                "skill_prior_correct": _mean_log_counts(event.skill_ids, skill_successes),
                "skill_prior_incorrect": _mean_log_counts(
                    event.skill_ids, skill_attempts, skill_successes
                ),
            }
        )
        attempts += 1
        successes += event.correct
        for skill in event.skill_ids:
            skill_attempts[skill] += 1
            skill_successes[skill] += event.correct
    return rows, history_sizes


def _mean_log_counts(
    tags: tuple[str, ...], counts: Counter[str], subtract: Counter[str] | None = None
) -> float:
    if not tags:
        return 0.0
    return float(
        sum(np.log1p(counts[tag] - (subtract[tag] if subtract is not None else 0)) for tag in tags)
        / len(tags)
    )


@dataclass(slots=True)
class Baselines:
    prevalence: float
    item_rates: dict[str, float]
    vocabulary: DictVectorizer
    logistic: ClassifierMixin

    @classmethod
    def fit(cls, events: Sequence[Event]) -> "Baselines":
        if not events:
            raise ValueError("Training needs at least one event.")
        rows, _ = history_features(events)
        labels = [event.correct for event in events]
        counts = Counter(event.item_id for event in events)
        correct: Counter[str] = Counter()
        for event in events:
            correct[event.item_id] += event.correct

        # A weak Beta(1, 1) prior ensures valid probabilities on one-class cohorts.
        prevalence = (sum(labels) + 1) / (len(labels) + 2)
        item_rates = {
            item: (correct[item] + 20 * prevalence) / (count + 20) for item, count in counts.items()
        }
        vocabulary = DictVectorizer(sparse=True)
        matrix = vocabulary.fit_transform(rows)
        logistic = (
            LogisticRegression(C=1.0, max_iter=1000) if len(set(labels)) == 2 else DummyClassifier()
        )
        logistic.fit(matrix, labels)
        return cls(prevalence, item_rates, vocabulary, logistic)

    def predict(self, events: Sequence[Event]) -> tuple[dict[str, NDArray[np.float64]], list[int]]:
        rows, history_sizes = history_features(events)
        global_scores = np.full(len(events), self.prevalence)
        item_scores = np.array(
            [self.item_rates.get(event.item_id, self.prevalence) for event in events]
        )
        if len(self.logistic.classes_) == 1:
            history_scores = global_scores.copy()
        else:
            history_scores = self.logistic.predict_proba(self.vocabulary.transform(rows))[:, 1]
        return {
            "global": global_scores,
            "item": item_scores,
            "history": history_scores,
        }, history_sizes
