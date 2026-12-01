"""Event and learner-weighted metrics with paired learner-level uncertainty."""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score

from skillgraph.events import Event

FloatArray = NDArray[np.float64]
EPSILON = 1e-7
HISTORY_BINS = (("0", 0, 1), ("1-4", 1, 5), ("5-19", 5, 20), ("20+", 20, None))


def event_losses(labels: NDArray[np.int64], scores: FloatArray) -> FloatArray:
    if scores.shape != labels.shape or not np.all(
        np.isfinite(scores) & (scores >= 0) & (scores <= 1)
    ):
        raise ValueError("Expected one finite probability in [0, 1] for each event.")
    safe = np.clip(scores, EPSILON, 1 - EPSILON)
    return -np.where(labels == 1, np.log(safe), np.log1p(-safe))


def _mean_or_none(values: FloatArray) -> float | None:
    return float(np.mean(values)) if values.size else None


def _learner_indices(events: Sequence[Event]) -> list[list[int]]:
    groups = defaultdict(list)
    for index, event in enumerate(events):
        groups[event.learner_id].append(index)
    return list(groups.values())


def _mean_by_learner(values: FloatArray, groups: list[list[int]]) -> float:
    return float(np.mean([np.mean(values[group]) for group in groups]))


def summarize(events: Sequence[Event], scores: FloatArray, history: list[int]) -> dict:
    labels = np.array([event.correct for event in events], dtype=np.int64)
    sizes = np.array(history)
    losses = event_losses(labels, scores)
    brier = np.square(labels - scores)
    groups = _learner_indices(events)
    slices = []
    for label, left, right in HISTORY_BINS:
        mask = (sizes >= left) if right is None else (sizes >= left) & (sizes < right)
        slices.append(
            {"label": label, "events": int(mask.sum()), "log_loss": _mean_or_none(losses[mask])}
        )

    # Equal-width bins. A score of exactly 1 belongs to the final bin.
    indices = np.minimum((scores * 10).astype(int), 9)
    calibration = []
    calibration_gap = 0.0
    for index in range(10):
        mask = indices == index
        predicted = _mean_or_none(scores[mask])
        observed = _mean_or_none(labels[mask])
        count = int(mask.sum())
        if predicted is not None and observed is not None:
            calibration_gap += count * abs(predicted - observed)
        calibration.append(
            {
                "lower": index / 10,
                "upper": (index + 1) / 10,
                "events": count,
                "mean_prediction": predicted,
                "observed_rate": observed,
            }
        )
    return {
        "metrics": {
            "log_loss": float(losses.mean()),
            "brier": float(brier.mean()),
            "roc_auc": float(roc_auc_score(labels, scores))
            if np.unique(labels).size == 2
            else None,
            "learner_mean_log_loss": _mean_by_learner(losses, groups),
            "learner_mean_brier": _mean_by_learner(brier, groups),
            "ece": calibration_gap / len(events),
        },
        "calibration": calibration,
        "slices": slices,
    }


def paired_interval(
    events: Sequence[Event], scores: FloatArray, reference: FloatArray, seed: int
) -> dict | None:
    """Bootstrap the event-weighted log-loss difference over whole learner clusters."""
    groups = _learner_indices(events)
    if len(groups) < 2:
        return None
    labels = np.array([event.correct for event in events], dtype=np.int64)
    delta = event_losses(labels, scores) - event_losses(labels, reference)
    totals = np.array([delta[group].sum() for group in groups])
    sizes = np.array([len(group) for group in groups])

    # Bound memory independently of the number of bootstrap draws.
    rng = np.random.default_rng(seed)
    means = []
    draws = 1000
    block = max(1, min(100, 250_000 // len(groups)))
    for start in range(0, draws, block):
        sample = rng.integers(0, len(groups), size=(min(block, draws - start), len(groups)))
        means.extend(totals[sample].sum(axis=1) / sizes[sample].sum(axis=1))
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "reference": "item",
        "estimate": float(delta.mean()),
        "ci95": [float(low), float(high)],
        "draws": draws,
    }
