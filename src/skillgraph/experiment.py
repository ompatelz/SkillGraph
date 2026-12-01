"""Coordinate split, fit and evaluation for one versioned experiment."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from hashlib import sha256
from itertools import groupby

from skillgraph.baselines import Baselines
from skillgraph.bkt import BayesianKnowledgeTracer
from skillgraph.calibration import SigmoidCalibrator, calibration_subset
from skillgraph.events import Event
from skillgraph.metrics import paired_interval, summarize
from skillgraph.splits import split_by_learner
from skillgraph.synthetic import ITEM_DETAILS

MODEL_LABELS = {
    "global": "Global prior",
    "item": "Item prior",
    "history": "History logistic",
    "bkt": "Bayesian knowledge tracing",
    "dkt": "Deep knowledge tracing",
}


def evaluate(
    events: Sequence[Event],
    *,
    seed: int,
    synthetic: bool,
    cohort: str,
    recurrent: bool = False,
    calibrate: bool = False,
) -> dict:
    if calibrate and cohort != "test":
        raise ValueError("Calibration requires a separate test cohort.")
    splits = split_by_learner(events, seed=seed)
    train, held_out = splits["train"], splits[cohort]
    counts = {
        split: {
            "learners": len({event.learner_id for event in partition}),
            "events": len(partition),
        }
        for split, partition in splits.items()
    }
    split_hash = sha256()
    for split, partition in splits.items():
        split_hash.update(f"{split}\n".encode())
        for event in partition:
            split_hash.update(event.event_id.encode())
            split_hash.update(b"\0")

    baselines = Baselines.fit(train)
    bkt = BayesianKnowledgeTracer.fit(train)
    dkt = None
    if recurrent:
        from skillgraph.dkt import DeepKnowledgeTracer

        dkt = DeepKnowledgeTracer.fit(train, seed=seed)

    calibration_data = None
    calibrators = {}
    if calibrate:
        reserved = calibration_subset(splits["validation"], seed)
        labels = [event.correct for event in reserved]
        calibration_data = {
            "method": "L2 sigmoid on raw logits",
            "learners": len({event.learner_id for event in reserved}),
            "events": len(reserved),
            "available": len(set(labels)) == 2,
        }
        if calibration_data["available"]:
            raw, _ = baselines.predict(reserved)
            raw["bkt"] = bkt.predict(reserved)
            if dkt is not None:
                raw["dkt"] = dkt.predict(reserved)
            calibrators = {
                key: SigmoidCalibrator.fit(probabilities, labels)
                for key, probabilities in raw.items()
            }

    scores, history = baselines.predict(held_out)
    scores["bkt"] = bkt.predict(held_out)
    if dkt is not None:
        scores["dkt"] = dkt.predict(held_out)

    models = []
    training_items = Counter(event.item_id for event in train)
    training_skills = frozenset(skill for event in train for skill in event.skill_ids)
    for key, predictions in scores.items():
        model = summarize(held_out, predictions, history)
        model.update(id=key, label=MODEL_LABELS[key])
        if key != "item":
            model["delta_vs_item"] = paired_interval(held_out, predictions, scores["item"], seed)
        mapping = calibrators.get(key)
        if mapping is not None:
            model["sigmoid_calibration"] = {
                **asdict(mapping),
                **summarize(held_out, mapping.predict(predictions), history),
            }
        models.append(model)

    replay = []
    if synthetic:
        # Reveal a prefix of a held-out sequence without publishing learner or event IDs.
        _, first_sequence = next(groupby(held_out, key=lambda event: event.learner_id))
        for index, event in enumerate(first_sequence):
            if index == 16:
                break
            replay.append(
                {
                    "item_id": event.item_id,
                    **ITEM_DETAILS.get(event.item_id, {}),
                    "skill_ids": list(event.skill_ids),
                    "correct": event.correct,
                    "probabilities": {key: float(values[index]) for key, values in scores.items()},
                }
            )

    return {
        "schema_version": 1,
        "dataset": "synthetic" if synthetic else "local-csv",
        "seed": seed,
        "cohort": cohort,
        "split_sha256": split_hash.hexdigest(),
        "counts": counts,
        "cohort_summary": {
            "prevalence": sum(event.correct for event in held_out) / len(held_out),
            "unseen_items": sum(event.item_id not in training_items for event in held_out),
            "rare_items": sum(0 < training_items[event.item_id] < 10 for event in held_out),
            "unseen_skill_events": sum(
                any(tag not in training_skills for tag in event.skill_ids) for event in held_out
            ),
            "no_skill_events": sum(not event.skill_ids for event in held_out),
        },
        "models": models,
        "calibration_fit": calibration_data,
        "replay": replay,
    }
