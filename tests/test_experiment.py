"""Regression checks for the prediction contract and published aggregates."""

from dataclasses import replace
from math import log
from pathlib import Path
from subprocess import run

import numpy as np
import pytest

from skillgraph.baselines import Baselines, history_features
from skillgraph.bkt import BayesianKnowledgeTracer
from skillgraph.events import Event
from skillgraph.experiment import evaluate
from skillgraph.metrics import paired_interval, summarize
from skillgraph.synthetic import generate_events


def _event(order: int, correct: int, learner: str = "a", item: str = "item") -> Event:
    return Event(
        learner_id=learner,
        event_id=f"{learner}-{order}",
        item_id=item,
        skill_ids=("addition",),
        order=order,
        correct=correct,
    )


def test_pre_target_features_and_learner_reset() -> None:
    events = [_event(0, 1), _event(1, 0), _event(2, 0), _event(0, 0, "b")]
    rows, sizes = history_features(events)
    assert sizes == [0, 1, 2, 0]
    assert rows[0] == rows[3]
    assert rows[1]["skill_prior_correct"] == pytest.approx(log(2))
    assert rows[1]["skill_prior_incorrect"] == 0
    assert rows[2]["learner_prior_incorrect"] == pytest.approx(log(2))


def test_current_and_future_responses_cannot_change_current_prediction() -> None:
    train = generate_events(23, learners=12)
    candidate = [_event(0, 1), _event(1, 0), _event(2, 0), _event(0, 0, "b")]
    candidate = [replace(event, skill_ids=("integers",)) for event in candidate]
    changed = [candidate[0], *(replace(e, correct=1 - e.correct) for e in candidate[1:])]
    baselines = Baselines.fit(train)
    before, _ = baselines.predict(candidate)
    after, _ = baselines.predict(changed)
    for name in before:
        np.testing.assert_allclose(before[name][:2], after[name][:2])
        assert before[name][0] == pytest.approx(before[name][3])
    assert before["history"][2] != pytest.approx(after["history"][2])

    bkt = BayesianKnowledgeTracer.fit(train)
    scores = bkt.predict(candidate)
    np.testing.assert_allclose(scores[:2], bkt.predict(changed)[:2])
    assert scores[0] == pytest.approx(scores[3])
    assert scores[2] != pytest.approx(bkt.predict(changed)[2])


def test_no_seen_classes_or_items_has_a_finite_fallback() -> None:
    model = Baselines.fit([_event(0, 1)])
    scores, _ = model.predict([_event(0, 0, item="unknown")])
    assert all(values.tolist() == [pytest.approx(2 / 3)] for values in scores.values())


def test_calculation_and_single_class_auc() -> None:
    events = [_event(0, 1), _event(1, 1)]
    report = summarize(events, np.array([0.5, 1]), [0, 1])
    assert report["metrics"]["brier"] == pytest.approx(0.125)
    assert report["metrics"]["log_loss"] == pytest.approx(log(2) / 2, abs=1e-7)
    assert report["metrics"]["roc_auc"] is None
    assert report["slices"][3] == {"label": "20+", "events": 0, "log_loss": None}
    assert report["calibration"][9]["events"] == 1


def test_paired_bootstrap_keeps_learner_events_together() -> None:
    events = [_event(0, 1), _event(1, 0), _event(0, 1, "b")]
    scores = np.array([0.9, 0.9, 0.6])
    baseline = np.array([0.5, 0.5, 0.5])
    interval = paired_interval(events, scores, baseline, 42)
    assert interval is not None
    assert interval["ci95"] == pytest.approx([log(0.5 / 0.6), log(0.5 / 0.3)])


def test_public_replay_and_private_aggregate_are_distinct() -> None:
    events = generate_events(42, learners=12)
    public = evaluate(events, seed=42, synthetic=True, cohort="test")
    private = evaluate(events, seed=42, synthetic=False, cohort="test")
    assert public["models"] == private["models"]
    assert public["counts"] == private["counts"]
    assert all("learner_id" not in step for step in public["replay"])
    assert len(public["replay"]) == 16
    assert private["replay"] == []
    for model in public["models"]:
        assert sum(part["events"] for part in model["slices"]) == public["counts"]["test"]["events"]


def test_cli_refuses_to_overwrite_source(tmp_path: Path) -> None:
    import sys

    csv = tmp_path / "data.csv"
    csv.write_text("example", encoding="utf-8")
    result = run(
        [sys.executable, "-m", "skillgraph.cli", "evaluate", str(csv), "--output", str(csv)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "different files" in result.stderr
    assert csv.read_text(encoding="utf-8") == "example"
