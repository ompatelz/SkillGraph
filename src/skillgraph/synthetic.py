"""Repeatable algebra exercise logs with simulated skill and item effects."""

import math
from random import Random

from skillgraph.events import Event

ITEMS = (
    ("add-integers", ("integers",), 0.9),
    ("subtract-integers", ("integers",), 0.4),
    ("simplify-fractions", ("fractions",), 0.3),
    ("add-fractions", ("fractions",), -0.6),
    ("combine-like-terms", ("expressions",), 0.5),
    ("distribute-a-factor", ("expressions",), -0.2),
    ("solve-one-step-equations", ("equations",), 0.1),
    ("solve-two-step-equations", ("equations", "expressions"), -0.6),
    ("solve-fraction-equations", ("equations", "fractions"), -1.1),
    ("check-a-solution", (), 0.0),
)


def generate_events(seed: int, *, learners: int = 240) -> tuple[Event, ...]:
    """Generate response histories with varied starting abilities and practice lengths."""
    rng = Random(seed)
    events = []
    for learner_index in range(learners):
        learner_id = f"sim-{learner_index:04d}"
        ability = rng.gauss(0, 0.65)
        skills = {
            name: rng.gauss(0, 0.8)
            for name in ("integers", "fractions", "expressions", "equations")
        }
        pace = rng.uniform(0.04, 0.14)
        for order in range(rng.randint(16, 32)):
            item, tags, ease = ITEMS[order] if order < len(ITEMS) else rng.choice(ITEMS)
            skill_effect = sum(skills[tag] for tag in tags) / max(len(tags), 1)
            probability = 1 / (1 + math.exp(-(ability + skill_effect + ease)))
            correct = int(rng.random() < probability)
            events.append(
                Event(
                    learner_id=learner_id,
                    event_id=f"{learner_id}-{order:02d}",
                    item_id=item,
                    skill_ids=tuple(sorted(tags)),
                    order=order,
                    correct=correct,
                )
            )
            for tag in tags:
                skills[tag] += pace
    return tuple(events)
