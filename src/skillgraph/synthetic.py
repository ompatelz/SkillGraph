"""Repeatable algebra exercise logs with simulated skill and item effects."""

import math
from random import Random

from skillgraph.events import Event

ITEMS = (
    ("add-integers", "Add integers", "\u22127 + 12", ("integers",), 0.9),
    ("subtract-integers", "Subtract integers", "5 \u2212 (\u22123)", ("integers",), 0.4),
    ("simplify-fractions", "Simplify fractions", "Simplify 18/24", ("fractions",), 0.3),
    ("add-fractions", "Add fractions", "1/4 + 2/3", ("fractions",), -0.6),
    ("combine-like-terms", "Combine like terms", "3x + 7 \u2212 x", ("expressions",), 0.5),
    ("distribute-a-factor", "Distribute a factor", "Expand 4(2x \u2212 3)", ("expressions",), -0.2),
    ("solve-one-step-equations", "Solve one-step equations", "x \u2212 5 = 9", ("equations",), 0.1),
    (
        "solve-two-step-equations",
        "Solve two-step equations",
        "3x + 4 = 19",
        ("equations", "expressions"),
        -0.6,
    ),
    (
        "solve-fraction-equations",
        "Solve fraction equations",
        "x/3 + 1/2 = 5/2",
        ("equations", "fractions"),
        -1.1,
    ),
    ("check-a-solution", "Check a solution", "Does x = 4 satisfy 2x + 1 = 9?", (), 0.0),
)

ITEM_DETAILS = {
    item: {"item_label": label, "prompt": prompt} for item, label, prompt, _, _ in ITEMS
}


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
            item, _, _, tags, ease = ITEMS[order] if order < len(ITEMS) else rng.choice(ITEMS)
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
