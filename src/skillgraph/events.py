"""Read canonical learner events from a CSV with one skill per row."""

import csv
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

_COLUMNS = ("learner_id", "event_id", "item_id", "skill_id", "order", "correct")


@dataclass(frozen=True, slots=True, kw_only=True)
class Event:
    """One labeled attempt with zero or more skill IDs."""

    learner_id: str
    event_id: str
    item_id: str
    skill_ids: tuple[str, ...]
    order: int
    correct: int


def read_events(path: Path) -> tuple[Event, ...]:
    """Group rows by event ID and return events in learner and attempt order.

    Skills retain their first occurrence within an event. An empty skill cell
    contributes no skill. Rows with the same event ID must agree on all other
    fields, and each learner must have a unique order value for every event.
    """
    events: dict[str, Event] = {}
    skills: dict[str, dict[str, None]] = defaultdict(dict)

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            if sorted(header) != sorted(_COLUMNS):
                raise ValueError(
                    f"CSV header must contain exactly these columns: {', '.join(_COLUMNS)}"
                )

            for values in reader:
                if not values:
                    continue
                line = reader.line_num
                if len(values) != len(_COLUMNS):
                    raise ValueError(f"Line {line}: expected {len(_COLUMNS)} columns")

                row = dict(zip(header, values, strict=True))
                for column in ("learner_id", "event_id", "item_id"):
                    if not row[column].strip():
                        raise ValueError(f"Line {line}: {column} must not be blank")

                try:
                    order = int(row["order"])
                except ValueError as exc:
                    raise ValueError(f"Line {line}: order must be an integer") from exc

                if row["correct"] not in ("0", "1"):
                    raise ValueError(f"Line {line}: correct must be 0 or 1")

                event = Event(
                    learner_id=row["learner_id"],
                    event_id=row["event_id"],
                    item_id=row["item_id"],
                    skill_ids=(),
                    order=order,
                    correct=int(row["correct"]),
                )
                if events.setdefault(event.event_id, event) != event:
                    raise ValueError(
                        f"Line {line}: contradictory rows for event_id {event.event_id!r}"
                    )

                if row["skill_id"]:
                    skills[event.event_id][row["skill_id"]] = None
        except csv.Error as exc:
            raise ValueError(f"Line {reader.line_num or 1}: invalid CSV: {exc}") from exc

    ordered = sorted(events.values(), key=lambda event: (event.learner_id, event.order))
    for previous, current in pairwise(ordered):
        if current.learner_id == previous.learner_id and current.order == previous.order:
            raise ValueError(
                f"Ambiguous order {current.order} for learner_id {current.learner_id!r}: "
                f"event_ids {previous.event_id!r} and {current.event_id!r}"
            )

    return tuple(
        replace(event, skill_ids=tuple(skills.get(event.event_id, ()))) for event in ordered
    )
