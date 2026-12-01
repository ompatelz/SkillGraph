"""Adapter for the corrected, collapsed 2009–2010 ASSISTments Skill Builder CSV."""

import csv
from dataclasses import replace
from pathlib import Path

from skillgraph.events import Event

# Corrected release: https://drive.google.com/file/d/1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE/view
# Column guide: https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data
_COLUMNS = ("original", "order_id", "user_id", "problem_id", "skill_id", "correct")


def read_assistments(path: Path) -> tuple[tuple[Event, ...], dict[str, int]]:
    """Read original problems and return canonical events plus aggregate counts.

    The source decodes as Windows-1252. Only original=1 (main problem) rows are
    eligible. Drop original=0 scaffolding rows before validating event fields
    or comparing occurrences of an order ID. The six named columns are the
    entire input projection. Correctness is the target, and blank or NA skill
    tokens contribute no skill. Underscores separate skills in the corrected
    release. Preserve the first occurrence of each skill when combining rows.

    The chronological order_id identifies the original problem log and sets
    within-learner order. Multiple eligible rows for one order ID must agree on
    learner, item, and label. Different order IDs can repeat a learner-item
    pair. The returned audit counts input rows and distinct output events.
    """
    by_order: dict[int, Event] = {}
    source_rows = scaffold_rows = 0

    with path.open(encoding="cp1252", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            if len(set(header)) != len(header) or not set(_COLUMNS).issubset(header):
                raise ValueError(f"CSV header must include unique columns: {', '.join(_COLUMNS)}")
            indexes = tuple(header.index(column) for column in _COLUMNS)

            for row in reader:
                if not row:
                    continue
                source_rows += 1
                line = reader.line_num
                if len(row) != len(header):
                    raise ValueError(f"Line {line}: expected {len(header)} columns")

                original, order_id, learner_id, item_id, skill_id, correct = (
                    row[index].strip() for index in indexes
                )
                if original == "0":
                    scaffold_rows += 1
                    continue
                if original != "1":
                    raise ValueError(f"Line {line}: original must be 0 or 1")
                if not learner_id or not item_id:
                    raise ValueError(f"Line {line}: user_id and problem_id must be nonempty")
                if correct not in ("0", "1"):
                    raise ValueError(f"Line {line}: correct must be 0 or 1")
                if not order_id.isascii() or not order_id.isdecimal():
                    raise ValueError(f"Line {line}: order_id must be a decimal integer")
                try:
                    order = int(order_id)
                except ValueError:
                    raise ValueError(f"Line {line}: order_id is out of range") from None

                skill_ids = tuple(
                    dict.fromkeys(skill for skill in skill_id.split("_") if skill not in ("", "NA"))
                )
                label = int(correct)
                previous = by_order.get(order)
                if previous is None:
                    by_order[order] = Event(
                        learner_id=learner_id,
                        event_id=str(order),
                        item_id=item_id,
                        skill_ids=skill_ids,
                        order=order,
                        correct=label,
                    )
                    continue
                if (previous.learner_id, previous.item_id, previous.correct) != (
                    learner_id,
                    item_id,
                    label,
                ):
                    raise ValueError(
                        f"Line {line}: contradictory eligible rows for the same order_id"
                    )
                merged_skills = tuple(dict.fromkeys((*previous.skill_ids, *skill_ids)))
                by_order[order] = replace(previous, skill_ids=merged_skills)
        except (csv.Error, UnicodeError):
            raise ValueError(f"Invalid Windows-1252 CSV near line {reader.line_num or 1}") from None

    events = tuple(sorted(by_order.values(), key=lambda event: (event.learner_id, event.order)))
    eligible_rows = source_rows - scaffold_rows
    correct_events = sum(event.correct for event in events)
    audit = {
        "source_rows": source_rows,
        "scaffold_rows": scaffold_rows,
        "eligible_rows": eligible_rows,
        "duplicate_rows": eligible_rows - len(events),
        "events": len(events),
        "learners": len({event.learner_id for event in events}),
        "items": len({event.item_id for event in events}),
        "skills": len({skill for event in events for skill in event.skill_ids}),
        "skillless_events": sum(not event.skill_ids for event in events),
        "multi_skill_events": sum(len(event.skill_ids) > 1 for event in events),
        "correct_events": correct_events,
        "incorrect_events": len(events) - correct_events,
    }
    return events, audit
