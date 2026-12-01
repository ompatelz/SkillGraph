"""Inspect local EdNet KT1 and Contents archives and write aggregate JSON."""

import argparse
import csv
import hashlib
import heapq
import io
import json
import re
import tempfile
import zlib
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

INTERACTION_COLUMNS = {"timestamp", "solving_id", "question_id", "user_answer", "elapsed_time"}
QUESTION_COLUMNS = {"question_id", "bundle_id", "correct_answer", "tags"}
ANSWERS = {"a", "b", "c", "d"}
LEARNER_CSV = re.compile(r"u[0-9]+\.csv")
QUESTION_ID = re.compile(r"q[0-9]+")
BUNDLE_ID = re.compile(r"b[0-9]+")
PREFIX_BYTES = 262_144
PREFIX_SHA256 = "be7e18383752c59d3722d0ce42fc19f735209d6b1b62e0ed52d11ac4d25dfd47"
CONTENTS_SHA256 = "aa910a0436d9dbac0ba232f55e27b37ad8d39da285fcf15f1c1eb5d064be98e7"
MAX_UNIX_MILLISECONDS = 253_402_300_799_999  # End of year 9999 UTC.
ARCHIVE_READ_ERRORS = (BadZipFile, RuntimeError, NotImplementedError, EOFError, zlib.error)


class AuditError(Exception):
    """A data or configuration error whose message is safe to print."""


@contextmanager
def _csv_rows(archive, member, required_columns):
    with archive.open(member) as stream:
        with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
            reader = csv.DictReader(text, strict=True)
            header = reader.fieldnames or []
            if len(set(header)) != len(header) or not required_columns <= set(header):
                raise AuditError("Required CSV header fields are missing or duplicated.")
            yield reader


def _valid_width(row):
    return None not in row and all(value is not None for value in row.values())


def _ascii_integer(value):
    return value.isascii() and value.isdecimal()


def _positive_int(value):
    if _ascii_integer(value) and len(value) <= 19:
        number = int(value)
        if number > 0:
            return number
    return None


def _inspect_questions(archive):
    counts = Counter(
        rows=0,
        malformed_rows=0,
        invalid_question_ids=0,
        duplicate_question_ids=0,
        duplicate_question_id_rows=0,
        invalid_bundle_ids=0,
        invalid_answer_keys=0,
        rows_without_tags=0,
        rows_with_multiple_tags=0,
        rows_with_repeated_tags=0,
        rows_with_unexpected_tag_tokens=0,
    )
    questions = {}
    duplicates = set()
    all_tags = set()
    try:
        with _csv_rows(archive, "contents/questions.csv", QUESTION_COLUMNS) as rows:
            for row in rows:
                counts["rows"] += 1
                if not _valid_width(row):
                    counts["malformed_rows"] += 1
                question, bundle = row["question_id"], row["bundle_id"]
                bundle_valid = BUNDLE_ID.fullmatch(bundle or "") is not None
                answer_valid = row["correct_answer"] in ANSWERS
                counts["invalid_bundle_ids"] += not bundle_valid
                counts["invalid_answer_keys"] += not answer_valid
                tokens = row["tags"].split(";") if row["tags"] else []
                valid = [token for token in tokens if _ascii_integer(token)]
                tags = frozenset(valid)
                all_tags.update(tags)
                counts["rows_without_tags"] += not tags
                counts["rows_with_multiple_tags"] += len(tags) > 1
                counts["rows_with_repeated_tags"] += len(valid) != len(tags)
                counts["rows_with_unexpected_tag_tokens"] += len(valid) + tokens.count("-1") != len(
                    tokens
                )
                if not QUESTION_ID.fullmatch(question or ""):
                    counts["invalid_question_ids"] += 1
                    continue
                if question in questions:
                    counts["duplicate_question_id_rows"] += 1
                    duplicates.add(question)
                questions[question] = (
                    bundle,
                    _valid_width(row) and bundle_valid,
                    answer_valid,
                    tags,
                )
    except (KeyError, UnicodeError, csv.Error, *ARCHIVE_READ_ERRORS):
        raise AuditError(
            "The Contents questions CSV is absent, unreadable, or malformed."
        ) from None
    counts["duplicate_question_ids"] = len(duplicates)
    counts["distinct_tags"] = len(all_tags)
    return questions, duplicates, counts


def _subset_rank(learner):
    return hashlib.sha256(f"skillgraph-v1:subset:42:{learner}".encode()).digest(), learner


def _select_members(archive, limit, exclusions, prefix_verified):
    members = {}
    duplicate_learners = set()
    excluded_offsets = set()
    prefix_members = []
    counts = Counter(learner_csv_members=0, other_csv_members=0, duplicate_learner_ids=0)
    # The earliest CSVs are determined by local header order, independent of
    # the ordering of entries in the ZIP central directory.
    if exclusions is None and not prefix_verified:
        raise AuditError(
            "KT1 prefix was unverified. Supply the inspected archive members with --exclude-member."
        )
    if prefix_verified:
        prefix_members = heapq.nsmallest(
            3,
            (info for info in archive.infolist() if info.filename.endswith(".csv")),
            key=lambda info: info.header_offset,
        )
        if len(prefix_members) != 3 or any(
            info.header_offset >= PREFIX_BYTES for info in prefix_members
        ):
            raise AuditError(
                "Could not verify the three inspected CSV members in the release prefix."
            )
        if exclusions is not None and exclusions != {info.filename for info in prefix_members}:
            raise AuditError("Explicit exclusions must match the three verified inspected members.")
        excluded_offsets = {info.header_offset for info in prefix_members}

    found_exclusions = set()
    excluded_learners = set()
    for info in archive.infolist():
        member_path = PurePosixPath(info.filename)
        if info.is_dir() or member_path.suffix != ".csv":
            continue
        if (
            not LEARNER_CSV.fullmatch(member_path.name)
            or member_path.is_absolute()
            or ".." in member_path.parts
            or "\\" in info.filename
        ):
            counts["other_csv_members"] += 1
            continue
        counts["learner_csv_members"] += 1
        learner = member_path.stem
        if learner in members:
            duplicate_learners.add(learner)
        members[learner] = info
        if info.header_offset in excluded_offsets or (
            exclusions is not None and info.filename in exclusions
        ):
            found_exclusions.add(info.filename)
            excluded_learners.add(learner)

    if exclusions is not None and found_exclusions != exclusions:
        raise AuditError("An explicit exclusion did not match a valid learner CSV member.")
    if prefix_members and len(excluded_learners) != 3:
        raise AuditError(
            "The three inspected prefix members do not identify three distinct learners."
        )
    counts["duplicate_learner_ids"] = len(duplicate_learners)
    counts["excluded_inspected_learners"] = len(excluded_learners)
    pool = members.keys() - duplicate_learners - excluded_learners
    counts["available_learners"] = len(pool)
    selected = heapq.nsmallest(limit, pool, key=_subset_rank)
    counts["selected_learners"] = len(selected)
    if not selected:
        raise AuditError("The archive contains no usable learner members after exclusions.")
    return (members[learner] for learner in selected), counts


def _inspect_spans(spans, counts):
    last_start = last_episode = last_end = None
    for start, end, episode in sorted(
        (start, end, episode) for episode, (start, end) in spans.items()
    ):
        if last_start is not None and start > last_start:
            counts["episode_id_decreases_in_span_order"] += episode < last_episode
        if last_end is None or start > last_end:
            counts["timestamp_groups"] += 1
            last_end = end
        else:
            counts["touching_episode_spans"] += start == last_end
            counts["overlapping_episode_spans"] += start < last_end
            last_end = max(last_end, end)
        last_start, last_episode = start, episode


def _inspect_learner(archive, member, questions, duplicates):
    counts = Counter()
    seen_times = {}
    tied_cross_episode_times = set()
    episode_bundles = defaultdict(set)
    spans = {}
    bundle_questions = Counter()
    valid_keys = set()
    last_time = last_episode = None
    with _csv_rows(archive, member, INTERACTION_COLUMNS) as rows:
        for row in rows:
            counts["rows"] += 1
            valid_width = _valid_width(row)
            counts["malformed_rows"] += not valid_width
            timestamp = _positive_int(row["timestamp"] or "")
            if timestamp is not None and timestamp > MAX_UNIX_MILLISECONDS:
                timestamp = None
            episode = _positive_int(row["solving_id"] or "")
            elapsed = row["elapsed_time"] or ""
            question = row["question_id"]
            counts["invalid_elapsed_time_rows"] += not _ascii_integer(elapsed)
            counts["invalid_timestamps"] += timestamp is None
            counts["invalid_episode_ids"] += episode is None
            if timestamp is not None and episode is not None:
                counts["timestamp_decreases_in_file_order"] += (
                    last_time is not None and timestamp < last_time
                )
                counts["episode_id_decreases_in_file_order"] += (
                    last_episode is not None and episode < last_episode
                )
                counts["repeated_timestamp_rows"] += timestamp in seen_times
                if seen_times.setdefault(timestamp, episode) != episode:
                    tied_cross_episode_times.add(timestamp)
                start, end = spans.get(episode, (timestamp, timestamp))
                spans[episode] = min(start, timestamp), max(end, timestamp)
                last_time, last_episode = timestamp, episode

            question_valid = QUESTION_ID.fullmatch(question or "") is not None
            submitted_answer_valid = row["user_answer"] in ANSWERS
            counts["invalid_question_ids"] += not question_valid
            counts["invalid_submitted_answers"] += not submitted_answer_valid
            if question_valid and episode is not None:
                bundle_questions[episode, question] += 1
            if not question_valid:
                continue
            if question in duplicates:
                counts["ambiguous_metadata_matches"] += 1
                continue
            if question not in questions:
                counts["missing_metadata_matches"] += 1
                continue
            bundle, metadata_valid, answer_key_valid, tags = questions[question]
            counts["unique_metadata_matches"] += 1
            counts["invalid_metadata_bundle_or_width_rows"] += not metadata_valid
            counts["invalid_joined_answer_keys"] += not answer_key_valid
            counts["matched_rows_without_tags"] += not tags
            counts["matched_rows_with_multiple_tags"] += len(tags) > 1
            counts["label_constructible_rows"] += submitted_answer_valid and answer_key_valid
            if episode is not None and metadata_valid:
                episode_bundles[episode].add(bundle)
            if (
                valid_width
                and timestamp is not None
                and episode is not None
                and metadata_valid
                and submitted_answer_valid
                and answer_key_valid
            ):
                valid_keys.add((episode, question))

    counts["timestamps_shared_across_episodes"] = len(tied_cross_episode_times)
    repeated_keys = {key for key, size in bundle_questions.items() if size > 1}
    counts["repeated_bundle_question_keys"] = len(repeated_keys)
    counts["rows_under_repeated_bundle_question_keys"] = sum(
        bundle_questions[key] for key in repeated_keys
    )
    counts["episodes_with_conflicting_bundle_metadata"] = sum(
        len(bundles) > 1 for bundles in episode_bundles.values()
    )
    counts["timed_episodes"] = len(spans)
    _inspect_spans(spans, counts)
    unresolved_sequence = (
        counts["invalid_timestamps"]
        or counts["invalid_episode_ids"]
        or counts["episodes_with_conflicting_bundle_metadata"]
    )
    counts["learners_with_unresolved_sequence"] = int(bool(unresolved_sequence))
    counts["learners_without_rows"] = int(counts["rows"] == 0)
    counts["eligible_rows_before_availability_gate"] = (
        0 if unresolved_sequence else len(valid_keys - repeated_keys)
    )
    counts["learners_with_eligible_rows_before_availability_gate"] = int(
        counts["eligible_rows_before_availability_gate"] > 0
    )
    return counts


def audit(interactions_path, contents_path, *, limit, exclusions=None):
    """Read both archives locally and return counts without including identities or outcomes."""
    if limit < 1:
        raise AuditError("The learner limit must be positive.")
    with (
        Path(contents_path).open("rb") as contents_stream,
        Path(interactions_path).open("rb") as interactions_stream,
    ):
        contents_hash = hashlib.file_digest(contents_stream, "sha256").hexdigest()
        interactions_hash = hashlib.file_digest(interactions_stream, "sha256").hexdigest()
        interactions_stream.seek(0)
        prefix_verified = (
            hashlib.sha256(interactions_stream.read(PREFIX_BYTES)).hexdigest() == PREFIX_SHA256
        )
        with ZipFile(contents_stream) as contents, ZipFile(interactions_stream) as interactions:
            if sum(info.filename == "contents/questions.csv" for info in contents.infolist()) != 1:
                raise AuditError(
                    "The Contents ZIP must contain exactly one contents/questions.csv member."
                )
            members, member_counts = _select_members(
                interactions, limit, exclusions, prefix_verified
            )
            questions, duplicates, question_counts = _inspect_questions(contents)
            overall = Counter(
                rows=0,
                timestamp_groups=0,
                episode_id_decreases_in_span_order=0,
                overlapping_episode_spans=0,
                touching_episode_spans=0,
                eligible_rows_before_availability_gate=0,
                learners_with_eligible_rows_before_availability_gate=0,
                missing_metadata_matches=0,
                ambiguous_metadata_matches=0,
            )
            unreadable = 0
            for member in members:
                try:
                    overall.update(_inspect_learner(interactions, member, questions, duplicates))
                except (AuditError, UnicodeError, csv.Error, *ARCHIVE_READ_ERRORS):
                    unreadable += 1
            member_counts["unreadable_selected_members"] = unreadable
            member_counts["parsed_selected_members"] = (
                member_counts["selected_learners"] - unreadable
            )
    return {
        "audit_version": 1,
        "archives": {
            "interactions_sha256": interactions_hash,
            "contents_sha256": contents_hash,
            "interactions_prefix_matches_source_audit": prefix_verified,
            "contents_matches_source_audit": contents_hash == CONTENTS_SHA256,
        },
        "selection": {
            "limit": limit,
            "seed": 42,
            "exclusion_mode": "release-prefix" if exclusions is None else "explicit",
            **member_counts,
        },
        "metadata": dict(question_counts),
        "interactions": dict(overall),
        "cross_bundle_answer_availability": "unverifiable_from_kt1_alone",
    }


def _write_report(output, report):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactions", type=Path, required=True)
    parser.add_argument("--contents", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exclude-member",
        action="append",
        metavar="ARCHIVE_MEMBER",
        help="Repeat for each inspected CSV member. Overrides verified prefix exclusions.",
    )
    args = parser.parse_args(argv)
    try:
        for source in (args.interactions, args.contents):
            same_path = args.output.resolve() == source.resolve()
            same_file = args.output.exists() and source.exists() and args.output.samefile(source)
            if same_path or same_file:
                raise AuditError("The output path must differ from both input archives.")
        exclusions = set(args.exclude_member) if args.exclude_member is not None else None
        report = audit(args.interactions, args.contents, limit=args.limit, exclusions=exclusions)
        _write_report(args.output, report)
    except AuditError as error:
        parser.exit(2, f"audit error: {error}\n")
    except (OSError, BadZipFile, EOFError):
        parser.exit(2, "audit error: could not read the local ZIP pair or write the report.\n")


if __name__ == "__main__":
    main()
