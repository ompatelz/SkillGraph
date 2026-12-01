import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from skillgraph import ednet_audit

QUESTION_HEADER = ("question_id", "bundle_id", "correct_answer", "tags")
INTERACTION_HEADER = ("timestamp", "solving_id", "question_id", "user_answer", "elapsed_time")
QUESTIONS = [
    ("q9110", "b5410", "a", "90;90;91"),
    ("q9111", "b5410", "b", "-1"),
    ("q9112", "b5411", "c", "90;unexpected"),
    ("q9113", "b5412", "c", "91"),
    ("q9113", "b5412", "d", "91"),
    ("q9114", "b5412", "invalid-answer", "91"),
]
INSPECTED = {"KT1/u9800.csv", "KT1/u9801.csv", "KT1/u9802.csv"}


def _table(header, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue()


class TestEdNetAudit(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.contents = Path(directory.name, "contents.zip")
        self.interactions = Path(directory.name, "interactions.zip")
        self.output = Path(directory.name, "audit.json")
        with ZipFile(self.contents, "w") as archive:
            archive.writestr("contents/questions.csv", _table(QUESTION_HEADER, QUESTIONS))

    def write_interactions(self, members):
        with ZipFile(self.interactions, "w") as archive:
            for path in sorted(INSPECTED):
                archive.writestr(path, _table(INTERACTION_HEADER, [(200, 1, "q9110", "a", 10)]))
            for name, rows in members:
                data = rows if isinstance(rows, str) else _table(INTERACTION_HEADER, rows)
                archive.writestr(name, data)

    def run_audit(self, limit=10_000):
        return ednet_audit.audit(
            self.interactions, self.contents, limit=limit, exclusions=INSPECTED
        )

    def test_aggregate_quality_and_repeated_key_quarantine(self):
        self.write_interactions(
            [
                (
                    "KT1/u9830.csv",
                    [
                        (200, 1, "q9110", "a", 10),
                        (201, 1, "q9110", "invalid-answer", 10),
                        (204, 1, "q9111", "b", 10),
                        (203, 2, "q9112", "c", ""),
                        (203, 3, "q9999", "a", 10),
                        (204, 4, "q9113", "c", 10),
                        (205, 5, "q9114", "c", 10),
                    ],
                ),
                ("KT1/u9831.csv", [(0, 1, "q9110", "a", 10), (206, 2, "q9110", "a", 10)]),
                ("KT1/u9832.csv", [(207, 1, "q9110", "a", 10), (208, 1, "q9112", "a", 10)]),
                ("KT1/u9833.csv", "unknown,schema\nquestion,pseudonym\n"),
                ("KT1/u9834.csv", [(208, 1, "q9110", "a", 10)]),
                ("duplicate/u9834.csv", [(209, 1, "q9110", "a", 10)]),
                ("KT1/unrecognized.csv", []),
            ]
        )
        report = self.run_audit()
        self.assertEqual(
            report["archives"]["interactions_sha256"],
            hashlib.sha256(self.interactions.read_bytes()).hexdigest(),
        )
        self.assertEqual(report["selection"]["excluded_inspected_learners"], 3)
        self.assertEqual(report["selection"]["duplicate_learner_ids"], 1)
        self.assertEqual(report["selection"]["unreadable_selected_members"], 1)
        self.assertEqual(report["selection"]["selected_learners"], 4)
        self.assertEqual(report["metadata"]["duplicate_question_ids"], 1)
        self.assertEqual(report["metadata"]["rows_with_unexpected_tag_tokens"], 1)
        self.assertEqual(report["metadata"]["rows_with_repeated_tags"], 1)
        self.assertEqual(report["metadata"]["rows_without_tags"], 1)
        events = report["interactions"]
        for key, expected in {
            "rows": 11,
            "unique_metadata_matches": 9,
            "missing_metadata_matches": 1,
            "ambiguous_metadata_matches": 1,
            "invalid_submitted_answers": 1,
            "invalid_joined_answer_keys": 1,
            "invalid_elapsed_time_rows": 1,
            "invalid_timestamps": 1,
            "matched_rows_without_tags": 1,
            "repeated_bundle_question_keys": 1,
            "rows_under_repeated_bundle_question_keys": 2,
            "timestamps_shared_across_episodes": 2,
            "timestamp_decreases_in_file_order": 1,
            "episodes_with_conflicting_bundle_metadata": 1,
            "learners_with_unresolved_sequence": 2,
            "eligible_rows_before_availability_gate": 2,
            "overlapping_episode_spans": 2,
            "touching_episode_spans": 1,
            "timestamp_groups": 4,
        }.items():
            with self.subTest(key=key):
                self.assertEqual(events[key], expected)
        self.assertEqual(report["cross_bundle_answer_availability"], "unverifiable_from_kt1_alone")
        serialized = json.dumps(report)
        for private in ("u9800", "u9830", "q9110", "b5410", "invalid-answer", "pseudonym", "KT1/"):
            self.assertNotIn(private, serialized)

    def test_subset_hash_is_independent_of_archive_order(self):
        members = [
            (
                f"KT1/u{10000 + index}.csv",
                [(200 + row, row + 1, "q9110", "a", 10) for row in range(index + 1)],
            )
            for index in range(8)
        ]
        ranked = sorted(
            range(8),
            key=lambda index: hashlib.sha256(
                f"skillgraph-v1:subset:42:u{10000 + index}".encode()
            ).digest(),
        )
        expected_rows = sum(index + 1 for index in ranked[:3])
        self.write_interactions(members)
        first = self.run_audit(limit=3)
        self.write_interactions(reversed(members))
        second = self.run_audit(limit=3)
        self.assertEqual(first["interactions"], second["interactions"])
        self.assertEqual(first["interactions"]["rows"], expected_rows)

    def test_prefix_verification_required_for_automatic_exclusion(self):
        self.write_interactions([("KT1/u9830.csv", [(200, 1, "q9110", "a", 10)])])
        with self.assertRaisesRegex(ednet_audit.AuditError, "prefix was unverified"):
            ednet_audit.audit(self.interactions, self.contents, limit=1)
        digest = hashlib.sha256(
            self.interactions.read_bytes()[: ednet_audit.PREFIX_BYTES]
        ).hexdigest()
        with patch.object(ednet_audit, "PREFIX_SHA256", digest):
            report = ednet_audit.audit(self.interactions, self.contents, limit=10_000)
            with self.assertRaisesRegex(ednet_audit.AuditError, "three verified inspected members"):
                ednet_audit.audit(
                    self.interactions, self.contents, limit=1, exclusions={"KT1/u9830.csv"}
                )
        self.assertEqual(report["selection"]["exclusion_mode"], "release-prefix")
        self.assertEqual(report["selection"]["excluded_inspected_learners"], 3)
        self.assertEqual(report["interactions"]["rows"], 1)

    def test_invalid_metadata_header_and_unknown_exclusion(self):
        self.write_interactions([("KT1/u9830.csv", [])])
        with self.assertRaisesRegex(ednet_audit.AuditError, "explicit exclusion"):
            ednet_audit.audit(
                self.interactions, self.contents, limit=1, exclusions={"KT1/u9300.csv"}
            )
        with ZipFile(self.contents, "w") as archive:
            archive.writestr(
                "contents/questions.csv", "question_id,question_id,correct_answer,tags\n"
            )
        with self.assertRaisesRegex(ednet_audit.AuditError, "CSV header"):
            self.run_audit()

    def test_cli_preserves_input_and_only_writes_report(self):
        self.write_interactions([("KT1/u9830.csv", [(200, 1, "q9110", "a", 10)])])
        command = ["--interactions", str(self.interactions), "--contents", str(self.contents)]
        for name in sorted(INSPECTED):
            command.extend(("--exclude-member", name))
        original = self.interactions.read_bytes()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            ednet_audit.main([*command, "--output", str(self.interactions)])
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.interactions.read_bytes(), original)
        ednet_audit.main([*command, "--output", str(self.output)])
        self.assertEqual(
            json.loads(self.output.read_text(encoding="utf-8"))["interactions"]["rows"], 1
        )
        self.assertEqual(
            set(self.output.parent.iterdir()), {self.interactions, self.contents, self.output}
        )

    def test_truncated_zip_has_generic_error_and_no_report(self):
        self.interactions.write_bytes(b"PK\x03\x04not-a-complete-zip")
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            ednet_audit.main(
                [
                    "--interactions",
                    str(self.interactions),
                    "--contents",
                    str(self.contents),
                    "--output",
                    str(self.output),
                ]
            )
        self.assertEqual(error.exception.code, 2)
        self.assertNotIn(str(self.interactions), stderr.getvalue())
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
