import csv
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path


from scripts.build_decivclaim450 import (
    REQUIRED_FIELDS,
    TARGET_SOURCE_COUNTS,
    build_dataset,
    validate_records,
    write_dataset,
)


ROOT = Path(__file__).resolve().parents[1]


class DeCivClaim450BuildTests(unittest.TestCase):
    def test_builds_exact_frozen_composition(self):
        records = build_dataset(ROOT)

        self.assertEqual(450, len(records))
        self.assertEqual(TARGET_SOURCE_COUNTS, Counter(r["source_dataset"] for r in records))
        self.assertEqual(450, len({r["claim_id"] for r in records}))
        self.assertEqual([], validate_records(records))

    def test_records_use_paper_schema_and_normalized_labels(self):
        records = build_dataset(ROOT)

        valid_gold = {"true", "false", "mixed", "uncertain"}
        valid_decisions = {"accept", "reject", "revise", "defer"}
        valid_ambiguity = {"0", "1", "2", "3"}
        for record in records:
            self.assertEqual(set(REQUIRED_FIELDS), set(record.keys()))
            for field in REQUIRED_FIELDS:
                self.assertNotEqual("", record[field], f"{record['claim_id']} has empty {field}")
            self.assertIn(record["gold_label"], valid_gold)
            self.assertIn(record["expected_decision"], valid_decisions)
            self.assertIn(record["ambiguity_level"], valid_ambiguity)

    def test_csv_round_trip_preserves_rows_and_header(self):
        records = build_dataset(ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "_test_decivclaim450.csv"
            write_dataset(records, output)
            with output.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                rows = list(reader)
            self.assertEqual(REQUIRED_FIELDS, reader.fieldnames)
            self.assertEqual(len(records), len(rows))
            self.assertEqual(records[0]["claim_id"], rows[0]["claim_id"])

    def test_wikipedia_revision_records_are_deidentified(self):
        records = [
            record
            for record in build_dataset(ROOT)
            if record["source_dataset"] == "WikipediaRevision"
        ]

        forbidden = re.compile(
            r"(\[\[Special:Contributions|\[\[User talk:|\b(?:\d{1,3}\.){3}\d{1,3}\b)"
        )
        for record in records:
            self.assertNotRegex(record["claim_text"], forbidden, record["claim_id"])
            self.assertNotRegex(record["evidence_text"], forbidden, record["claim_id"])


if __name__ == "__main__":
    unittest.main()
