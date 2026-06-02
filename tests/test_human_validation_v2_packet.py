import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.prepare_human_validation_v2_packet import (
    ANSWER_KEY_FIELDS,
    PACKET_FIELDS,
    prepare_human_validation_v2_packet,
)


class HumanValidationV2PacketTests(unittest.TestCase):
    def test_builds_nonbalanced_packet_with_full_evidence_passages(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)

            outputs = prepare_human_validation_v2_packet(root, output_dir)

            packet_rows = self.read_csv(outputs["packet"])
            answer_rows = self.read_csv(outputs["answer_key"])

            self.assertEqual(100, len(packet_rows))
            self.assertEqual(100, len(answer_rows))
            self.assertEqual(
                {"accept": 45, "reject": 30, "defer": 15, "revise": 10},
                dict(Counter(row["hidden_expected_decision"] for row in answer_rows)),
            )
            self.assertEqual({"HotpotQA", "TruthfulQA"}, {row["source_dataset"] for row in packet_rows})
            self.assertTrue(all(len(row["evidence_text"]) >= 120 for row in packet_rows))
            self.assertFalse(any("FEVER gold evidence references" in row["evidence_text"] for row in packet_rows))
            self.assertFalse(any("Wikipedia revision metadata" in row["evidence_text"] for row in packet_rows))

    def test_public_packet_is_blinded_and_revise_rows_are_repairable(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)

            outputs = prepare_human_validation_v2_packet(root, output_dir)

            packet_rows = self.read_csv(outputs["packet"])
            answer_rows = self.read_csv(outputs["answer_key"])
            packet_fieldnames = self.fieldnames(outputs["packet"])
            answer_fieldnames = self.fieldnames(outputs["answer_key"])

            self.assertEqual(PACKET_FIELDS, packet_fieldnames)
            self.assertEqual(ANSWER_KEY_FIELDS, answer_fieldnames)
            self.assertNotIn("hidden_expected_decision", packet_fieldnames)
            self.assertNotIn("hidden_gold_label", packet_fieldnames)

            answer_by_case = {row["case_id"]: row for row in answer_rows}
            revise_case_ids = [
                case_id
                for case_id, row in answer_by_case.items()
                if row["hidden_expected_decision"] == "revise"
            ]
            revise_rows = [row for row in packet_rows if row["case_id"] in revise_case_ids]

            self.assertEqual(10, len(revise_rows))
            self.assertTrue(
                all("Corrected wording supported by evidence:" in row["evidence_text"] for row in revise_rows)
            )
            self.assertTrue(all("Non-supporting context excerpt" in row["evidence_text"] for row in revise_rows))
            self.assertTrue(all(row["claim_type"] == "repairable_false_support_clause" for row in revise_rows))

    def test_writes_ten_blinded_reviewer_forms(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)

            outputs = prepare_human_validation_v2_packet(root, output_dir)

            reviewer_dir = outputs["reviewer_dir"]
            reviewer_files = sorted(reviewer_dir.glob("human_validation_v2_R*.csv"))
            self.assertEqual(10, len(reviewer_files))
            r01_rows = self.read_csv(reviewer_dir / "human_validation_v2_R01.csv")
            self.assertEqual(100, len(r01_rows))
            self.assertEqual({"R01"}, {row["reviewer_id"] for row in r01_rows})
            self.assertNotIn("hidden_expected_decision", self.fieldnames(reviewer_dir / "human_validation_v2_R01.csv"))

    def read_csv(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def fieldnames(self, path: Path) -> list[str]:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle).fieldnames or [])


if __name__ == "__main__":
    unittest.main()
