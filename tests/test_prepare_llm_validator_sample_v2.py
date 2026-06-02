import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.prepare_llm_validator_sample_v2 import prepare_sample_v2


class LlmValidatorSampleV2Tests(unittest.TestCase):
    def test_builds_balanced_sample_with_clean_revise_cases(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "llm_validator_sample100_v2.csv"

            rows = prepare_sample_v2(root, output_path)

            self.assertEqual(100, len(rows))
            self.assertTrue(output_path.exists())
            self.assertEqual(
                {"accept": 25, "reject": 25, "defer": 25, "revise": 25},
                dict(Counter(row["hidden_expected_decision"] for row in rows)),
            )

            revise_rows = [row for row in rows if row["hidden_expected_decision"] == "revise"]
            self.assertEqual(25, len(revise_rows))
            self.assertTrue(all(row["source_dataset"] != "WikipediaRevision" for row in revise_rows))
            self.assertTrue(
                all(row["claim_type"] in {"repairable_answer_claim", "repairable_misconception_claim"} for row in revise_rows)
            )
            self.assertTrue(all("Corrected wording supported by evidence:" in row["evidence_text"] for row in revise_rows))

    def test_written_csv_round_trips_expected_schema(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "llm_validator_sample100_v2.csv"
            prepare_sample_v2(root, output_path)

            with output_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(100, len(rows))
            self.assertIn("validator_prompt", rows[0])
            self.assertNotIn("hidden_expected_decision", rows[0]["validator_prompt"])
            self.assertNotIn("hidden_gold_label", rows[0]["validator_prompt"])


if __name__ == "__main__":
    unittest.main()
