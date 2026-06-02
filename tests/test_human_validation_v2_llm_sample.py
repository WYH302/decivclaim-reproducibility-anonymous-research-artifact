import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.prepare_human_validation_v2_llm_sample import (
    FIELDNAMES,
    prepare_human_validation_v2_llm_sample,
)


class HumanValidationV2LlmSampleTests(unittest.TestCase):
    def read_csv(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_builds_llm_sample_from_human_validation_v2_packet(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "human_validation_v2_llm_sample.csv"
            summary_path = Path(tmp) / "human_validation_v2_llm_sample_summary.json"

            rows = prepare_human_validation_v2_llm_sample(root, output_path, summary_path)

            self.assertEqual(100, len(rows))
            self.assertTrue(output_path.exists())
            self.assertTrue(summary_path.exists())
            self.assertEqual(FIELDNAMES, list(self.read_csv(output_path)[0].keys()))
            self.assertEqual(
                {"accept": 45, "reject": 30, "defer": 15, "revise": 10},
                dict(Counter(row["hidden_expected_decision"] for row in rows)),
            )
            self.assertEqual(
                {"HotpotQA": 70, "TruthfulQA": 30},
                dict(Counter(row["source_dataset"] for row in rows)),
            )

    def test_prompts_include_public_evidence_but_not_hidden_answer_fields(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            rows = prepare_human_validation_v2_llm_sample(
                root,
                Path(tmp) / "human_validation_v2_llm_sample.csv",
                Path(tmp) / "human_validation_v2_llm_sample_summary.json",
            )

            for row in rows:
                prompt = row["validator_prompt"]
                self.assertIn(row["claim_text"], prompt)
                self.assertIn(row["evidence_text"], prompt)
                self.assertIn("Allowed decision values: accept, reject, defer, revise.", prompt)
                self.assertIn("Use revise when", prompt)
                self.assertIn("Use defer when", prompt)
                self.assertNotIn("hidden_expected_decision", prompt)
                self.assertNotIn("hidden_gold_label", prompt)
                self.assertNotIn("construction_method", prompt)
                self.assertNotIn("hidden_notes", prompt)
                self.assertNotIn("Decision must be one of", prompt)

    def test_summary_records_distribution_and_leakage_audit(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = Path(tmp) / "human_validation_v2_llm_sample_summary.json"
            prepare_human_validation_v2_llm_sample(
                root,
                Path(tmp) / "human_validation_v2_llm_sample.csv",
                summary_path,
            )

            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            self.assertEqual(100, summary["rows"])
            self.assertEqual(
                {"accept": 45, "reject": 30, "defer": 15, "revise": 10},
                summary["expected_decision_counts"],
            )
            self.assertEqual(0, summary["prompt_hidden_field_leaks"])
            self.assertEqual(100, summary["prompts_with_claim_and_evidence"])
            self.assertEqual(
                "prepared_for_real_llm_validation_not_yet_a_result",
                summary["status"],
            )


if __name__ == "__main__":
    unittest.main()
