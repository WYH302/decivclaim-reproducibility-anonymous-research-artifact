import csv
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_human_sanity_annotation import FORM_FIELDS, REVIEWERS, build_rows, write_csv
from scripts.summarize_human_sanity_annotations import summarize


class HumanSanityAnnotationTests(unittest.TestCase):
    def test_builds_blinded_ten_reviewer_template(self):
        packet_rows = [
            {
                "case_id": "SANITY_001",
                "source_dataset": "FEVER",
                "claim_text": "Claim text",
                "gold_label": "true",
                "expected_decision": "accept",
                "evidence_text": "Evidence text",
                "manual_review_priority": "normal",
            }
        ]

        form_rows, answer_rows = build_rows(packet_rows)

        self.assertEqual(len(REVIEWERS), len(form_rows))
        self.assertEqual({"R01", "R10"}, {form_rows[0]["reviewer_id"], form_rows[-1]["reviewer_id"]})
        self.assertEqual("", form_rows[0]["human_decision"])
        self.assertNotIn("gold_label", form_rows[0])
        self.assertNotIn("expected_decision", form_rows[0])
        self.assertEqual("accept", answer_rows[0]["expected_decision"])

    def test_summary_counts_valid_decisions_and_expected_agreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            forms_dir = root / "data" / "processed" / "human_sanity_check_forms"
            filled_path = forms_dir / "human_sanity_check_10x100_filled.csv"
            answer_key_path = forms_dir / "human_sanity_check_answer_key.csv"
            rows = [
                {
                    "reviewer_id": "R01",
                    "case_id": "SANITY_001",
                    "source_dataset": "FEVER",
                    "claim_text": "Claim text",
                    "evidence_text": "Evidence text",
                    "human_decision": "accept",
                    "confidence_1_to_5": "5",
                    "evidence_sufficient": "yes",
                    "rationale": "Supported",
                    "seconds_spent": "20",
                    "notes": "",
                },
                {
                    "reviewer_id": "R02",
                    "case_id": "SANITY_001",
                    "source_dataset": "FEVER",
                    "claim_text": "Claim text",
                    "evidence_text": "Evidence text",
                    "human_decision": "reject",
                    "confidence_1_to_5": "3",
                    "evidence_sufficient": "yes",
                    "rationale": "Not supported",
                    "seconds_spent": "25",
                    "notes": "",
                },
            ]
            write_csv(filled_path, rows, FORM_FIELDS)
            write_csv(
                answer_key_path,
                [
                    {
                        "case_id": "SANITY_001",
                        "source_dataset": "FEVER",
                        "gold_label": "true",
                        "expected_decision": "accept",
                        "manual_review_priority": "normal",
                    }
                ],
                ["case_id", "source_dataset", "gold_label", "expected_decision", "manual_review_priority"],
            )

            report = summarize(root, filled_path)

            self.assertEqual(2, report["valid_decisions"])
            self.assertEqual(0.5, report["agreement_with_expected"])
            self.assertEqual(0.0, report["mean_pairwise_case_agreement"])


if __name__ == "__main__":
    unittest.main()
