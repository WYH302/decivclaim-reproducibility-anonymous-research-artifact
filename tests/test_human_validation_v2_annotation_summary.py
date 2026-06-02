import tempfile
import unittest
from pathlib import Path

from scripts.summarize_human_validation_v2_annotations import summarize_human_validation_v2


class HumanValidationV2AnnotationSummaryTests(unittest.TestCase):
    def test_summarizes_completed_ten_reviewer_v2_annotations(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)

            summary = summarize_human_validation_v2(root, output_dir=output_dir)

            self.assertEqual([], summary["validation_errors"])
            self.assertEqual(1000, summary["rows"])
            self.assertEqual(1000, summary["valid_decisions"])
            self.assertEqual(100, summary["cases_with_annotations"])
            self.assertEqual([f"R{i:02d}" for i in range(1, 11)], summary["completed_reviewers"])
            self.assertEqual(
                {"accept": 433, "defer": 149, "reject": 332, "revise": 86},
                summary["decision_counts"],
            )
            self.assertIn("majority_confusion_by_expected", summary)
            self.assertIn("human_vs_llm_majority_confusion", summary)

    def test_writes_combined_case_summary_table_and_json(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)

            summary = summarize_human_validation_v2(root, output_dir=output_dir)

            self.assertTrue(Path(summary["filled_path"]).exists())
            self.assertTrue(Path(summary["summary_path"]).exists())
            self.assertTrue(Path(summary["case_summary_path"]).exists())
            self.assertTrue(Path(summary["table_path"]).exists())
            self.assertEqual(100, summary["human_vs_llm_cases"])
            self.assertGreaterEqual(summary["human_vs_llm_majority_agreement"], 0.0)
            self.assertLessEqual(summary["human_vs_llm_majority_agreement"], 1.0)


if __name__ == "__main__":
    unittest.main()
