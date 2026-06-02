import unittest

from scripts.summarize_multi_model_validator import (
    build_case_consensus,
    confusion_rows,
    pairwise_agreement,
    summarize_consensus,
)


class SummarizeMultiModelValidatorTests(unittest.TestCase):
    def test_build_case_consensus_counts_majority_and_ties(self):
        rows = [
            {"case_id": "C1", "provider": "a", "model": "m1", "hidden_expected_decision": "accept", "human_majority_decision": "accept", "predicted_decision": "accept", "parse_error": ""},
            {"case_id": "C1", "provider": "b", "model": "m2", "hidden_expected_decision": "accept", "human_majority_decision": "accept", "predicted_decision": "accept", "parse_error": ""},
            {"case_id": "C1", "provider": "c", "model": "m3", "hidden_expected_decision": "accept", "human_majority_decision": "accept", "predicted_decision": "reject", "parse_error": ""},
            {"case_id": "C2", "provider": "a", "model": "m1", "hidden_expected_decision": "reject", "human_majority_decision": "reject", "predicted_decision": "accept", "parse_error": ""},
            {"case_id": "C2", "provider": "b", "model": "m2", "hidden_expected_decision": "reject", "human_majority_decision": "reject", "predicted_decision": "reject", "parse_error": ""},
        ]

        consensus = build_case_consensus(rows)

        self.assertEqual("accept", consensus[0]["majority_decision"])
        self.assertEqual("true", consensus[0]["majority_correct"])
        self.assertEqual("true", consensus[0]["majority_agrees_with_human"])
        self.assertEqual("true", consensus[1]["tie"])

    def test_summarize_consensus_reports_ensemble_quality(self):
        consensus = [
            {"case_id": "C1", "hidden_expected_decision": "accept", "human_majority_decision": "accept", "majority_decision": "accept", "tie": "false", "wrong_model_count": "0"},
            {"case_id": "C2", "hidden_expected_decision": "reject", "human_majority_decision": "reject", "majority_decision": "reject", "tie": "false", "wrong_model_count": "1"},
            {"case_id": "C3", "hidden_expected_decision": "defer", "human_majority_decision": "defer", "majority_decision": "", "tie": "true", "wrong_model_count": "2"},
        ]

        summary = summarize_consensus(consensus)

        self.assertEqual(3, summary["cases"])
        self.assertEqual(2, summary["majority_cases"])
        self.assertAlmostEqual(1.0, summary["majority_accuracy"])
        self.assertAlmostEqual(1 / 3, summary["tie_rate"])
        self.assertEqual(1, summary["cases_with_two_or_more_wrong_models"])

    def test_confusion_rows_and_pairwise_agreement(self):
        rows = [
            {"provider": "a", "model": "m1", "case_id": "C1", "hidden_expected_decision": "accept", "predicted_decision": "accept"},
            {"provider": "a", "model": "m1", "case_id": "C2", "hidden_expected_decision": "reject", "predicted_decision": "accept"},
            {"provider": "b", "model": "m2", "case_id": "C1", "hidden_expected_decision": "accept", "predicted_decision": "accept"},
            {"provider": "b", "model": "m2", "case_id": "C2", "hidden_expected_decision": "reject", "predicted_decision": "reject"},
        ]

        confusion = confusion_rows(rows)
        pairs = pairwise_agreement(rows)

        self.assertIn({"provider": "a", "model": "m1", "expected": "reject", "predicted": "accept", "count": 1}, confusion)
        self.assertEqual("a:m1", pairs[0]["model_a"])
        self.assertEqual("b:m2", pairs[0]["model_b"])
        self.assertAlmostEqual(0.5, pairs[0]["agreement"])


if __name__ == "__main__":
    unittest.main()
