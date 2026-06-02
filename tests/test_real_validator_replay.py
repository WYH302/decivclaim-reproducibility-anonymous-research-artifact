import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.summarize_real_validator_replay import metric_summary, summarize_replay


class RealValidatorReplayTests(unittest.TestCase):
    def test_metric_summary_defines_far_over_reference_non_accepts(self):
        expected = {
            "C1": "accept",
            "C2": "reject",
            "C3": "revise",
            "C4": "defer",
        }
        predictions = {
            "C1": "accept",
            "C2": "accept",
            "C3": "revise",
            "C4": "accept",
        }

        summary = metric_summary(predictions, expected)

        self.assertAlmostEqual(0.5, summary["accuracy"])
        self.assertAlmostEqual(2 / 3, summary["false_acceptance_rate"])

    def test_summarizes_human_llm_packet_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            table_path = Path(tmp) / "table11_real_validator_replay.csv"

            rows = summarize_replay(table_path=table_path)

        by_method = {row["method"]: row for row in rows}
        self.assertEqual(6, len(rows))
        self.assertEqual("0.9300", by_method["LLM majority, ties->defer"]["accuracy"])
        self.assertEqual("0.0000", by_method["LLM majority, ties->defer"]["false_acceptance_rate"])
        self.assertEqual("0.9800", by_method["Rep.-weighted vote (LOO)"]["accuracy"])
        self.assertEqual("0.9800", by_method["Adaptive De-Civ replay"]["accuracy"])
        self.assertEqual("1.0000", by_method["Adaptive De-Civ replay"]["defer_recall"])
        self.assertEqual("1.0000", by_method["Adaptive De-Civ replay"]["revise_recall"])


if __name__ == "__main__":
    unittest.main()
