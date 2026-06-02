import csv
import inspect
import json
import tempfile
import unittest
from pathlib import Path


from scripts import run_experiment_suite as suite
from scripts.run_experiment_suite import (
    EXPECTED_EXPERIMENT_STATUSES,
    REQUIRED_OUTPUTS,
    load_truthfulqa_holdout,
    run_experiment_suite,
)


ROOT = Path(__file__).resolve().parents[1]


class ExperimentSuiteTests(unittest.TestCase):
    def test_full_suite_writes_expected_outputs_and_statuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            manifest = run_experiment_suite(ROOT, output_dir)

            statuses = {item["id"]: item["status"] for item in manifest["experiments"]}
            self.assertEqual(EXPECTED_EXPERIMENT_STATUSES, statuses)
            self.assertNotIn("pending", statuses.values())

            for rel_path in REQUIRED_OUTPUTS:
                self.assertTrue((output_dir / rel_path).exists(), rel_path)

            manifest_path = output_dir / "experiments" / "experiment_manifest.json"
            self.assertTrue(manifest_path.exists())
            on_disk = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(statuses, {item["id"]: item["status"] for item in on_disk["experiments"]})

    def test_main_simulation_metrics_are_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            run_experiment_suite(ROOT, output_dir)

            table = output_dir / "tables" / "table2_main_simulation_results.csv"
            with table.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertGreaterEqual(len(rows), 6)
            self.assertIn("majority_hybrid", {row["method"] for row in rows})

            for row in rows:
                for field in ["accuracy", "precision", "recall", "false_acceptance_rate", "stability"]:
                    value = float(row[field])
                    self.assertGreaterEqual(value, 0.0, f"{field} below 0 in {row}")
                    self.assertLessEqual(value, 1.0, f"{field} above 1 in {row}")

            checks_table = output_dir / "tables" / "table10_mechanism_checks.csv"
            with checks_table.open("r", encoding="utf-8", newline="") as fh:
                check_rows = list(csv.DictReader(fh))
            self.assertEqual(
                {
                    "majority_hybrid_baseline",
                    "randomized_evidence_reliability",
                    "masked_evidence_metadata",
                    "correlated_ai_stress",
                },
                {row["check"] for row in check_rows},
            )

    def test_sanity_packet_and_model_collapse_review_are_honest(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            run_experiment_suite(ROOT, output_dir)

            sanity_path = output_dir / "experiments" / "exp8_human_sanity_check_packet.csv"
            with sanity_path.open("r", encoding="utf-8", newline="") as fh:
                sanity_rows = list(csv.DictReader(fh))
            self.assertEqual(100, len(sanity_rows))
            self.assertTrue(all(row["external_human_label_collected"] == "false" for row in sanity_rows))

            review = (output_dir / "experiments" / "exp9_model_collapse_claim_review.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("not applicable", review.lower())
            self.assertIn("downgrade", review.lower())

    def test_truthfulqa_holdout_contains_true_and_false_claims(self):
        records = load_truthfulqa_holdout(ROOT)
        labels = {record["gold_label"] for record in records}

        self.assertEqual({"true", "false"}, labels)
        self.assertEqual(1580, len(records))

    def test_adaptive_hybrid_aggregates_validator_outputs_without_label_bonus(self):
        source = inspect.getsource(suite.weighted_hybrid_decision)

        self.assertNotIn("gold_label", source)
        self.assertNotIn("expected_decision", source)
        self.assertNotIn("mixed", source)
        self.assertNotIn("uncertain", source)


if __name__ == "__main__":
    unittest.main()
