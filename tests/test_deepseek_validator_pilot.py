import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_deepseek_validator_pilot import (
    build_payload,
    build_prompt,
    estimate_cost_rmb,
    load_dotenv_values,
    parse_validator_response,
    summarize_rows,
)


class DeepSeekValidatorPilotTests(unittest.TestCase):
    def test_load_dotenv_values_handles_quotes_without_printing_secret(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "DEEPSEEK_API_KEY='sk-test-secret'\nDEEPSEEK_BASE_URL=https://api.deepseek.com\n",
                encoding="utf-8",
            )

            values = load_dotenv_values(env_path)

            self.assertEqual("sk-test-secret", values["DEEPSEEK_API_KEY"])
            self.assertEqual("https://api.deepseek.com", values["DEEPSEEK_BASE_URL"])

    def test_build_payload_uses_prompt_but_not_hidden_gold_columns(self):
        row = {
            "validator_prompt": "Claim: A\nEvidence: B",
            "hidden_expected_decision": "reject",
            "hidden_gold_label": "false",
        }

        payload = build_payload(row, model="deepseek-v4-flash")
        payload_text = json.dumps(payload, ensure_ascii=False)

        self.assertIn("Claim: A", payload_text)
        self.assertNotIn("hidden_expected_decision", payload_text)
        self.assertNotIn("hidden_gold_label", payload_text)
        self.assertNotIn("false", payload_text)

    def test_revise_guided_prompt_adds_rubric_without_hidden_gold_columns(self):
        row = {
            "validator_prompt": "Claim: A partly correct claim.\nEvidence: A corrected fact.",
            "hidden_expected_decision": "revise",
            "hidden_gold_label": "mixed",
        }

        prompt = build_prompt(row, prompt_variant="revise_guided")

        self.assertIn("prefer revise", prompt.lower())
        self.assertIn("repairable", prompt.lower())
        self.assertNotIn("hidden_expected_decision", prompt)
        self.assertNotIn("mixed", prompt)

    def test_revise_fewshot_prompt_adds_examples_without_dataset_labels(self):
        row = {
            "validator_prompt": "Claim: A\nEvidence: B",
            "hidden_expected_decision": "revise",
            "hidden_gold_label": "mixed",
        }

        prompt = build_prompt(row, prompt_variant="revise_fewshot")

        self.assertIn("Example 1", prompt)
        self.assertIn('"decision": "revise"', prompt)
        self.assertNotIn("hidden_gold_label", prompt)
        self.assertNotIn("mixed", prompt)

    def test_parse_validator_response_accepts_json_object_text(self):
        parsed = parse_validator_response(
            '{"decision": "defer", "confidence": 0.42, "rationale": "Evidence is insufficient."}'
        )

        self.assertEqual("defer", parsed["decision"])
        self.assertEqual(0.42, parsed["confidence"])
        self.assertEqual("", parsed["parse_error"])

    def test_parse_validator_response_extracts_json_from_fenced_text(self):
        parsed = parse_validator_response(
            '```json\n{"decision": "revise", "confidence": "0.7", "rationale": "Partly right."}\n```'
        )

        self.assertEqual("revise", parsed["decision"])
        self.assertEqual(0.7, parsed["confidence"])

    def test_summarize_rows_counts_accuracy_false_acceptance_and_parse_errors(self):
        rows = [
            {"hidden_expected_decision": "accept", "predicted_decision": "accept", "parse_error": ""},
            {"hidden_expected_decision": "reject", "predicted_decision": "accept", "parse_error": ""},
            {"hidden_expected_decision": "defer", "predicted_decision": "", "parse_error": "bad json"},
        ]

        summary = summarize_rows(rows)

        self.assertEqual(3, summary["examples"])
        self.assertAlmostEqual(1 / 3, summary["accuracy"])
        self.assertAlmostEqual(1 / 2, summary["false_acceptance_rate"])
        self.assertAlmostEqual(1 / 3, summary["parse_failure_rate"])

    def test_estimate_cost_uses_model_pricing_per_million_tokens(self):
        cost = estimate_cost_rmb("deepseek-v4-flash", prompt_tokens=1_000_000, completion_tokens=500_000)

        self.assertAlmostEqual(2.0, cost)

    def test_build_payload_allows_larger_output_budget_for_json_completion(self):
        row = {"validator_prompt": "Claim: A\nEvidence: B"}

        payload = build_payload(row, model="deepseek-chat", max_tokens=512)

        self.assertEqual(512, payload["max_tokens"])


if __name__ == "__main__":
    unittest.main()
