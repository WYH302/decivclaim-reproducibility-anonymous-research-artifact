import json
import http.client
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.run_multi_model_validator_pilot import (
    ModelSpec,
    build_provider_payload,
    call_provider,
    extract_provider_response,
    load_dotenv_values,
    model_specs_from_config,
    parse_model_specs,
    summarize_by_model,
)


class MultiModelValidatorPilotTests(unittest.TestCase):
    def test_parse_model_specs_requires_provider_and_model(self):
        specs = parse_model_specs(["openai:gpt-5-mini", "responses:gpt-5.4"])

        self.assertEqual(
            [ModelSpec("openai", "gpt-5-mini"), ModelSpec("responses", "gpt-5.4")],
            specs,
        )
        with self.assertRaises(ValueError):
            parse_model_specs(["gpt-5-mini"])

    def test_model_specs_from_config_uses_defaults_when_only_keys_are_present(self):
        config = {
            "OPENAI_API_KEY": "sk-test",
            "ANTHROPIC_API_KEY": "sk-ant-test",
            "GEMINI_API_KEY": "gem-test",
        }

        specs = model_specs_from_config(config)

        self.assertIn(ModelSpec("openai", "gpt-5-mini"), specs)
        self.assertIn(ModelSpec("anthropic", "claude-sonnet-4-20250514"), specs)
        self.assertIn(ModelSpec("gemini", "gemini-3.5-flash"), specs)

    def test_model_specs_from_config_honors_explicit_model_lists(self):
        config = {
            "OPENAI_API_KEY": "sk-test",
            "OPENAI_MODELS": "gpt-5-mini,gpt-5-nano",
            "DEEPSEEK_API_KEY": "ds-test",
            "DEEPSEEK_MODELS": "deepseek-chat",
        }

        specs = model_specs_from_config(config)

        self.assertEqual(
            [
                ModelSpec("deepseek", "deepseek-chat"),
                ModelSpec("openai", "gpt-5-mini"),
                ModelSpec("openai", "gpt-5-nano"),
            ],
            specs,
        )

    def test_provider_payloads_include_prompt_but_not_hidden_labels(self):
        row = {
            "validator_prompt": "Claim: A\nEvidence: B",
            "hidden_expected_decision": "reject",
            "hidden_gold_label": "false",
        }

        for provider in ["deepseek", "openai", "anthropic", "gemini", "responses"]:
            payload = build_provider_payload(ModelSpec(provider, "model-x"), row, "revise_guided", 512)
            payload_text = json.dumps(payload, ensure_ascii=False)
            self.assertIn("Claim: A", payload_text)
            self.assertNotIn("hidden_expected_decision", payload_text)
            self.assertNotIn("hidden_gold_label", payload_text)
            self.assertNotIn("false", payload_text)

    def test_extract_provider_response_normalizes_text_and_usage(self):
        openai_response = {
            "choices": [{"message": {"content": '{"decision":"accept"}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        }
        anthropic_response = {
            "content": [{"type": "text", "text": '{"decision":"reject"}'}],
            "usage": {"input_tokens": 11, "output_tokens": 4},
        }
        gemini_response = {
            "candidates": [{"content": {"parts": [{"text": '{"decision":"defer"}'}]}}],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 5, "totalTokenCount": 17},
        }
        responses_response = {
            "output_text": '{"decision":"revise"}',
            "usage": {"input_tokens": 13, "output_tokens": 6, "total_tokens": 19},
        }

        self.assertEqual("accept", json.loads(extract_provider_response("openai", openai_response)["text"])["decision"])
        self.assertEqual(10, extract_provider_response("openai", openai_response)["prompt_tokens"])
        self.assertEqual("reject", json.loads(extract_provider_response("anthropic", anthropic_response)["text"])["decision"])
        self.assertEqual(4, extract_provider_response("anthropic", anthropic_response)["completion_tokens"])
        self.assertEqual("defer", json.loads(extract_provider_response("gemini", gemini_response)["text"])["decision"])
        self.assertEqual(17, extract_provider_response("gemini", gemini_response)["total_tokens"])
        self.assertEqual("revise", json.loads(extract_provider_response("responses", responses_response)["text"])["decision"])
        self.assertEqual(19, extract_provider_response("responses", responses_response)["total_tokens"])

    def test_summarize_by_model_includes_human_majority_agreement(self):
        rows = [
            {
                "provider": "openai",
                "model": "gpt-5-mini",
                "case_id": "HV2_001",
                "hidden_expected_decision": "accept",
                "predicted_decision": "accept",
                "parse_error": "",
            },
            {
                "provider": "openai",
                "model": "gpt-5-mini",
                "case_id": "HV2_002",
                "hidden_expected_decision": "reject",
                "predicted_decision": "accept",
                "parse_error": "",
            },
        ]
        human_majority = {"HV2_001": "accept", "HV2_002": "reject"}

        summary = summarize_by_model(rows, human_majority)

        item = summary["models"][0]
        self.assertEqual("openai", item["provider"])
        self.assertEqual("gpt-5-mini", item["model"])
        self.assertEqual(2, item["examples"])
        self.assertAlmostEqual(0.5, item["accuracy"])
        self.assertAlmostEqual(0.5, item["human_majority_agreement"])

    def test_load_dotenv_values_keeps_secret_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("OPENAI_API_KEY='sk-test'\nOPENAI_MODELS=gpt-5-mini\n", encoding="utf-8")

            values = load_dotenv_values(env_path)

            self.assertEqual("sk-test", values["OPENAI_API_KEY"])
            self.assertEqual("gpt-5-mini", values["OPENAI_MODELS"])

    def test_script_can_be_executed_directly_from_repo_root(self):
        result = subprocess.run(
            [sys.executable, "scripts/run_multi_model_validator_pilot.py", "--help"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("--model-spec", result.stdout)

    def test_call_provider_records_remote_disconnect_as_api_error(self):
        spec = ModelSpec("anthropic", "claude-sonnet-4-20250514")
        payload = {"model": spec.model, "max_tokens": 8, "messages": [{"role": "user", "content": "test"}]}
        config = {"ANTHROPIC_API_KEY": "test-key"}

        with mock.patch(
            "scripts.run_multi_model_validator_pilot.urllib.request.urlopen",
            side_effect=http.client.RemoteDisconnected("closed"),
        ):
            result = call_provider(spec, payload, config, timeout=0.01)

        self.assertEqual("", result["http_status"])
        self.assertIn("closed", result["api_error"])
        self.assertEqual("", result["response_text"])


if __name__ == "__main__":
    unittest.main()
