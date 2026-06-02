# Multi-Model Validator Protocol

The multi-model runner is `scripts/run_multi_model_validator_pilot.py`. It evaluates the same Human Validation v2 model-facing packet across configured provider/model routes.

Supported route styles in the runner include DeepSeek, OpenAI-compatible, Anthropic, Gemini-style, and Responses-compatible validators. Each call records provider, model, prompt, raw response, parsed decision, latency, token usage, parse status, hidden-label accuracy, and agreement with the completed human majority.

Operational rules:

- Run a 10-case smoke test before a full 100-case run.
- Require clean JSON parsing before replacing archived results.
- Load API keys from environment variables only.
- Do not report provider-specific results as a standardized vendor benchmark.

Default input: `data/processed/human_validation_v2/human_validation_v2_llm_sample.csv`.

