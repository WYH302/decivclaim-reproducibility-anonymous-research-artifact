# LLM Validator Protocol

Status: completed for the archived local package.

The LLM validator tasks use blinded prompts generated from processed claim packets. Prompts include public claim text, evidence text, source metadata, and the four allowed decisions: `accept`, `reject`, `revise`, and `defer`. Hidden answer-key fields and expected decisions are excluded from model prompts.

The first DeepSeek pilot used `data/processed/llm_validator_sample100.csv`; the corrected v2 pilot uses `data/processed/llm_validator_sample100_v2.csv` and replaces metadata-only revise cases with repairable evidence cases. Provider credentials are loaded from environment variables only. API keys must not be written into source, data, Markdown, LaTeX, or CSV files.

Primary archived outputs:

- `results/experiments/llm_validator_pilot100_deepseek_chat.csv`
- `results/experiments/llm_validator_pilot100_deepseek_chat_summary.json`
- `results/experiments/llm_validator_v2_prompt_ablation_summary.csv`

The pilot is reported as a diagnostic integration check, not as the main evidence for De-Civ Lite.

