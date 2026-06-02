# LLM Validator Prompt Ablation

The prompt ablation compares baseline, revise-guided, and revise-fewshot prompts for the DeepSeek validator pilot.

V1 finding: the original sample produced weak revise behavior because revise cases were too closely tied to Wikipedia revision metadata rather than clean repairable evidence. This was treated as an artifact diagnosis, not a model failure claim.

V2 finding: after rebuilding the sample with repairable HotpotQA and TruthfulQA evidence, revise-aware prompts recover revise decisions more reliably. The archived summary is `results/experiments/llm_validator_v2_prompt_ablation_summary.csv`.

Reporting boundary: the ablation supports prompt and packet debugging only. It is not used as a production benchmark and is not mixed into the deterministic simulation tables.

