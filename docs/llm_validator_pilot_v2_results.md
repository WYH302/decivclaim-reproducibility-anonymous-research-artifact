# Corrected LLM Validator v2 Results

The corrected v2 sample is stored at `data/processed/llm_validator_sample100_v2.csv`. It balances accept, reject, defer, and revise examples and uses repairable evidence for revise cases.

Archived results:

- Baseline, revise-guided, and revise-fewshot outputs under `results/experiments/llm_validator_pilot100_v2_deepseek_chat_*`
- Summary table: `results/experiments/llm_validator_v2_prompt_ablation_summary.csv`

The v2 results show that clean repairable evidence makes `revise` recoverable, while false acceptance remains the main safety metric. These results remain single-model diagnostics and do not replace the hybrid consensus simulation.

