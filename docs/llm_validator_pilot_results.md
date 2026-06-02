# DeepSeek LLM Validator Pilot Results

The first 100-claim DeepSeek pilot used `data/processed/llm_validator_sample100.csv` and `deepseek-chat`.

Archived outputs:

- `results/experiments/llm_validator_pilot100_deepseek_chat.csv`
- `results/experiments/llm_validator_pilot100_deepseek_chat_summary.json`
- `results/experiments/llm_validator_prompt_ablation_summary.csv`

Summary:

- Accuracy: 0.6700
- False acceptance rate: 0.2800
- Parse failure rate: 0.0000
- Defer recall: 0.8800
- Revise recall: 0.0000

The run exposed a packet artifact: v1 revise cases were not clean repairable evidence cases. This motivated the corrected v2 packet and is reported as a diagnostic limitation.

