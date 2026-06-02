# Human Validation v2 DeepSeek Pilot Results

The Human Validation v2 DeepSeek run evaluates `deepseek-chat` on the corrected 100-case v2 packet with the revise-guided prompt.

Archived outputs:

- `results/experiments/human_validation_v2_pilot100_deepseek_chat_revise_guided.csv`
- `results/experiments/human_validation_v2_pilot100_deepseek_chat_revise_guided_summary.json`

Summary:

- Accuracy: 0.8500
- False acceptance rate: 0.0727
- Parse failure rate: 0.0000
- Defer recall: 0.5333
- Revise recall: 0.6000

This run is a single-model diagnostic. It demonstrates that the corrected packet and JSON-only prompt can be executed cleanly, but it is not the paper's main consensus benchmark.

