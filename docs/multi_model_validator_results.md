# Multi-Model Validator Results

The completed four-model diagnostic runs the Human Validation v2 model-facing packet through four configured validator routes using the same revise-guided prompt family.

Archived outputs:

- Full output: `results/experiments/human_validation_v2_four_model_pilot100.csv`
- Default output copy: `results/experiments/human_validation_v2_multi_model_pilot.csv`
- Summary: `results/experiments/human_validation_v2_multi_model_pilot_summary.json`
- Model table: `results/tables/table9_multi_model_validator_summary.csv`
- Confusion table: `results/experiments/human_validation_v2_multi_model_confusion.csv`
- Case consensus: `results/experiments/human_validation_v2_multi_model_case_consensus.csv`
- Consensus summary: `results/experiments/human_validation_v2_multi_model_consensus_summary.json`

The run contains 400 API calls over 100 cases per model, with zero provider failures and zero parse failures in the archived result. Three validators reach 0.8400 hidden-label accuracy and the strongest validator reaches 0.9800. Four-model majority decisions are non-tied on 91 cases and reach 0.9780 accuracy with 0.0000 false acceptance. Treating the nine tied cases as `defer` gives all-case accuracy 0.9300 with 0.0000 false acceptance.

The result is reported as a real-validator diagnostic. It is not a standardized vendor benchmark and does not replace the deterministic hybrid-consensus simulations.

