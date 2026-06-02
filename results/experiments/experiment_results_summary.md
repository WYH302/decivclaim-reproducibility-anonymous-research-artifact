# De-Civ Lite Experiment Results Summary

This local suite completes the first-paper deterministic experiments on the frozen `DeCivClaim-450` archive.

| Experiment | Status | Primary artifacts |
| --- | --- | --- |
| exp1_monte_carlo | complete | `tables/table2_main_simulation_results.csv`, `experiments/exp1_weight_sweep.csv`, `experiments/exp1_bias_adversarial_heatmap.csv`, ... |
| exp2_ablation | complete | `tables/table3_ablation_study.csv`, `plots/figure4_ablation_study.svg` |
| exp3_fever_end_to_end | complete | `tables/table4_fever_end_to_end.csv`, `plots/figure5_fever_end_to_end.svg` |
| exp4_hotpotqa_multi_hop | complete | `tables/table5_hotpotqa_multi_hop.csv`, `plots/figure5_hotpotqa_filtered_vs_raw.svg` |
| exp5_truthfulqa_holdout | complete | `experiments/exp5_truthfulqa_holdout.csv`, `tables/appendix_table_a1_truthfulqa.csv`, `plots/figure6_truthfulqa_holdout.svg` |
| exp6_ai_diversity | complete | `experiments/exp6_ai_diversity_correlated_error.csv`, `plots/figure7_ai_diversity.svg` |
| exp7_cost_latency | complete | `tables/table6_cost_latency_throughput.csv`, `plots/figure8_cost_latency.svg` |
| exp8_human_sanity_check | complete | `experiments/exp8_human_sanity_check_packet.csv`, `tables/table7_human_sanity_check_summary.csv`, `experiments/exp8_case_studies.md` |
| exp9_model_collapse_review | not_applicable | `experiments/exp9_model_collapse_claim_review.md` |
| exp10_mechanism_checks | complete | `tables/table10_mechanism_checks.csv` |

Boundary notes:

- No network access, external LLM API call, or hidden data download is used.
- Experiment 8 creates a human sanity-check packet; it does not claim external human labels were collected.
- Experiment 9 is marked not applicable because this paper version should downgrade strong model-collapse claims.