# Human Sanity Check 10-Annotator Protocol

The initial human sanity check used a 100-case packet with 10 blinded reviewer forms. Reviewers selected one of `accept`, `reject`, `revise`, or `defer` without web search or discussion.

Artifacts:

- Forms: `data/processed/human_sanity_check_forms/human_sanity_check_R01.csv` through `human_sanity_check_R10.csv`
- Answer key: `data/processed/human_sanity_check_forms/human_sanity_check_answer_key.csv`
- Filled labels: `data/processed/human_sanity_check_forms/human_sanity_check_10x100_filled.csv`
- Summary: `results/experiments/human_sanity_check_10x100_summary.json`

The main finding was diagnostic: reviewers strongly agreed with each other but often rejected hidden proxy labels because the packet exposed evidence references and revision metadata rather than complete evidence passages. The paper reports this as evidence-binding feedback, not as simple human inaccuracy.

