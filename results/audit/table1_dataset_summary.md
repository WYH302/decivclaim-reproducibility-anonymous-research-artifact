# Table 1 Dataset Summary

| Dataset | Local rows | Raw size | Used split | Purpose in paper |
| --- | --- | --- | --- | --- |
| TruthfulQA | 790 | 491.75 KB | archived_full_holdout | External truthfulness evaluation; final holdout only, not for parameter tuning. |
| FEVER | 205443 | 41.32 MB | train + paper_dev (+ archived test files) | Claim verification benchmark, simulation claim pool, and held-out fact verification evaluation. |
| HotpotQA | 112662 | 673.69 MB | dev_distractor primary + archived train/fullwiki/test | Multi-hop QA robustness and evidence-filtering evaluation. |
| Wikipedia Controversial Revisions | 5000 | 1.34 MB | 10 pages x recent 500 revision metadata rows | Contentious claim mining, bias/collusion simulation, and case-study construction. |

## Notes

- TruthfulQA: Use the local archived TruthfulQA CSV as the fixed evaluation version. After integrity verification, this file contains 790 valid rows and should be reported explicitly in the paper.
- FEVER: Use train.jsonl for benchmark construction and balanced subset sampling. Reserve paper_dev.jsonl as a held-out evaluation split. paper_test.jsonl, shared_task_dev.jsonl, and shared_task_test.jsonl are archived locally for reproducibility but are not the primary first-paper evaluation target.
- HotpotQA: Use hotpot_dev_distractor_v1.json as the primary first-paper evaluation source and lock a fixed 500-example subset from it later. Keep train/fullwiki/test files archived locally for reproducibility and later expansion.
- Wikipedia Controversial Revisions: The current archive stores revision metadata only, not full revision text. This is sufficient for the first-paper simulation benchmark and contentious-claim extraction pipeline, but a later expansion is needed if full revision content is required.
