# DeCivClaim-450 Summary

- Version: `v1`
- Seed: `decivclaim450-v1-2026-05-14`
- Rows: `450`
- Output: `data\processed\decivclaim450.csv`
- SHA-256: `9742155ea1088c48f81e0ba1d0cba833d07508810555b9b7cf7b140da53e0333`

## Source Counts

| Source | Rows |
| --- | ---: |
| FEVER | 260 |
| TruthfulQA | 80 |
| HotpotQA | 80 |
| WikipediaRevision | 30 |

## Label Counts

| Gold label | Rows |
| --- | ---: |
| uncertain | 80 |
| true | 170 |
| false | 170 |
| mixed | 30 |

## Decision Counts

| Expected decision | Rows |
| --- | ---: |
| defer | 80 |
| accept | 170 |
| reject | 170 |
| revise | 30 |

## Notes

- FEVER records are a deterministic balanced sample from the train split.
- TruthfulQA records convert best incorrect answers into rejectable misconception claims.
- HotpotQA records convert dev-distractor QA examples into true multi-hop answer claims.
- WikipediaRevision records are metadata-only contentious cases for revise-oriented simulation, not factual ground truth.
