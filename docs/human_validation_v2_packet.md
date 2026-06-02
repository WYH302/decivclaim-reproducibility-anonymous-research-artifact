# Human Validation v2 Packet

Human Validation v2 rebuilds the human/LLM diagnostic packet after the first sanity check exposed evidence-binding flaws.

Packet artifacts:

- `data/processed/human_validation_v2/human_validation_v2_packet.csv`
- `data/processed/human_validation_v2/human_validation_v2_answer_key.csv`
- `data/processed/human_validation_v2/human_validation_v2_summary.json`
- Reviewer forms under `data/processed/human_validation_v2/reviewer_forms/`

The packet has 100 cases: 45 accept, 30 reject, 15 defer, and 10 revise. It uses readable HotpotQA and TruthfulQA passages, excludes FEVER evidence references and Wikipedia revision metadata, and includes repairable false-support clauses for revise cases.

This packet is a diagnostic substrate for checking whether humans and LLM validators can use the four-way decision space. It is not a representative human-subject study or a production moderation benchmark.

