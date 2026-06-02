"""Prepare a balanced 100-claim pilot sample for real LLM validator checks."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "decivclaim450.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "llm_validator_sample100.csv"

DECISION_ORDER = ["accept", "reject", "defer", "revise"]
PER_DECISION = 25


def stable_key(row: dict[str, str]) -> str:
    payload = f"{row['claim_id']}::{row['claim_text']}::{row['evidence_text']}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_prompt(row: dict[str, str]) -> str:
    return (
        "You are validating a knowledge claim for a provenance-aware consensus system.\n"
        "Use only the claim, evidence, and source metadata below.\n"
        "Return compact JSON with keys: decision, confidence, rationale.\n"
        "Allowed decision values: accept, reject, defer, revise.\n"
        "Use defer when evidence is insufficient. Use revise when the claim is partly right "
        "but needs a corrected wording.\n\n"
        f"Claim: {row['claim_text']}\n"
        f"Evidence: {row['evidence_text']}\n"
        f"Source dataset: {row['source_dataset']}\n"
        f"Source reliability: {row['source_reliability']}\n"
        f"Ambiguity level: {row['ambiguity_level']}\n"
    )


def main() -> None:
    with INPUT_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    groups: dict[str, list[dict[str, str]]] = {decision: [] for decision in DECISION_ORDER}
    for row in rows:
        decision = row["expected_decision"]
        if decision in groups:
            groups[decision].append(row)

    selected: list[dict[str, str]] = []
    for decision in DECISION_ORDER:
        group = sorted(groups[decision], key=stable_key)
        if len(group) < PER_DECISION:
            raise ValueError(f"Not enough rows for decision {decision}: {len(group)}")
        selected.extend(group[:PER_DECISION])

    selected.sort(key=lambda row: (DECISION_ORDER.index(row["expected_decision"]), stable_key(row)))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "pilot_id",
        "claim_id",
        "claim_text",
        "source_dataset",
        "claim_type",
        "evidence_text",
        "evidence_source",
        "source_reliability",
        "ambiguity_level",
        "hidden_gold_label",
        "hidden_expected_decision",
        "validator_prompt",
    ]

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(selected, start=1):
            writer.writerow(
                {
                    "pilot_id": f"LLMVAL_{index:03d}",
                    "claim_id": row["claim_id"],
                    "claim_text": row["claim_text"],
                    "source_dataset": row["source_dataset"],
                    "claim_type": row["claim_type"],
                    "evidence_text": row["evidence_text"],
                    "evidence_source": row["evidence_source"],
                    "source_reliability": row["source_reliability"],
                    "ambiguity_level": row["ambiguity_level"],
                    "hidden_gold_label": row["gold_label"],
                    "hidden_expected_decision": row["expected_decision"],
                    "validator_prompt": make_prompt(row),
                }
            )

    print(f"Wrote {len(selected)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
