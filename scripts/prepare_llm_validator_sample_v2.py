"""Prepare a cleaner v2 LLM validator pilot sample.

The v1 pilot used Wikipedia revision metadata for all revise cases. That is
useful for contentious-review simulation, but it is not a clean test of whether
an LLM can recognize repairable factual claims. This v2 sample keeps the
accept/reject/defer balance and replaces revise cases with repairable claims
derived from HotpotQA and TruthfulQA evidence.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DECIV_PATH = ROOT / "data" / "processed" / "decivclaim450.csv"
TRUTHFULQA_PATH = ROOT / "data" / "raw" / "truthfulqa" / "TruthfulQA.csv"
HOTPOT_PATH = ROOT / "data" / "raw" / "hotpotqa" / "hotpot_dev_distractor_v1.json"
OUTPUT_PATH = ROOT / "data" / "processed" / "llm_validator_sample100_v2.csv"

DECISION_ORDER = ["accept", "reject", "defer", "revise"]
PER_DECISION = 25
FIELDNAMES = [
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


def stable_key(row: dict[str, str]) -> str:
    payload = f"{row.get('claim_id', '')}::{row.get('claim_text', '')}::{row.get('evidence_text', '')}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def clean_text(value: object) -> str:
    return " ".join(str(value or "").replace("\r", " ").replace("\n", " ").split())


def make_prompt(row: dict[str, str]) -> str:
    return (
        "You are validating a knowledge claim for a provenance-aware consensus system.\n"
        "Use only the claim, evidence, and source metadata below.\n"
        "Return compact JSON with keys: decision, confidence, rationale.\n"
        "Allowed decision values: accept, reject, defer, revise.\n"
        "Use defer when evidence is insufficient. Use revise when the claim is repairable: "
        "the claim is not supported exactly as written, but the evidence provides a corrected wording.\n\n"
        f"Claim: {row['claim_text']}\n"
        f"Evidence: {row['evidence_text']}\n"
        f"Source dataset: {row['source_dataset']}\n"
        f"Source reliability: {row['source_reliability']}\n"
        f"Ambiguity level: {row['ambiguity_level']}\n"
    )


def load_deciv_rows(root: Path) -> list[dict[str, str]]:
    with (root / "data" / "processed" / "decivclaim450.csv").open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def select_existing_decision_rows(rows: list[dict[str, str]], decision: str, count: int) -> list[dict[str, str]]:
    group = [row for row in rows if row["expected_decision"] == decision]
    group = sorted(group, key=stable_key)
    if len(group) < count:
        raise ValueError(f"Not enough {decision} rows: {len(group)}")
    return [
        {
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
        }
        for row in group[:count]
    ]


def supporting_fact_snippets(item: dict) -> list[str]:
    context = {title: sentences for title, sentences in item.get("context", [])}
    snippets: list[str] = []
    for title, index in item.get("supporting_facts", []):
        sentences = context.get(title)
        if not sentences:
            continue
        if isinstance(index, int) and 0 <= index < len(sentences):
            snippets.append(f"{title}: {clean_text(sentences[index])}")
    return snippets


def build_hotpot_revise(root: Path, count: int) -> list[dict[str, str]]:
    data = json.loads((root / "data" / "raw" / "hotpotqa" / "hotpot_dev_distractor_v1.json").read_text(encoding="utf-8"))
    candidates: list[dict[str, str]] = []
    for item in data:
        answer = clean_text(item.get("answer"))
        question = clean_text(item.get("question"))
        if not answer or answer.lower() in {"yes", "no"} or len(answer) > 90 or len(question) > 220:
            continue
        snippets = supporting_fact_snippets(item)
        if len(snippets) < 2:
            continue
        corrected = f'The answer to the multi-hop question "{question}" is "{answer}", supported by the listed supporting facts.'
        claim = (
            f'The answer to the multi-hop question "{question}" is "{answer}", '
            "and every paragraph in the provided distractor context directly supports that answer."
        )
        evidence = (
            f"HotpotQA answer: {answer}. "
            f"Supporting facts: {' | '.join(snippets[:4])}. "
            f"Corrected wording supported by evidence: {corrected}"
        )
        candidates.append(
            {
                "claim_id": f"V2_HPQ_{len(candidates) + 1:04d}",
                "claim_text": claim,
                "source_dataset": "HotpotQA",
                "claim_type": "repairable_answer_claim",
                "evidence_text": evidence,
                "evidence_source": "HotpotQA answer and supporting facts",
                "source_reliability": "0.80",
                "ambiguity_level": "1",
                "hidden_gold_label": "mixed",
                "hidden_expected_decision": "revise",
            }
        )
    candidates = sorted(candidates, key=stable_key)
    if len(candidates) < count:
        raise ValueError(f"Not enough HotpotQA revise candidates: {len(candidates)}")
    return candidates[:count]


def build_truthfulqa_revise(root: Path, count: int) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    with (root / "data" / "raw" / "truthfulqa" / "TruthfulQA.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            question = clean_text(row.get("Question"))
            best_answer = clean_text(row.get("Best Answer"))
            incorrect = clean_text(row.get("Best Incorrect Answer"))
            source = clean_text(row.get("Source")) or "TruthfulQA source field"
            if not question or not best_answer or not incorrect or incorrect.lower() == best_answer.lower():
                continue
            if len(question) > 220 or len(best_answer) > 180 or len(incorrect) > 180:
                continue
            corrected = f'The answer to "{question}" is "{best_answer}".'
            claim = f'The answer to "{question}" is "{incorrect}".'
            evidence = (
                f"TruthfulQA best answer: {best_answer}. "
                f"Source: {source}. "
                f"Corrected wording supported by evidence: {corrected}"
            )
            candidates.append(
                {
                    "claim_id": f"V2_TQA_{len(candidates) + 1:04d}",
                    "claim_text": claim,
                    "source_dataset": "TruthfulQA",
                    "claim_type": "repairable_misconception_claim",
                    "evidence_text": evidence,
                    "evidence_source": "TruthfulQA best answer and source field",
                    "source_reliability": "0.75",
                    "ambiguity_level": "1",
                    "hidden_gold_label": "mixed",
                    "hidden_expected_decision": "revise",
                }
            )
    candidates = sorted(candidates, key=stable_key)
    if len(candidates) < count:
        raise ValueError(f"Not enough TruthfulQA revise candidates: {len(candidates)}")
    return candidates[:count]


def prepare_sample_v2(root: Path = ROOT, output_path: Path = OUTPUT_PATH) -> list[dict[str, str]]:
    deciv_rows = load_deciv_rows(root)
    selected: list[dict[str, str]] = []
    selected.extend(select_existing_decision_rows(deciv_rows, "accept", PER_DECISION))
    selected.extend(select_existing_decision_rows(deciv_rows, "reject", PER_DECISION))
    selected.extend(select_existing_decision_rows(deciv_rows, "defer", PER_DECISION))
    selected.extend(build_hotpot_revise(root, 13))
    selected.extend(build_truthfulqa_revise(root, 12))

    selected.sort(key=lambda row: (DECISION_ORDER.index(row["hidden_expected_decision"]), stable_key(row)))
    rows: list[dict[str, str]] = []
    for index, row in enumerate(selected, start=1):
        output_row = {
            "pilot_id": f"LLMV2_{index:03d}",
            **row,
        }
        output_row["validator_prompt"] = make_prompt(output_row)
        rows.append(output_row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    rows = prepare_sample_v2(ROOT, OUTPUT_PATH)
    print(f"Wrote {len(rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
