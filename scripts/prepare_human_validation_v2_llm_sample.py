"""Prepare a real-LLM validator sample from the Human Validation v2 packet.

This sample is not a result. It is the blinded model-facing input that can be
passed to ``run_deepseek_validator_pilot.py`` or another real LLM validator
runner. Hidden labels are retained as CSV columns for offline scoring, but are
not placed in validator prompts.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "data" / "processed" / "human_validation_v2"
DEFAULT_PACKET_PATH = DEFAULT_INPUT_DIR / "human_validation_v2_packet.csv"
DEFAULT_ANSWER_KEY_PATH = DEFAULT_INPUT_DIR / "human_validation_v2_answer_key.csv"
DEFAULT_OUTPUT_PATH = DEFAULT_INPUT_DIR / "human_validation_v2_llm_sample.csv"
DEFAULT_SUMMARY_PATH = DEFAULT_INPUT_DIR / "human_validation_v2_llm_sample_summary.json"

ALLOWED_DECISIONS = {"accept", "reject", "defer", "revise"}
DECISION_ORDER = ["accept", "reject", "defer", "revise"]
FIELDNAMES = [
    "pilot_id",
    "case_id",
    "claim_id",
    "source_dataset",
    "source_record_id",
    "claim_type",
    "claim_text",
    "evidence_text",
    "evidence_source",
    "source_url",
    "source_reliability",
    "ambiguity_level",
    "hidden_gold_label",
    "hidden_expected_decision",
    "validator_prompt",
]

PROMPT_HIDDEN_FIELD_TERMS = [
    "hidden_expected_decision",
    "hidden_gold_label",
    "construction_method",
    "hidden_notes",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def clean_text(value: object) -> str:
    return " ".join(str(value or "").replace("\r", " ").replace("\n", " ").split())


def make_prompt(row: dict[str, str]) -> str:
    source_url = row.get("source_url", "").strip() or "not provided"
    return (
        "You are validating a knowledge claim for a provenance-aware consensus system.\n"
        "Use only the claim, evidence passage, and public source metadata below.\n"
        "Return compact JSON with keys: decision, confidence, rationale.\n"
        "Allowed decision values: accept, reject, defer, revise.\n"
        "Use accept when the evidence supports the claim as written.\n"
        "Use reject when the evidence contradicts the claim.\n"
        "Use revise when the claim is repairable: the evidence does not support the claim exactly as written, "
        "but it provides corrected wording or a narrower supported version.\n"
        "Use defer when the evidence is readable but insufficient, incomplete, or ambiguous.\n\n"
        f"Case ID: {row['case_id']}\n"
        f"Claim: {row['claim_text']}\n"
        f"Evidence passage: {row['evidence_text']}\n"
        f"Evidence source: {row['evidence_source']}\n"
        f"Source dataset: {row['source_dataset']}\n"
        f"Source URL: {source_url}\n"
        f"Source reliability score: {row['source_reliability']}\n"
        f"Ambiguity level: {row['ambiguity_level']}\n"
    )


def load_answer_key(answer_key_path: Path) -> dict[str, dict[str, str]]:
    answer_rows = read_csv(answer_key_path)
    answer_key: dict[str, dict[str, str]] = {}
    for row in answer_rows:
        case_id = row.get("case_id", "")
        if not case_id:
            raise ValueError("Answer key row missing case_id")
        if case_id in answer_key:
            raise ValueError(f"Duplicate answer key case_id: {case_id}")
        decision = row.get("hidden_expected_decision", "")
        if decision not in ALLOWED_DECISIONS:
            raise ValueError(f"Invalid hidden_expected_decision for {case_id}: {decision}")
        answer_key[case_id] = row
    return answer_key


def build_rows(packet_rows: list[dict[str, str]], answer_key: dict[str, dict[str, str]]) -> list[dict[str, str]]:
    output_rows: list[dict[str, str]] = []
    for index, packet_row in enumerate(packet_rows, start=1):
        case_id = packet_row.get("case_id", "")
        if not case_id:
            raise ValueError("Packet row missing case_id")
        if case_id not in answer_key:
            raise ValueError(f"Missing answer key row for {case_id}")
        answer_row = answer_key[case_id]
        output_row = {
            "pilot_id": f"HV2LLM_{index:03d}",
            "case_id": case_id,
            "claim_id": case_id,
            "source_dataset": clean_text(packet_row.get("source_dataset")),
            "source_record_id": clean_text(packet_row.get("source_record_id")),
            "claim_type": clean_text(packet_row.get("claim_type")),
            "claim_text": clean_text(packet_row.get("claim_text")),
            "evidence_text": clean_text(packet_row.get("evidence_text")),
            "evidence_source": clean_text(packet_row.get("evidence_source")),
            "source_url": clean_text(packet_row.get("source_url")),
            "source_reliability": clean_text(packet_row.get("source_reliability")),
            "ambiguity_level": clean_text(packet_row.get("ambiguity_level")),
            "hidden_gold_label": clean_text(answer_row.get("hidden_gold_label")),
            "hidden_expected_decision": clean_text(answer_row.get("hidden_expected_decision")),
        }
        output_row["validator_prompt"] = make_prompt(output_row)
        output_rows.append(output_row)

    if set(answer_key) != {row["case_id"] for row in output_rows}:
        missing_public_rows = sorted(set(answer_key) - {row["case_id"] for row in output_rows})
        raise ValueError(f"Answer key contains rows not present in packet: {missing_public_rows[:5]}")
    return output_rows


def display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def build_summary(rows: list[dict[str, str]], output_path: Path, answer_key_path: Path, root: Path) -> dict:
    decision_counts = Counter(row["hidden_expected_decision"] for row in rows)
    source_counts = Counter(row["source_dataset"] for row in rows)
    claim_type_counts = Counter(row["claim_type"] for row in rows)
    hidden_leaks = sum(
        1
        for row in rows
        if any(term in row["validator_prompt"] for term in PROMPT_HIDDEN_FIELD_TERMS)
    )
    prompts_with_claim_and_evidence = sum(
        1 for row in rows if row["claim_text"] in row["validator_prompt"] and row["evidence_text"] in row["validator_prompt"]
    )
    return {
        "dataset": "Human Validation v2 LLM sample",
        "version": "human-validation-v2-llm",
        "status": "prepared_for_real_llm_validation_not_yet_a_result",
        "rows": len(rows),
        "source_counts": dict(source_counts),
        "expected_decision_counts": {
            decision: decision_counts.get(decision, 0) for decision in DECISION_ORDER if decision_counts.get(decision, 0)
        },
        "claim_type_counts": dict(claim_type_counts),
        "prompt_hidden_field_leaks": hidden_leaks,
        "prompts_with_claim_and_evidence": prompts_with_claim_and_evidence,
        "output_path": display_path(output_path, root),
        "answer_key_path": display_path(answer_key_path, root),
        "note": (
            "Hidden labels are available only for offline scoring. They are not inserted into validator_prompt."
        ),
    }


def prepare_human_validation_v2_llm_sample(
    root: Path = ROOT,
    output_path: Path | None = None,
    summary_path: Path | None = None,
) -> list[dict[str, str]]:
    input_dir = root / "data" / "processed" / "human_validation_v2"
    packet_path = input_dir / "human_validation_v2_packet.csv"
    answer_key_path = input_dir / "human_validation_v2_answer_key.csv"
    output_path = output_path or input_dir / "human_validation_v2_llm_sample.csv"
    summary_path = summary_path or input_dir / "human_validation_v2_llm_sample_summary.json"

    packet_rows = read_csv(packet_path)
    answer_key = load_answer_key(answer_key_path)
    rows = build_rows(packet_rows, answer_key)
    write_csv(output_path, rows, FIELDNAMES)
    summary = build_summary(rows, output_path, answer_key_path, root)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def main() -> None:
    rows = prepare_human_validation_v2_llm_sample(ROOT, DEFAULT_OUTPUT_PATH, DEFAULT_SUMMARY_PATH)
    print(f"Wrote {len(rows)} rows to {DEFAULT_OUTPUT_PATH}")
    print(f"Wrote summary to {DEFAULT_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
