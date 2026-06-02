"""Prepare blinded human sanity-check annotation forms."""

from __future__ import annotations

import csv
from pathlib import Path


REVIEWERS = [f"R{i:02d}" for i in range(1, 11)]
ALLOWED_DECISIONS = "accept|reject|revise|defer"


FORM_FIELDS = [
    "reviewer_id",
    "case_id",
    "source_dataset",
    "claim_text",
    "evidence_text",
    "human_decision",
    "confidence_1_to_5",
    "evidence_sufficient",
    "rationale",
    "seconds_spent",
    "notes",
]

ANSWER_KEY_FIELDS = [
    "case_id",
    "source_dataset",
    "gold_label",
    "expected_decision",
    "manual_review_priority",
]


def read_packet(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_rows(packet_rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    form_rows: list[dict[str, str]] = []
    answer_rows: list[dict[str, str]] = []

    for row in packet_rows:
        answer_rows.append(
            {
                "case_id": row["case_id"],
                "source_dataset": row["source_dataset"],
                "gold_label": row["gold_label"],
                "expected_decision": row["expected_decision"],
                "manual_review_priority": row["manual_review_priority"],
            }
        )
        for reviewer_id in REVIEWERS:
            form_rows.append(
                {
                    "reviewer_id": reviewer_id,
                    "case_id": row["case_id"],
                    "source_dataset": row["source_dataset"],
                    "claim_text": row["claim_text"],
                    "evidence_text": row["evidence_text"],
                    "human_decision": "",
                    "confidence_1_to_5": "",
                    "evidence_sufficient": "",
                    "rationale": "",
                    "seconds_spent": "",
                    "notes": f"Decision must be one of: {ALLOWED_DECISIONS}",
                }
            )

    return form_rows, answer_rows


def prepare(root: Path) -> dict[str, Path]:
    packet_path = root / "results" / "experiments" / "exp8_human_sanity_check_packet.csv"
    output_dir = root / "data" / "processed" / "human_sanity_check_forms"
    combined_path = output_dir / "human_sanity_check_10x100_template.csv"
    answer_key_path = output_dir / "human_sanity_check_answer_key.csv"

    packet_rows = read_packet(packet_path)
    form_rows, answer_rows = build_rows(packet_rows)

    write_csv(combined_path, form_rows, FORM_FIELDS)
    write_csv(answer_key_path, answer_rows, ANSWER_KEY_FIELDS)

    for reviewer_id in REVIEWERS:
        reviewer_rows = [row for row in form_rows if row["reviewer_id"] == reviewer_id]
        write_csv(output_dir / f"human_sanity_check_{reviewer_id}.csv", reviewer_rows, FORM_FIELDS)

    return {
        "combined": combined_path,
        "answer_key": answer_key_path,
        "output_dir": output_dir,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    outputs = prepare(root)
    print(f"Wrote {outputs['combined']}")
    print(f"Wrote {outputs['answer_key']}")
    print(f"Wrote reviewer forms in {outputs['output_dir']}")


if __name__ == "__main__":
    main()
