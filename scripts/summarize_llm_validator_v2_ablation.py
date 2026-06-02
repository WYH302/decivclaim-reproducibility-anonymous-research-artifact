"""Summarize the v2 DeepSeek validator prompt ablation artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path


LABELS = ("accept", "reject", "defer", "revise")
VARIANTS = ("baseline", "revise_guided", "revise_fewshot")


def summarize(root: Path) -> list[dict[str, str]]:
    experiments = root / "results" / "experiments"
    rows: list[dict[str, str]] = []

    for variant in VARIANTS:
        csv_path = experiments / f"llm_validator_pilot100_v2_deepseek_chat_{variant}.csv"
        summary_path = experiments / f"llm_validator_pilot100_v2_deepseek_chat_{variant}_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        records = list(csv.DictReader(csv_path.open(encoding="utf-8")))

        confusion = {expected: {predicted: 0 for predicted in LABELS} for expected in LABELS}
        for record in records:
            expected = record["hidden_expected_decision"]
            predicted = record["predicted_decision"]
            if predicted not in LABELS:
                predicted = "defer"
            confusion[expected][predicted] += 1

        row: dict[str, str] = {
            "prompt_variant": variant,
            "sample": "llm_validator_sample100_v2",
            "examples": str(summary["examples"]),
            "accuracy": f"{summary['accuracy']:.4f}",
            "false_acceptance_rate": f"{summary['false_acceptance_rate']:.4f}",
            "parse_failure_rate": f"{summary['parse_failure_rate']:.4f}",
            "defer_recall": f"{summary['defer_recall']:.4f}",
            "revise_recall": f"{summary['revise_recall']:.4f}",
            "avg_latency_ms": f"{summary['avg_latency_ms']:.2f}",
            "total_prompt_tokens": str(summary["total_prompt_tokens"]),
            "total_completion_tokens": str(summary["total_completion_tokens"]),
            "total_estimated_cost_rmb": f"{summary['total_estimated_cost_rmb']:.6f}",
        }
        for expected in LABELS:
            row[f"confusion_{expected}"] = ";".join(
                f"{predicted}:{confusion[expected][predicted]}" for predicted in LABELS
            )
        rows.append(row)

    return rows


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output_path = root / "results" / "experiments" / "llm_validator_v2_prompt_ablation_summary.csv"
    rows = summarize(root)

    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {output_path}")
    for row in rows:
        print(
            row["prompt_variant"],
            row["accuracy"],
            row["false_acceptance_rate"],
            row["defer_recall"],
            row["revise_recall"],
        )


if __name__ == "__main__":
    main()
