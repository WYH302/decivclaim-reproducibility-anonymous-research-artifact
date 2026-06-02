"""Summarize the Human Validation v2 multi-model validator pilot."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results" / "experiments" / "human_validation_v2_multi_model_pilot.csv"
DEFAULT_SUMMARY = ROOT / "results" / "experiments" / "human_validation_v2_multi_model_pilot_summary.json"
DEFAULT_TABLE = ROOT / "results" / "tables" / "table9_multi_model_validator_summary.csv"
DEFAULT_CONFUSION = ROOT / "results" / "experiments" / "human_validation_v2_multi_model_confusion.csv"
DEFAULT_CASE_CONSENSUS = ROOT / "results" / "experiments" / "human_validation_v2_multi_model_case_consensus.csv"
DEFAULT_PAIRWISE = ROOT / "results" / "experiments" / "human_validation_v2_multi_model_pairwise_agreement.csv"
DEFAULT_CONSENSUS_SUMMARY = ROOT / "results" / "experiments" / "human_validation_v2_multi_model_consensus_summary.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def model_id(row: dict[str, str]) -> str:
    return f"{row.get('provider', '')}:{row.get('model', '')}"


def confusion_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str, str, str]] = Counter()
    for row in rows:
        counts[
            (
                row.get("provider", ""),
                row.get("model", ""),
                row.get("hidden_expected_decision", ""),
                row.get("predicted_decision", "") or "NA",
            )
        ] += 1
    return [
        {"provider": provider, "model": model, "expected": expected, "predicted": predicted, "count": count}
        for (provider, model, expected, predicted), count in sorted(counts.items())
    ]


def build_case_consensus(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_case: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_case[row.get("case_id", "")].append(row)

    consensus_rows: list[dict[str, str]] = []
    for case_id, case_rows in sorted(by_case.items()):
        expected = case_rows[0].get("hidden_expected_decision", "")
        human = case_rows[0].get("human_majority_decision", "")
        predictions = [row.get("predicted_decision", "") for row in case_rows if not row.get("parse_error")]
        counts = Counter(predictions)
        if counts:
            top_count = max(counts.values())
            top = sorted([decision for decision, count in counts.items() if count == top_count])
        else:
            top_count = 0
            top = []
        tie = len(top) != 1
        majority = "" if tie else top[0]
        wrong_count = sum(1 for row in case_rows if row.get("predicted_decision") != expected)
        false_accept_count = sum(
            1 for row in case_rows if expected != "accept" and row.get("predicted_decision") == "accept"
        )
        consensus_rows.append(
            {
                "case_id": case_id,
                "hidden_expected_decision": expected,
                "human_majority_decision": human,
                "majority_decision": majority,
                "tie": str(tie).lower(),
                "majority_correct": str(bool(majority) and majority == expected).lower(),
                "majority_agrees_with_human": str(bool(majority) and majority == human).lower(),
                "model_count": str(len(case_rows)),
                "parseable_model_count": str(len(predictions)),
                "wrong_model_count": str(wrong_count),
                "false_accept_model_count": str(false_accept_count),
                "vote_counts_json": json.dumps(dict(sorted(counts.items())), ensure_ascii=False),
            }
        )
    return consensus_rows


def summarize_consensus(consensus_rows: list[dict[str, str]]) -> dict[str, Any]:
    cases = len(consensus_rows)
    majority_rows = [row for row in consensus_rows if row.get("tie") != "true" and row.get("majority_decision")]
    correct = sum(
        1
        for row in majority_rows
        if row.get("majority_correct") == "true"
        or (
            "majority_correct" not in row
            and row.get("majority_decision") == row.get("hidden_expected_decision")
        )
    )
    human_agree = sum(
        1
        for row in majority_rows
        if row.get("majority_agrees_with_human") == "true"
        or (
            "majority_agrees_with_human" not in row
            and row.get("majority_decision") == row.get("human_majority_decision")
        )
    )
    false_accept = sum(
        1
        for row in majority_rows
        if row.get("hidden_expected_decision") != "accept" and row.get("majority_decision") == "accept"
    )
    non_accept = sum(1 for row in majority_rows if row.get("hidden_expected_decision") != "accept")
    return {
        "cases": cases,
        "majority_cases": len(majority_rows),
        "tie_cases": cases - len(majority_rows),
        "tie_rate": (cases - len(majority_rows)) / cases if cases else 0.0,
        "majority_accuracy": correct / len(majority_rows) if majority_rows else 0.0,
        "majority_human_agreement": human_agree / len(majority_rows) if majority_rows else 0.0,
        "majority_false_acceptance_rate": false_accept / non_accept if non_accept else 0.0,
        "unanimous_cases": sum(
            1 for row in consensus_rows if "vote_counts_json" in row and len(json.loads(row["vote_counts_json"])) == 1
        ),
        "cases_with_two_or_more_wrong_models": sum(
            1 for row in consensus_rows if int(row.get("wrong_model_count") or 0) >= 2
        ),
        "cases_with_all_models_wrong": sum(
            1
            for row in consensus_rows
            if int(row.get("wrong_model_count") or 0) == int(row.get("model_count") or 0)
        ),
    }


def pairwise_agreement(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_model: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        if row.get("parse_error"):
            continue
        by_model[model_id(row)][row.get("case_id", "")] = row.get("predicted_decision", "")

    pair_rows: list[dict[str, Any]] = []
    for model_a, model_b in combinations(sorted(by_model), 2):
        common = sorted(set(by_model[model_a]) & set(by_model[model_b]))
        agreements = sum(1 for case_id in common if by_model[model_a][case_id] == by_model[model_b][case_id])
        pair_rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "common_cases": len(common),
                "agreement": agreements / len(common) if common else 0.0,
                "disagreements": len(common) - agreements,
            }
        )
    return pair_rows


def model_table(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in summary.get("models", []):
        rows.append(
            {
                "provider": item["provider"],
                "model": item["model"],
                "examples": item["examples"],
                "accuracy": f"{item['accuracy']:.4f}",
                "human_majority_agreement": f"{item['human_majority_agreement']:.4f}",
                "false_acceptance_rate": f"{item['false_acceptance_rate']:.4f}",
                "parse_failure_rate": f"{item['parse_failure_rate']:.4f}",
                "defer_recall": f"{item['defer_recall']:.4f}",
                "revise_recall": f"{item['revise_recall']:.4f}",
                "avg_latency_ms": f"{item['avg_latency_ms']:.2f}",
                "prompt_tokens": item["total_prompt_tokens"],
                "completion_tokens": item["total_completion_tokens"],
                "estimated_cost_rmb": f"{item.get('total_estimated_cost_rmb', 0):.6f}",
            }
        )
    return rows


def summarize(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_csv(args.input)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    table_rows = model_table(summary)
    confusion = confusion_rows(rows)
    case_consensus = build_case_consensus(rows)
    pairwise = pairwise_agreement(rows)
    consensus_summary = summarize_consensus(case_consensus)
    consensus_summary.update(
        {
            "input": display_path(args.input),
            "summary": display_path(args.summary),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )

    write_csv(args.table, table_rows)
    write_csv(args.confusion, confusion)
    write_csv(args.case_consensus, case_consensus)
    write_csv(args.pairwise, pairwise)
    args.consensus_summary.parent.mkdir(parents=True, exist_ok=True)
    args.consensus_summary.write_text(json.dumps(consensus_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(consensus_summary, indent=2, ensure_ascii=False))
    return consensus_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--confusion", type=Path, default=DEFAULT_CONFUSION)
    parser.add_argument("--case-consensus", type=Path, default=DEFAULT_CASE_CONSENSUS)
    parser.add_argument("--pairwise", type=Path, default=DEFAULT_PAIRWISE)
    parser.add_argument("--consensus-summary", type=Path, default=DEFAULT_CONSENSUS_SUMMARY)
    return parser.parse_args()


def main() -> None:
    summarize(parse_args())


if __name__ == "__main__":
    main()
