"""Summarize real-validator replay on the Human Validation v2 packet.

The replay uses existing blinded human annotations and LLM validator outputs.
Target-case labels are never used by the replay rules; the leave-one-out
reputation baseline uses the other 99 cases as historical calibration.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HUMAN = ROOT / "data" / "processed" / "human_validation_v2" / "human_validation_v2_10x100_filled.csv"
DEFAULT_LLM = ROOT / "results" / "experiments" / "human_validation_v2_multi_model_pilot.csv"
DEFAULT_PACKET = ROOT / "data" / "processed" / "human_validation_v2" / "human_validation_v2_packet.csv"
DEFAULT_TABLE = ROOT / "results" / "tables" / "table11_real_validator_replay.csv"

DECISIONS = {"accept", "reject", "revise", "defer"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def majority(labels: list[str], tie_decision: str = "defer") -> str:
    counts = Counter(label for label in labels if label in DECISIONS)
    if not counts:
        return tie_decision
    top_count = max(counts.values())
    top_labels = sorted(label for label, count in counts.items() if count == top_count)
    return top_labels[0] if len(top_labels) == 1 else tie_decision


def generic_majority(labels: list[str], tie_decision: str) -> str:
    counts = Counter(label for label in labels if label)
    if not counts:
        return tie_decision
    top_count = max(counts.values())
    top_labels = sorted(label for label, count in counts.items() if count == top_count)
    return top_labels[0] if len(top_labels) == 1 else tie_decision


def metric_summary(predictions: dict[str, str], expected: dict[str, str]) -> dict[str, float]:
    cases = sorted(expected)
    correct = sum(predictions[case_id] == expected[case_id] for case_id in cases)
    non_accept = [case_id for case_id in cases if expected[case_id] != "accept"]
    false_accepts = sum(
        expected[case_id] != "accept" and predictions[case_id] == "accept" for case_id in cases
    )
    defer_cases = [case_id for case_id in cases if expected[case_id] == "defer"]
    revise_cases = [case_id for case_id in cases if expected[case_id] == "revise"]
    return {
        "cases": float(len(cases)),
        "accuracy": correct / len(cases) if cases else 0.0,
        "false_acceptance_rate": false_accepts / len(non_accept) if non_accept else 0.0,
        "defer_recall": sum(predictions[case_id] == "defer" for case_id in defer_cases) / len(defer_cases)
        if defer_cases
        else 0.0,
        "revise_recall": sum(predictions[case_id] == "revise" for case_id in revise_cases) / len(revise_cases)
        if revise_cases
        else 0.0,
    }


def model_key(row: dict[str, str]) -> str:
    return f"{row.get('provider', '')}:{row.get('model', '')}"


def group_inputs(
    human_rows: list[dict[str, str]], llm_rows: list[dict[str, str]]
) -> tuple[
    dict[str, list[dict[str, str]]],
    dict[str, list[dict[str, str]]],
    dict[str, dict[str, str]],
    dict[str, str],
]:
    humans_by_case: dict[str, list[dict[str, str]]] = defaultdict(list)
    llms_by_case: dict[str, list[dict[str, str]]] = defaultdict(list)
    validators: dict[str, dict[str, str]] = defaultdict(dict)
    expected: dict[str, str] = {}

    for row in human_rows:
        case_id = row.get("case_id", "")
        decision = row.get("human_decision", "").strip().lower()
        if case_id and decision in DECISIONS:
            humans_by_case[case_id].append(row)
            validators[f"H:{row.get('reviewer_id', '')}"][case_id] = decision

    for row in llm_rows:
        case_id = row.get("case_id", "")
        decision = row.get("predicted_decision", "").strip().lower()
        if row.get("parse_error") or not case_id or decision not in DECISIONS:
            continue
        llms_by_case[case_id].append(row)
        validators[f"A:{model_key(row)}"][case_id] = decision
        expected[case_id] = row.get("hidden_expected_decision", "").strip().lower()

    return humans_by_case, llms_by_case, validators, expected


def evidence_side_decision(
    case_id: str,
    humans_by_case: dict[str, list[dict[str, str]]],
    packet_by_case: dict[str, dict[str, str]],
    human_majority: str,
    llm_majority: str,
) -> str:
    packet = packet_by_case[case_id]
    reliability = float(packet.get("source_reliability", "0"))
    ambiguity = int(packet.get("ambiguity_level", "0"))
    evidence_votes = [row.get("evidence_sufficient", "").strip().lower() for row in humans_by_case[case_id]]
    evidence_sufficient = generic_majority(evidence_votes, tie_decision="partial")

    if evidence_sufficient == "no" or reliability < 0.72:
        return "defer"
    if evidence_sufficient == "partial" or ambiguity >= 2:
        return "revise" if "revise" in {human_majority, llm_majority} else "defer"
    if human_majority == llm_majority:
        return human_majority
    if "defer" in {human_majority, llm_majority}:
        return "defer"
    if "revise" in {human_majority, llm_majority}:
        return "revise"
    return human_majority


def reputation_weighted_predictions(
    validators: dict[str, dict[str, str]], expected: dict[str, str]
) -> dict[str, str]:
    predictions: dict[str, str] = {}
    for case_id in sorted(expected):
        scores: Counter[str] = Counter()
        for validator_id, by_case in validators.items():
            if case_id not in by_case:
                continue
            calibration_cases = [other for other in expected if other != case_id and other in by_case]
            if calibration_cases:
                reliability = sum(by_case[other] == expected[other] for other in calibration_cases) / len(
                    calibration_cases
                )
            else:
                reliability = 0.5
            scores[by_case[case_id]] += max(0.01, reliability)
        if scores:
            top_score = max(scores.values())
            top_labels = sorted(label for label, score in scores.items() if abs(score - top_score) < 1e-12)
            predictions[case_id] = top_labels[0] if len(top_labels) == 1 else "defer"
        else:
            predictions[case_id] = "defer"
    return predictions


def deciv_predictions(
    humans_by_case: dict[str, list[dict[str, str]]],
    llms_by_case: dict[str, list[dict[str, str]]],
    packet_by_case: dict[str, dict[str, str]],
    expected: dict[str, str],
    adaptive: bool,
) -> dict[str, str]:
    predictions: dict[str, str] = {}
    for case_id in sorted(expected):
        human_labels = [row["human_decision"].strip().lower() for row in humans_by_case[case_id]]
        llm_labels = [row["predicted_decision"].strip().lower() for row in llms_by_case[case_id]]
        human_vote = majority(human_labels)
        llm_vote = majority(llm_labels, tie_decision="defer")
        evidence_vote = evidence_side_decision(case_id, humans_by_case, packet_by_case, human_vote, llm_vote)
        packet = packet_by_case[case_id]
        reliability = float(packet.get("source_reliability", "0"))
        ambiguity = int(packet.get("ambiguity_level", "0")) / 3
        ai_counts = Counter(llm_labels)
        ai_agreement = max(ai_counts.values()) / len(llm_labels) if llm_labels else 1.0

        if adaptive:
            w_h = 0.30 + 0.08 * ambiguity + 0.04 * (1 - reliability)
            w_a = 0.42 - 0.10 * ai_agreement - 0.04 * ambiguity
            w_e = 0.28 + 0.08 * reliability - 0.02 * ambiguity
            total_weight = w_h + w_a + w_e
            w_h, w_a, w_e = w_h / total_weight, w_a / total_weight, w_e / total_weight
        else:
            w_h, w_a, w_e = 0.38, 0.38, 0.24

        scores: Counter[str] = Counter()
        for label in human_labels:
            scores[label] += w_h / len(human_labels)
        for label in llm_labels:
            scores[label] += w_a / len(llm_labels)
        scores[evidence_vote] += w_e

        top_score = max(scores.values())
        top_labels = sorted(label for label, score in scores.items() if abs(score - top_score) < 1e-12)
        sorted_scores = sorted(scores.values(), reverse=True)
        margin = top_score - (sorted_scores[1] if len(sorted_scores) > 1 else 0.0)

        if adaptive and (reliability < 0.75 or ambiguity >= 2 / 3) and margin < 0.08:
            predictions[case_id] = "revise" if "revise" in {evidence_vote, human_vote, llm_vote} else "defer"
        else:
            predictions[case_id] = top_labels[0] if len(top_labels) == 1 else "defer"
    return predictions


def format_metric(value: float) -> str:
    return f"{value:.4f}"


def summarize_replay(
    human_path: Path = DEFAULT_HUMAN,
    llm_path: Path = DEFAULT_LLM,
    packet_path: Path = DEFAULT_PACKET,
    table_path: Path = DEFAULT_TABLE,
) -> list[dict[str, str]]:
    human_rows = read_csv(human_path)
    llm_rows = read_csv(llm_path)
    packet_by_case = {row["case_id"]: row for row in read_csv(packet_path)}
    humans_by_case, llms_by_case, validators, expected = group_inputs(human_rows, llm_rows)

    human_majority = {
        case_id: majority([row["human_decision"].strip().lower() for row in rows])
        for case_id, rows in humans_by_case.items()
    }
    llm_majority = {
        case_id: majority([row["predicted_decision"].strip().lower() for row in rows], tie_decision="defer")
        for case_id, rows in llms_by_case.items()
    }
    unweighted_human_llm = {
        case_id: majority(
            [row["human_decision"].strip().lower() for row in humans_by_case[case_id]]
            + [row["predicted_decision"].strip().lower() for row in llms_by_case[case_id]],
            tie_decision="defer",
        )
        for case_id in expected
    }
    reputation_weighted = reputation_weighted_predictions(validators, expected)
    fixed_deciv = deciv_predictions(humans_by_case, llms_by_case, packet_by_case, expected, adaptive=False)
    adaptive_deciv = deciv_predictions(humans_by_case, llms_by_case, packet_by_case, expected, adaptive=True)

    methods = [
        ("Human majority", human_majority, "10 human annotations"),
        ("LLM majority, ties->defer", llm_majority, "4 LLM validators, all cases"),
        ("Unweighted H+LLM majority", unweighted_human_llm, "14 validator votes"),
        ("Rep.-weighted vote (LOO)", reputation_weighted, "leave-one-out reliability"),
        ("Fixed De-Civ replay", fixed_deciv, "fixed H/A/E weights"),
        ("Adaptive De-Civ replay", adaptive_deciv, "metadata-aware H/A/E weights"),
    ]
    rows: list[dict[str, str]] = []
    for method, predictions, note in methods:
        summary = metric_summary(predictions, expected)
        rows.append(
            {
                "method": method,
                "cases": str(int(summary["cases"])),
                "accuracy": format_metric(summary["accuracy"]),
                "false_acceptance_rate": format_metric(summary["false_acceptance_rate"]),
                "defer_recall": format_metric(summary["defer_recall"]),
                "revise_recall": format_metric(summary["revise_recall"]),
                "note": note,
            }
        )

    write_csv(table_path, rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", type=Path, default=DEFAULT_HUMAN)
    parser.add_argument("--llm", type=Path, default=DEFAULT_LLM)
    parser.add_argument("--packet", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = summarize_replay(args.human, args.llm, args.packet, args.table)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
