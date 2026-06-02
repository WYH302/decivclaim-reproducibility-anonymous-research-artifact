"""Summarize completed Human Validation v2 annotations."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


DECISIONS = {"accept", "reject", "revise", "defer"}
EVIDENCE_VALUES = {"yes", "no", "partial"}
REVIEWERS = [f"R{i:02d}" for i in range(1, 11)]

FORM_FIELDS = [
    "reviewer_id",
    "case_id",
    "source_dataset",
    "source_record_id",
    "claim_type",
    "claim_text",
    "evidence_text",
    "evidence_source",
    "source_url",
    "source_reliability",
    "ambiguity_level",
    "human_decision",
    "confidence_1_to_5",
    "evidence_sufficient",
    "rationale",
    "seconds_spent",
    "notes",
]

CASE_SUMMARY_FIELDS = [
    "case_id",
    "source_dataset",
    "claim_type",
    "expected_decision",
    "llm_decision",
    "majority_decision",
    "majority_count",
    "annotations",
    "pairwise_agreement",
    "mean_confidence",
    "accept",
    "reject",
    "revise",
    "defer",
]

HIDDEN_FIELDS = {
    "hidden_gold_label",
    "hidden_expected_decision",
    "construction_method",
    "hidden_notes",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def normalize_row(row: dict[str, str]) -> dict[str, str]:
    normalized = dict(row)
    for field in ["reviewer_id", "case_id", "source_dataset", "source_record_id", "claim_type"]:
        normalized[field] = normalized.get(field, "").strip()
    normalized["human_decision"] = normalized.get("human_decision", "").strip().lower()
    normalized["evidence_sufficient"] = normalized.get("evidence_sufficient", "").strip().lower()
    normalized["confidence_1_to_5"] = normalized.get("confidence_1_to_5", "").strip()
    normalized["seconds_spent"] = normalized.get("seconds_spent", "").strip()
    normalized["rationale"] = normalized.get("rationale", "").strip()
    normalized["notes"] = normalized.get("notes", "").strip()
    return normalized


def validate_rows(rows: list[dict[str, str]], reviewer_id: str, answer_case_ids: set[str]) -> list[str]:
    errors: list[str] = []
    seen_case_ids: set[str] = set()
    for index, row in enumerate(rows, start=2):
        missing_fields = [field for field in FORM_FIELDS if field not in row]
        if missing_fields:
            errors.append(f"{reviewer_id} row {index}: missing fields {missing_fields}")
            continue

        hidden = sorted(field for field in HIDDEN_FIELDS if field in row)
        if hidden:
            errors.append(f"{reviewer_id} row {index}: hidden fields exposed {hidden}")

        if row["reviewer_id"].strip() != reviewer_id:
            errors.append(f"{reviewer_id} row {index}: reviewer_id mismatch {row['reviewer_id']!r}")

        case_id = row["case_id"].strip()
        if case_id in seen_case_ids:
            errors.append(f"{reviewer_id} row {index}: duplicate case_id {case_id}")
        seen_case_ids.add(case_id)

        decision = row["human_decision"].strip().lower()
        if decision not in DECISIONS:
            errors.append(f"{reviewer_id} row {index}: invalid human_decision {decision!r}")

        confidence = row["confidence_1_to_5"].strip()
        if confidence not in {"1", "2", "3", "4", "5"}:
            errors.append(f"{reviewer_id} row {index}: invalid confidence_1_to_5 {confidence!r}")

        evidence_sufficient = row["evidence_sufficient"].strip().lower()
        if evidence_sufficient not in EVIDENCE_VALUES:
            errors.append(f"{reviewer_id} row {index}: invalid evidence_sufficient {evidence_sufficient!r}")

        seconds_spent = row["seconds_spent"].strip()
        try:
            if float(seconds_spent) < 0:
                errors.append(f"{reviewer_id} row {index}: negative seconds_spent {seconds_spent!r}")
        except ValueError:
            errors.append(f"{reviewer_id} row {index}: invalid seconds_spent {seconds_spent!r}")

        if not row["rationale"].strip():
            errors.append(f"{reviewer_id} row {index}: empty rationale")

    case_ids = {row.get("case_id", "").strip() for row in rows}
    if case_ids != answer_case_ids:
        missing = sorted(answer_case_ids - case_ids)
        extra = sorted(case_ids - answer_case_ids)
        errors.append(f"{reviewer_id}: case_id mismatch; missing={missing[:5]}, extra={extra[:5]}")
    return errors


def combine_reviewer_files(root: Path, filled_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    forms_dir = root / "data" / "processed" / "human_validation_v2" / "reviewer_forms"
    answer_key_path = root / "data" / "processed" / "human_validation_v2" / "human_validation_v2_answer_key.csv"
    answer_case_ids = {row["case_id"] for row in read_csv(answer_key_path)}
    combined: list[dict[str, str]] = []
    errors: list[str] = []

    for reviewer_id in REVIEWERS:
        reviewer_path = forms_dir / f"human_validation_v2_{reviewer_id}.csv"
        if not reviewer_path.exists():
            errors.append(f"missing reviewer file {reviewer_path}")
            continue
        rows = [normalize_row(row) for row in read_csv(reviewer_path)]
        if len(rows) != 100:
            errors.append(f"{reviewer_id}: expected 100 rows, found {len(rows)}")
        errors.extend(validate_rows(rows, reviewer_id, answer_case_ids))
        combined.extend(rows)

    if not errors:
        write_csv(filled_path, combined, FORM_FIELDS)
    return combined, errors


def pairwise_agreement(labels: list[str]) -> float:
    labels = [label for label in labels if label in DECISIONS]
    if len(labels) < 2:
        return 0.0
    pairs = 0
    agree = 0
    for left_index, left in enumerate(labels):
        for right in labels[left_index + 1 :]:
            pairs += 1
            if left == right:
                agree += 1
    return agree / pairs if pairs else 0.0


def fleiss_kappa(by_case: dict[str, list[str]]) -> float:
    label_totals = Counter()
    p_values: list[float] = []
    total_ratings = 0
    for labels in by_case.values():
        labels = [label for label in labels if label in DECISIONS]
        n = len(labels)
        if n < 2:
            continue
        counts = Counter(labels)
        total_ratings += n
        label_totals.update(counts)
        p_values.append((sum(count * count for count in counts.values()) - n) / (n * (n - 1)))
    if not p_values or not total_ratings:
        return 0.0
    p_bar = sum(p_values) / len(p_values)
    p_e = sum((count / total_ratings) ** 2 for count in label_totals.values())
    if p_e == 1.0:
        return 1.0
    return (p_bar - p_e) / (1.0 - p_e)


def load_llm_predictions(root: Path) -> dict[str, str]:
    path = root / "results" / "experiments" / "human_validation_v2_pilot100_deepseek_chat_revise_guided.csv"
    if not path.exists():
        return {}
    predictions: dict[str, str] = {}
    for row in read_csv(path):
        case_id = row.get("claim_id") or row.get("case_id")
        if case_id:
            predictions[case_id] = row.get("predicted_decision", "").strip().lower()
    return predictions


def display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def build_table_rows(summary: dict) -> list[dict[str, object]]:
    return [
        {"metric": "annotators", "value": len(summary["reviewers"])},
        {"metric": "cases", "value": summary["cases_with_annotations"]},
        {"metric": "annotations", "value": summary["rows"]},
        {"metric": "valid_decisions", "value": summary["valid_decisions"]},
        {"metric": "individual_agreement_with_expected", "value": f"{summary['agreement_with_expected']:.4f}"},
        {"metric": "majority_agreement_with_expected", "value": f"{summary['majority_agreement_with_expected']:.4f}"},
        {"metric": "human_vs_llm_majority_agreement", "value": f"{summary['human_vs_llm_majority_agreement']:.4f}"},
        {"metric": "mean_pairwise_case_agreement", "value": f"{summary['mean_pairwise_case_agreement']:.4f}"},
        {"metric": "fleiss_kappa", "value": f"{summary['fleiss_kappa']:.4f}"},
        {"metric": "mean_majority_strength", "value": f"{summary['mean_majority_strength']:.4f}"},
        {"metric": "unanimous_cases", "value": summary["unanimous_cases"]},
        {"metric": "majority_tie_cases", "value": summary["majority_tie_cases"]},
        {"metric": "mean_confidence", "value": f"{summary['mean_confidence']:.4f}"},
        {"metric": "mean_seconds_per_annotation", "value": f"{summary['mean_seconds_per_annotation']:.2f}"},
    ]


def summarize_human_validation_v2(root: Path, output_dir: Path | None = None) -> dict:
    root = Path(root)
    standard_outputs = output_dir is None
    output_dir = output_dir or root / "results" / "experiments"
    output_dir.mkdir(parents=True, exist_ok=True)

    if standard_outputs:
        filled_path = root / "data" / "processed" / "human_validation_v2" / "human_validation_v2_10x100_filled.csv"
        summary_path = root / "results" / "experiments" / "human_validation_v2_10x100_summary.json"
        case_summary_path = root / "results" / "experiments" / "human_validation_v2_10x100_case_summary.csv"
        table_path = root / "results" / "tables" / "table8_human_validation_v2_summary.csv"
    else:
        filled_path = output_dir / "human_validation_v2_10x100_filled.csv"
        summary_path = output_dir / "human_validation_v2_10x100_summary.json"
        case_summary_path = output_dir / "human_validation_v2_10x100_case_summary.csv"
        table_path = output_dir / "table8_human_validation_v2_summary.csv"

    answer_key_path = root / "data" / "processed" / "human_validation_v2" / "human_validation_v2_answer_key.csv"
    answer_key = {row["case_id"]: row for row in read_csv(answer_key_path)}
    rows, validation_errors = combine_reviewer_files(root, filled_path)
    llm_predictions = load_llm_predictions(root)

    reviewer_counts = Counter()
    reviewer_valid = Counter()
    decision_counts = Counter()
    evidence_counts = Counter()
    by_case: dict[str, list[str]] = defaultdict(list)
    by_case_confidence: dict[str, list[int]] = defaultdict(list)
    by_case_seconds: dict[str, list[float]] = defaultdict(list)
    individual_confusion: dict[str, Counter] = defaultdict(Counter)
    source_summary = defaultdict(lambda: {"annotations": 0, "matches_expected": 0, "decision_counts": Counter()})
    claim_type_summary = defaultdict(lambda: {"annotations": 0, "matches_expected": 0, "decision_counts": Counter()})
    valid_total = 0
    matches_expected = 0
    confidence_total = 0
    seconds_total = 0.0

    for row in rows:
        reviewer_id = row["reviewer_id"]
        decision = row["human_decision"]
        case_id = row["case_id"]
        expected = answer_key.get(case_id, {}).get("hidden_expected_decision", "")
        source_dataset = row.get("source_dataset", "")
        claim_type = row.get("claim_type", "")

        reviewer_counts[reviewer_id] += 1
        if decision not in DECISIONS:
            continue
        reviewer_valid[reviewer_id] += 1
        valid_total += 1
        decision_counts[decision] += 1
        evidence_counts[row["evidence_sufficient"]] += 1
        by_case[case_id].append(decision)
        confidence = int(row["confidence_1_to_5"])
        seconds = float(row["seconds_spent"])
        by_case_confidence[case_id].append(confidence)
        by_case_seconds[case_id].append(seconds)
        confidence_total += confidence
        seconds_total += seconds
        individual_confusion[expected][decision] += 1
        source_summary[source_dataset]["annotations"] += 1
        source_summary[source_dataset]["decision_counts"][decision] += 1
        claim_type_summary[claim_type]["annotations"] += 1
        claim_type_summary[claim_type]["decision_counts"][decision] += 1
        if decision == expected:
            matches_expected += 1
            source_summary[source_dataset]["matches_expected"] += 1
            claim_type_summary[claim_type]["matches_expected"] += 1

    majority_counts = Counter()
    majority_matches = 0
    majority_ties = 0
    unanimous_cases = 0
    majority_strengths: list[float] = []
    case_agreements: list[float] = []
    majority_confusion: dict[str, Counter] = defaultdict(Counter)
    human_vs_llm_confusion: dict[str, Counter] = defaultdict(Counter)
    human_vs_llm_cases = 0
    human_vs_llm_matches = 0
    case_summary_rows: list[dict[str, object]] = []

    for case_id in sorted(by_case):
        labels = by_case[case_id]
        counts = Counter(labels)
        top_count = max(counts.values())
        top_labels = sorted(label for label, count in counts.items() if count == top_count)
        expected = answer_key.get(case_id, {}).get("hidden_expected_decision", "")
        source_dataset = answer_key.get(case_id, {}).get("source_dataset", "")
        claim_type = next((row["claim_type"] for row in rows if row["case_id"] == case_id), "")
        llm_decision = llm_predictions.get(case_id, "")

        if len(top_labels) == 1:
            majority = top_labels[0]
            if majority == expected:
                majority_matches += 1
            if llm_decision:
                human_vs_llm_cases += 1
                human_vs_llm_confusion[majority][llm_decision] += 1
                if majority == llm_decision:
                    human_vs_llm_matches += 1
        else:
            majority = "tie"
            majority_ties += 1
            if llm_decision:
                human_vs_llm_confusion[majority][llm_decision] += 1
        majority_counts[majority] += 1
        majority_confusion[expected][majority] += 1
        if top_count == len(labels):
            unanimous_cases += 1
        majority_strengths.append(top_count / len(labels))
        case_agreement = pairwise_agreement(labels)
        case_agreements.append(case_agreement)
        case_summary_rows.append(
            {
                "case_id": case_id,
                "source_dataset": source_dataset,
                "claim_type": claim_type,
                "expected_decision": expected,
                "llm_decision": llm_decision,
                "majority_decision": majority,
                "majority_count": top_count,
                "annotations": len(labels),
                "pairwise_agreement": f"{case_agreement:.4f}",
                "mean_confidence": f"{sum(by_case_confidence[case_id]) / len(by_case_confidence[case_id]):.4f}",
                "accept": counts["accept"],
                "reject": counts["reject"],
                "revise": counts["revise"],
                "defer": counts["defer"],
            }
        )

    cases_with_annotations = len(by_case)
    completed_reviewers = [reviewer for reviewer in REVIEWERS if reviewer_counts[reviewer] == 100]
    summary = {
        "filled_path": display_path(filled_path, root),
        "summary_path": display_path(summary_path, root),
        "case_summary_path": display_path(case_summary_path, root),
        "table_path": display_path(table_path, root),
        "rows": len(rows),
        "valid_decisions": valid_total,
        "reviewers": sorted(reviewer_counts),
        "expected_reviewers": REVIEWERS,
        "completed_reviewers": completed_reviewers,
        "reviewer_rows": dict(sorted(reviewer_counts.items())),
        "reviewer_valid_decisions": dict(sorted(reviewer_valid.items())),
        "decision_counts": dict(sorted(decision_counts.items())),
        "evidence_sufficient_counts": dict(sorted(evidence_counts.items())),
        "agreement_with_expected": matches_expected / valid_total if valid_total else 0.0,
        "majority_decision_counts": dict(sorted(majority_counts.items())),
        "majority_agreement_with_expected": majority_matches / cases_with_annotations if cases_with_annotations else 0.0,
        "majority_confusion_by_expected": {
            expected: dict(sorted(counts.items())) for expected, counts in sorted(majority_confusion.items())
        },
        "individual_confusion_by_expected": {
            expected: dict(sorted(counts.items())) for expected, counts in sorted(individual_confusion.items())
        },
        "human_vs_llm_cases": human_vs_llm_cases,
        "human_vs_llm_majority_agreement": human_vs_llm_matches / human_vs_llm_cases if human_vs_llm_cases else 0.0,
        "human_vs_llm_majority_confusion": {
            human: dict(sorted(counts.items())) for human, counts in sorted(human_vs_llm_confusion.items())
        },
        "source_summary": {
            source: {
                "annotations": bucket["annotations"],
                "agreement_with_expected": bucket["matches_expected"] / bucket["annotations"]
                if bucket["annotations"]
                else 0.0,
                "decision_counts": dict(sorted(bucket["decision_counts"].items())),
            }
            for source, bucket in sorted(source_summary.items())
        },
        "claim_type_summary": {
            claim_type: {
                "annotations": bucket["annotations"],
                "agreement_with_expected": bucket["matches_expected"] / bucket["annotations"]
                if bucket["annotations"]
                else 0.0,
                "decision_counts": dict(sorted(bucket["decision_counts"].items())),
            }
            for claim_type, bucket in sorted(claim_type_summary.items())
        },
        "majority_tie_cases": majority_ties,
        "unanimous_cases": unanimous_cases,
        "mean_majority_strength": sum(majority_strengths) / len(majority_strengths) if majority_strengths else 0.0,
        "mean_pairwise_case_agreement": sum(case_agreements) / len(case_agreements) if case_agreements else 0.0,
        "fleiss_kappa": fleiss_kappa(by_case),
        "mean_confidence": confidence_total / valid_total if valid_total else 0.0,
        "mean_seconds_per_annotation": seconds_total / valid_total if valid_total else 0.0,
        "cases_with_annotations": cases_with_annotations,
        "validation_errors": validation_errors,
    }

    if validation_errors:
        return summary

    write_csv(case_summary_path, case_summary_rows, CASE_SUMMARY_FIELDS)
    write_csv(table_path, build_table_rows(summary), ["metric", "value"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    summary = summarize_human_validation_v2(root)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["validation_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
