"""Summarize completed human sanity-check annotations."""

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
    "claim_text",
    "evidence_text",
    "human_decision",
    "confidence_1_to_5",
    "evidence_sufficient",
    "rationale",
    "seconds_spent",
    "notes",
]
HIDDEN_FIELDS = {"gold_label", "expected_decision", "manual_review_priority"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def normalize_row(row: dict[str, str]) -> dict[str, str]:
    normalized = dict(row)
    normalized["human_decision"] = normalized.get("human_decision", "").strip().lower()
    normalized["evidence_sufficient"] = normalized.get("evidence_sufficient", "").strip().lower()
    normalized["confidence_1_to_5"] = normalized.get("confidence_1_to_5", "").strip()
    normalized["seconds_spent"] = normalized.get("seconds_spent", "").strip()
    normalized["rationale"] = normalized.get("rationale", "").strip()
    normalized["notes"] = normalized.get("notes", "").strip()
    return normalized


def validate_rows(
    rows: list[dict[str, str]],
    expected_reviewer_id: str | None = None,
    require_unique_case_ids: bool = False,
) -> list[str]:
    errors: list[str] = []
    seen_case_ids: set[str] = set()

    for index, row in enumerate(rows, start=2):
        missing_fields = [field for field in FORM_FIELDS if field not in row]
        if missing_fields:
            errors.append(f"row {index}: missing fields {missing_fields}")
            continue

        hidden_fields = sorted(field for field in HIDDEN_FIELDS if field in row)
        if hidden_fields:
            errors.append(f"row {index}: hidden answer fields exposed {hidden_fields}")

        reviewer_id = row["reviewer_id"].strip()
        if expected_reviewer_id and reviewer_id != expected_reviewer_id:
            errors.append(f"row {index}: reviewer_id {reviewer_id} does not match {expected_reviewer_id}")

        case_id = row["case_id"].strip()
        if not case_id:
            errors.append(f"row {index}: missing case_id")
        elif require_unique_case_ids and case_id in seen_case_ids:
            errors.append(f"row {index}: duplicate case_id {case_id}")
        seen_case_ids.add(case_id)

        decision = row["human_decision"].strip().lower()
        if decision not in DECISIONS:
            errors.append(f"row {index}: invalid human_decision {decision!r}")

        confidence = row["confidence_1_to_5"].strip()
        if confidence not in {"1", "2", "3", "4", "5"}:
            errors.append(f"row {index}: invalid confidence_1_to_5 {confidence!r}")

        evidence_sufficient = row["evidence_sufficient"].strip().lower()
        if evidence_sufficient not in EVIDENCE_VALUES:
            errors.append(f"row {index}: invalid evidence_sufficient {evidence_sufficient!r}")

        seconds_spent = row["seconds_spent"].strip()
        try:
            if float(seconds_spent) < 0:
                errors.append(f"row {index}: negative seconds_spent {seconds_spent!r}")
        except ValueError:
            errors.append(f"row {index}: invalid seconds_spent {seconds_spent!r}")

        if not row["rationale"].strip():
            errors.append(f"row {index}: empty rationale")

    return errors


def combine_reviewer_files(root: Path, output_path: Path | None = None) -> tuple[Path, list[str]]:
    forms_dir = root / "data" / "processed" / "human_sanity_check_forms"
    output_path = output_path or forms_dir / "human_sanity_check_10x100_filled.csv"
    answer_key_path = forms_dir / "human_sanity_check_answer_key.csv"
    answer_case_ids = {row["case_id"] for row in read_csv(answer_key_path)}

    combined_rows: list[dict[str, str]] = []
    errors: list[str] = []
    reference_case_ids: set[str] | None = None

    for reviewer_id in REVIEWERS:
        reviewer_path = forms_dir / f"human_sanity_check_{reviewer_id}.csv"
        if not reviewer_path.exists():
            errors.append(f"missing reviewer file {reviewer_path}")
            continue

        rows = [normalize_row(row) for row in read_csv(reviewer_path)]
        errors.extend(f"{reviewer_id}: {error}" for error in validate_rows(rows, reviewer_id, True))
        if len(rows) != 100:
            errors.append(f"{reviewer_id}: expected 100 rows, found {len(rows)}")

        case_ids = {row["case_id"] for row in rows}
        if case_ids != answer_case_ids:
            missing = sorted(answer_case_ids - case_ids)
            extra = sorted(case_ids - answer_case_ids)
            errors.append(f"{reviewer_id}: case_id mismatch; missing={missing[:3]}, extra={extra[:3]}")
        if reference_case_ids is None:
            reference_case_ids = case_ids
        elif case_ids != reference_case_ids:
            errors.append(f"{reviewer_id}: case_id set differs from previous reviewers")

        combined_rows.extend(rows)

    if errors:
        return output_path, errors

    write_csv(output_path, combined_rows, FORM_FIELDS)
    return output_path, []


def pairwise_agreement(labels: list[str]) -> float:
    labels = [label for label in labels if label in DECISIONS]
    if len(labels) < 2:
        return 0.0
    pairs = 0
    agree = 0
    for i, left in enumerate(labels):
        for right in labels[i + 1 :]:
            pairs += 1
            if left == right:
                agree += 1
    return agree / pairs if pairs else 0.0


def fleiss_kappa(by_case: dict[str, list[str]]) -> float:
    case_labels = [[label for label in labels if label in DECISIONS] for labels in by_case.values()]
    case_labels = [labels for labels in case_labels if labels]
    if not case_labels:
        return 0.0

    label_totals = Counter()
    p_values: list[float] = []
    total_ratings = 0
    for labels in case_labels:
        counts = Counter(labels)
        n = len(labels)
        if n < 2:
            continue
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


def summarize(root: Path, filled_path: Path | None = None) -> dict:
    forms_dir = root / "data" / "processed" / "human_sanity_check_forms"
    validation_errors: list[str] = []
    if filled_path is None:
        filled_path, validation_errors = combine_reviewer_files(root)
    else:
        validation_errors = validate_rows([normalize_row(row) for row in read_csv(filled_path)])
    answer_key_path = forms_dir / "human_sanity_check_answer_key.csv"

    if validation_errors:
        return {
            "filled_path": display_path(filled_path, root),
            "rows": 0,
            "valid_decisions": 0,
            "reviewers": [],
            "expected_reviewers": REVIEWERS,
            "completed_reviewers": [],
            "reviewer_rows": {},
            "reviewer_valid_decisions": {},
            "decision_counts": {},
            "evidence_sufficient_counts": {},
            "agreement_with_expected": 0.0,
            "majority_decision_counts": {},
            "majority_agreement_with_expected": 0.0,
            "majority_tie_cases": 0,
            "unanimous_cases": 0,
            "mean_majority_strength": 0.0,
            "mean_pairwise_case_agreement": 0.0,
            "mean_confidence": 0.0,
            "mean_seconds_per_annotation": 0.0,
            "cases_with_annotations": 0,
            "validation_errors": validation_errors,
        }

    rows = read_csv(filled_path)
    answer_key = {row["case_id"]: row for row in read_csv(answer_key_path)}

    reviewer_counts = Counter()
    reviewer_valid = Counter()
    decision_counts = Counter()
    evidence_sufficient_counts = Counter()
    matches_expected = 0
    valid_total = 0
    confidence_total = 0
    seconds_total = 0.0
    by_case: dict[str, list[str]] = defaultdict(list)
    by_case_confidence: dict[str, list[int]] = defaultdict(list)
    by_source = defaultdict(
        lambda: {
            "annotations": 0,
            "matches_expected": 0,
            "decision_counts": Counter(),
            "evidence_sufficient_counts": Counter(),
        }
    )
    individual_confusion: dict[str, Counter] = defaultdict(Counter)

    for row in rows:
        reviewer_id = row["reviewer_id"]
        decision = row.get("human_decision", "").strip().lower()
        evidence_sufficient = row.get("evidence_sufficient", "").strip().lower()
        reviewer_counts[reviewer_id] += 1
        if decision in DECISIONS:
            reviewer_valid[reviewer_id] += 1
            decision_counts[decision] += 1
            evidence_sufficient_counts[evidence_sufficient] += 1
            valid_total += 1
            by_case[row["case_id"]].append(decision)
            confidence = int(row["confidence_1_to_5"])
            confidence_total += confidence
            seconds_total += float(row["seconds_spent"])
            by_case_confidence[row["case_id"]].append(confidence)
            expected = answer_key.get(row["case_id"], {}).get("expected_decision")
            source_dataset = row.get("source_dataset", "")
            source_bucket = by_source[source_dataset]
            source_bucket["annotations"] += 1
            source_bucket["decision_counts"][decision] += 1
            source_bucket["evidence_sufficient_counts"][evidence_sufficient] += 1
            individual_confusion[expected][decision] += 1
            if decision == expected:
                matches_expected += 1
                source_bucket["matches_expected"] += 1

    case_agreements = [pairwise_agreement(labels) for labels in by_case.values() if labels]
    majority_counts = Counter()
    majority_matches = 0
    majority_ties = 0
    unanimous_cases = 0
    case_majority_strengths: list[float] = []
    case_summary_rows: list[dict[str, object]] = []
    majority_confusion: dict[str, Counter] = defaultdict(Counter)
    majority_by_source = defaultdict(
        lambda: {
            "cases": 0,
            "matches_expected": 0,
            "majority_decision_counts": Counter(),
        }
    )

    for case_id, labels in by_case.items():
        counts = Counter(labels)
        top_count = max(counts.values())
        top_labels = sorted(label for label, count in counts.items() if count == top_count)
        expected = answer_key.get(case_id, {}).get("expected_decision")
        source_dataset = answer_key.get(case_id, {}).get("source_dataset")
        if len(top_labels) == 1:
            majority = top_labels[0]
            majority_counts[majority] += 1
            majority_confusion[expected][majority] += 1
            if majority == expected:
                majority_matches += 1
                majority_by_source[source_dataset]["matches_expected"] += 1
        else:
            majority_ties += 1
            majority_counts["tie"] += 1
            majority = "tie"
            majority_confusion[expected]["tie"] += 1
        if top_count == len(labels):
            unanimous_cases += 1
        case_majority_strengths.append(top_count / len(labels))
        majority_by_source[source_dataset]["cases"] += 1
        majority_by_source[source_dataset]["majority_decision_counts"][majority] += 1
        case_summary_rows.append(
            {
                "case_id": case_id,
                "source_dataset": source_dataset,
                "expected_decision": expected,
                "majority_decision": majority,
                "majority_count": top_count,
                "annotations": len(labels),
                "pairwise_agreement": f"{pairwise_agreement(labels):.4f}",
                "mean_confidence": f"{sum(by_case_confidence[case_id]) / len(by_case_confidence[case_id]):.4f}",
                "accept": counts["accept"],
                "reject": counts["reject"],
                "revise": counts["revise"],
                "defer": counts["defer"],
            }
        )

    completed_reviewers = [reviewer for reviewer, count in sorted(reviewer_counts.items()) if count == 100]
    valid_cases = len(by_case)
    source_summary = {}
    for source_dataset, source_bucket in sorted(by_source.items()):
        annotations = source_bucket["annotations"]
        source_summary[source_dataset] = {
            "annotations": annotations,
            "agreement_with_expected": source_bucket["matches_expected"] / annotations if annotations else 0.0,
            "decision_counts": dict(sorted(source_bucket["decision_counts"].items())),
            "evidence_sufficient_counts": dict(sorted(source_bucket["evidence_sufficient_counts"].items())),
        }
    majority_source_summary = {}
    for source_dataset, source_bucket in sorted(majority_by_source.items()):
        cases = source_bucket["cases"]
        majority_source_summary[source_dataset] = {
            "cases": cases,
            "majority_agreement_with_expected": source_bucket["matches_expected"] / cases if cases else 0.0,
            "majority_decision_counts": dict(sorted(source_bucket["majority_decision_counts"].items())),
        }
    summary = {
        "filled_path": display_path(filled_path, root),
        "rows": len(rows),
        "valid_decisions": valid_total,
        "reviewers": sorted(reviewer_counts),
        "expected_reviewers": REVIEWERS,
        "completed_reviewers": completed_reviewers,
        "reviewer_rows": dict(sorted(reviewer_counts.items())),
        "reviewer_valid_decisions": dict(sorted(reviewer_valid.items())),
        "decision_counts": dict(sorted(decision_counts.items())),
        "evidence_sufficient_counts": dict(sorted(evidence_sufficient_counts.items())),
        "agreement_with_expected": matches_expected / valid_total if valid_total else 0.0,
        "individual_confusion_by_expected": {
            expected: dict(sorted(counts.items())) for expected, counts in sorted(individual_confusion.items())
        },
        "majority_decision_counts": dict(sorted(majority_counts.items())),
        "majority_agreement_with_expected": majority_matches / valid_cases if valid_cases else 0.0,
        "majority_confusion_by_expected": {
            expected: dict(sorted(counts.items())) for expected, counts in sorted(majority_confusion.items())
        },
        "source_summary": source_summary,
        "majority_source_summary": majority_source_summary,
        "case_summary_rows": case_summary_rows,
        "majority_tie_cases": majority_ties,
        "unanimous_cases": unanimous_cases,
        "mean_majority_strength": sum(case_majority_strengths) / len(case_majority_strengths)
        if case_majority_strengths
        else 0.0,
        "mean_pairwise_case_agreement": sum(case_agreements) / len(case_agreements) if case_agreements else 0.0,
        "fleiss_kappa": fleiss_kappa(by_case),
        "mean_confidence": confidence_total / valid_total if valid_total else 0.0,
        "mean_seconds_per_annotation": seconds_total / valid_total if valid_total else 0.0,
        "cases_with_annotations": valid_cases,
        "validation_errors": validation_errors,
    }
    return summary


def build_table_rows(summary: dict) -> list[dict[str, object]]:
    return [
        {"metric": "annotators", "value": len(summary["reviewers"])},
        {"metric": "cases", "value": summary["cases_with_annotations"]},
        {"metric": "annotations", "value": summary["rows"]},
        {"metric": "valid_decisions", "value": summary["valid_decisions"]},
        {"metric": "individual_agreement_with_expected", "value": f"{summary['agreement_with_expected']:.4f}"},
        {"metric": "majority_agreement_with_expected", "value": f"{summary['majority_agreement_with_expected']:.4f}"},
        {"metric": "mean_pairwise_case_agreement", "value": f"{summary['mean_pairwise_case_agreement']:.4f}"},
        {"metric": "fleiss_kappa", "value": f"{summary['fleiss_kappa']:.4f}"},
        {"metric": "mean_majority_strength", "value": f"{summary['mean_majority_strength']:.4f}"},
        {"metric": "unanimous_cases", "value": summary["unanimous_cases"]},
        {"metric": "majority_tie_cases", "value": summary["majority_tie_cases"]},
        {"metric": "mean_confidence", "value": f"{summary['mean_confidence']:.4f}"},
        {"metric": "mean_seconds_per_annotation", "value": f"{summary['mean_seconds_per_annotation']:.2f}"},
    ]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    summary = summarize(root)
    if summary["validation_errors"]:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        raise SystemExit(1)

    output_path = root / "results" / "experiments" / "human_sanity_check_10x100_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    persisted_summary = dict(summary)
    case_summary_rows = persisted_summary.pop("case_summary_rows")
    output_path.write_text(json.dumps(persisted_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    case_summary_path = root / "results" / "experiments" / "human_sanity_check_10x100_case_summary.csv"
    write_csv(
        case_summary_path,
        case_summary_rows,
        [
            "case_id",
            "source_dataset",
            "expected_decision",
            "majority_decision",
            "majority_count",
            "annotations",
            "pairwise_agreement",
            "mean_confidence",
            "accept",
            "reject",
            "revise",
            "defer",
        ],
    )
    table_path = root / "results" / "tables" / "table7_human_sanity_check_summary.csv"
    write_csv(table_path, build_table_rows(summary), ["metric", "value"])
    print(json.dumps(persisted_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
