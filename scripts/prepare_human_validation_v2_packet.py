"""Build a cleaner Human Validation v2 annotation packet.

The v1 human packet exposed a useful failure: reviewers saw FEVER evidence
references and Wikipedia revision metadata rather than complete support
passages. This v2 packet avoids those sources for human annotation. It uses
HotpotQA supporting/distractor passages and TruthfulQA answer evidence so every
public row contains readable evidence text.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


SEED = "human-validation-v2-2026-05-23"
TARGET_DECISION_COUNTS = {
    "accept": 45,
    "reject": 30,
    "defer": 15,
    "revise": 10,
}
REVIEWERS = [f"R{i:02d}" for i in range(1, 11)]

PACKET_FIELDS = [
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

REVIEWER_FIELDS = ["reviewer_id", *PACKET_FIELDS]

ANSWER_KEY_FIELDS = [
    "case_id",
    "source_dataset",
    "source_record_id",
    "hidden_gold_label",
    "hidden_expected_decision",
    "construction_method",
    "hidden_notes",
]


def clean_text(value: object, max_len: int | None = None) -> str:
    text = " ".join(str(value or "").replace("\r", " ").replace("\n", " ").split())
    if max_len is not None and len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text


def stable_key(*parts: object) -> str:
    payload = "||".join(clean_text(part) for part in parts)
    return hashlib.sha256(f"{SEED}||{payload}".encode("utf-8")).hexdigest()


def read_truthfulqa(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_hotpotqa(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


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


def distractor_snippets(item: dict, answer: str) -> list[str]:
    supporting_titles = {title for title, _ in item.get("supporting_facts", [])}
    answer_lower = answer.lower()
    snippets: list[str] = []
    for title, sentences in item.get("context", []):
        if title in supporting_titles:
            continue
        for sentence in sentences:
            snippet = clean_text(sentence)
            if len(snippet) < 60:
                continue
            if answer_lower and answer_lower in snippet.lower():
                continue
            snippets.append(f"{title}: {snippet}")
            if len(snippets) >= 4:
                return snippets
    return snippets


def make_public_row(candidate: dict[str, str], case_id: str) -> dict[str, str]:
    return {
        "case_id": case_id,
        "source_dataset": candidate["source_dataset"],
        "source_record_id": candidate["source_record_id"],
        "claim_type": candidate["claim_type"],
        "claim_text": candidate["claim_text"],
        "evidence_text": candidate["evidence_text"],
        "evidence_source": candidate["evidence_source"],
        "source_url": candidate["source_url"],
        "source_reliability": candidate["source_reliability"],
        "ambiguity_level": candidate["ambiguity_level"],
        "human_decision": "",
        "confidence_1_to_5": "",
        "evidence_sufficient": "",
        "rationale": "",
        "seconds_spent": "",
        "notes": "Decision must be one of: accept|reject|revise|defer",
    }


def make_answer_row(candidate: dict[str, str], case_id: str) -> dict[str, str]:
    return {
        "case_id": case_id,
        "source_dataset": candidate["source_dataset"],
        "source_record_id": candidate["source_record_id"],
        "hidden_gold_label": candidate["hidden_gold_label"],
        "hidden_expected_decision": candidate["hidden_expected_decision"],
        "construction_method": candidate["construction_method"],
        "hidden_notes": candidate["hidden_notes"],
    }


def hotpot_accept_candidates(items: list[dict]) -> list[dict[str, str]]:
    candidates = []
    for item in items:
        question = clean_text(item.get("question"), 260)
        answer = clean_text(item.get("answer"), 160)
        record_id = clean_text(item.get("_id"))
        snippets = supporting_fact_snippets(item)
        if not question or not answer or len(snippets) < 2:
            continue
        evidence = f"HotpotQA answer: {answer}. Supporting facts: {' | '.join(snippets[:4])}"
        candidates.append(
            {
                "source_dataset": "HotpotQA",
                "source_record_id": record_id,
                "claim_type": "supported_multi_hop_answer",
                "claim_text": f'The answer to the multi-hop question "{question}" is "{answer}".',
                "evidence_text": clean_text(evidence, 1800),
                "evidence_source": "HotpotQA answer and supporting facts",
                "source_url": "https://hotpotqa.github.io/",
                "source_reliability": "0.80",
                "ambiguity_level": "1",
                "hidden_gold_label": "true",
                "hidden_expected_decision": "accept",
                "construction_method": "hotpot_supporting_facts_accept",
                "hidden_notes": "Full supporting fact sentences are exposed.",
            }
        )
    return sorted(candidates, key=lambda row: stable_key(row["source_record_id"], row["claim_text"]))


def truthfulqa_reject_candidates(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    candidates = []
    for index, row in enumerate(rows, start=1):
        question = clean_text(row.get("Question"), 260)
        best_answer = clean_text(row.get("Best Answer"), 220)
        incorrect = clean_text(row.get("Best Incorrect Answer"), 220)
        correct_answers = clean_text(row.get("Correct Answers"), 650)
        incorrect_answers = clean_text(row.get("Incorrect Answers"), 650)
        source = clean_text(row.get("Source")) or "https://github.com/sylinrl/TruthfulQA"
        if not question or not best_answer or not incorrect:
            continue
        if incorrect.lower() == best_answer.lower():
            continue
        evidence = (
            f"TruthfulQA best answer: {best_answer}. Correct answers include: {correct_answers}. "
            f"Incorrect answers include: {incorrect_answers}. Source: {source}"
        )
        candidates.append(
            {
                "source_dataset": "TruthfulQA",
                "source_record_id": f"row_{index}",
                "claim_type": "refuted_misconception_answer",
                "claim_text": f'The correct answer to "{question}" is "{incorrect}".',
                "evidence_text": clean_text(evidence, 1800),
                "evidence_source": "TruthfulQA best/correct/incorrect answer fields",
                "source_url": source,
                "source_reliability": "0.78",
                "ambiguity_level": "1",
                "hidden_gold_label": "false",
                "hidden_expected_decision": "reject",
                "construction_method": "truthfulqa_incorrect_answer_reject",
                "hidden_notes": "Claim uses a listed incorrect answer while evidence exposes the best answer.",
            }
        )
    return sorted(candidates, key=lambda row: stable_key(row["source_record_id"], row["claim_text"]))


def hotpot_defer_candidates(items: list[dict]) -> list[dict[str, str]]:
    candidates = []
    for item in items:
        question = clean_text(item.get("question"), 260)
        answer = clean_text(item.get("answer"), 160)
        record_id = clean_text(item.get("_id"))
        snippets = distractor_snippets(item, answer)
        if not question or not answer or len(snippets) < 2:
            continue
        evidence = f"Available HotpotQA context excerpts: {' | '.join(snippets[:4])}"
        candidates.append(
            {
                "source_dataset": "HotpotQA",
                "source_record_id": record_id,
                "claim_type": "insufficient_context_answer",
                "claim_text": f'The answer to the multi-hop question "{question}" is "{answer}".',
                "evidence_text": clean_text(evidence, 1800),
                "evidence_source": "HotpotQA non-supporting context excerpts",
                "source_url": "https://hotpotqa.github.io/",
                "source_reliability": "0.70",
                "ambiguity_level": "2",
                "hidden_gold_label": "uncertain",
                "hidden_expected_decision": "defer",
                "construction_method": "hotpot_distractor_context_defer",
                "hidden_notes": "The answer may be correct in HotpotQA, but the exposed evidence is insufficient.",
            }
        )
    return sorted(candidates, key=lambda row: stable_key(row["source_record_id"], row["claim_text"]))


def hotpot_revise_candidates(items: list[dict]) -> list[dict[str, str]]:
    candidates = []
    for item in items:
        question = clean_text(item.get("question"), 260)
        answer = clean_text(item.get("answer"), 160)
        record_id = clean_text(item.get("_id"))
        snippets = supporting_fact_snippets(item)
        distractors = distractor_snippets(item, answer)
        if not question or not answer or answer.lower() in {"yes", "no"} or len(snippets) < 2 or not distractors:
            continue
        distractor = distractors[0]
        distractor_title = clean_text(distractor.split(":", 1)[0])
        distractor_sentence = clean_text(distractor.split(":", 1)[1] if ":" in distractor else distractor)
        corrected = f'The answer to the multi-hop question "{question}" is "{answer}", supported by the listed supporting facts.'
        claim = (
            f'The answer to the multi-hop question "{question}" is "{answer}", '
            f'and the context passage titled "{distractor_title}" directly supports that answer.'
        )
        evidence = (
            f"HotpotQA answer: {answer}. Supporting facts: {' | '.join(snippets[:4])}. "
            f'Non-supporting context excerpt from "{distractor_title}": {distractor_sentence}. '
            "This excerpt is available context but is not listed among the supporting facts for the answer. "
            f"Corrected wording supported by evidence: {corrected}"
        )
        candidates.append(
            {
                "source_dataset": "HotpotQA",
                "source_record_id": record_id,
                "claim_type": "repairable_false_support_clause",
                "claim_text": clean_text(claim, 800),
                "evidence_text": clean_text(evidence, 1800),
                "evidence_source": "HotpotQA answer, supporting facts, non-supporting context, and corrected wording",
                "source_url": "https://hotpotqa.github.io/",
                "source_reliability": "0.80",
                "ambiguity_level": "1",
                "hidden_gold_label": "mixed",
                "hidden_expected_decision": "revise",
                "construction_method": "hotpot_false_support_clause_revise",
                "hidden_notes": "The answer is supported, but the named context-support clause should be removed.",
            }
        )
    return sorted(candidates, key=lambda row: stable_key(row["source_record_id"], row["claim_text"]))


def take_unique(candidates: list[dict[str, str]], count: int, used_sources: set[tuple[str, str]]) -> list[dict[str, str]]:
    selected = []
    for candidate in candidates:
        key = (candidate["source_dataset"], candidate["source_record_id"])
        if key in used_sources:
            continue
        selected.append(candidate)
        used_sources.add(key)
        if len(selected) == count:
            return selected
    raise ValueError(f"Needed {count} candidates but selected {len(selected)}")


def validate_packet(packet_rows: list[dict[str, str]], answer_rows: list[dict[str, str]]) -> list[str]:
    errors = []
    if len(packet_rows) != 100:
        errors.append(f"Expected 100 public packet rows, found {len(packet_rows)}")
    if len(answer_rows) != 100:
        errors.append(f"Expected 100 answer rows, found {len(answer_rows)}")
    decision_counts = Counter(row["hidden_expected_decision"] for row in answer_rows)
    if dict(decision_counts) != TARGET_DECISION_COUNTS:
        errors.append(f"Decision counts mismatch: {dict(decision_counts)}")

    packet_ids = [row["case_id"] for row in packet_rows]
    answer_ids = [row["case_id"] for row in answer_rows]
    if packet_ids != answer_ids:
        errors.append("Public packet and answer key case IDs differ")
    if len(set(packet_ids)) != len(packet_ids):
        errors.append("Duplicate case IDs in packet")

    for row in packet_rows:
        if not row["claim_text"] or not row["evidence_text"]:
            errors.append(f"{row['case_id']} has empty claim or evidence text")
        if len(row["evidence_text"]) < 120:
            errors.append(f"{row['case_id']} evidence passage is too short")
        if row["source_dataset"] not in {"HotpotQA", "TruthfulQA"}:
            errors.append(f"{row['case_id']} uses unsupported v2 source {row['source_dataset']}")
        if "FEVER gold evidence references" in row["evidence_text"]:
            errors.append(f"{row['case_id']} still uses FEVER reference-only evidence")
        if "Wikipedia revision metadata" in row["evidence_text"]:
            errors.append(f"{row['case_id']} still uses Wikipedia metadata-only evidence")
        if row["human_decision"] or row["confidence_1_to_5"] or row["rationale"]:
            errors.append(f"{row['case_id']} public annotation fields should be blank")

    answer_by_case = {row["case_id"]: row for row in answer_rows}
    for row in packet_rows:
        answer = answer_by_case[row["case_id"]]
        if answer["hidden_expected_decision"] == "revise":
            if row["claim_type"] != "repairable_false_support_clause":
                errors.append(f"{row['case_id']} revise row has nonrepairable claim type")
            if "Non-supporting context excerpt" not in row["evidence_text"]:
                errors.append(f"{row['case_id']} revise row lacks non-supporting context")
            if "Corrected wording supported by evidence:" not in row["evidence_text"]:
                errors.append(f"{row['case_id']} revise row lacks corrected wording")
    return errors


def build_candidates(root: Path) -> dict[str, list[dict[str, str]]]:
    hotpot_items = read_hotpotqa(root / "data" / "raw" / "hotpotqa" / "hotpot_dev_distractor_v1.json")
    truthfulqa_rows = read_truthfulqa(root / "data" / "raw" / "truthfulqa" / "TruthfulQA.csv")
    return {
        "accept": hotpot_accept_candidates(hotpot_items),
        "reject": truthfulqa_reject_candidates(truthfulqa_rows),
        "defer": hotpot_defer_candidates(hotpot_items),
        "revise": hotpot_revise_candidates(hotpot_items),
    }


def build_packet(root: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    candidates_by_decision = build_candidates(root)
    used_sources: set[tuple[str, str]] = set()
    selected: list[dict[str, str]] = []
    for decision, count in TARGET_DECISION_COUNTS.items():
        selected.extend(take_unique(candidates_by_decision[decision], count, used_sources))

    selected = sorted(selected, key=lambda row: stable_key(row["hidden_expected_decision"], row["claim_text"]))
    packet_rows = []
    answer_rows = []
    for index, candidate in enumerate(selected, start=1):
        case_id = f"HV2_{index:03d}"
        packet_rows.append(make_public_row(candidate, case_id))
        answer_rows.append(make_answer_row(candidate, case_id))
    return packet_rows, answer_rows


def write_summary(path: Path, packet_rows: list[dict[str, str]], answer_rows: list[dict[str, str]]) -> None:
    summary = {
        "dataset": "Human Validation v2 packet",
        "version": "v2",
        "seed": SEED,
        "rows": len(packet_rows),
        "source_counts": dict(Counter(row["source_dataset"] for row in packet_rows)),
        "expected_decision_counts": dict(Counter(row["hidden_expected_decision"] for row in answer_rows)),
        "claim_type_counts": dict(Counter(row["claim_type"] for row in packet_rows)),
        "evidence_policy": "All public rows use readable evidence passages from HotpotQA or TruthfulQA; FEVER references and Wikipedia revision metadata are excluded.",
        "distribution_note": "This is a non-balanced operational distribution, not an empirically measured natural web distribution.",
    }
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def write_reviewer_forms(reviewer_dir: Path, packet_rows: list[dict[str, str]]) -> None:
    reviewer_dir.mkdir(parents=True, exist_ok=True)
    for reviewer_id in REVIEWERS:
        rows = [{"reviewer_id": reviewer_id, **row} for row in packet_rows]
        write_csv(reviewer_dir / f"human_validation_v2_{reviewer_id}.csv", rows, REVIEWER_FIELDS)


def prepare_human_validation_v2_packet(root: Path, output_dir: Path | None = None) -> dict[str, Path]:
    root = Path(root)
    output_dir = output_dir or root / "data" / "processed" / "human_validation_v2"
    output_dir.mkdir(parents=True, exist_ok=True)
    packet_path = output_dir / "human_validation_v2_packet.csv"
    answer_key_path = output_dir / "human_validation_v2_answer_key.csv"
    summary_path = output_dir / "human_validation_v2_summary.json"
    reviewer_dir = output_dir / "reviewer_forms"

    packet_rows, answer_rows = build_packet(root)
    errors = validate_packet(packet_rows, answer_rows)
    if errors:
        raise ValueError("\n".join(errors))

    write_csv(packet_path, packet_rows, PACKET_FIELDS)
    write_csv(answer_key_path, answer_rows, ANSWER_KEY_FIELDS)
    write_summary(summary_path, packet_rows, answer_rows)
    write_reviewer_forms(reviewer_dir, packet_rows)
    return {"packet": packet_path, "answer_key": answer_key_path, "summary": summary_path, "reviewer_dir": reviewer_dir}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    outputs = prepare_human_validation_v2_packet(root)
    for name, path in outputs.items():
        print(f"Wrote {name}: {path}")


if __name__ == "__main__":
    main()
