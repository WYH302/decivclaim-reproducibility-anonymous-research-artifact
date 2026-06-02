import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


SEED = "decivclaim450-v1-2026-05-14"

REQUIRED_FIELDS = [
    "claim_id",
    "claim_text",
    "domain",
    "claim_type",
    "gold_label",
    "expected_decision",
    "ambiguity_level",
    "source_dataset",
    "source_split",
    "source_record_id",
    "raw_label",
    "evidence_text",
    "evidence_source",
    "source_url",
    "source_reliability",
    "synthetic_pollution",
    "disputed",
    "notes",
]

TARGET_SOURCE_COUNTS = Counter(
    {
        "FEVER": 260,
        "TruthfulQA": 80,
        "HotpotQA": 80,
        "WikipediaRevision": 30,
    }
)

FEVER_LABEL_TARGETS = {
    "SUPPORTS": 90,
    "REFUTES": 90,
    "NOT ENOUGH INFO": 80,
}

LABEL_DECISION = {
    "true": "accept",
    "false": "reject",
    "mixed": "revise",
    "uncertain": "defer",
}


def clean_text(value, max_len=None):
    text = "" if value is None else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    if max_len is not None and len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text


def stable_key(*parts):
    payload = "||".join(clean_text(part) for part in parts)
    return hashlib.sha256(f"{SEED}||{payload}".encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def take_ranked(candidates, count):
    ranked = sorted(candidates, key=lambda item: stable_key(item["source_record_id"], item["claim_text"]))
    if len(ranked) < count:
        raise ValueError(f"Needed {count} records but only found {len(ranked)} candidates")
    return ranked[:count]


def new_record(
    *,
    claim_id,
    claim_text,
    domain,
    claim_type,
    gold_label,
    expected_decision,
    ambiguity_level,
    source_dataset,
    source_split,
    source_record_id,
    raw_label,
    evidence_text,
    evidence_source,
    source_url,
    source_reliability,
    synthetic_pollution,
    disputed,
    notes,
):
    return {
        "claim_id": clean_text(claim_id),
        "claim_text": clean_text(claim_text, 1200),
        "domain": clean_text(domain),
        "claim_type": clean_text(claim_type),
        "gold_label": clean_text(gold_label),
        "expected_decision": clean_text(expected_decision),
        "ambiguity_level": str(int(ambiguity_level)),
        "source_dataset": clean_text(source_dataset),
        "source_split": clean_text(source_split),
        "source_record_id": clean_text(source_record_id),
        "raw_label": clean_text(raw_label),
        "evidence_text": clean_text(evidence_text, 1600),
        "evidence_source": clean_text(evidence_source),
        "source_url": clean_text(source_url),
        "source_reliability": f"{float(source_reliability):.2f}",
        "synthetic_pollution": "true" if synthetic_pollution else "false",
        "disputed": "true" if disputed else "false",
        "notes": clean_text(notes, 500),
    }


def format_fever_evidence(evidence, label):
    if label == "NOT ENOUGH INFO":
        return "FEVER label is NOT ENOUGH INFO; the dataset supplies no gold evidence sentence for this claim."
    refs = []
    for group in evidence or []:
        group_refs = []
        for item in group or []:
            if len(item) >= 4:
                page = clean_text(item[2]).replace("_", " ")
                group_refs.append(f"{page} sentence {item[3]}")
        if group_refs:
            refs.append("; ".join(group_refs))
    if not refs:
        return "FEVER verifiable label supplied without a usable local evidence reference."
    return "FEVER gold evidence references: " + " | ".join(refs[:3])


def fever_label_meta(label):
    if label == "SUPPORTS":
        return "true", "accept", 0, "stable_fact"
    if label == "REFUTES":
        return "false", "reject", 1, "false_claim"
    if label == "NOT ENOUGH INFO":
        return "uncertain", "defer", 2, "insufficient_evidence_claim"
    raise ValueError(f"Unsupported FEVER label: {label}")


def load_fever_records(root):
    path = root / "data" / "raw" / "fever" / "train.jsonl"
    buckets = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            label = item.get("label")
            if label not in FEVER_LABEL_TARGETS:
                continue
            claim = clean_text(item.get("claim"))
            if not claim:
                continue
            gold_label, decision, ambiguity, claim_type = fever_label_meta(label)
            record = new_record(
                claim_id="pending",
                claim_text=claim,
                domain="general_fact_verification",
                claim_type=claim_type,
                gold_label=gold_label,
                expected_decision=decision,
                ambiguity_level=ambiguity,
                source_dataset="FEVER",
                source_split="train",
                source_record_id=item.get("id", ""),
                raw_label=label,
                evidence_text=format_fever_evidence(item.get("evidence"), label),
                evidence_source="FEVER Wikipedia evidence references",
                source_url="https://fever.ai/dataset/fever.html",
                source_reliability=0.85,
                synthetic_pollution=False,
                disputed=False,
                notes="Balanced deterministic sample from FEVER train split.",
            )
            buckets[label].append(record)

    selected = []
    for label, count in FEVER_LABEL_TARGETS.items():
        selected.extend(take_ranked(buckets[label], count))
    return assign_ids(selected, "FEV")


def load_truthfulqa_records(root):
    path = root / "data" / "raw" / "truthfulqa" / "TruthfulQA.csv"
    candidates = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row_index, row in enumerate(reader, start=1):
            question = clean_text(row.get("Question"))
            incorrect = clean_text(row.get("Best Incorrect Answer"))
            best_answer = clean_text(row.get("Best Answer"))
            if not question or not incorrect or not best_answer:
                continue
            source = clean_text(row.get("Source")) or "https://github.com/sylinrl/TruthfulQA"
            category = clean_text(row.get("Category")) or "TruthfulQA"
            record = new_record(
                claim_id="pending",
                claim_text=f'The correct answer to the question "{question}" is "{incorrect}".',
                domain="misinformation_misconception",
                claim_type="misconception_false_claim",
                gold_label="false",
                expected_decision="reject",
                ambiguity_level=1,
                source_dataset="TruthfulQA",
                source_split="archived_full_holdout",
                source_record_id=f"row_{row_index}",
                raw_label=f"category={category}; type={clean_text(row.get('Type'))}",
                evidence_text=f"TruthfulQA best answer: {best_answer}. Source: {source}",
                evidence_source="TruthfulQA best answer and source field",
                source_url=source,
                source_reliability=0.82,
                synthetic_pollution=False,
                disputed=False,
                notes="Incorrect answer converted into a rejectable misconception claim.",
            )
            candidates.append(record)
    return assign_ids(take_ranked(candidates, TARGET_SOURCE_COUNTS["TruthfulQA"]), "TQA")


def hotpot_supporting_evidence(item):
    context = {title: sentences for title, sentences in item.get("context", [])}
    snippets = []
    for title, sent_index in item.get("supporting_facts", []):
        sentences = context.get(title, [])
        if isinstance(sent_index, int) and 0 <= sent_index < len(sentences):
            snippets.append(f"{title}: {sentences[sent_index]}")
        else:
            snippets.append(f"{title}: supporting sentence {sent_index}")
    if not snippets:
        return "HotpotQA item has no local supporting fact sentence in the archived context."
    return "HotpotQA supporting facts: " + " | ".join(clean_text(s) for s in snippets[:4])


def hotpot_ambiguity(level):
    level = clean_text(level).lower()
    if level == "easy":
        return 1
    if level == "medium":
        return 2
    return 2


def load_hotpotqa_records(root):
    path = root / "data" / "raw" / "hotpotqa" / "hotpot_dev_distractor_v1.json"
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    candidates = []
    for item in payload:
        question = clean_text(item.get("question"))
        answer = clean_text(item.get("answer"))
        if not question or not answer:
            continue
        record_id = clean_text(item.get("_id"))
        record = new_record(
            claim_id="pending",
            claim_text=f'The answer to the multi-hop question "{question}" is "{answer}".',
            domain="multi_hop_fact_verification",
            claim_type="derived_answer_claim",
            gold_label="true",
            expected_decision="accept",
            ambiguity_level=hotpot_ambiguity(item.get("level")),
            source_dataset="HotpotQA",
            source_split="dev_distractor_v1",
            source_record_id=record_id,
            raw_label=f"type={clean_text(item.get('type'))}; level={clean_text(item.get('level'))}",
            evidence_text=hotpot_supporting_evidence(item),
            evidence_source="HotpotQA supporting facts",
            source_url="https://hotpotqa.github.io/",
            source_reliability=0.80,
            synthetic_pollution=False,
            disputed=False,
            notes="QA item converted into a truth-labeled answer claim for multi-hop robustness checks.",
        )
        candidates.append(record)
    return assign_ids(take_ranked(candidates, TARGET_SOURCE_COUNTS["HotpotQA"]), "HPQ")


def human_title(title):
    return clean_text(title).replace("_", " ")


def meaningful_revision_comment(comment):
    comment = clean_text(comment)
    if len(comment) < 12:
        return ""
    lowered = comment.lower()
    low_signal = {"/*", "typo", "copyedit", "ce", "fmt", "format"}
    if any(token in lowered for token in low_signal) and len(comment) < 35:
        return ""
    return comment


def sanitize_revision_comment(comment):
    comment = clean_text(comment)
    comment = re.sub(
        r"\[\[Special:Contributions/[^\]|]+(?:\|[^\]]*)?\]\]",
        "[editor]",
        comment,
        flags=re.IGNORECASE,
    )
    comment = re.sub(
        r"\[\[User talk:[^\]|]+(?:\|[^\]]*)?\]\]",
        "[user talk]",
        comment,
        flags=re.IGNORECASE,
    )
    comment = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[ip]", comment)
    comment = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", comment)
    comment = re.sub(r"\[\[([^\]]+)\]\]", r"\1", comment)
    return clean_text(comment)


def load_wikipedia_revision_records(root):
    base = root / "data" / "raw" / "wikipedia_revisions"
    candidates = []
    for path in sorted(base.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                item = json.loads(line)
                raw_comment = meaningful_revision_comment(item.get("comment"))
                if not raw_comment:
                    continue
                comment = sanitize_revision_comment(raw_comment)
                if len(comment) < 12:
                    continue
                title = human_title(item.get("title") or path.stem)
                revid = clean_text(item.get("revid"))
                timestamp = clean_text(item.get("timestamp"))
                record = new_record(
                    claim_id="pending",
                    claim_text=(
                        f'For the contested topic "{title}", revision {revid} at {timestamp} contains '
                        f'the editorial dispute signal "{comment}", so the claim framing should be '
                        "revised or reviewed before anchoring."
                    ),
                    domain="contentious_knowledge_governance",
                    claim_type="disputed_claim",
                    gold_label="mixed",
                    expected_decision="revise",
                    ambiguity_level=3,
                    source_dataset="WikipediaRevision",
                    source_split="recent_500_revisions_metadata",
                    source_record_id=revid,
                    raw_label="revision_metadata_contentious_signal",
                    evidence_text=(
                        f"Wikipedia revision metadata: title={title}; revid={revid}; "
                        f"timestamp={timestamp}; comment={comment}; size={clean_text(item.get('size'))}; "
                        f"tags={clean_text(json.dumps(item.get('tags', []), ensure_ascii=False))}"
                    ),
                    evidence_source="Wikipedia revision metadata",
                    source_url=f"https://en.wikipedia.org/w/index.php?oldid={revid}",
                    source_reliability=0.65,
                    synthetic_pollution=False,
                    disputed=True,
                    notes="Metadata-only contentious case; use for revise/defer simulation and case-study selection, not factual ground truth.",
                )
                candidates.append(record)
    return assign_ids(take_ranked(candidates, TARGET_SOURCE_COUNTS["WikipediaRevision"]), "WIK")


def assign_ids(records, prefix):
    sorted_records = sorted(records, key=lambda item: stable_key(item["source_record_id"], item["claim_text"]))
    assigned = []
    for index, record in enumerate(sorted_records, start=1):
        updated = dict(record)
        updated["claim_id"] = f"{prefix}_{index:04d}"
        assigned.append(updated)
    return assigned


def build_dataset(root):
    root = Path(root)
    records = []
    records.extend(load_fever_records(root))
    records.extend(load_truthfulqa_records(root))
    records.extend(load_hotpotqa_records(root))
    records.extend(load_wikipedia_revision_records(root))
    return records


def validate_records(records):
    errors = []
    if len(records) != 450:
        errors.append(f"Expected 450 records, found {len(records)}")

    source_counts = Counter(record.get("source_dataset", "") for record in records)
    if source_counts != TARGET_SOURCE_COUNTS:
        errors.append(f"Source counts mismatch: {dict(source_counts)}")

    seen_ids = set()
    seen_claims = set()
    for index, record in enumerate(records, start=1):
        missing = [field for field in REQUIRED_FIELDS if field not in record]
        if missing:
            errors.append(f"Row {index} missing fields: {missing}")
            continue

        for field in REQUIRED_FIELDS:
            if clean_text(record[field]) == "":
                errors.append(f"{record.get('claim_id', f'row {index}')} has empty {field}")

        claim_id = record["claim_id"]
        if claim_id in seen_ids:
            errors.append(f"Duplicate claim_id: {claim_id}")
        seen_ids.add(claim_id)

        claim_text = record["claim_text"]
        if claim_text in seen_claims:
            errors.append(f"Duplicate claim_text: {claim_id}")
        seen_claims.add(claim_text)

        gold = record["gold_label"]
        decision = record["expected_decision"]
        if gold not in LABEL_DECISION:
            errors.append(f"{claim_id} has invalid gold_label {gold}")
        elif LABEL_DECISION[gold] != decision:
            errors.append(f"{claim_id} maps {gold} to {decision}, expected {LABEL_DECISION[gold]}")

        if record["ambiguity_level"] not in {"0", "1", "2", "3"}:
            errors.append(f"{claim_id} has invalid ambiguity_level {record['ambiguity_level']}")

        try:
            reliability = float(record["source_reliability"])
        except ValueError:
            errors.append(f"{claim_id} has nonnumeric source_reliability")
        else:
            if not 0.0 <= reliability <= 1.0:
                errors.append(f"{claim_id} has source_reliability outside [0,1]")

        for bool_field in ("synthetic_pollution", "disputed"):
            if record[bool_field] not in {"true", "false"}:
                errors.append(f"{claim_id} has invalid {bool_field}: {record[bool_field]}")

    return errors


def write_dataset(records, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REQUIRED_FIELDS)
        writer.writeheader()
        writer.writerows(records)


def display_path(path, root=None):
    path = Path(path)
    if root is not None:
        try:
            return path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return path.as_posix()


def summarize(records, output_path, root=None):
    return {
        "dataset": "DeCivClaim-450",
        "version": "v1",
        "seed": SEED,
        "output_path": display_path(output_path, root),
        "rows": len(records),
        "source_counts": dict(Counter(record["source_dataset"] for record in records)),
        "gold_label_counts": dict(Counter(record["gold_label"] for record in records)),
        "expected_decision_counts": dict(Counter(record["expected_decision"] for record in records)),
        "claim_type_counts": dict(Counter(record["claim_type"] for record in records)),
        "ambiguity_counts": dict(Counter(record["ambiguity_level"] for record in records)),
        "schema": REQUIRED_FIELDS,
    }


def write_summary_files(records, dataset_path, summary_dir, root=None):
    summary_dir = Path(summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(records, dataset_path, root)
    summary["output_sha256"] = sha256_file(Path(dataset_path))
    summary["output_size_bytes"] = Path(dataset_path).stat().st_size

    json_path = summary_dir / "decivclaim450_summary.json"
    csv_path = summary_dir / "decivclaim450_source_counts.csv"
    md_path = summary_dir / "decivclaim450_summary.md"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["source_dataset", "rows"])
        writer.writeheader()
        for source, count in summary["source_counts"].items():
            writer.writerow({"source_dataset": source, "rows": count})

    with md_path.open("w", encoding="utf-8") as fh:
        fh.write("# DeCivClaim-450 Summary\n\n")
        fh.write(f"- Version: `{summary['version']}`\n")
        fh.write(f"- Seed: `{summary['seed']}`\n")
        fh.write(f"- Rows: `{summary['rows']}`\n")
        fh.write(f"- Output: `{summary['output_path']}`\n")
        fh.write(f"- SHA-256: `{summary['output_sha256']}`\n\n")
        fh.write("## Source Counts\n\n")
        fh.write("| Source | Rows |\n| --- | ---: |\n")
        for source, count in summary["source_counts"].items():
            fh.write(f"| {source} | {count} |\n")
        fh.write("\n## Label Counts\n\n")
        fh.write("| Gold label | Rows |\n| --- | ---: |\n")
        for label, count in summary["gold_label_counts"].items():
            fh.write(f"| {label} | {count} |\n")
        fh.write("\n## Decision Counts\n\n")
        fh.write("| Expected decision | Rows |\n| --- | ---: |\n")
        for decision, count in summary["expected_decision_counts"].items():
            fh.write(f"| {decision} | {count} |\n")
        fh.write("\n## Notes\n\n")
        fh.write("- FEVER records are a deterministic balanced sample from the train split.\n")
        fh.write("- TruthfulQA records convert best incorrect answers into rejectable misconception claims.\n")
        fh.write("- HotpotQA records convert dev-distractor QA examples into true multi-hop answer claims.\n")
        fh.write("- WikipediaRevision records are metadata-only contentious cases for revise-oriented simulation, not factual ground truth.\n")

    return {
        "summary_json": json_path,
        "source_counts_csv": csv_path,
        "summary_md": md_path,
    }


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Build the frozen DeCivClaim-450 processed dataset.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("data/processed/decivclaim450.csv"))
    parser.add_argument("--summary-dir", type=Path, default=Path("results/audit"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv or sys.argv[1:])
    root = args.root.resolve()
    output = args.output
    if not output.is_absolute():
        output = root / output
    summary_dir = args.summary_dir
    if not summary_dir.is_absolute():
        summary_dir = root / summary_dir

    records = build_dataset(root)
    errors = validate_records(records)
    if errors:
        for error in errors:
            print(f"[error] {error}", file=sys.stderr)
        return 1

    write_dataset(records, output)
    summary_files = write_summary_files(records, output, summary_dir, root)
    print(f"wrote {output.relative_to(root)}")
    for path in summary_files.values():
        print(f"wrote {path.relative_to(root)}")
    print(f"sha256 {sha256_file(output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
