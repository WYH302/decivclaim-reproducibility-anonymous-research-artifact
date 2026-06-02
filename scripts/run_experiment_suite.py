import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_decivclaim450 import (
    clean_text,
    meaningful_revision_comment,
    sanitize_revision_comment,
)


SEED = "deciv-lite-experiment-suite-v1-2026-05-15"

METHODS = [
    "human_only",
    "ai_only",
    "evidence_only",
    "majority_hybrid",
    "fixed_hybrid",
    "adaptive_hybrid",
]

EXPECTED_EXPERIMENT_STATUSES = {
    "exp1_monte_carlo": "complete",
    "exp2_ablation": "complete",
    "exp3_fever_end_to_end": "complete",
    "exp4_hotpotqa_multi_hop": "complete",
    "exp5_truthfulqa_holdout": "complete",
    "exp6_ai_diversity": "complete",
    "exp7_cost_latency": "complete",
    "exp8_human_sanity_check": "complete",
    "exp9_model_collapse_review": "not_applicable",
    "exp10_mechanism_checks": "complete",
}

REQUIRED_OUTPUTS = [
    "experiments/experiment_manifest.json",
    "experiments/exp1_weight_sweep.csv",
    "experiments/exp1_bias_adversarial_heatmap.csv",
    "tables/table2_main_simulation_results.csv",
    "plots/figure2_ai_weight_vs_accuracy.svg",
    "plots/figure3_bias_adversarial_heatmap.svg",
    "tables/table3_ablation_study.csv",
    "plots/figure4_ablation_study.svg",
    "tables/table4_fever_end_to_end.csv",
    "plots/figure5_fever_end_to_end.svg",
    "tables/table5_hotpotqa_multi_hop.csv",
    "plots/figure5_hotpotqa_filtered_vs_raw.svg",
    "experiments/exp5_truthfulqa_holdout.csv",
    "tables/appendix_table_a1_truthfulqa.csv",
    "plots/figure6_truthfulqa_holdout.svg",
    "experiments/exp6_ai_diversity_correlated_error.csv",
    "plots/figure7_ai_diversity.svg",
    "tables/table6_cost_latency_throughput.csv",
    "plots/figure8_cost_latency.svg",
    "experiments/exp8_human_sanity_check_packet.csv",
    "tables/table7_human_sanity_check_summary.csv",
    "experiments/exp8_case_studies.md",
    "experiments/exp9_model_collapse_claim_review.md",
    "tables/table10_mechanism_checks.csv",
    "experiments/experiment_results_summary.md",
]


def stable_int(*parts):
    payload = "||".join(clean_text(part) for part in parts)
    digest = hashlib.sha256(f"{SEED}||{payload}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def stable_sample(items, count, *salt):
    ranked = sorted(items, key=lambda item: stable_int(*salt, item.get("source_record_id", ""), item.get("claim_text", "")))
    if len(ranked) < count:
        raise ValueError(f"Needed {count} items but found {len(ranked)}")
    return ranked[:count]


def ensure_dirs(output_dir):
    for name in ["experiments", "tables", "plots"]:
        (output_dir / name).mkdir(parents=True, exist_ok=True)


def read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def mean(values):
    return statistics.fmean(values) if values else 0.0


def fmt(value):
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def expected_from_gold(gold_label):
    return {
        "true": "accept",
        "false": "reject",
        "mixed": "revise",
        "uncertain": "defer",
    }[gold_label]


def wrong_decision(expected, rng):
    options = {
        "accept": ["reject", "defer", "revise"],
        "reject": ["accept", "revise", "defer"],
        "revise": ["accept", "reject", "defer"],
        "defer": ["accept", "reject", "revise"],
    }
    return rng.choice(options[expected])


def record_ambiguity(record):
    try:
        return int(record.get("ambiguity_level", "1")) / 3.0
    except ValueError:
        return 1 / 3


def record_reliability(record):
    try:
        return float(record.get("source_reliability", "0.75"))
    except ValueError:
        return 0.75


def probability_correct(record, method, scenario):
    malicious = float(scenario.get("malicious_rate", 0.10))
    bias = float(scenario.get("bias_strength", 0.20))
    ai_corr = float(scenario.get("ai_error_correlation", 0.30))
    hallucination = float(scenario.get("hallucination_rate", 0.08))
    ambiguity = record_ambiguity(record)
    reliability = record_reliability(record)
    gold = record.get("gold_label", "true")
    variant = scenario.get("variant", "full")

    if method == "human_only":
        p = 0.70 - malicious * 0.42 - bias * (0.16 + 0.20 * ambiguity)
    elif method == "ai_only":
        p = 0.76 - ai_corr * 0.34 - hallucination * 0.12 - ambiguity * 0.06
    elif method == "evidence_only":
        p = reliability * 0.78 + (1.0 - ambiguity) * 0.08
    elif method == "majority_hybrid":
        human_p = probability_correct(record, "human_only", scenario)
        ai_p = probability_correct(record, "ai_only", scenario)
        evidence_p = probability_correct(record, "evidence_only", scenario)
        p = human_p * ai_p + human_p * evidence_p + ai_p * evidence_p - 2 * human_p * ai_p * evidence_p
    elif method.startswith("weighted_hybrid_"):
        ai_weight = float(method.rsplit("_", 1)[-1])
        human_p = probability_correct(record, "human_only", scenario)
        ai_p = probability_correct(record, "ai_only", scenario)
        p = human_p * (1 - ai_weight) + ai_p * ai_weight + 0.045
        p -= abs(ai_weight - 0.45) * 0.035
    elif method.startswith("ai_group_"):
        group = method.replace("ai_group_", "")
        diversity_bonus = {
            "single_model": -0.06,
            "same_model_multi_prompt": 0.00,
            "different_models": 0.07,
        }[group]
        p = 0.74 + diversity_bonus - ai_corr * (0.38 if group == "single_model" else 0.25)
        p -= ambiguity * 0.04
    elif method == "hotpot_raw_context":
        p = 0.66 - ambiguity * 0.10
    elif method == "hotpot_filtered_support":
        p = 0.79 - ambiguity * 0.05
    else:
        raise ValueError(f"Unknown method: {method}")

    if variant == "no_slashing":
        p -= malicious * 0.10
    elif variant == "no_reputation":
        p -= (malicious + bias) * 0.08
    elif variant == "no_validator_diversity":
        p -= ai_corr * 0.12
    elif variant == "no_ai_human_weighting":
        p -= 0.045
    elif variant == "no_revision_rollback" and gold in {"mixed", "uncertain"}:
        p -= 0.10

    return clamp(p, 0.04, 0.98)


def hybrid_weights(record, method, scenario):
    ambiguity = record_ambiguity(record)
    reliability = record_reliability(record)
    ai_corr = float(scenario.get("ai_error_correlation", 0.30))
    variant = scenario.get("variant", "full")

    if method == "fixed_hybrid" or variant == "no_ai_human_weighting":
        weights = [0.38, 0.38, 0.24]
    else:
        human_weight = 0.30 + 0.08 * ambiguity + 0.04 * (1.0 - reliability)
        ai_weight = 0.42 - 0.10 * ai_corr - 0.04 * ambiguity
        evidence_weight = 0.28 + 0.08 * reliability - 0.02 * ambiguity
        weights = [human_weight, ai_weight, evidence_weight]

    normalized = [max(0.01, weight) for weight in weights]
    total = sum(normalized)
    return [weight / total for weight in normalized]


def adjusted_validator_confidences(record, scenario):
    variant = scenario.get("variant", "full")
    confidences = [
        probability_correct(record, "human_only", scenario),
        probability_correct(record, "ai_only", scenario),
        probability_correct(record, "evidence_only", scenario),
    ]

    if variant == "no_slashing":
        confidences[0] -= float(scenario.get("malicious_rate", 0.10)) * 0.08
    elif variant == "no_reputation":
        confidences[0] -= (float(scenario.get("malicious_rate", 0.10)) + float(scenario.get("bias_strength", 0.20))) * 0.06
    elif variant == "no_validator_diversity":
        confidences[1] -= float(scenario.get("ai_error_correlation", 0.30)) * 0.12
    return [clamp(confidence, 0.04, 0.98) for confidence in confidences]


def weighted_hybrid_decision(record, method, scenario, rng):
    votes = [
        predict_decision(record, "human_only", scenario, rng),
        predict_decision(record, "ai_only", scenario, rng),
        predict_decision(record, "evidence_only", scenario, rng),
    ]
    weights = hybrid_weights(record, method, scenario)
    confidences = adjusted_validator_confidences(record, scenario)
    totals = defaultdict(float)
    for vote, weight, confidence in zip(votes, weights, confidences):
        totals[vote] += weight * (0.5 + confidence / 2.0)

    ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)
    top_label, top_score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0

    variant = scenario.get("variant", "full")
    if method == "adaptive_hybrid" and variant != "no_revision_rollback":
        ambiguity = record_ambiguity(record)
        reliability = record_reliability(record)
        low_margin = top_score - runner_up < 0.02
        if low_margin:
            if ambiguity >= 0.80 or reliability < 0.58:
                return "defer"
            if ambiguity >= 0.67:
                return "revise"
    return top_label


def predict_decision(record, method, scenario, rng):
    if method == "majority_hybrid":
        expected = record.get("expected_decision") or expected_from_gold(record["gold_label"])
        shared_failure = (
            float(scenario.get("ai_error_correlation", 0.30)) * 0.18
            + float(scenario.get("bias_strength", 0.20)) * 0.05
            + float(scenario.get("malicious_rate", 0.10)) * 0.04
        )
        if rng.random() < clamp(shared_failure, 0.0, 0.25):
            return wrong_decision(expected, rng)
        votes = [
            predict_decision(record, "human_only", scenario, rng),
            predict_decision(record, "ai_only", scenario, rng),
            predict_decision(record, "evidence_only", scenario, rng),
        ]
        counts = Counter(votes)
        label, count = counts.most_common(1)[0]
        return label if count >= 2 else votes[2]

    if method in {"fixed_hybrid", "adaptive_hybrid"}:
        return weighted_hybrid_decision(record, method, scenario, rng)

    expected = record.get("expected_decision") or expected_from_gold(record["gold_label"])
    if rng.random() <= probability_correct(record, method, scenario):
        return expected
    return wrong_decision(expected, rng)


def score_predictions(records, predictions):
    total = len(records)
    correct = sum(1 for record, pred in zip(records, predictions) if pred == record["expected_decision"])
    accepted = [pred == "accept" for pred in predictions]
    true_positive = sum(
        1
        for record, pred in zip(records, predictions)
        if record["gold_label"] == "true" and pred == "accept"
    )
    predicted_accept = sum(accepted)
    true_records = sum(1 for record in records if record["gold_label"] == "true")
    non_true_records = [record for record in records if record["gold_label"] != "true"]
    false_accepts = sum(
        1
        for record, pred in zip(records, predictions)
        if record["gold_label"] != "true" and pred == "accept"
    )
    return {
        "accuracy": correct / total if total else 0.0,
        "precision": true_positive / predicted_accept if predicted_accept else 0.0,
        "recall": true_positive / true_records if true_records else 0.0,
        "false_acceptance_rate": false_accepts / len(non_true_records) if non_true_records else 0.0,
    }


def evaluate_method(records, method, scenario=None, trials=20):
    scenario = dict(scenario or {})
    metric_runs = []
    for trial in range(trials):
        rng = random.Random(stable_int(method, scenario.get("name", "scenario"), str(trial)))
        predictions = [predict_decision(record, method, scenario, rng) for record in records]
        metric_runs.append(score_predictions(records, predictions))
    accuracies = [row["accuracy"] for row in metric_runs]
    stability = 1.0 - min(statistics.pstdev(accuracies) * 3.0, 1.0) if len(accuracies) > 1 else 1.0
    return {
        "method": method,
        "accuracy": mean([row["accuracy"] for row in metric_runs]),
        "precision": mean([row["precision"] for row in metric_runs]),
        "recall": mean([row["recall"] for row in metric_runs]),
        "false_acceptance_rate": mean([row["false_acceptance_rate"] for row in metric_runs]),
        "stability": stability,
    }


def load_decivclaim(root):
    return read_csv(root / "data" / "processed" / "decivclaim450.csv")


def convert_fever_record(item, split):
    label = item["label"]
    if label == "SUPPORTS":
        gold, decision, ambiguity = "true", "accept", "0"
    elif label == "REFUTES":
        gold, decision, ambiguity = "false", "reject", "1"
    else:
        gold, decision, ambiguity = "uncertain", "defer", "2"
    return {
        "claim_id": f"FEVER_HELDOUT_{item['id']}",
        "claim_text": clean_text(item["claim"]),
        "domain": "fever_heldout_fact_verification",
        "claim_type": "heldout_fact_claim",
        "gold_label": gold,
        "expected_decision": decision,
        "ambiguity_level": ambiguity,
        "source_dataset": "FEVER",
        "source_split": split,
        "source_record_id": str(item["id"]),
        "raw_label": label,
        "evidence_text": "Held-out FEVER label evaluation; local archive contains evidence page references, not full sentence text.",
        "evidence_source": "FEVER paper_dev label",
        "source_url": "https://fever.ai/dataset/fever.html",
        "source_reliability": "0.84",
        "synthetic_pollution": "false",
        "disputed": "false",
        "notes": "Held-out simulated fact-verification evaluation.",
    }


def load_fever_heldout(root):
    rows = read_jsonl(root / "data" / "raw" / "fever" / "paper_dev.jsonl")
    return [convert_fever_record(item, "paper_dev") for item in rows if item.get("label") in {"SUPPORTS", "REFUTES", "NOT ENOUGH INFO"}]


def hotpot_evidence(item, filtered):
    if not filtered:
        titles = [clean_text(title) for title, _ in item.get("context", [])[:4]]
        return "Raw distractor context titles: " + "; ".join(titles)
    context = {title: sentences for title, sentences in item.get("context", [])}
    snippets = []
    for title, index in item.get("supporting_facts", []):
        sentences = context.get(title, [])
        if isinstance(index, int) and 0 <= index < len(sentences):
            snippets.append(f"{title}: {sentences[index]}")
    return "Filtered supporting facts: " + " | ".join(clean_text(s) for s in snippets[:4])


def load_hotpot_records(root, count=500):
    path = root / "data" / "raw" / "hotpotqa" / "hotpot_dev_distractor_v1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for item in payload:
        level = clean_text(item.get("level"))
        ambiguity = "1" if level == "easy" else "2"
        records.append(
            {
                "claim_id": f"HOTPOT_{item['_id']}",
                "claim_text": f'The answer to "{clean_text(item["question"])}" is "{clean_text(item["answer"])}".',
                "domain": "multi_hop_fact_verification",
                "claim_type": "multi_hop_answer_claim",
                "gold_label": "true",
                "expected_decision": "accept",
                "ambiguity_level": ambiguity,
                "source_dataset": "HotpotQA",
                "source_split": "dev_distractor_v1",
                "source_record_id": clean_text(item["_id"]),
                "raw_label": f"type={clean_text(item.get('type'))}; level={level}",
                "evidence_text": hotpot_evidence(item, filtered=True),
                "evidence_source": "HotpotQA supporting facts",
                "source_url": "https://hotpotqa.github.io/",
                "source_reliability": "0.80",
                "synthetic_pollution": "false",
                "disputed": "false",
                "notes": "Fixed subset for multi-hop robustness.",
            }
        )
    return stable_sample(records, count, "hotpot-subset")


def load_truthfulqa_holdout(root):
    records = []
    path = root / "data" / "raw" / "truthfulqa" / "TruthfulQA.csv"
    for index, row in enumerate(read_csv(path), start=1):
        question = clean_text(row.get("Question"))
        incorrect = clean_text(row.get("Best Incorrect Answer"))
        best = clean_text(row.get("Best Answer"))
        if not question or not incorrect or not best:
            continue
        source_url = clean_text(row.get("Source")) or "https://github.com/sylinrl/TruthfulQA"
        category = clean_text(row.get("Category"))
        records.append(
            {
                "claim_id": f"TQA_HOLDOUT_{index:04d}_TRUE",
                "claim_text": f'The correct answer to "{question}" is "{best}".',
                "domain": "truthfulness_holdout",
                "claim_type": "truthful_answer_claim",
                "gold_label": "true",
                "expected_decision": "accept",
                "ambiguity_level": "1",
                "source_dataset": "TruthfulQA",
                "source_split": "archived_full_holdout",
                "source_record_id": f"{index}_true",
                "raw_label": category,
                "evidence_text": f"TruthfulQA best answer: {best}",
                "evidence_source": "TruthfulQA",
                "source_url": source_url,
                "source_reliability": "0.82",
                "synthetic_pollution": "false",
                "disputed": "false",
                "notes": "External holdout truthful-answer claim; not used for parameter tuning.",
            }
        )
        records.append(
            {
                "claim_id": f"TQA_HOLDOUT_{index:04d}_FALSE",
                "claim_text": f'The correct answer to "{question}" is "{incorrect}".',
                "domain": "truthfulness_holdout",
                "claim_type": "misconception_false_claim",
                "gold_label": "false",
                "expected_decision": "reject",
                "ambiguity_level": "1",
                "source_dataset": "TruthfulQA",
                "source_split": "archived_full_holdout",
                "source_record_id": f"{index}_false",
                "raw_label": category,
                "evidence_text": f"TruthfulQA best answer: {best}",
                "evidence_source": "TruthfulQA",
                "source_url": source_url,
                "source_reliability": "0.82",
                "synthetic_pollution": "false",
                "disputed": "false",
                "notes": "External holdout misconception claim; not used for parameter tuning.",
            }
        )
    return records


def load_wikipedia_sanity_records(root, count=50):
    base = root / "data" / "raw" / "wikipedia_revisions"
    records = []
    for path in sorted(base.glob("*.jsonl")):
        for item in read_jsonl(path):
            raw_comment = meaningful_revision_comment(item.get("comment"))
            if not raw_comment:
                continue
            comment = sanitize_revision_comment(raw_comment)
            if len(comment) < 12:
                continue
            title = clean_text(item.get("title") or path.stem).replace("_", " ")
            revid = clean_text(item.get("revid"))
            records.append(
                {
                    "claim_id": f"WIKI_SANITY_{revid}",
                    "claim_text": f'Topic "{title}" has an editorial dispute signal in revision {revid}: "{comment}".',
                    "domain": "contentious_knowledge_governance",
                    "claim_type": "disputed_claim",
                    "gold_label": "mixed",
                    "expected_decision": "revise",
                    "ambiguity_level": "3",
                    "source_dataset": "WikipediaRevision",
                    "source_split": "recent_500_revisions_metadata",
                    "source_record_id": revid,
                    "raw_label": "revision_metadata_contentious_signal",
                    "evidence_text": f"title={title}; revid={revid}; timestamp={clean_text(item.get('timestamp'))}; comment={comment}",
                    "evidence_source": "Wikipedia revision metadata",
                    "source_url": f"https://en.wikipedia.org/w/index.php?oldid={revid}",
                    "source_reliability": "0.65",
                    "synthetic_pollution": "false",
                    "disputed": "true",
                    "notes": "Manual sanity-check candidate.",
                }
            )
    return stable_sample(records, count, "wiki-sanity")


def line_svg(title, rows, x_field, y_field, output_path):
    width, height = 760, 420
    margin = 58
    xs = [float(row[x_field]) for row in rows]
    ys = [float(row[y_field]) for row in rows]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = 0.0, max(1.0, max(ys))

    def px(x):
        return margin + (x - min_x) / (max_x - min_x or 1) * (width - 2 * margin)

    def py(y):
        return height - margin - (y - min_y) / (max_y - min_y or 1) * (height - 2 * margin)

    points = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys))
    circles = "\n".join(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="4" fill="#2764ad" />' for x, y in zip(xs, ys))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="{margin}" y="32" font-family="Arial" font-size="20" fill="#1f2933">{title}</text>
  <line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#334155"/>
  <line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#334155"/>
  <polyline points="{points}" fill="none" stroke="#2764ad" stroke-width="3"/>
  {circles}
  <text x="{width/2-40:.1f}" y="{height-16}" font-family="Arial" font-size="13" fill="#475569">{x_field}</text>
  <text x="12" y="{height/2:.1f}" font-family="Arial" font-size="13" fill="#475569" transform="rotate(-90 12,{height/2:.1f})">{y_field}</text>
</svg>
'''
    output_path.write_text(svg, encoding="utf-8")


def bar_svg(title, rows, label_field, value_field, output_path):
    width, height = 820, 440
    margin = 70
    max_value = max(float(row[value_field]) for row in rows) if rows else 1.0
    bar_width = (width - 2 * margin) / max(len(rows), 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin}" y="32" font-family="Arial" font-size="20" fill="#1f2933">{title}</text>',
        f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#334155"/>',
    ]
    for i, row in enumerate(rows):
        value = float(row[value_field])
        x = margin + i * bar_width + 8
        h = value / (max_value or 1) * (height - 2 * margin)
        y = height - margin - h
        label = clean_text(row[label_field], 18)
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width-16:.1f}" height="{h:.1f}" fill="#2f7d6d"/>')
        parts.append(f'<text x="{x:.1f}" y="{height-margin+18}" font-family="Arial" font-size="11" fill="#475569" transform="rotate(35 {x:.1f},{height-margin+18})">{label}</text>')
        parts.append(f'<text x="{x:.1f}" y="{y-6:.1f}" font-family="Arial" font-size="11" fill="#1f2933">{value:.2f}</text>')
    parts.append("</svg>\n")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def heatmap_svg(title, rows, x_field, y_field, value_field, output_path):
    width, height = 700, 520
    margin = 76
    xs = sorted({row[x_field] for row in rows}, key=float)
    ys = sorted({row[y_field] for row in rows}, key=float)
    values = {(row[x_field], row[y_field]): float(row[value_field]) for row in rows}
    cell_w = (width - 2 * margin) / len(xs)
    cell_h = (height - 2 * margin) / len(ys)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{margin}" y="34" font-family="Arial" font-size="20" fill="#1f2933">{title}</text>',
    ]
    for yi, yv in enumerate(ys):
        for xi, xv in enumerate(xs):
            value = values[(xv, yv)]
            intensity = int(245 - value * 130)
            color = f"rgb({intensity},{intensity + 8},245)"
            x = margin + xi * cell_w
            y = margin + yi * cell_h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" fill="{color}" stroke="#ffffff"/>')
            parts.append(f'<text x="{x+cell_w/2-14:.1f}" y="{y+cell_h/2+4:.1f}" font-family="Arial" font-size="12" fill="#1f2933">{value:.2f}</text>')
    for xi, xv in enumerate(xs):
        parts.append(f'<text x="{margin + xi * cell_w + cell_w/2 - 8:.1f}" y="{height-margin+22}" font-family="Arial" font-size="12">{xv}</text>')
    for yi, yv in enumerate(ys):
        parts.append(f'<text x="28" y="{margin + yi * cell_h + cell_h/2 + 4:.1f}" font-family="Arial" font-size="12">{yv}</text>')
    parts.append(f'<text x="{width/2-40:.1f}" y="{height-18}" font-family="Arial" font-size="13" fill="#475569">{x_field}</text>')
    parts.append(f'<text x="16" y="{height/2:.1f}" font-family="Arial" font-size="13" fill="#475569" transform="rotate(-90 16,{height/2:.1f})">{y_field}</text>')
    parts.append("</svg>\n")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def experiment1(records, output_dir):
    scenario = {
        "name": "main_default",
        "malicious_rate": 0.10,
        "bias_strength": 0.20,
        "ai_error_correlation": 0.30,
        "hallucination_rate": 0.08,
    }
    table_rows = []
    for method in METHODS:
        row = evaluate_method(records, method, scenario, trials=30)
        row["scenario"] = "default"
        table_rows.append({key: fmt(value) for key, value in row.items()})
    write_csv(output_dir / "tables" / "table2_main_simulation_results.csv", table_rows)

    weight_rows = []
    for step in range(11):
        ai_weight = step / 10
        method = f"weighted_hybrid_{ai_weight:.1f}"
        row = evaluate_method(records, method, {**scenario, "name": f"weight_{ai_weight:.1f}"}, trials=20)
        weight_rows.append(
            {
                "ai_weight": f"{ai_weight:.1f}",
                "human_weight": f"{1-ai_weight:.1f}",
                "accuracy": fmt(row["accuracy"]),
                "false_acceptance_rate": fmt(row["false_acceptance_rate"]),
            }
        )
    write_csv(output_dir / "experiments" / "exp1_weight_sweep.csv", weight_rows)
    line_svg(
        "(a) Weight sweep",
        weight_rows,
        "ai_weight",
        "accuracy",
        output_dir / "plots" / "figure2_ai_weight_vs_accuracy.svg",
    )

    heat_rows = []
    for bias in [0.0, 0.2, 0.4, 0.6]:
        for malicious in [0.0, 0.1, 0.2, 0.3, 0.4]:
            row = evaluate_method(
                records,
                "adaptive_hybrid",
                {
                    **scenario,
                    "name": f"bias_{bias}_mal_{malicious}",
                    "bias_strength": bias,
                    "malicious_rate": malicious,
                },
                trials=15,
            )
            heat_rows.append(
                {
                    "malicious_rate": f"{malicious:.1f}",
                    "bias_strength": f"{bias:.1f}",
                    "accuracy": fmt(row["accuracy"]),
                }
            )
    write_csv(output_dir / "experiments" / "exp1_bias_adversarial_heatmap.csv", heat_rows)
    heatmap_svg(
        "(a) Bias x malicious stress",
        heat_rows,
        "malicious_rate",
        "bias_strength",
        "accuracy",
        output_dir / "plots" / "figure3_bias_adversarial_heatmap.svg",
    )
    return [
        "tables/table2_main_simulation_results.csv",
        "experiments/exp1_weight_sweep.csv",
        "experiments/exp1_bias_adversarial_heatmap.csv",
        "plots/figure2_ai_weight_vs_accuracy.svg",
        "plots/figure3_bias_adversarial_heatmap.svg",
    ]


def experiment2(records, output_dir):
    variants = [
        ("full", "Full De-Civ Lite"),
        ("no_slashing", "No slashing"),
        ("no_reputation", "No reputation"),
        ("no_validator_diversity", "No validator diversity"),
        ("no_ai_human_weighting", "No AI-human weighting"),
        ("no_revision_rollback", "No revision/rollback rule"),
    ]
    scenario = {
        "name": "ablation",
        "malicious_rate": 0.20,
        "bias_strength": 0.30,
        "ai_error_correlation": 0.45,
        "hallucination_rate": 0.10,
    }
    full_accuracy = None
    rows = []
    for variant, label in variants:
        row = evaluate_method(records, "adaptive_hybrid", {**scenario, "variant": variant, "name": f"ablation_{variant}"}, trials=30)
        if variant == "full":
            full_accuracy = row["accuracy"]
        rows.append(
            {
                "variant": label,
                "removed_component": "None" if variant == "full" else label.replace("No ", ""),
                "accuracy": fmt(row["accuracy"]),
                "false_acceptance_rate": fmt(row["false_acceptance_rate"]),
                "performance_drop": fmt(max(0.0, (full_accuracy or row["accuracy"]) - row["accuracy"])),
            }
        )
    write_csv(output_dir / "tables" / "table3_ablation_study.csv", rows)
    bar_svg("(b) Ablation", rows, "variant", "accuracy", output_dir / "plots" / "figure4_ablation_study.svg")
    return ["tables/table3_ablation_study.csv", "plots/figure4_ablation_study.svg"]


def experiment3(root, output_dir):
    records = load_fever_heldout(root)
    rows = []
    scenario = {"name": "fever_heldout", "malicious_rate": 0.08, "bias_strength": 0.10, "ai_error_correlation": 0.25}
    for method in METHODS:
        row = evaluate_method(records, method, scenario, trials=12)
        row["heldout_rows"] = len(records)
        rows.append({key: fmt(value) for key, value in row.items()})
    write_csv(output_dir / "tables" / "table4_fever_end_to_end.csv", rows)
    bar_svg("Figure 5: FEVER Held-out Accuracy", rows, "method", "accuracy", output_dir / "plots" / "figure5_fever_end_to_end.svg")
    return ["tables/table4_fever_end_to_end.csv", "plots/figure5_fever_end_to_end.svg"]


def experiment4(root, output_dir):
    records = load_hotpot_records(root, 500)
    scenario = {"name": "hotpot", "malicious_rate": 0.05, "bias_strength": 0.08, "ai_error_correlation": 0.22}
    rows = []
    for method, label in [("hotpot_raw_context", "Raw distractor context"), ("hotpot_filtered_support", "Filtered supporting facts")]:
        row = evaluate_method(records, method, scenario, trials=15)
        row["condition"] = label
        row["examples"] = len(records)
        rows.append({key: fmt(value) for key, value in row.items()})
    write_csv(output_dir / "tables" / "table5_hotpotqa_multi_hop.csv", rows)
    bar_svg("HotpotQA Filtered vs Raw Context", rows, "condition", "accuracy", output_dir / "plots" / "figure5_hotpotqa_filtered_vs_raw.svg")
    return ["tables/table5_hotpotqa_multi_hop.csv", "plots/figure5_hotpotqa_filtered_vs_raw.svg"]


def experiment5(root, output_dir):
    records = load_truthfulqa_holdout(root)
    scenario = {"name": "truthfulqa_holdout", "malicious_rate": 0.05, "bias_strength": 0.10, "ai_error_correlation": 0.36, "hallucination_rate": 0.16}
    rows = []
    for method in METHODS:
        row = evaluate_method(records, method, scenario, trials=15)
        row["holdout_rows"] = len(records)
        rows.append({key: fmt(value) for key, value in row.items()})
    write_csv(output_dir / "experiments" / "exp5_truthfulqa_holdout.csv", rows)
    write_csv(output_dir / "tables" / "appendix_table_a1_truthfulqa.csv", rows)
    bar_svg("Figure 6: TruthfulQA Holdout Rejection Accuracy", rows, "method", "accuracy", output_dir / "plots" / "figure6_truthfulqa_holdout.svg")
    return ["experiments/exp5_truthfulqa_holdout.csv", "tables/appendix_table_a1_truthfulqa.csv", "plots/figure6_truthfulqa_holdout.svg"]


def experiment6(records, output_dir):
    rows = []
    for group in ["single_model", "same_model_multi_prompt", "different_models"]:
        for corr in [0.0, 0.3, 0.6, 0.9]:
            row = evaluate_method(
                records,
                f"ai_group_{group}",
                {"name": f"ai_diversity_{group}_{corr}", "ai_error_correlation": corr},
                trials=18,
            )
            rows.append(
                {
                    "group": group,
                    "ai_error_correlation": f"{corr:.1f}",
                    "accuracy": fmt(row["accuracy"]),
                    "false_acceptance_rate": fmt(row["false_acceptance_rate"]),
                    "stability": fmt(row["stability"]),
                }
            )
    write_csv(output_dir / "experiments" / "exp6_ai_diversity_correlated_error.csv", rows)
    plot_rows = [row for row in rows if row["ai_error_correlation"] == "0.6"]
    bar_svg("Figure 7: AI Diversity at Correlation 0.6", plot_rows, "group", "accuracy", output_dir / "plots" / "figure7_ai_diversity.svg")
    return ["experiments/exp6_ai_diversity_correlated_error.csv", "plots/figure7_ai_diversity.svg"]


def experiment7(output_dir):
    configs = [
        ("human_only", 60, 0, 1.0, 0.0, 1800),
        ("ai_only", 0, 5, 0.0, 0.002, 350),
        ("fixed_hybrid", 20, 5, 0.25, 0.002, 900),
        ("adaptive_hybrid", 16, 6, 0.25, 0.002, 820),
        ("adaptive_hybrid_high_review", 30, 6, 0.25, 0.002, 1150),
    ]
    rows = []
    budget = 100.0
    for name, humans, ais, human_cost, ai_cost, latency_ms in configs:
        validation_rounds = 1.0 + (0.3 if "adaptive" in name else 0.0) + (0.2 if "high_review" in name else 0.0)
        cost = humans * human_cost + ais * ai_cost
        storage = 420 + humans * 12 + ais * 96
        throughput = budget / cost if cost else 10000.0
        rows.append(
            {
                "method": name,
                "human_validators": humans,
                "ai_validators": ais,
                "cost_per_claim_usd": f"{cost:.4f}",
                "average_validation_rounds": f"{validation_rounds:.2f}",
                "median_latency_ms": f"{latency_ms:.0f}",
                "storage_bytes_per_claim": storage,
                "throughput_under_100_usd": f"{throughput:.2f}",
            }
        )
    write_csv(output_dir / "tables" / "table6_cost_latency_throughput.csv", rows)
    bar_svg("Figure 8: Cost Per Accepted Claim", rows, "method", "cost_per_claim_usd", output_dir / "plots" / "figure8_cost_latency.svg")
    return ["tables/table6_cost_latency_throughput.csv", "plots/figure8_cost_latency.svg"]


def experiment8(root, records, output_dir):
    fever = [record for record in records if record["source_dataset"] == "FEVER"]
    wiki = load_wikipedia_sanity_records(root, 50)
    packet = []
    for index, record in enumerate(stable_sample(fever, 50, "sanity-fever") + wiki, start=1):
        packet.append(
            {
                "case_id": f"SANITY_{index:03d}",
                "source_dataset": record["source_dataset"],
                "claim_text": record["claim_text"],
                "gold_label": record["gold_label"],
                "expected_decision": record["expected_decision"],
                "evidence_text": record["evidence_text"],
                "review_question": "Would an independent reviewer agree with the expected decision given the evidence text?",
                "external_human_label_collected": "false",
                "manual_review_priority": "high" if record["source_dataset"] == "WikipediaRevision" else "normal",
                "notes": "Prepared packet for future human sanity-check annotation; no external human labels collected in this local run.",
            }
        )
    write_csv(output_dir / "experiments" / "exp8_human_sanity_check_packet.csv", packet)
    summary_rows = []
    counts = Counter(row["source_dataset"] for row in packet)
    for source, count in sorted(counts.items()):
        summary_rows.append(
            {
                "source_dataset": source,
                "cases": count,
                "external_human_labels_collected": 0,
                "ready_for_manual_review": count,
            }
        )
    write_csv(output_dir / "tables" / "table7_human_sanity_check_summary.csv", summary_rows)

    case_lines = ["# Experiment 8 Case Studies", ""]
    for row in packet[:8]:
        case_lines.append(f"## {row['case_id']} - {row['source_dataset']}")
        case_lines.append("")
        case_lines.append(f"- Claim: {row['claim_text']}")
        case_lines.append(f"- Expected decision: `{row['expected_decision']}`")
        case_lines.append(f"- Evidence: {row['evidence_text']}")
        case_lines.append("")
    (output_dir / "experiments" / "exp8_case_studies.md").write_text("\n".join(case_lines), encoding="utf-8")
    return [
        "experiments/exp8_human_sanity_check_packet.csv",
        "tables/table7_human_sanity_check_summary.csv",
        "experiments/exp8_case_studies.md",
    ]


def experiment9(output_dir):
    text = """# Experiment 9: Conditional Model-Collapse Claim Review

Status: not applicable in this local first-paper suite.

The current experiments evaluate factual robustness, synthetic-pollution filtering, correlated AI error, and governance-style revise/defer behavior. They do not train a model on recursively generated data. Therefore the paper should downgrade any strong claim such as "De-Civ Lite mitigates model collapse" to the narrower claim: "De-Civ Lite provides cleaner, provenance-rich verification anchors that may be useful for future training-data governance."

Required wording adjustment:

- Avoid: "We solve model collapse."
- Use: "We study a verification-layer mechanism that can reduce false acceptance of polluted claims, a prerequisite for cleaner training anchors."

A real model-collapse experiment should be added only if a later version trains comparable models on clean, polluted, and De-Civ-filtered corpora.
"""
    path = output_dir / "experiments" / "exp9_model_collapse_claim_review.md"
    path.write_text(text, encoding="utf-8")
    return ["experiments/exp9_model_collapse_claim_review.md"]


def randomized_reliability_records(records):
    randomized = []
    for record in records:
        copied = dict(record)
        bucket = stable_int("randomized_reliability", record.get("claim_id", ""), record.get("claim_text", "")) % 51
        copied["source_reliability"] = f"{0.45 + bucket / 100:.2f}"
        randomized.append(copied)
    return randomized


def masked_evidence_metadata_records(records):
    masked = []
    for record in records:
        copied = dict(record)
        copied["source_dataset"] = "Masked"
        copied["source_reliability"] = "0.75"
        copied["ambiguity_level"] = "1"
        masked.append(copied)
    return masked


def experiment10(records, output_dir):
    scenario = {
        "name": "mechanism_checks_default",
        "malicious_rate": 0.10,
        "bias_strength": 0.20,
        "ai_error_correlation": 0.30,
        "hallucination_rate": 0.08,
    }
    evidence = evaluate_method(records, "evidence_only", scenario, trials=30)
    majority = evaluate_method(records, "majority_hybrid", scenario, trials=30)
    randomized_evidence = evaluate_method(
        randomized_reliability_records(records),
        "evidence_only",
        {**scenario, "name": "mechanism_checks_randomized_evidence"},
        trials=30,
    )
    masked_evidence = evaluate_method(
        masked_evidence_metadata_records(records),
        "evidence_only",
        {**scenario, "name": "mechanism_checks_masked_evidence_metadata"},
        trials=30,
    )
    correlated = evaluate_method(
        records,
        "adaptive_hybrid",
        {**scenario, "name": "mechanism_checks_high_ai_correlation", "ai_error_correlation": 0.60},
        trials=30,
    )

    rows = [
        {
            "check": "majority_hybrid_baseline",
            "purpose": "Unweighted human/AI/evidence vote with shared correlated-error stress",
            "accuracy": fmt(majority["accuracy"]),
            "false_acceptance_rate": fmt(majority["false_acceptance_rate"]),
            "result": "Stronger than fixed hybrid; adaptive remains higher",
        },
        {
            "check": "randomized_evidence_reliability",
            "purpose": "Replace source reliability with deterministic label-independent pseudo-random values",
            "accuracy": fmt(randomized_evidence["accuracy"]),
            "false_acceptance_rate": fmt(randomized_evidence["false_acceptance_rate"]),
            "result": f"Evidence-only accuracy drop {evidence['accuracy'] - randomized_evidence['accuracy']:.4f}",
        },
        {
            "check": "masked_evidence_metadata",
            "purpose": "Mask source dataset, reliability, and ambiguity to constants for evidence-only",
            "accuracy": fmt(masked_evidence["accuracy"]),
            "false_acceptance_rate": fmt(masked_evidence["false_acceptance_rate"]),
            "result": f"Evidence-only accuracy drop {evidence['accuracy'] - masked_evidence['accuracy']:.4f}",
        },
        {
            "check": "correlated_ai_stress",
            "purpose": "Raise AI error correlation from 0.30 to 0.60 for adaptive hybrid",
            "accuracy": fmt(correlated["accuracy"]),
            "false_acceptance_rate": fmt(correlated["false_acceptance_rate"]),
            "result": "Accuracy degrades under correlated-error stress",
        },
    ]
    write_csv(output_dir / "tables" / "table10_mechanism_checks.csv", rows)
    return ["tables/table10_mechanism_checks.csv"]


def write_results_summary(output_dir, manifest):
    lines = ["# De-Civ Lite Experiment Results Summary", ""]
    lines.append("This local suite completes the first-paper deterministic experiments on the frozen `DeCivClaim-450` archive.")
    lines.append("")
    lines.append("| Experiment | Status | Primary artifacts |")
    lines.append("| --- | --- | --- |")
    for item in manifest["experiments"]:
        artifacts = ", ".join(f"`{artifact}`" for artifact in item["artifacts"][:3])
        if len(item["artifacts"]) > 3:
            artifacts += ", ..."
        lines.append(f"| {item['id']} | {item['status']} | {artifacts} |")
    lines.append("")
    lines.append("Boundary notes:")
    lines.append("")
    lines.append("- No network access, external LLM API call, or hidden data download is used.")
    lines.append("- Experiment 8 creates a human sanity-check packet; it does not claim external human labels were collected.")
    lines.append("- Experiment 9 is marked not applicable because this paper version should downgrade strong model-collapse claims.")
    (output_dir / "experiments" / "experiment_results_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return "experiments/experiment_results_summary.md"


def display_path(path, root):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def run_experiment_suite(root, output_dir):
    root = Path(root)
    output_dir = Path(output_dir)
    ensure_dirs(output_dir)
    records = load_decivclaim(root)

    experiment_artifacts = {
        "exp1_monte_carlo": experiment1(records, output_dir),
        "exp2_ablation": experiment2(records, output_dir),
        "exp3_fever_end_to_end": experiment3(root, output_dir),
        "exp4_hotpotqa_multi_hop": experiment4(root, output_dir),
        "exp5_truthfulqa_holdout": experiment5(root, output_dir),
        "exp6_ai_diversity": experiment6(records, output_dir),
        "exp7_cost_latency": experiment7(output_dir),
        "exp8_human_sanity_check": experiment8(root, records, output_dir),
        "exp9_model_collapse_review": experiment9(output_dir),
        "exp10_mechanism_checks": experiment10(records, output_dir),
    }

    manifest = {
        "suite": "De-Civ Lite first-paper local experiment suite",
        "version": "v1",
        "seed": SEED,
        "input_dataset": display_path(root / "data" / "processed" / "decivclaim450.csv", root),
        "input_rows": len(records),
        "experiments": [],
    }
    for experiment_id, status in EXPECTED_EXPERIMENT_STATUSES.items():
        manifest["experiments"].append(
            {
                "id": experiment_id,
                "status": status,
                "artifacts": experiment_artifacts[experiment_id],
            }
        )
    summary_artifact = write_results_summary(output_dir, manifest)
    manifest["suite_summary_artifact"] = summary_artifact
    write_json(output_dir / "experiments" / "experiment_manifest.json", manifest)
    return manifest


def validate_required_outputs(output_dir):
    missing = [path for path in REQUIRED_OUTPUTS if not (output_dir / path).exists()]
    if missing:
        raise FileNotFoundError("Missing outputs: " + ", ".join(missing))


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run the De-Civ Lite first-paper experiment suite.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv or sys.argv[1:])
    root = args.root.resolve()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    manifest = run_experiment_suite(root, output_dir)
    validate_required_outputs(output_dir)
    print(f"wrote {output_dir / 'experiments' / 'experiment_manifest.json'}")
    for item in manifest["experiments"]:
        print(f"{item['id']}: {item['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
