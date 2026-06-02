"""Audit the local CIKM paper package for submission-readiness blockers."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path


BLOCKER_PATTERN = re.compile(
    r"Citation `.*?' undefined|Reference `.*?' undefined|There were undefined references|"
    r"Package natbib Warning|! LaTeX Error|! Emergency stop"
)


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def detect_genai_start_page(pdf_path: Path, total_pages: int) -> int | None:
    if not pdf_path.exists() or total_pages <= 0:
        return None
    for page in range(1, total_pages + 1):
        try:
            result = subprocess.run(
                ["pdftotext", "-f", str(page), "-l", str(page), str(pdf_path), "-"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except OSError:
            return None
        if result.returncode == 0 and "GenAI Usage Disclosure" in result.stdout:
            return page
    return None


def find_paper_root(root: Path) -> Path:
    env_root = os.environ.get("CIKM_PAPER_ROOT")
    paper_candidates = []
    if env_root:
        paper_candidates.append(Path(env_root))
    paper_candidates.extend([root, root / "paper", root.parent / "paper"])
    return next((path for path in paper_candidates if (path / "2026CIKM").exists()), root / "paper")


def audit_submission(root: Path) -> dict:
    paper_root = find_paper_root(root)
    docs_root = root / "docs"
    if not docs_root.exists() and (paper_root / "docs").exists():
        docs_root = paper_root / "docs"

    paper_dir = paper_root / "2026CIKM"
    tex_path = paper_dir / "deciv_lite_cikm2026.tex"
    pdf_path = paper_dir / "deciv_lite_cikm2026.pdf"
    log_path = paper_dir / "deciv_lite_cikm2026.log"
    short_tex_path = paper_dir / "deciv_lite_cikm2026_short.tex"
    short_pdf_path = paper_dir / "deciv_lite_cikm2026_short.pdf"
    short_log_path = paper_dir / "deciv_lite_cikm2026_short.log"
    figures_dir = paper_dir / "figures"
    supplement_path = paper_dir / "SUPPLEMENT_README.md"
    checklist_path = paper_dir / "SUBMISSION_CHECKLIST.md"
    llm_sample_path = root / "data" / "processed" / "llm_validator_sample100.csv"
    llm_protocol_path = docs_root / "llm_validator_protocol.md"
    llm_result_path = root / "results" / "experiments" / "llm_validator_pilot100_deepseek_chat.csv"
    llm_summary_path = root / "results" / "experiments" / "llm_validator_pilot100_deepseek_chat_summary.json"
    llm_ablation_summary_path = root / "results" / "experiments" / "llm_validator_prompt_ablation_summary.csv"
    llm_ablation_doc_path = docs_root / "llm_validator_prompt_ablation.md"
    llm_v2_sample_path = root / "data" / "processed" / "llm_validator_sample100_v2.csv"
    llm_v2_summary_path = root / "results" / "experiments" / "llm_validator_v2_prompt_ablation_summary.csv"
    llm_v2_doc_path = docs_root / "llm_validator_pilot_v2_results.md"
    human_annotation_protocol_path = docs_root / "human_sanity_check_10_annotator_protocol.md"
    human_annotation_forms_dir = root / "data" / "processed" / "human_sanity_check_forms"
    human_annotation_filled_path = human_annotation_forms_dir / "human_sanity_check_10x100_filled.csv"
    human_annotation_summary_path = root / "results" / "experiments" / "human_sanity_check_10x100_summary.json"
    human_annotation_case_summary_path = (
        root / "results" / "experiments" / "human_sanity_check_10x100_case_summary.csv"
    )
    human_annotation_table_path = root / "results" / "tables" / "table7_human_sanity_check_summary.csv"
    human_validation_v2_dir = root / "data" / "processed" / "human_validation_v2"
    human_validation_v2_packet_path = human_validation_v2_dir / "human_validation_v2_packet.csv"
    human_validation_v2_answer_key_path = human_validation_v2_dir / "human_validation_v2_answer_key.csv"
    human_validation_v2_summary_path = human_validation_v2_dir / "human_validation_v2_summary.json"
    human_validation_v2_llm_sample_path = human_validation_v2_dir / "human_validation_v2_llm_sample.csv"
    human_validation_v2_llm_summary_path = human_validation_v2_dir / "human_validation_v2_llm_sample_summary.json"
    human_validation_v2_reviewer_dir = human_validation_v2_dir / "reviewer_forms"
    human_validation_v2_doc_path = docs_root / "human_validation_v2_packet.md"
    human_validation_v2_llm_pilot_path = (
        root / "results" / "experiments" / "human_validation_v2_pilot100_deepseek_chat_revise_guided.csv"
    )
    human_validation_v2_llm_pilot_summary_path = (
        root / "results" / "experiments" / "human_validation_v2_pilot100_deepseek_chat_revise_guided_summary.json"
    )
    human_validation_v2_llm_pilot_doc_path = docs_root / "human_validation_v2_llm_pilot_results.md"
    human_validation_v2_filled_path = human_validation_v2_dir / "human_validation_v2_10x100_filled.csv"
    human_validation_v2_annotation_summary_path = (
        root / "results" / "experiments" / "human_validation_v2_10x100_summary.json"
    )
    human_validation_v2_annotation_case_summary_path = (
        root / "results" / "experiments" / "human_validation_v2_10x100_case_summary.csv"
    )
    human_validation_v2_annotation_table_path = root / "results" / "tables" / "table8_human_validation_v2_summary.csv"
    human_validation_v2_annotation_doc_path = docs_root / "human_validation_v2_results.md"
    human_validation_v2_multi_model_path = (
        root / "results" / "experiments" / "human_validation_v2_multi_model_pilot.csv"
    )
    human_validation_v2_multi_model_summary_path = (
        root / "results" / "experiments" / "human_validation_v2_multi_model_pilot_summary.json"
    )
    human_validation_v2_multi_model_table_path = root / "results" / "tables" / "table9_multi_model_validator_summary.csv"
    human_validation_v2_multi_model_confusion_path = (
        root / "results" / "experiments" / "human_validation_v2_multi_model_confusion.csv"
    )
    human_validation_v2_multi_model_consensus_summary_path = (
        root / "results" / "experiments" / "human_validation_v2_multi_model_consensus_summary.json"
    )
    human_validation_v2_multi_model_doc_path = docs_root / "multi_model_validator_results.md"
    human_validation_v2_replay_table_path = root / "results" / "tables" / "table11_real_validator_replay.csv"
    llm_v2_result_paths = [
        root / "results" / "experiments" / f"llm_validator_pilot100_v2_deepseek_chat_{variant}{suffix}"
        for variant in ["baseline", "revise_guided", "revise_fewshot"]
        for suffix in [".csv", "_summary.json"]
    ]

    tex = read_text(tex_path)
    short_tex = read_text(short_tex_path)
    log = read_text(log_path)
    short_log = read_text(short_log_path)
    supplement = read_text(supplement_path)
    llm_protocol = read_text(llm_protocol_path).lower()
    combined_api_docs = f"{supplement}\n{llm_protocol}".lower()
    llm_marked_not_run = "prepared, not run" in llm_protocol
    llm_marked_completed = "status: completed" in llm_protocol
    llm_results_exist = llm_result_path.exists() and llm_summary_path.exists()
    llm_ablation_results_exist = llm_ablation_summary_path.exists() and llm_ablation_doc_path.exists()
    llm_v2_results_exist = llm_v2_summary_path.exists() and all(path.exists() for path in llm_v2_result_paths)
    human_summary = {}
    if human_annotation_summary_path.exists():
        try:
            human_summary = json.loads(read_text(human_annotation_summary_path))
        except json.JSONDecodeError:
            human_summary = {}
    human_validation_v2_summary = {}
    if human_validation_v2_summary_path.exists():
        try:
            human_validation_v2_summary = json.loads(read_text(human_validation_v2_summary_path))
        except json.JSONDecodeError:
            human_validation_v2_summary = {}
    human_validation_v2_llm_summary = {}
    if human_validation_v2_llm_summary_path.exists():
        try:
            human_validation_v2_llm_summary = json.loads(read_text(human_validation_v2_llm_summary_path))
        except json.JSONDecodeError:
            human_validation_v2_llm_summary = {}
    human_validation_v2_llm_pilot_summary = {}
    if human_validation_v2_llm_pilot_summary_path.exists():
        try:
            human_validation_v2_llm_pilot_summary = json.loads(read_text(human_validation_v2_llm_pilot_summary_path))
        except json.JSONDecodeError:
            human_validation_v2_llm_pilot_summary = {}
    human_validation_v2_annotation_summary = {}
    if human_validation_v2_annotation_summary_path.exists():
        try:
            human_validation_v2_annotation_summary = json.loads(read_text(human_validation_v2_annotation_summary_path))
        except json.JSONDecodeError:
            human_validation_v2_annotation_summary = {}
    human_validation_v2_multi_model_summary = {}
    if human_validation_v2_multi_model_summary_path.exists():
        try:
            human_validation_v2_multi_model_summary = json.loads(read_text(human_validation_v2_multi_model_summary_path))
        except json.JSONDecodeError:
            human_validation_v2_multi_model_summary = {}
    human_validation_v2_multi_model_consensus_summary = {}
    if human_validation_v2_multi_model_consensus_summary_path.exists():
        try:
            human_validation_v2_multi_model_consensus_summary = json.loads(
                read_text(human_validation_v2_multi_model_consensus_summary_path)
            )
        except json.JSONDecodeError:
            human_validation_v2_multi_model_consensus_summary = {}

    result_figures = len(list(figures_dir.glob("figure*.pdf"))) if figures_dir.exists() else 0
    log_has_blockers = bool(BLOCKER_PATTERN.search(log)) if log else False
    short_log_has_blockers = bool(BLOCKER_PATTERN.search(short_log)) if short_log else False
    short_page_match = re.search(r"Output written on .*?\((\d+) pages", short_log)
    short_pdf_pages = int(short_page_match.group(1)) if short_page_match else 0
    genai_start_page = detect_genai_start_page(short_pdf_path, short_pdf_pages)
    short_content_pages = genai_start_page - 1 if genai_start_page else short_pdf_pages
    primary_tex = tex if tex else short_tex

    checks = {
        "tex_exists": tex_path.exists() or short_tex_path.exists(),
        "pdf_exists": (pdf_path.exists() and pdf_path.stat().st_size > 0)
        or (short_pdf_path.exists() and short_pdf_path.stat().st_size > 0),
        "clean_latex_log": (log_path.exists() and not log_has_blockers)
        or (short_log_path.exists() and not short_log_has_blockers),
        "short_tex_exists": short_tex_path.exists(),
        "short_pdf_exists": short_pdf_path.exists() and short_pdf_path.stat().st_size > 0,
        "short_clean_latex_log": short_log_path.exists() and not short_log_has_blockers,
        "short_pdf_pages": short_pdf_pages,
        "short_content_pages": short_content_pages,
        "short_genai_start_page": genai_start_page or 0,
        "short_uses_official_class": r"\documentclass[sigconf,natbib=true,anonymous=true]{acmart}" in short_tex
        and "review," not in short_tex.splitlines()[0]
        and "\\linenumbers" not in short_tex,
        "short_genai_disclosure_present": "\\section*{GenAI Usage Disclosure}" in short_tex
        and short_tex.find("\\section*{GenAI Usage Disclosure}") < short_tex.find("\\bibliographystyle"),
        "short_majority_baseline_present": "Majority hybrid" in short_tex and "0.7108" in short_tex,
        "short_far_definition_present": "\\mathrm{FAR}" in short_tex and "reference non-accept" in short_tex,
        "short_classic_aggregation_cited": all(
            key in short_tex for key in ["dawid1979maximum", "raykar2010learning", "whitehill2009whose"]
        ),
        "short_real_validator_replay_present": "Real-validator replay" in short_tex
        and "Rep.-weighted vote" in short_tex
        and "Adaptive replay" in short_tex
        and human_validation_v2_replay_table_path.exists(),
        "short_mechanism_checks_present": (
            "Mechanism checks" in short_tex or "Aggregation and artifact checks" in short_tex
        )
        and ("Randomized evidence" in short_tex or "Rand. evidence" in short_tex)
        and (root / "results" / "tables" / "table10_mechanism_checks.csv").exists(),
        "short_llm_names_anonymized": all(name not in short_tex for name in ["DeepSeek", "Gemini", "Claude", "GPT-5.5"]),
        "result_figures": result_figures,
        "parameter_table_present": (
            ("Simulation parameters" in primary_tex or "Default simulation parameters" in primary_tex)
            and ("human competence" in primary_tex.lower() or "malicious rate" in primary_tex.lower())
        ),
        "limitations_are_rebuttal_aware": all(
            phrase in primary_tex
            for phrase in [
                "not representative human-subject studies",
                "rather than deployed blockchain",
                "model collapse is motivation rather than measured outcome",
            ]
        ),
        "llm_pilot_sample_exists": llm_sample_path.exists() and llm_sample_path.stat().st_size > 0,
        "llm_pilot_marked_not_run": llm_marked_not_run,
        "llm_pilot_marked_completed": llm_marked_completed,
        "llm_pilot_results_exist": llm_results_exist,
        "llm_prompt_ablation_results_exist": llm_ablation_results_exist,
        "llm_pilot_v2_sample_exists": llm_v2_sample_path.exists() and llm_v2_sample_path.stat().st_size > 0,
        "llm_pilot_v2_results_exist": llm_v2_results_exist,
        "llm_pilot_v2_doc_exists": llm_v2_doc_path.exists() and llm_v2_doc_path.stat().st_size > 0,
        "llm_pilot_status_valid": llm_marked_not_run or (llm_marked_completed and llm_results_exist),
        "supplement_readme_exists": supplement_path.exists() and supplement_path.stat().st_size > 0,
        "submission_checklist_exists": checklist_path.exists() and checklist_path.stat().st_size > 0,
        "human_annotation_protocol_exists": human_annotation_protocol_path.exists()
        and human_annotation_protocol_path.stat().st_size > 0,
        "human_annotation_forms_exist": human_annotation_forms_dir.exists()
        and (human_annotation_forms_dir / "human_sanity_check_10x100_template.csv").exists()
        and (human_annotation_forms_dir / "human_sanity_check_answer_key.csv").exists()
        and all((human_annotation_forms_dir / f"human_sanity_check_R{i:02d}.csv").exists() for i in range(1, 11)),
        "human_annotation_results_exist": human_annotation_filled_path.exists()
        and human_annotation_summary_path.exists()
        and human_annotation_case_summary_path.exists()
        and human_annotation_table_path.exists(),
        "human_annotation_results_valid": human_summary.get("rows") == 1000
        and human_summary.get("valid_decisions") == 1000
        and human_summary.get("cases_with_annotations") == 100
        and human_summary.get("validation_errors") == [],
        "human_validation_v2_packet_exists": human_validation_v2_packet_path.exists()
        and human_validation_v2_answer_key_path.exists()
        and human_validation_v2_summary_path.exists()
        and human_validation_v2_doc_path.exists()
        and human_validation_v2_reviewer_dir.exists()
        and all((human_validation_v2_reviewer_dir / f"human_validation_v2_R{i:02d}.csv").exists() for i in range(1, 11)),
        "human_validation_v2_packet_valid": human_validation_v2_summary.get("rows") == 100
        and human_validation_v2_summary.get("expected_decision_counts")
        == {"accept": 45, "reject": 30, "revise": 10, "defer": 15}
        and human_validation_v2_summary.get("source_counts") == {"HotpotQA": 70, "TruthfulQA": 30},
        "human_validation_v2_llm_sample_exists": human_validation_v2_llm_sample_path.exists()
        and human_validation_v2_llm_summary_path.exists(),
        "human_validation_v2_llm_sample_valid": human_validation_v2_llm_summary.get("rows") == 100
        and human_validation_v2_llm_summary.get("expected_decision_counts")
        == {"accept": 45, "reject": 30, "defer": 15, "revise": 10}
        and human_validation_v2_llm_summary.get("source_counts") == {"HotpotQA": 70, "TruthfulQA": 30}
        and human_validation_v2_llm_summary.get("prompt_hidden_field_leaks") == 0
        and human_validation_v2_llm_summary.get("prompts_with_claim_and_evidence") == 100,
        "human_validation_v2_llm_pilot_results_exist": human_validation_v2_llm_pilot_path.exists()
        and human_validation_v2_llm_pilot_summary_path.exists(),
        "human_validation_v2_llm_pilot_results_valid": human_validation_v2_llm_pilot_summary.get("examples") == 100
        and human_validation_v2_llm_pilot_summary.get("provider") == "deepseek"
        and human_validation_v2_llm_pilot_summary.get("model") == "deepseek-chat"
        and human_validation_v2_llm_pilot_summary.get("prompt_variant") == "revise_guided"
        and human_validation_v2_llm_pilot_summary.get("parse_failure_rate") == 0.0,
        "human_validation_v2_llm_pilot_doc_exists": human_validation_v2_llm_pilot_doc_path.exists()
        and human_validation_v2_llm_pilot_doc_path.stat().st_size > 0,
        "human_validation_v2_annotation_results_exist": human_validation_v2_filled_path.exists()
        and human_validation_v2_annotation_summary_path.exists()
        and human_validation_v2_annotation_case_summary_path.exists()
        and human_validation_v2_annotation_table_path.exists(),
        "human_validation_v2_annotation_results_valid": human_validation_v2_annotation_summary.get("rows") == 1000
        and human_validation_v2_annotation_summary.get("valid_decisions") == 1000
        and human_validation_v2_annotation_summary.get("cases_with_annotations") == 100
        and human_validation_v2_annotation_summary.get("validation_errors") == []
        and human_validation_v2_annotation_summary.get("majority_agreement_with_expected", 0) >= 0.95
        and human_validation_v2_annotation_summary.get("human_vs_llm_cases") == 100,
        "human_validation_v2_annotation_doc_exists": human_validation_v2_annotation_doc_path.exists()
        and human_validation_v2_annotation_doc_path.stat().st_size > 0,
        "human_validation_v2_multi_model_results_exist": human_validation_v2_multi_model_path.exists()
        and human_validation_v2_multi_model_summary_path.exists()
        and human_validation_v2_multi_model_table_path.exists()
        and human_validation_v2_multi_model_confusion_path.exists()
        and human_validation_v2_multi_model_consensus_summary_path.exists(),
        "human_validation_v2_multi_model_results_valid": human_validation_v2_multi_model_summary.get(
            "total_model_runs"
        )
        == 4
        and human_validation_v2_multi_model_summary.get("total_examples") == 400
        and all(
            item.get("examples") == 100 and item.get("parse_failure_rate") == 0.0
            for item in human_validation_v2_multi_model_summary.get("models", [])
        )
        and max((item.get("accuracy", 0) for item in human_validation_v2_multi_model_summary.get("models", [])), default=0)
        >= 0.95
        and human_validation_v2_multi_model_consensus_summary.get("cases") == 100
        and human_validation_v2_multi_model_consensus_summary.get("majority_false_acceptance_rate") == 0.0,
        "human_validation_v2_multi_model_doc_exists": human_validation_v2_multi_model_doc_path.exists()
        and human_validation_v2_multi_model_doc_path.stat().st_size > 0,
        "deepseek_api_key_documented": all(
            phrase in combined_api_docs
            for phrase in ["deepseek_api_key", "https://api.deepseek.com", "do not write api keys"]
        ),
    }

    errors = []
    if not checks["tex_exists"]:
        errors.append("Missing paper LaTeX source.")
    if not checks["pdf_exists"]:
        errors.append("Missing compiled paper PDF.")
    if log_path.exists() and log_has_blockers:
        errors.append("LaTeX log contains unresolved warnings or errors.")
    if not checks["short_tex_exists"]:
        errors.append("Missing CIKM Short paper LaTeX source.")
    if not checks["short_pdf_exists"]:
        errors.append("Missing compiled CIKM Short paper PDF.")
    if short_log_path.exists() and short_log_has_blockers:
        errors.append("CIKM Short LaTeX log contains unresolved warnings or errors.")
    if checks["short_content_pages"] <= 0 or checks["short_content_pages"] > 4:
        errors.append("CIKM Short paper content page count is outside the 1--4 page target.")
    if checks["short_tex_exists"] and not checks["short_uses_official_class"]:
        errors.append("CIKM Short paper does not use the official anonymous sigconf class.")
    if checks["short_tex_exists"] and not checks["short_genai_disclosure_present"]:
        errors.append("CIKM Short paper is missing GenAI Usage Disclosure before references.")
    if checks["short_tex_exists"] and not checks["short_majority_baseline_present"]:
        errors.append("CIKM Short paper is missing the majority-hybrid baseline.")
    if checks["short_tex_exists"] and not checks["short_far_definition_present"]:
        errors.append("CIKM Short paper is missing an explicit FAR definition.")
    if checks["short_tex_exists"] and not checks["short_classic_aggregation_cited"]:
        errors.append("CIKM Short paper is missing classic aggregation citation anchors.")
    if checks["short_tex_exists"] and not checks["short_real_validator_replay_present"]:
        errors.append("CIKM Short paper is missing the real-validator replay table.")
    if checks["short_tex_exists"] and not checks["short_mechanism_checks_present"]:
        errors.append("CIKM Short paper is missing reproducible mechanism checks.")
    if checks["short_tex_exists"] and not checks["short_llm_names_anonymized"]:
        errors.append("CIKM Short paper exposes provider-specific LLM names in the diagnostic table.")
    if result_figures < 4:
        errors.append("Fewer than four paper-ready result figures are available.")
    if not checks["parameter_table_present"]:
        errors.append("Simulation parameter table is missing from the paper.")
    if not checks["limitations_are_rebuttal_aware"]:
        errors.append("Rebuttal-aware limitations are incomplete.")
    if not checks["llm_pilot_sample_exists"]:
        errors.append("Missing prepared LLM pilot sample.")
    if not checks["llm_pilot_status_valid"]:
        errors.append("LLM pilot protocol/results status is inconsistent.")
    if checks["llm_pilot_marked_completed"] and not checks["llm_prompt_ablation_results_exist"]:
        errors.append("Missing completed LLM prompt ablation artifacts.")
    if not checks["llm_pilot_v2_sample_exists"]:
        errors.append("Missing corrected LLM pilot v2 sample.")
    if not checks["llm_pilot_v2_results_exist"]:
        errors.append("Missing corrected LLM pilot v2 result artifacts.")
    if not checks["llm_pilot_v2_doc_exists"]:
        errors.append("Missing corrected LLM pilot v2 documentation.")
    if not checks["supplement_readme_exists"]:
        errors.append("Missing supplementary reproducibility README.")
    if not checks["submission_checklist_exists"]:
        errors.append("Missing submission checklist.")
    if not checks["human_annotation_protocol_exists"]:
        errors.append("Missing 10-annotator human sanity-check protocol.")
    if not checks["human_annotation_forms_exist"]:
        errors.append("Missing blinded human sanity-check annotation forms.")
    if not checks["human_annotation_results_exist"]:
        errors.append("Missing completed human sanity-check annotation results.")
    if checks["human_annotation_results_exist"] and not checks["human_annotation_results_valid"]:
        errors.append("Completed human sanity-check summary failed validation.")
    if not checks["human_validation_v2_packet_exists"]:
        errors.append("Missing prepared Human Validation v2 packet artifacts.")
    if checks["human_validation_v2_packet_exists"] and not checks["human_validation_v2_packet_valid"]:
        errors.append("Prepared Human Validation v2 packet failed validation.")
    if not checks["human_validation_v2_llm_sample_exists"]:
        errors.append("Missing prepared Human Validation v2 LLM sample artifacts.")
    if checks["human_validation_v2_llm_sample_exists"] and not checks["human_validation_v2_llm_sample_valid"]:
        errors.append("Prepared Human Validation v2 LLM sample failed validation.")
    if not checks["human_validation_v2_llm_pilot_results_exist"]:
        errors.append("Missing Human Validation v2 DeepSeek pilot result artifacts.")
    if checks["human_validation_v2_llm_pilot_results_exist"] and not checks["human_validation_v2_llm_pilot_results_valid"]:
        errors.append("Human Validation v2 DeepSeek pilot summary failed validation.")
    if not checks["human_validation_v2_llm_pilot_doc_exists"]:
        errors.append("Missing Human Validation v2 DeepSeek pilot documentation.")
    if not checks["human_validation_v2_annotation_results_exist"]:
        errors.append("Missing completed Human Validation v2 annotation result artifacts.")
    if checks["human_validation_v2_annotation_results_exist"] and not checks["human_validation_v2_annotation_results_valid"]:
        errors.append("Completed Human Validation v2 annotation summary failed validation.")
    if not checks["human_validation_v2_annotation_doc_exists"]:
        errors.append("Missing Human Validation v2 annotation documentation.")
    if not checks["human_validation_v2_multi_model_results_exist"]:
        errors.append("Missing Human Validation v2 multi-model result artifacts.")
    if checks["human_validation_v2_multi_model_results_exist"] and not checks[
        "human_validation_v2_multi_model_results_valid"
    ]:
        errors.append("Human Validation v2 multi-model summary failed validation.")
    if not checks["human_validation_v2_multi_model_doc_exists"]:
        errors.append("Missing Human Validation v2 multi-model documentation.")
    if not checks["deepseek_api_key_documented"]:
        errors.append("DeepSeek API key placement is not documented safely.")

    return {"checks": checks, "errors": errors}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    report = audit_submission(root)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
