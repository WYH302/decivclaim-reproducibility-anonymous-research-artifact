import tempfile
import unittest
from pathlib import Path

from scripts.audit_cikm_submission import audit_submission, find_paper_root


class CikmSubmissionAuditTests(unittest.TestCase):
    def test_current_submission_package_passes_core_checks(self):
        root = Path(__file__).resolve().parents[1]
        if not (find_paper_root(root) / "2026CIKM").exists():
            self.skipTest("local CIKM paper package is not present")
        report = audit_submission(root)

        self.assertEqual([], report["errors"])
        self.assertGreaterEqual(report["checks"]["result_figures"], 4)
        self.assertTrue(report["checks"]["pdf_exists"])
        self.assertTrue(report["checks"]["short_pdf_exists"])
        self.assertTrue(report["checks"]["short_clean_latex_log"])
        self.assertLessEqual(report["checks"]["short_content_pages"], 4)
        self.assertGreaterEqual(report["checks"]["short_pdf_pages"], report["checks"]["short_content_pages"])
        self.assertGreater(report["checks"]["short_genai_start_page"], report["checks"]["short_content_pages"])
        self.assertTrue(report["checks"]["short_uses_official_class"])
        self.assertTrue(report["checks"]["short_genai_disclosure_present"])
        self.assertTrue(report["checks"]["short_majority_baseline_present"])
        self.assertTrue(report["checks"]["short_far_definition_present"])
        self.assertTrue(report["checks"]["short_classic_aggregation_cited"])
        self.assertTrue(report["checks"]["short_real_validator_replay_present"])
        self.assertTrue(report["checks"]["short_mechanism_checks_present"])
        self.assertTrue(report["checks"]["short_llm_names_anonymized"])
        self.assertTrue(report["checks"]["parameter_table_present"])
        self.assertTrue(report["checks"]["limitations_are_rebuttal_aware"])
        self.assertTrue(report["checks"]["llm_pilot_status_valid"])
        self.assertTrue(report["checks"]["llm_pilot_results_exist"])
        self.assertTrue(report["checks"]["llm_prompt_ablation_results_exist"])
        self.assertTrue(report["checks"]["llm_pilot_v2_sample_exists"])
        self.assertTrue(report["checks"]["llm_pilot_v2_results_exist"])
        self.assertTrue(report["checks"]["llm_pilot_v2_doc_exists"])
        self.assertTrue(report["checks"]["supplement_readme_exists"])
        self.assertTrue(report["checks"]["submission_checklist_exists"])
        self.assertTrue(report["checks"]["human_annotation_protocol_exists"])
        self.assertTrue(report["checks"]["human_annotation_forms_exist"])
        self.assertTrue(report["checks"]["human_annotation_results_exist"])
        self.assertTrue(report["checks"]["human_annotation_results_valid"])
        self.assertTrue(report["checks"]["human_validation_v2_packet_exists"])
        self.assertTrue(report["checks"]["human_validation_v2_packet_valid"])
        self.assertTrue(report["checks"]["human_validation_v2_llm_sample_exists"])
        self.assertTrue(report["checks"]["human_validation_v2_llm_sample_valid"])
        self.assertTrue(report["checks"]["human_validation_v2_llm_pilot_results_exist"])
        self.assertTrue(report["checks"]["human_validation_v2_llm_pilot_results_valid"])
        self.assertTrue(report["checks"]["human_validation_v2_llm_pilot_doc_exists"])
        self.assertTrue(report["checks"]["human_validation_v2_annotation_results_exist"])
        self.assertTrue(report["checks"]["human_validation_v2_annotation_results_valid"])
        self.assertTrue(report["checks"]["human_validation_v2_annotation_doc_exists"])
        self.assertTrue(report["checks"]["human_validation_v2_multi_model_results_exist"])
        self.assertTrue(report["checks"]["human_validation_v2_multi_model_results_valid"])
        self.assertTrue(report["checks"]["human_validation_v2_multi_model_doc_exists"])
        self.assertTrue(report["checks"]["deepseek_api_key_documented"])

    def test_missing_pdf_is_reported_as_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paper_dir = root / "2026CIKM"
            paper_dir.mkdir()
            (paper_dir / "deciv_lite_cikm2026.tex").write_text(
                "\\section{Limitations}\nnot a production multi-LLM API benchmark\n",
                encoding="utf-8",
            )

            report = audit_submission(root)

            self.assertIn("Missing compiled paper PDF.", report["errors"])


if __name__ == "__main__":
    unittest.main()
