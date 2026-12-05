import tempfile
import unittest
from pathlib import Path

from toolbar.accuracy import (
    NO_READABLE_TEXT,
    calculate_ocr_metrics,
    normalize_ocr,
    summarize_ocr_metrics,
)
from toolbar.payload_totals import write_evaluation_report


class UnifiedAgreementReportTests(unittest.TestCase):
    def test_exact_ocr_similarity_counts_as_a_match_in_report(self):
        pipeline_results = [{
            "image": "sample.jpg",
            "question": "What text is on the refrigerator?",
            "task_type": "TEXT",
            "route": "CROP",
            "status": "SUCCESS",
            "answer": "KUHL",
            "payload_metrics": {"total_payload_bytes": 100}
        }]
        baseline_results = [{
            "image": "sample.jpg",
            "question": "What text is on the refrigerator?",
            "status": "SUCCESS",
            "answer": "KUHL",
            "payload_metrics": {"total_payload_bytes": 200}
        }]
        comparisons = [{
            "image": "sample.jpg",
            "question": "What text is on the refrigerator?",
            "agreement": 1,
            "accuracy": None,
            "similarity": 1.0,
            "similarity_metric": "normalized_edit"
        }]
        summary = {
            "total_paired_images": 1,
            "evaluated_paired_images": 1,
            "average_payload_reduction_percent": 50.0,
            "pipeline": {
                "average_latency_ms": 10,
                "average_total_payload_bytes": 100
            },
            "baseline": {
                "average_latency_ms": 20,
                "average_total_payload_bytes": 200
            },
            "paired_accuracy": {
                "agreement_accuracy_percent": 100.0,
                "evaluated_images": 1,
                "matched_images": 1,
                "mismatched_images": 0
            }
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "evaluation.txt"
            write_evaluation_report(
                report_path,
                pipeline_results,
                baseline_results,
                comparisons,
                summary
            )
            report = report_path.read_text(encoding="utf-8")

        self.assertIn(
            "Exact agreement: 100.0% (1 evaluated; 1 MATCH, 0 MISMATCH)",
            report
        )
        self.assertIn(
            "Exact agreement: MATCH (OCR normalized edit similarity: 100.00%)",
            report
        )
        self.assertNotIn("Average OCR normalized edit similarity:", report)
        self.assertNotIn("OCR Evaluation Summary", report)
        self.assertNotIn("OCR word F1:", report)


class OCRMetricsReportTests(unittest.TestCase):
    def generate_report(
        self,
        pipeline_answer,
        baseline_answer,
        agreement,
        similarity=None,
        include_ocr=True,
        task_type="TEXT",
        pipeline_status="SUCCESS",
        baseline_status="SUCCESS"
    ):
        question = (
            "Read text"
            if task_type == "TEXT"
            else "Is there a zebra?"
        )
        pipeline_results = [{
            "image": "sample.jpg",
            "question": question,
            "task_type": task_type,
            "route": (
                "FULL_IMAGE"
                if task_type == "TEXT"
                else "DETECTIONS"
            ),
            "status": pipeline_status,
            "answer": pipeline_answer,
            "payload_metrics": {"total_payload_bytes": 100}
        }]
        baseline_results = [{
            "image": "sample.jpg",
            "question": question,
            "status": baseline_status,
            "answer": baseline_answer,
            "payload_metrics": {"total_payload_bytes": 200}
        }]
        ocr_metrics = None
        if (
            include_ocr
            and task_type == "TEXT"
            and pipeline_status == "SUCCESS"
            and baseline_status == "SUCCESS"
        ):
            pipeline_value = normalize_ocr(
                pipeline_answer,
                preserve_structure=True
            )
            baseline_value = normalize_ocr(
                baseline_answer,
                preserve_structure=True
            )
            ocr_metrics = calculate_ocr_metrics(
                pipeline_value,
                baseline_value
            )
            if ocr_metrics is not None:
                ocr_metrics["pipeline_normalized"] = pipeline_value
                ocr_metrics["baseline_normalized"] = baseline_value
        comparisons = [{
            "image": "sample.jpg",
            "question": question,
            "agreement": agreement,
            "accuracy": agreement if similarity is None else None,
            "similarity": similarity,
            "similarity_metric": (
                "normalized_edit"
                if task_type == "TEXT"
                else None
            ),
            "ocr_metrics": ocr_metrics
        }]
        evaluated = int(agreement is not None)
        matched = int(agreement == 1)
        summary = {
            "total_paired_images": 1,
            "evaluated_paired_images": int(
                pipeline_status == "SUCCESS"
                and baseline_status == "SUCCESS"
            ),
            "average_payload_reduction_percent": 50.0,
            "pipeline": {
                "average_latency_ms": 10,
                "average_total_payload_bytes": 100
            },
            "baseline": {
                "average_latency_ms": 20,
                "average_total_payload_bytes": 200
            },
            "paired_accuracy": {
                "agreement_accuracy_percent": (
                    float(agreement * 100)
                    if agreement is not None
                    else None
                ),
                "evaluated_images": evaluated,
                "matched_images": matched,
                "mismatched_images": evaluated - matched,
                "ocr_metrics": summarize_ocr_metrics(comparisons)
            }
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "evaluation.txt"
            write_evaluation_report(
                report_path,
                pipeline_results,
                baseline_results,
                comparisons,
                summary
            )
            return report_path.read_text(encoding="utf-8")

    def test_partial_ocr_metrics_are_written_to_report(self):
        report = self.generate_report(
            "AIRFRANCE",
            "AIRFRANCE F-HPJA",
            agreement=0,
            similarity=0.5625
        )
        self.assertIn("OCR Evaluation Summary", report)
        self.assertIn("OCR evaluated images: 1", report)
        self.assertIn("Structure-preserving exact match: 0.0%", report)
        self.assertIn("Average word precision: 100.0%", report)
        self.assertIn("Average word recall: 50.0%", report)
        self.assertIn("Average word F1: 66.67%", report)
        self.assertIn("Average character error rate: 43.75%", report)
        self.assertIn("Text presence agreement: 100.0%", report)
        self.assertIn("Text-only Evaluation", report)
        self.assertIn("Text-only evaluated images: 1", report)
        self.assertIn("Text-only word F1: 66.67%", report)
        self.assertIn("Text-only character error rate: 43.75%", report)
        self.assertIn("Text Presence Breakdown", report)
        self.assertIn("Both have readable text: 1", report)
        self.assertIn("OCR structure-preserving exact match: MISMATCH", report)
        self.assertIn("OCR word precision: 100.00%", report)
        self.assertIn("OCR word recall: 50.00%", report)
        self.assertIn("OCR word F1: 66.67%", report)
        self.assertIn("OCR character error rate: 43.75%", report)
        self.assertIn("OCR text presence agreement: MATCH", report)
        self.assertIn("OCR pipeline normalized text: airfrance", report)
        self.assertIn("OCR baseline normalized text: airfrance f-hpja", report)
        self.assertIn("OCR matched words: 1", report)
        self.assertIn("OCR pipeline word count: 1", report)
        self.assertIn("OCR baseline word count: 2", report)
        self.assertIn("OCR character edit distance: 7", report)
        self.assertIn("OCR pipeline character count: 9", report)
        self.assertIn("OCR baseline character count: 16", report)

    def test_legacy_and_structure_preserving_agreement_are_separate(self):
        report = self.generate_report(
            "F-HPJA",
            "F HPJA",
            agreement=1,
            similarity=1.0
        )
        self.assertIn(
            "Exact agreement: 100.0% (1 evaluated; 1 MATCH, 0 MISMATCH)",
            report
        )
        self.assertIn(
            "Exact agreement: MATCH (OCR normalized edit similarity: 100.00%)",
            report
        )
        self.assertIn("Structure-preserving exact match: 0.0%", report)
        self.assertIn("OCR structure-preserving exact match: MISMATCH", report)
        self.assertIn("OCR pipeline normalized text: f-hpja", report)
        self.assertIn("OCR baseline normalized text: f hpja", report)
        self.assertIn("OCR word F1: 0.00%", report)
        self.assertIn("OCR character error rate: 16.67%", report)

    def test_both_no_text_answers_are_excluded_from_text_only_summary(self):
        report = self.generate_report(
            "No readable text.",
            "No readable text.",
            agreement=1
        )
        self.assertIn("OCR evaluated images: 1", report)
        self.assertIn("Average word F1: 100.0%", report)
        self.assertIn("Average character error rate: 0.0%", report)
        self.assertIn("Text presence agreement: 100.0%", report)
        self.assertIn("Text-only evaluated images: 0", report)
        self.assertIn("Text-only word F1: N/A", report)
        self.assertIn("Text-only character error rate: N/A", report)
        self.assertIn("Both no readable text: 1", report)
        self.assertIn("OCR structure-preserving exact match: MATCH", report)
        self.assertIn("OCR word F1: 100.00%", report)
        self.assertIn("OCR character error rate: 0.00%", report)
        self.assertIn("OCR text presence agreement: MATCH", report)
        self.assertIn(
            f"OCR pipeline normalized text: {NO_READABLE_TEXT}",
            report
        )

    def test_pipeline_only_text_reports_undefined_cer(self):
        report = self.generate_report(
            "AIRFRANCE",
            "No readable text.",
            agreement=0
        )
        self.assertIn("Average word F1: 0.0%", report)
        self.assertIn("Average character error rate: N/A", report)
        self.assertIn("CER evaluated images: 0", report)
        self.assertIn("CER not evaluated images: 1", report)
        self.assertIn("Text-only evaluated images: 1", report)
        self.assertIn("Text-only word F1: 0.0%", report)
        self.assertIn("Text-only character error rate: N/A", report)
        self.assertIn("Pipeline only text: 1", report)
        self.assertIn("OCR character error rate: N/A", report)
        self.assertIn("OCR text presence agreement: MISMATCH", report)

    def test_baseline_only_text_reports_full_character_error(self):
        report = self.generate_report(
            "No readable text.",
            "AIRFRANCE",
            agreement=0
        )
        self.assertIn("Average word F1: 0.0%", report)
        self.assertIn("Average character error rate: 100.0%", report)
        self.assertIn("CER evaluated images: 1", report)
        self.assertIn("CER not evaluated images: 0", report)
        self.assertIn("Text-only evaluated images: 1", report)
        self.assertIn("Text-only word F1: 0.0%", report)
        self.assertIn("Text-only character error rate: 100.0%", report)
        self.assertIn("Baseline only text: 1", report)
        self.assertIn("OCR character error rate: 100.00%", report)
        self.assertIn("OCR text presence agreement: MISMATCH", report)

    def test_character_error_rate_above_one_is_not_clipped(self):
        report = self.generate_report(
            "AAAA",
            "A",
            agreement=0,
            similarity=0.25
        )
        self.assertIn("Average character error rate: 300.0%", report)
        self.assertIn("OCR character error rate: 300.00%", report)
        self.assertIn("OCR character edit distance: 3", report)

    def test_failed_ocr_pair_does_not_display_ocr_metrics(self):
        report = self.generate_report(
            "AIRFRANCE",
            "",
            agreement=None,
            baseline_status="FAILED"
        )
        self.assertIn("Baseline status: FAILED", report)
        self.assertIn(
            "Agreement/similarity: N/A (unsupported or unparseable)",
            report
        )
        self.assertNotIn("OCR Evaluation Summary", report)
        self.assertNotIn("OCR word F1:", report)
        self.assertNotIn("OCR character error rate:", report)

    def test_non_ocr_report_does_not_display_ocr_metrics(self):
        report = self.generate_report(
            "Yes",
            "Yes",
            agreement=1,
            task_type="EXISTENCE"
        )
        self.assertIn("Task: EXISTENCE", report)
        self.assertIn("Exact agreement: MATCH", report)
        self.assertNotIn("OCR Evaluation Summary", report)
        self.assertNotIn("Text-only Evaluation", report)
        self.assertNotIn("OCR word F1:", report)

    def test_missing_ocr_metrics_remain_backward_compatible(self):
        report = self.generate_report(
            "KUHL",
            "KUHL",
            agreement=1,
            similarity=1.0,
            include_ocr=False
        )
        self.assertIn(
            "Exact agreement: MATCH (OCR normalized edit similarity: 100.00%)",
            report
        )
        self.assertNotIn("OCR Evaluation Summary", report)
        self.assertNotIn("OCR word F1:", report)

    def test_existing_payload_and_latency_fields_are_preserved(self):
        report = self.generate_report(
            "AIRFRANCE",
            "AIRFRANCE F-HPJA",
            agreement=0,
            similarity=0.5625
        )
        self.assertIn("Pipeline average end-to-end latency: 10 ms", report)
        self.assertIn("Baseline average end-to-end latency: 20 ms", report)
        self.assertIn("Pipeline average total payload: 100 bytes", report)
        self.assertIn("Baseline average total payload: 200 bytes", report)
        self.assertIn("Average payload reduction: 50.0%", report)
        self.assertIn("Pipeline total payload: 100 bytes", report)
        self.assertIn("Baseline total payload: 200 bytes", report)
        self.assertIn(
            "Exact agreement: 0.0% (1 evaluated; 0 MATCH, 1 MISMATCH)",
            report
        )
        self.assertIn("OCR word F1: 66.67%", report)


if __name__ == "__main__":
    unittest.main()