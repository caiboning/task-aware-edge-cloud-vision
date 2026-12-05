import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from toolbar.accuracy import run_accuracy
from toolbar.validated_accuracy import run_validated_accuracy


class ValidatedAccuracyTests(unittest.TestCase):
    def evaluate(self, cases):
        pipeline = []
        baseline = []
        for index, case in enumerate(cases):
            image = f"image_{index}.jpg"
            is_ocr = case.get("ocr", True)
            question = "Read text" if is_ocr else "Is there a bus?"
            task_type = "TEXT" if is_ocr else "EXISTENCE"
            answer = case.get("answer", "AIRFRANCE")
            task = {
                "semantic_type": "ocr" if is_ocr else "existence",
                "task_type": task_type,
                "answer": answer,
                "route": "FULL_IMAGE",
            }
            task.update(case.get("validation", {}))
            pipeline.append({
                "image": image, "question": question,
                "status": case.get("status", "SUCCESS"),
                "task_type": task_type, "answer": answer,
                "task_results": [task],
            })
            baseline.append({
                "image": image, "question": question,
                "status": case.get("baseline_status", "SUCCESS"),
                "answer": case.get("baseline", "AIRFRANCE"),
            })
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for name, data in (("results.json", pipeline), ("baseline_results.json", baseline)):
                (output / name).write_text(json.dumps(data), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                original, original_rows = run_accuracy(output)
                summary, rows = run_validated_accuracy(output)
            self.assertEqual(original, {k: v for k, v in summary.items() if k != "validated_accuracy"})
            for old, new in zip(original_rows, rows):
                self.assertEqual(old, {key: new[key] for key in old})
            self.assertEqual(json.loads((output / "results.json").read_text()), pipeline)
            self.assertEqual(json.loads((output / "baseline_results.json").read_text()), baseline)
            self.assertEqual(json.loads((output / "validated_accuracy_summary.json").read_text()), summary)
            self.assertEqual(json.loads((output / "validated_accuracy_results.json").read_text()), rows)
            report = (output / "validated_accuracy_report.txt").read_text()
            self.assertIn("Overall OCR", report)
            self.assertIn("Validated OCR", report)
            return summary, rows

    @staticmethod
    def validation(eligible=True, manual=False):
        return {"ocr_validation_applied": True, "ocr_metadata": {
            "accuracy_eligible": eligible, "manual_review_required": manual,
            "status": "UNVERIFIED_TEXT" if manual else "REGION_SUPPORTED_TEXT",
        }}

    def test_manual_review_excluded_only_from_validated(self):
        summary, rows = self.evaluate([
            {"validation": self.validation()},
            {"answer": "OTHER", "validation": self.validation(False, True)},
        ])
        validated = summary["validated_accuracy"]
        self.assertEqual(summary["agreement_accuracy_percent"], 50.0)
        self.assertEqual(validated["agreement_accuracy_percent"], 100.0)
        self.assertEqual(validated["manual_review_images"], 1)
        self.assertEqual(validated["manual_review_evaluated_images"], 1)
        self.assertEqual(validated["validation_coverage_percent"], 50.0)
        self.assertEqual(validated["ocr_metrics"]["average_word_f1_percent"], 100.0)
        self.assertEqual(rows[1]["agreement"], 0)

    def test_unvalidated_and_historical_answers_are_not_eligible(self):
        summary, rows = self.evaluate([{}, {"validation": {"ocr_validation_applied": False}}])
        validated = summary["validated_accuracy"]
        self.assertEqual(summary["evaluated_images"], 2)
        self.assertEqual(validated["evaluated_images"], 0)
        self.assertEqual(validated["validation_coverage_percent"], 0.0)
        self.assertIsNone(validated["agreement_accuracy_percent"])
        self.assertEqual(validated["exclusion_counts"], {"NOT_APPLIED": 2})

    def test_manual_review_overrides_eligible_flag(self):
        summary, rows = self.evaluate([{"validation": self.validation(True, True)}])
        self.assertFalse(rows[0]["included_in_validated_accuracy"])
        self.assertEqual(rows[0]["validation_state"], "MANUAL_REVIEW")

    def test_missing_metadata_is_excluded(self):
        summary, rows = self.evaluate([{"validation": {"ocr_validation_applied": True}}])
        self.assertEqual(rows[0]["validation_state"], "INVALID_METADATA")
        self.assertEqual(summary["validated_accuracy"]["evaluated_images"], 0)

    def test_no_text_pair_remains_eligible(self):
        summary, rows = self.evaluate([{
            "answer": "No readable text.", "baseline": "No readable text.",
            "validation": self.validation(),
        }])
        self.assertEqual(summary["validated_accuracy"]["ocr_metrics"]["both_no_text_images"], 1)

    def test_failed_pair_does_not_inflate_coverage(self):
        summary, rows = self.evaluate([{
            "baseline_status": "FAILED", "validation": self.validation(False, True),
        }])
        validated = summary["validated_accuracy"]
        self.assertEqual(validated["manual_review_images"], 1)
        self.assertEqual(validated["manual_review_evaluated_images"], 0)
        self.assertIsNone(validated["validation_coverage_percent"])

    def test_non_ocr_is_not_part_of_ocr_coverage(self):
        summary, rows = self.evaluate([
            {"ocr": False, "answer": "Yes", "baseline": "Yes"},
            {"validation": self.validation()},
        ])
        self.assertEqual(summary["evaluated_images"], 2)
        self.assertEqual(summary["validated_accuracy"]["evaluated_images"], 1)
        self.assertEqual(summary["validated_accuracy"]["validation_coverage_percent"], 100.0)


if __name__ == "__main__":
    unittest.main()