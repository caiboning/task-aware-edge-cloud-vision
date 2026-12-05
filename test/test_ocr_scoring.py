import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from models.OCR.ocr_validation import validate_ocr_answer
from models.OCR.text_quality import filter_ocr_answer
from toolbar.validated_accuracy import run_validated_accuracy


class OCRScoringTests(unittest.TestCase):
    def test_isolated_fragments(self):
        for answer in ("E G", " E\nG ", "p", "r", "F G"):
            self.assertEqual(filter_ocr_answer(answer), "No readable text.")

    def test_keep_meaningful_text(self):
        for answer in ("EGG", "AIRFRANCE", "IBM", "24", "SV-6260", "XII I V X", "A", "I", "中文", "مطعم", "E G ROLEX", "E.G.", "No readable text.", "", None):
            self.assertEqual(filter_ocr_answer(answer), answer)

    def test_validation_retains_raw_answer(self):
        assessment = {
            "detected_region_count": 1, "valid_region_count": 1,
            "rejected_region_count": 0, "has_detected_regions": True,
            "has_valid_regions": True, "status": "VALID_REGION_DETECTED"
        }
        result = validate_ocr_answer("E G", assessment)
        self.assertEqual(result["answer"], "No readable text.")
        metadata = result["ocr_metadata"]
        self.assertEqual(metadata["original_vlm_answer"], "E G")
        self.assertTrue(metadata["text_fragments_filtered"])
        self.assertEqual(metadata["reason"], "ISOLATED_LETTER_FRAGMENTS")
        self.assertTrue(metadata["accuracy_eligible"])

    def test_mixed_batch(self):
        cases = [
            ("TEXT", "ocr", "ROLEX LINCOLN ST", "ROLEX", True, "SUCCESS"),
            ("EXISTENCE", "existence", "Yes", "Yes", False, "SUCCESS"),
            ("COUNT", "counting", "2", "3", False, "SUCCESS"),
            ("LIST", "listing", "person car chair", "person car dog", False, "SUCCESS"),
            ("TEXT", "ocr", "OTHER", "ROLEX", False, "SUCCESS"),
            ("TEXT", "ocr", "AIRFRANCE", "AIRFRANCE", True, "FAILED"),
        ]
        pipeline, baseline = [], []
        for i, (kind, semantic, answer, reference, eligible, status) in enumerate(cases):
            image = f"{i}.jpg"
            question = "Read text" if semantic == "ocr" else "How many people?" if semantic == "counting" else "What objects are in this image?" if semantic == "listing" else "Is there a person?"
            task = {"task_type": kind, "semantic_type": semantic, "route": "FULL_IMAGE", "answer": answer}
            if semantic == "ocr":
                task.update({"ocr_validation_applied": True, "ocr_metadata": {"accuracy_eligible": eligible, "manual_review_required": not eligible}})
            pipeline.append({"image": image, "question": question, "task_type": kind, "answer": answer, "status": "SUCCESS", "task_results": [task]})
            baseline.append({"image": image, "question": question, "answer": reference, "status": status})
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            for name, rows in (("results.json", pipeline), ("baseline_results.json", baseline)):
                (output / name).write_text(json.dumps(rows), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                summary, rows = run_validated_accuracy(output)
            self.assertEqual([row["accuracy_score"] for row in rows], [0.5, 1, 0, 0.5, 0, None])
            self.assertEqual(summary["accuracy_percent"], 40.0)
            self.assertEqual(summary["agreement_accuracy_percent"], 20.0)
            self.assertEqual(summary["accuracy_evaluated_images"], 5)
            self.assertEqual(rows[3]["accuracy_scoring_method"], "jaccard")
            self.assertEqual(rows[3]["agreement"], 0)
            self.assertEqual(summary["validated_accuracy"]["accuracy_percent"], 50.0)
            self.assertEqual(summary["validated_accuracy"]["validation_coverage_percent"], 50.0)
            self.assertEqual(summary["validated_accuracy"]["overall_ocr"]["accuracy_percent"], 25.0)


if __name__ == "__main__":
    unittest.main()