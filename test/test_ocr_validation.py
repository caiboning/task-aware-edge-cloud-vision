import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.OCR.region_quality import assess_regions
from models.OCR.ocr_validation import validate_ocr_answer


def build_region(area_ratio, text_height, confidence=0.95):
    return {
        "polygon_area_ratio": area_ratio,
        "text_height": text_height,
        "confidence": confidence
    }


class TestOCRValidation(unittest.TestCase):
    def test_valid_region_with_text(self):
        assessment = assess_regions([
            build_region(0.008, 17.0)
        ])
        result = validate_ocr_answer("AIRFRANCE", assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(result["answer"], "AIRFRANCE")
        self.assertEqual(metadata["status"], "REGION_SUPPORTED_TEXT")
        self.assertFalse(metadata["manual_review_required"])
        self.assertTrue(metadata["accuracy_eligible"])

    def test_valid_region_without_text(self):
        assessment = assess_regions([
            build_region(0.008, 17.0)
        ])
        result = validate_ocr_answer("No readable text.", assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(result["answer"], "No readable text.")
        self.assertEqual(metadata["status"], "NO_READABLE_TEXT")
        self.assertFalse(metadata["manual_review_required"])
        self.assertTrue(metadata["accuracy_eligible"])
        self.assertEqual(
            metadata["reason"],
            "VLM_FOUND_NO_READABLE_TEXT"
        )

    def test_no_region_with_text(self):
        assessment = assess_regions([])
        result = validate_ocr_answer("James Reed", assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(result["answer"], "James Reed")
        self.assertEqual(metadata["status"], "UNVERIFIED_TEXT")
        self.assertTrue(metadata["manual_review_required"])
        self.assertFalse(metadata["accuracy_eligible"])
        self.assertEqual(metadata["reason"], "NO_TEXT_DETECTED")

    def test_no_region_without_text(self):
        assessment = assess_regions([])
        result = validate_ocr_answer("No readable text.", assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(result["answer"], "No readable text.")
        self.assertEqual(metadata["status"], "NO_READABLE_TEXT")
        self.assertFalse(metadata["manual_review_required"])
        self.assertTrue(metadata["accuracy_eligible"])
        self.assertEqual(metadata["reason"], "NO_TEXT_DETECTED")

    def test_rejected_region_with_text(self):
        assessment = assess_regions([
            build_region(0.0001, 5.0)
        ])
        result = validate_ocr_answer("SONY", assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(result["answer"], "SONY")
        self.assertEqual(metadata["status"], "UNVERIFIED_TEXT")
        self.assertTrue(metadata["manual_review_required"])
        self.assertFalse(metadata["accuracy_eligible"])
        self.assertEqual(metadata["reason"], "ALL_REGIONS_REJECTED")

    def test_rejected_region_without_text(self):
        assessment = assess_regions([
            build_region(0.0001, 5.0)
        ])
        result = validate_ocr_answer("No readable text.", assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(result["answer"], "No readable text.")
        self.assertEqual(metadata["status"], "NO_READABLE_TEXT")
        self.assertFalse(metadata["manual_review_required"])
        self.assertTrue(metadata["accuracy_eligible"])
        self.assertEqual(metadata["reason"], "ALL_REGIONS_REJECTED")

    def test_mixed_regions_with_text(self):
        assessment = assess_regions([
            build_region(0.008, 17.0),
            build_region(0.0001, 5.0)
        ])
        result = validate_ocr_answer("AIRFRANCE", assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(metadata["status"], "REGION_SUPPORTED_TEXT")
        self.assertEqual(metadata["detected_region_count"], 2)
        self.assertEqual(metadata["valid_region_count"], 1)
        self.assertEqual(metadata["rejected_region_count"], 1)
        self.assertTrue(metadata["accuracy_eligible"])

    def test_mixed_regions_without_text(self):
        assessment = assess_regions([
            build_region(0.008, 17.0),
            build_region(0.0001, 5.0)
        ])
        result = validate_ocr_answer("No readable text.", assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(metadata["status"], "NO_READABLE_TEXT")
        self.assertFalse(metadata["manual_review_required"])
        self.assertTrue(metadata["accuracy_eligible"])

    def test_empty_vlm_answer(self):
        assessment = assess_regions([])
        result = validate_ocr_answer("", assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(metadata["status"], "OCR_RECOGNITION_FAILED")
        self.assertTrue(metadata["manual_review_required"])
        self.assertFalse(metadata["accuracy_eligible"])

    def test_missing_vlm_answer(self):
        assessment = assess_regions([])
        result = validate_ocr_answer(None, assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(metadata["status"], "OCR_RECOGNITION_FAILED")
        self.assertTrue(metadata["manual_review_required"])
        self.assertFalse(metadata["accuracy_eligible"])

    def test_whitespace_vlm_answer(self):
        assessment = assess_regions([])
        result = validate_ocr_answer("   ", assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(metadata["status"], "OCR_RECOGNITION_FAILED")
        self.assertTrue(metadata["manual_review_required"])
        self.assertFalse(metadata["accuracy_eligible"])

    def test_original_answer_preserved(self):
        assessment = assess_regions([
            build_region(0.008, 17.0)
        ])
        answer = "AIRFRANCE F-HPJA"
        result = validate_ocr_answer(answer, assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(result["answer"], answer)
        self.assertEqual(metadata["original_vlm_answer"], answer)

    def test_no_readable_text_normalization(self):
        assessment = assess_regions([])
        result = validate_ocr_answer("No readable text", assessment)
        metadata = result["ocr_metadata"]
        self.assertEqual(result["answer"], "No readable text.")
        self.assertFalse(metadata["vlm_has_text"])
        self.assertTrue(metadata["accuracy_eligible"])

    def test_validation_level(self):
        assessment = assess_regions([
            build_region(0.008, 17.0)
        ])
        result = validate_ocr_answer("AIRFRANCE", assessment)
        self.assertEqual(
            result["ocr_metadata"]["validation_level"],
            "IMAGE_LEVEL"
        )


if __name__ == "__main__":
    unittest.main()