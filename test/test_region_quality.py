import copy
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.OCR.region_quality import assess_region, assess_regions


def build_region(area_ratio, text_height, confidence=0.95):
    return {
        "polygon_area_ratio": area_ratio,
        "text_height": text_height,
        "confidence": confidence
    }


class TestRegionQuality(unittest.TestCase):
    def test_valid_region(self):
        region = build_region(0.008, 17.0)
        result = assess_region(region)
        self.assertTrue(result["quality_passed"])
        self.assertEqual(result["rejection_reasons"], [])

    def test_area_too_small(self):
        region = build_region(0.0001, 12.0)
        result = assess_region(region)
        self.assertFalse(result["quality_passed"])
        self.assertEqual(
            result["rejection_reasons"],
            ["AREA_TOO_SMALL"]
        )

    def test_height_too_small(self):
        region = build_region(0.003, 5.0)
        result = assess_region(region)
        self.assertFalse(result["quality_passed"])
        self.assertEqual(
            result["rejection_reasons"],
            ["HEIGHT_TOO_SMALL"]
        )

    def test_both_thresholds_failed(self):
        region = build_region(0.0001, 5.0)
        result = assess_region(region)
        self.assertFalse(result["quality_passed"])
        self.assertEqual(
            result["rejection_reasons"],
            ["AREA_TOO_SMALL", "HEIGHT_TOO_SMALL"]
        )

    def test_threshold_boundary(self):
        region = build_region(0.0005, 8.0)
        result = assess_region(region)
        self.assertTrue(result["quality_passed"])

    def test_no_detected_regions(self):
        result = assess_regions([])
        self.assertEqual(
            result["status"],
            "NO_TEXT_DETECTED"
        )
        self.assertEqual(result["detected_region_count"], 0)
        self.assertEqual(result["valid_region_count"], 0)
        self.assertFalse(result["has_detected_regions"])
        self.assertFalse(result["has_valid_regions"])

    def test_all_regions_rejected(self):
        regions = [
            build_region(0.0001, 5.0),
            build_region(0.0002, 6.0)
        ]
        result = assess_regions(regions)
        self.assertEqual(
            result["status"],
            "NO_VALID_REGION"
        )
        self.assertEqual(result["detected_region_count"], 2)
        self.assertEqual(result["valid_region_count"], 0)
        self.assertEqual(result["rejected_region_count"], 2)
        self.assertTrue(result["has_detected_regions"])
        self.assertFalse(result["has_valid_regions"])

    def test_all_regions_valid(self):
        regions = [
            build_region(0.008, 17.0),
            build_region(0.002, 12.0)
        ]
        result = assess_regions(regions)
        self.assertEqual(
            result["status"],
            "VALID_REGION_DETECTED"
        )
        self.assertEqual(result["valid_region_count"], 2)
        self.assertEqual(result["rejected_region_count"], 0)
        self.assertTrue(result["has_valid_regions"])
        self.assertFalse(result["has_rejected_regions"])

    def test_mixed_regions(self):
        regions = [
            build_region(0.008, 17.0),
            build_region(0.0001, 5.0),
            build_region(0.002, 12.0)
        ]
        result = assess_regions(regions)
        self.assertEqual(
            result["status"],
            "VALID_REGION_DETECTED"
        )
        self.assertEqual(result["detected_region_count"], 3)
        self.assertEqual(result["valid_region_count"], 2)
        self.assertEqual(result["rejected_region_count"], 1)
        self.assertTrue(result["has_rejected_regions"])
        self.assertEqual(
            [region["region_id"] for region in result["valid_regions"]],
            [1, 3]
        )

    def test_custom_thresholds(self):
        regions = [
            build_region(0.001, 9.0),
            build_region(0.008, 17.0)
        ]
        result = assess_regions(
            regions,
            min_area_ratio=0.002,
            min_text_height=12.0
        )
        self.assertEqual(result["valid_region_count"], 1)
        self.assertEqual(result["rejected_region_count"], 1)

    def test_original_regions_unchanged(self):
        regions = [
            build_region(0.008, 17.0),
            build_region(0.0001, 5.0)
        ]
        original_regions = copy.deepcopy(regions)
        assess_regions(regions)
        self.assertEqual(regions, original_regions)

    def test_confidence_does_not_override_quality(self):
        region = build_region(0.0001, 5.0, 0.99)
        result = assess_region(region)
        self.assertFalse(result["quality_passed"])

    def test_invalid_area_threshold(self):
        with self.assertRaises(ValueError):
            assess_regions([], min_area_ratio=-0.1)
        with self.assertRaises(ValueError):
            assess_regions([], min_area_ratio=1.1)

    def test_invalid_height_threshold(self):
        with self.assertRaises(ValueError):
            assess_regions([], min_text_height=-1.0)


if __name__ == "__main__":
    unittest.main()