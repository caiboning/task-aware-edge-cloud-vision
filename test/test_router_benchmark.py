"""Check benchmark accounting offline; real-model evaluation is test_router.py."""

from collections import Counter
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import test_router as benchmark


def case(**changes):
    return {"id": "case", "question": "How many dogs are visible?", "variant": "direct",
            "expected_category": "counting", "expected_route": "DETECTIONS",
            "expected_target": "dog", "expected_attribute": None, **changes}


def plan(kind="counting", target="dog"):
    return {"tasks": [{"task_type": kind, "target": target, "attribute": None}]}


class RouterBenchmarkTests(unittest.TestCase):
    def test_dataset_is_balanced_unique_and_fixed(self):
        data = benchmark.load_dataset(benchmark.DEFAULT_DATASET)
        self.assertEqual(len(data["cases"]), 108)
        self.assertEqual(Counter(c["expected_category"] for c in data["cases"]),
                         dict.fromkeys(benchmark.CATEGORIES, 18))
        for category in benchmark.CATEGORIES:
            self.assertEqual({c["variant"] for c in data["cases"] if c["expected_category"] == category},
                             {"direct", "paraphrase", "boundary", "unsupported_target"})

    def test_invalid_or_duplicate_annotations_are_rejected(self):
        for cases in ([case(), case()], [case(expected_category="unknown")], [case(expected_route="LOCAL")],
                      [case(question=" ")], [case(expected_target=42)]):
            with TemporaryDirectory() as directory:
                path = Path(directory) / "questions.json"
                path.write_text(json.dumps({"schema_version": 1, "cases": cases}))
                with self.assertRaises(ValueError):
                    benchmark.load_dataset(path)

    def test_classification_and_route_are_independent(self):
        # A wrong existence prediction still picks the right DETECTIONS route.
        row = benchmark.evaluate_case(case(), lambda question: plan("existence"))
        self.assertFalse(row["classification_correct"])
        self.assertTrue(row["route_correct"])
        self.assertFalse(row["joint_correct"])
        self.assertTrue(row["oracle_route_correct"])
        # Correct category, wrong unsupported target: classification passes, route fails.
        # Attribute routing does not use the question to repair an incorrect target.
        row = benchmark.evaluate_case(case(question="What color is the dog?", expected_category="attribute",
                                           expected_route="CROP", expected_attribute="color"),
                                      lambda question: plan("attribute", "helmet"))
        self.assertTrue(row["classification_correct"])
        self.assertFalse(row["route_correct"])

    def test_multiple_predictions_fail_exact_question_accuracy(self):
        duplicate = {"tasks": plan()["tasks"] * 2}
        row = benchmark.evaluate_case(case(), lambda question: duplicate)
        self.assertEqual(row["predicted_category"], "MULTIPLE")
        self.assertEqual(row["predicted_route"], "MULTIPLE")
        self.assertFalse(row["classification_correct"])
        self.assertFalse(row["route_correct"])

    def test_errors_remain_in_denominator_and_confusion_matrix(self):
        good = benchmark.evaluate_case(case(), lambda question: plan())
        failed = benchmark.evaluate_case(case(id="bad"), Mock(side_effect=ValueError("bad JSON")))
        summary = benchmark.summarize([good, failed], 2)
        self.assertEqual(summary["status"], "COMPLETE")
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["classification_accuracy"], 0.5)
        self.assertEqual(summary["route_accuracy"], 0.5)
        matrix = summary["classification_confusion"]
        self.assertEqual(sum(map(sum, matrix["counts"])), 2)
        self.assertEqual(matrix["counts"][1][-1], 1)
        self.assertEqual(benchmark.summarize([good], 2)["status"], "INCOMPLETE")

    def test_profiles_and_labels_are_not_modified(self):
        original = case()
        before = copy.deepcopy(original)
        with patch("toolbar.profiler._append_profile") as append:
            row = benchmark.evaluate_case(original, lambda question: plan())
        append.assert_not_called()
        self.assertEqual(original, before)
        self.assertEqual(len(row["stage_profiles"]), 2)  # gold-target and predicted-target router calls

    def test_raw_backend_recording_does_not_change_inference_arguments(self):
        response = {"choices": [{"message": {"content": "raw output"}}]}
        backend = Mock()
        backend.create_chat_completion.return_value = response
        recording = benchmark.RecordingBackend(backend)
        self.assertIs(recording.create_chat_completion(messages=[{"role": "user", "content": "question"}],
                                                       temperature=0), response)
        backend.create_chat_completion.assert_called_once_with(
            messages=[{"role": "user", "content": "question"}], temperature=0)
        self.assertIs(recording.response, response)

    def test_report_includes_all_predictions_and_only_real_mistakes(self):
        rows = [benchmark.evaluate_case(case(), lambda question: plan()),
                benchmark.evaluate_case(case(id="wrong"), lambda question: plan("existence"))]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark.write_report(root, rows, benchmark.summarize(rows, 2))
            self.assertEqual(len(json.loads((root / "results.json").read_text())), 2)
            self.assertIn("classification: 1/2 = 50.00%", (root / "report.txt").read_text())
            self.assertIn("route: 2/2 = 100.00%", (root / "report.txt").read_text())
            self.assertEqual(len((root / "mistakes.csv").read_text().splitlines()), 2)
            self.assertTrue((root / "classification_confusion.csv").is_file())
            self.assertTrue((root / "route_confusion.csv").is_file())


if __name__ == "__main__":
    unittest.main()
