"""Recheck full saved experiments and publish without local inference or cloud calls."""

import contextlib
import copy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jetson_validate as validation
from pipeline_utils.routing import load_calibration_profiles
from test.test_yolo_calibration import resource_records
from toolbar.accuracy import normalize_existence, normalize_counting, normalize_list
from toolbar.calibration_categories import YOLO_MODELS
from toolbar.calibration_quality import atomic_json, read_json, shared_references
from toolbar.performance_profiles import performance_evaluation


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.workers = self.enterContext(patch.object(validation, "run_worker", side_effect=AssertionError("No inference")))
        self.preflight = self.enterContext(patch.object(validation, "preflight", side_effect=AssertionError("Offline publish")))
        self.cloud = self.enterContext(patch("baseline.ask_deepseek", side_effect=AssertionError("No cloud calls")))

    def experiment(self, question="How many people?", count=20, invalid=0, category="counting", status="FAILED"):
        directory = validation.question_profile_dir(self.root / "categories" / category, question)
        session = directory / "sessions/calibrate"
        task = {"counting": "COUNT", "existence": "EXISTENCE", "listing": "LIST"}[category]
        answer = {"counting": "2", "existence": "yes", "listing": "person, car"}[category]
        dataset = [{"path": str(self.root / "images" / f"{i}.jpg"), "pixel_sha256": str(i)} for i in range(count)]
        manifest = {"status": status, "category": category, "question": question, "task_type": task,
                    "calibration_session": str(session), "datasets": {"calibration": dataset},
                    "environment": {"device": {"device_id": "jetson"}, "reference_model": "ref", "settings": {}}}
        history = {"models": {}, "stage_profiles": [], "pipeline_runs": []}
        for model in YOLO_MODELS:
            for n in range(3):
                history["stage_profiles"].extend(resource_records(model, question, f"{model}-{n}"))
            results, refs = [], []
            for i in range(count):
                run = {"run_id": f"{question}-{model}-{i}", "image": f"{i}.jpg", "question": question,
                       "device_id": "jetson", "status": "SUCCESS", "task_type": task, "route": "DETECTIONS",
                       "answer": answer, "task_results": [{"semantic_type": category, "answer": answer}],
                       "runtime_metrics": [{"stage": "yolo_detection", "model": YOLO_MODELS[model]}],
                       "payload_metrics": {"network_payload_bytes": 0}}
                ref = {"image": f"{i}.jpg", "question": question, "status": "SUCCESS",
                       "answer": "unclear" if i < invalid else answer,
                       "runtime_metrics": [{"stage": "deepseek_cloud_inference", "model": "ref"}]}
                history["pipeline_runs"].append({**run, "task_types": [task], "classification_reused": False,
                                                "stages": run["runtime_metrics"], "summary": {"total_latency_ms": 10 + i},
                                                "evaluation": performance_evaluation(run, ref)})
                results.append(run)
                refs.append(ref)
            batch = session / f"{model}_benchmark"
            atomic_json(batch / "results.json", results)
            atomic_json(batch / "baseline_results.json", refs)
        atomic_json(directory / "model_profiles.json", history)
        atomic_json(directory / "calibration_manifest.json", manifest)
        return directory

    def publish(self, question="How many people?", category="counting", *extra):
        return validation.main(["--stage", "publish", "--category", category, "--question", question,
                                "--profile-dir", str(self.root), *extra])

    def test_larger_experiment_replaces_previous_without_accumulating_questions(self):
        self.experiment()
        self.assertEqual(self.publish(), 0)
        aggregate = self.root / "categories/counting/model_profiles.json"
        old = aggregate.read_bytes()
        directory = self.experiment(count=128, invalid=6)
        original = read_json(directory / "model_profiles.json")
        self.assertEqual(self.publish(), 0)
        data = read_json(aggregate)
        self.assertEqual(len(data["pipeline_runs"]), 384)
        self.assertEqual(len(data["question_calibrations"]["How many people?"]["history"]["pipeline_runs"]), 384)
        updated = read_json(directory / "model_profiles.json")
        self.assertEqual(original["stage_profiles"], updated["stage_profiles"])
        for before, after in zip(original["pipeline_runs"], updated["pipeline_runs"]):
            self.assertEqual({k: v for k, v in before.items() if k != "evaluation"},
                             {k: v for k, v in after.items() if k != "evaluation"})
        profiles = load_calibration_profiles(self.root)[1]["counting"]
        for route in profiles["routes"]:
            self.assertEqual(route["end_to_end_latency_ms"]["count"], 128)
            self.assertEqual(route["accuracy"][0]["count"], 122)
        self.experiment("How many cars?")
        self.assertEqual(self.publish("How many cars?"), 0)
        self.assertEqual(len(read_json(aggregate)["pipeline_runs"]), 384)
        self.assertEqual(read_json(aggregate)["benchmark_questions"], ["How many people?"])
        self.assertTrue(any(p.read_bytes() == old for p in aggregate.parent.glob("category_profile_backups/*.json")))
        self.workers.assert_not_called()
        self.preflight.assert_not_called()
        self.cloud.assert_not_called()

    def test_threshold_failure_preserves_last_good_aggregate_and_manifest(self):
        self.experiment()
        self.assertEqual(self.publish(), 0)
        aggregate = self.root / "categories/counting/model_profiles.json"
        before = aggregate.read_bytes()
        directory = self.experiment(count=128, invalid=7)
        manifest = (directory / "calibration_manifest.json").read_bytes()
        self.assertEqual(self.publish(), 1)
        self.assertEqual(aggregate.read_bytes(), before)
        self.assertEqual((directory / "calibration_manifest.json").read_bytes(), manifest)
        report = read_json(sorted((directory / "sessions/publish").glob("*/summary.json"))[-1])
        self.assertEqual(report["models"]["YOLO11n"]["valid"], 121)
        self.assertEqual(report["models"]["YOLO11n"]["failure_counts"], {"reference_answer_parse_failure": 7})
        self.assertIn("below 95.0%", report["error"])

    def test_configurable_coverage_boundary_and_valid_zero(self):
        directory = self.experiment(count=20, invalid=1)
        path = directory / "sessions/calibrate/YOLO11n_benchmark/results.json"
        runs = read_json(path)
        runs[-1]["answer"] = runs[-1]["task_results"][0]["answer"] = "9"
        atomic_json(path, runs)
        # Raw answer changes are normally forbidden; update fixture history to match its saved prediction.
        data = read_json(directory / "model_profiles.json")
        data["pipeline_runs"][19]["answer"] = "9"
        data["pipeline_runs"][19]["task_results"][0]["answer"] = "9"
        atomic_json(directory / "model_profiles.json", data)
        self.assertEqual(self.publish("How many people?", "counting", "--minimum-valid-coverage", "1"), 1)
        self.assertEqual(self.publish(), 0)
        manifest = read_json(directory / "calibration_manifest.json")
        self.assertEqual(manifest["evaluation_coverage"]["YOLO11n"]["valid_zero_scores"], 1)
        self.assertEqual(manifest["evaluation_coverage"]["YOLO11n"]["coverage"], 0.95)

    def test_compatibility_mismatch_cannot_replace_published_data(self):
        directory = self.experiment()
        self.assertEqual(self.publish(), 0)
        aggregate = self.root / "categories/counting/model_profiles.json"
        before = aggregate.read_bytes()
        manifest = read_json(directory / "calibration_manifest.json")
        manifest["environment"]["settings"] = {"different": True}
        atomic_json(directory / "calibration_manifest.json", manifest)
        self.assertEqual(self.publish(), 1)
        self.assertEqual(aggregate.read_bytes(), before)

    def test_incomplete_local_run_set_cannot_pass_by_lowering_coverage(self):
        directory = self.experiment(count=128)
        path = directory / "sessions/calibrate/YOLO11n_benchmark/results.json"
        atomic_json(path, read_json(path)[:-1])
        self.assertEqual(self.publish("How many people?", "counting", "--minimum-valid-coverage", "0.1"), 1)
        self.assertFalse((self.root / "categories/counting/model_profiles.json").exists())

    def test_shared_reference_selection_does_not_choose_highest_model_agreement(self):
        directory = self.experiment()
        batches = {}
        for model in YOLO_MODELS:
            path = directory / f"sessions/calibrate/{model}_benchmark/results.json"
            refs = read_json(path.with_name("baseline_results.json"))
            # First model reference disagrees with every detector; it is still used for all models.
            refs[0]["answer"] = "7" if model == "YOLO11n" else "2"
            batches[model] = {"results": read_json(path), "references": refs, "path": path}
        bank = shared_references(batches, read_json(directory / "calibration_manifest.json"))
        self.assertEqual(bank["entries"]["0.jpg"]["reference"]["answer"], "7")
        self.assertEqual(bank["entries"]["0.jpg"]["source_model"], "YOLO11n")
        # A valid bank is stable across JSON round-trips.
        self.assertEqual(shared_references(batches, read_json(directory / "calibration_manifest.json"),
                                          json.loads(json.dumps(bank))), bank)
        batches["YOLO11s"]["results"][0]["question"] = "different"
        with self.assertRaisesRegex(ValueError, "different questions"):
            shared_references(batches, read_json(directory / "calibration_manifest.json"))

    def test_clear_parser_omissions_and_failure_diagnostics(self):
        self.assertFalse(normalize_existence("Based on the image, there does not appear to be a person visible."))
        self.assertEqual(normalize_counting("There is a single person in this image."), 1)
        self.assertIsNone(normalize_counting("There are hundreds of people; an exact count is not feasible."))
        self.assertEqual(normalize_list("YOLO did not detect any supported objects."), set())
        self.assertIsNone(normalize_list("Trees, sky and a signpost."))
        run = {"status": "SUCCESS", "task_type": "COUNT", "question": "How many?",
               "task_results": [{"semantic_type": "counting", "answer": "2"}]}
        ref = {"status": "SUCCESS", "answer": "3", "runtime_metrics": [
            {"stage": "deepseek_cloud_inference", "model": "ref"}]}
        wrong = performance_evaluation(run, ref)
        self.assertEqual(wrong["accuracy_score"], 0)
        self.assertEqual(wrong["failure_reasons"], [])
        self.assertEqual(performance_evaluation(run, {**ref, "status": "FAILED"})["failure_reasons"], ["cloud_api_failure"])
        self.assertEqual(performance_evaluation(run, {**ref, "answer": "unclear"})["failure_reasons"], ["reference_answer_parse_failure"])
        run["task_results"][0]["answer"] = "unclear"
        self.assertEqual(performance_evaluation(run, ref)["failure_reasons"], ["local_answer_parse_failure"])


if __name__ == "__main__":
    unittest.main()
