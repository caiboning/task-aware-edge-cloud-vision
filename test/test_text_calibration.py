"""OCR crop calibration and bounded reference recovery, without real inference."""

import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

import baseline
import jetson_validate as validation
import PC_validate
from models.DEEPSEEK import deepseek
from test import test_attribute_calibration
from toolbar import config
from toolbar.accuracy import evaluate_accuracy_record
from toolbar.calibration_categories import LOCAL_CATEGORIES, YOLO_MODELS
from toolbar.calibration_references import run_calibration_baseline
from toolbar.performance_profiles import performance_evaluation
from toolbar.performance_summary import build_performance_profiles
from pipeline_utils.routing import DEEPSEEK_MODEL, load_calibration_profiles
from test.test_yolo_calibration import resource_records
from test.test_category_routing import history as vlm_history


class TextYoloCalibrationTests(test_attribute_calibration.AttributeCalibrationTests):
    category = "text_yolo"
    task_type = "TEXT"
    semantic_type = "ocr"
    attribute = "text"
    question = "Read the words on the bus."
    method = "word_f1"
    scores = {"YOLO11n": 0.5, "YOLO11s": 0.8, "YOLOv8n": 0.6}
    selected_model = "YOLO11s"

    def test_category_specification_and_default_route(self):
        from toolbar.router import route_task
        self.assertEqual(LOCAL_CATEGORIES[self.category], ("TEXT", "CROP", "ncnn"))
        args = validation.parse_args(["--category", self.category])
        self.assertEqual(args.expected_task, "TEXT")
        with patch("toolbar.router.save_stage_profile"):
            decision = route_task({"task_type": "ocr", "target": "bus", "attribute": "text"}, question=args.question)
        self.assertEqual((decision["task_type"], decision["route"]), ("TEXT", "CROP"))

    def test_crop_ocr_uses_existing_word_f1_for_all_outcomes(self):
        for route, answer, reference, expected in (
                ("CROP", "Apple Banana Pear", "Apple Banana Orange", 2 / 3),
                ("CLOUD_ANSWER", "Apple Banana Pear", "Apple Banana Orange", 2 / 3),
                ("DETECTIONS", "No bus was detected. No readable text.", "No readable text.", 1)):
            run = {"status": "SUCCESS", "task_type": "TEXT", "task_types": ["TEXT"],
                   "route": route, "requested_route": "CROP", "question": "Read text on the bus",
                   "task_results": [{"semantic_type": "ocr", "answer": answer, "route": route}]}
            ref = {"status": "SUCCESS", "answer": reference, "runtime_metrics": [
                {"stage": "deepseek_cloud_inference", "model": "ref"}]}
            score = performance_evaluation(run, ref)
            self.assertEqual(score["accuracy_score"], evaluate_accuracy_record(run, ref)["accuracy_score"])
            self.assertAlmostEqual(score["accuracy_score"], expected)
            self.assertEqual(score["accuracy_scoring_method"], "word_f1")

    def test_crop_statistics_do_not_mix_attribute_or_full_image_vlm(self):
        def record(task, route, requested, stage, model, index):
            return {"run_id": str(index), "device_id": "jetson", "task_type": task,
                    "task_types": [task], "route": route, "requested_route": requested,
                    "classification_reused": False, "status": "SUCCESS", "summary": {"total_latency_ms": 10},
                    "stages": [{"stage": stage, "model": model},
                               {"stage": "deepseek_cloud_inference", "model": "ref"}]}
        text = record("TEXT", "CROP", "CROP", "yolo_detection", "YOLO11n", 0)
        attribute = record("ATTRIBUTE", "CROP", "CROP", "yolo_detection", "YOLO11n", 1)
        vlm = record("TEXT", "FULL_IMAGE", "FULL_IMAGE", "smolvlm_inference", "qwen3-vl:2b-instruct", 2)
        history = {"category": "text_yolo", "compatibility": {"reference_model": "ref"},
                   "pipeline_runs": [text, attribute, vlm], "stage_profiles": []}
        profiles = build_performance_profiles(history)
        self.assertEqual(len(profiles["routes"]), 1)
        self.assertEqual(profiles["routes"][0]["run_count"], 1)
        history["category"] = "attribute_yolo"
        self.assertEqual(build_performance_profiles(history)["routes"][0]["task_type"], "ATTRIBUTE")

    def test_workers_enable_network_and_reference_retries_only_when_needed(self):
        import main
        original = baseline.run_baseline
        for kind in ("fixed", "normal", "negative"):
            job = {"kind": kind, "family": "yolo", "models": list(YOLO_MODELS), "model": "YOLO11n",
                   "category": "text_yolo", "question": self.question, "profile_dir": "/tmp/profiles",
                   "image_dir": "/tmp/images", "output_dir": "/tmp/results", "reference_retries": 1}
            def inspect(args):
                if kind == "fixed":
                    self.assertEqual(baseline.run_baseline.keywords["reference_retries"], 1)
                else:
                    self.assertIs(baseline.run_baseline, original)
                    self.assertEqual(args[args.index("--network") + 1], "available")
            with patch.dict(vars(config)), patch.object(sys, "argv", ["worker", json.dumps(job)]), \
                    patch.object(main, "OUTPUT_DIR"), patch.object(main, "main", side_effect=inspect):
                exec(validation.WORKER, {})
            self.assertIs(baseline.run_baseline, original)


class CalibrationReferenceRetryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.images = self.root / "images"
        self.images.mkdir()
        self.output = self.root / "output"
        self.output.mkdir()
        for name in ("good.jpg", "retry.jpg"):
            Image.new("RGB", (4, 4), "white").save(self.images / name)
        self.paths = sorted(self.images.glob("*.jpg"))
        self.pipeline = [{"image": p.name, "question": "Read text", "status": "SUCCESS", "task_type": "TEXT"}
                         for p in self.paths]
        self.enterContext(patch.dict(vars(config), IMAGE_DIR=self.images, PIPELINE_OUTPUT_DIR=self.output))
        self.enterContext(patch.object(deepseek, "DEEPSEEK_MAX_TOKENS", 4096))
        self.enterContext(patch("toolbar.profiler.save_stage_profile"))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(baseline.logger, "exception"))

    def run_references(self, responses, retries=2):
        limits = []
        def cloud(*args, **kwargs):
            limits.append(deepseek.DEEPSEEK_MAX_TOKENS)
            result = responses.pop(0)
            if isinstance(result, Exception):
                raise result
            return result, 0.1, 100
        with patch.object(baseline, "ask_deepseek", side_effect=cloud) as calls:
            summary = run_calibration_baseline(baseline.run_baseline, reference_retries=retries,
                                              question="Read text", image_paths=self.paths,
                                              pipeline_results=self.pipeline)
        self.assertIs(config.PIPELINE_OUTPUT_DIR, self.output)
        self.assertEqual(deepseek.DEEPSEEK_MAX_TOKENS, 4096)
        return summary, limits, calls.call_count

    def limit_error(self):
        return RuntimeError("The DeepSeek response exhausted its 4096-token output limit before producing an answer. Increase DEEPSEEK_MAX_TOKENS and retry.")

    def test_output_limit_retries_only_failed_reference_and_keeps_originals(self):
        summary, limits, calls = self.run_references(["first answer", self.limit_error(), "recovered answer"])
        self.assertEqual(limits, [4096, 4096, 8192])
        self.assertEqual(calls, 3)
        self.assertEqual(summary["failed_images"], 0)
        backup = next(self.output.glob("reference_retry_*/baseline_before_retry.json"))
        before = json.loads(backup.read_text())
        after = json.loads((self.output / "baseline_results.json").read_text())
        self.assertEqual(before[0], after[0])
        self.assertEqual(before[1]["status"], "FAILED")
        self.assertEqual(after[1]["answer"], "recovered answer")
        self.assertEqual(json.loads((backup.parent / "attempt.json").read_text())["images"], ["retry.jpg"])

    def test_exhausted_retry_budget_still_fails_without_fabricating_accuracy(self):
        summary, limits, _ = self.run_references(["first", self.limit_error(), self.limit_error(), self.limit_error()])
        self.assertEqual(limits, [4096, 4096, 8192, 16384])
        self.assertEqual(summary["failed_images"], 1)
        failed = json.loads((self.output / "baseline_results.json").read_text())[1]
        self.assertEqual(failed["status"], "FAILED")
        self.assertIsNone(performance_evaluation(self.pipeline[1], failed)["accuracy_score"])

    def test_other_cloud_failures_retry_without_changing_token_limit(self):
        summary, limits, _ = self.run_references(["first", RuntimeError("timeout"), "recovered"])
        self.assertEqual(limits, [4096, 4096, 4096])
        self.assertEqual(summary["failed_images"], 0)

    def test_zero_retries_and_non_ocr_leave_failed_records_visible(self):
        for non_ocr in (False, True):
            if non_ocr:
                for row in self.pipeline:
                    row["task_type"] = "ATTRIBUTE"
            summary, limits, calls = self.run_references(["first", self.limit_error()], retries=2 if non_ocr else 0)
            self.assertEqual(calls, 2)
            self.assertEqual(summary["failed_images"], 1)
            self.assertFalse(list(self.output.glob("reference_retry_*")))

    def test_settings_restored_after_unexpected_retry_error(self):
        original = baseline.run_baseline
        count = 0
        def runner(**kwargs):
            nonlocal count
            count += 1
            if count == 2:
                raise OSError("disk unavailable")
            return original(**kwargs)
        with patch.object(baseline, "ask_deepseek", side_effect=self.limit_error()), \
                self.assertRaisesRegex(OSError, "disk unavailable"):
            run_calibration_baseline(runner, question="Read text", image_paths=self.paths, pipeline_results=self.pipeline)
        self.assertIs(config.PIPELINE_OUTPUT_DIR, self.output)
        self.assertEqual(deepseek.DEEPSEEK_MAX_TOKENS, 4096)
        self.assertTrue((self.output / "baseline_results.json").exists())

    def test_pc_history_wrapper_forwards_category(self):
        with patch.object(PC_validate, "ORIGINAL_CHECKED_HISTORY", return_value={}) as check:
            PC_validate.checked_history({}, "pc", "ref", category="text")
            self.assertEqual(check.call_args.kwargs["category"], "text")


class CalibrationProgressTests(unittest.TestCase):
    def test_failed_first_model_does_not_skip_others_and_progress_cannot_route(self):
        for category in ("text_yolo", "text"):
            with self.subTest(category=category), TemporaryDirectory() as directory, \
                    patch.object(validation, "preflight", return_value={
                        "device": {"device_id": "jetson"}, "reference_model": DEEPSEEK_MODEL, "settings": {}}), \
                    patch.object(validation, "check_datasets", return_value={"calibration": [{"path": "one.png"}]}), \
                    patch.object(validation, "unload_candidates"), patch.dict("os.environ"), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                root = Path(directory)
                category_dir = root / "categories" / category
                question = validation.CATEGORY_QUESTIONS[category]
                question_dir = validation.question_profile_dir(category_dir, question)
                models = list(YOLO_MODELS) if category == "text_yolo" else list(validation.MODELS)
                jobs = []
                fail_first = True
                unrelated = root / "categories/attribute_yolo/model_profiles.json"
                unrelated.parent.mkdir(parents=True)
                unrelated.write_text('{"preserve": true}')

                def worker(job, log):
                    jobs.append(job)
                    path = Path(job["profile_dir"]) / "model_profiles.json"
                    data = validation.read_json(path)
                    model = job["model"]
                    if job["kind"] == "resource":
                        if category == "text_yolo":
                            data["stage_profiles"].extend(resource_records(model, question, str(len(jobs))))
                        else:
                            sample = vlm_history("text", question)["stage_profiles"][0]
                            data["stage_profiles"].append({**sample, "model": model,
                                "benchmark_id": str(len(jobs)), "peak_additional_system_memory_bytes": 100})
                        validation.write_json(path, data)
                        return
                    if category == "text_yolo":
                        # The first detector found no target; others have crop evidence.
                        route = "DETECTIONS" if fail_first and model == models[0] else "CROP"
                        result = test_attribute_calibration.crop_result(model, route, "TEXT")
                    else:
                        result = {"image": "one.png", "status": "SUCCESS", "task_type": "TEXT",
                                  "route": "FULL_IMAGE", "task_results": [{"vlm_calls": 1}],
                                  "runtime_metrics": [{"stage": "smolvlm_inference", "model": model}],
                                  "payload_metrics": {"network_payload_bytes": 0}}
                    result.update(run_id=model, question=question)
                    data["pipeline_runs"].append({**result, "device_id": "jetson", "task_types": ["TEXT"],
                        "classification_reused": False, "stages": result["runtime_metrics"],
                        "summary": {"total_latency_ms": 10}, "evaluation": {
                            "accuracy_schema_version": 2, "accuracy_scoring_method": "word_f1",
                            "accuracy_basis": "validated_f1", "included_in_validated_accuracy": True,
                            "validated_accuracy_score": 0.5,
                            "accuracy_score": 0.5, "evaluation_valid": True,
                            "quality_profile_eligible": not (category == "text" and fail_first and model == models[0]),
                            "reference_status": "SUCCESS", "reference_models": [DEEPSEEK_MODEL]}})
                    validation.write_json(path, data)
                    output = Path(job["output_dir"])
                    output.mkdir(parents=True)
                    validation.write_json(output / "results.json", [result])

                command = ["--category", category, "--stage", "calibrate", "--profile-dir", str(root)]
                with patch.object(validation, "run_worker", side_effect=worker):
                    self.assertEqual(validation.main(command), 1)
                    self.assertEqual([j["model"] for j in jobs if j["kind"] == "fixed"], models)
                    target = category_dir / "model_profiles.json"
                    data = validation.read_json(target)
                    self.assertEqual(data["calibration_status"], "INCOMPLETE")
                    statuses = data["calibration_progress"]["model_status"]
                    self.assertEqual(statuses[models[0]]["status"], "FAILED")
                    self.assertTrue(all(statuses[m]["status"] == "PASS" for m in models[1:]))
                    self.assertEqual(len(data["pipeline_runs"]), len(models))
                    self.assertNotIn(category, load_calibration_profiles(root)[1])
                    self.assertEqual(load_calibration_profiles(category_dir), ({"routes": [], "memory": []}, {}))
                    with self.assertRaisesRegex(ValueError, "Incomplete calibration"):
                        load_calibration_profiles(question_dir)

                    # A successful rerun replaces the unusable snapshot with the full aggregate.
                    fail_first = False
                    self.assertEqual(validation.main(command), 0)
                    self.assertEqual(validation.read_json(target)["calibration_status"], "COMPLETE")
                    self.assertEqual(len(load_calibration_profiles(root)[1][category]["routes"]), len(models))
                    completed = target.read_bytes()

                    # A later failed attempt preserves the previous usable category byte-for-byte.
                    fail_first = True
                    self.assertEqual(validation.main(command), 1)
                    self.assertEqual(target.read_bytes(), completed)
                    self.assertEqual(unrelated.read_text(), '{"preserve": true}')


if __name__ == "__main__":
    unittest.main()
