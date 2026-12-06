"""Attribute calibration covers detector choice and the observed crop outcomes."""

import contextlib
import copy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import jetson_validate as validation
from pipeline_utils.routing import DEEPSEEK_MODEL, load_calibration_profiles, plan_routes
from pipeline_utils.task_execution import execute_tasks
from toolbar.calibration_categories import YOLO_MODELS
from toolbar.performance_summary import build_performance_profiles
from test.test_yolo_calibration import resource_records, result


def crop_result(model, route, task_type="ATTRIBUTE"):
    record = result(model, task_type)
    record.update(route=route, requested_route="CROP")
    record["device_selection"]["selected_candidate"].update(route="CROP", models=[
        {"model_id": model, "inference_backend": "ncnn"},
        {"model_id": DEEPSEEK_MODEL, "inference_backend": "http_api"}])
    if route != "DETECTIONS":
        record["runtime_metrics"].append({"stage": "deepseek_cloud_inference", "model": DEEPSEEK_MODEL})
        record["payload_metrics"]["network_payload_bytes"] = 300
    return record


class AttributeCalibrationTests(unittest.TestCase):
    category = "attribute_yolo"
    task_type = "ATTRIBUTE"
    semantic_type = "attribute"
    attribute = "color"
    question = "What color is the bus?"
    method = "exact_agreement"
    scores = dict.fromkeys(YOLO_MODELS, 1.0)
    selected_model = "YOLO11n"

    def test_all_three_detectors_publish_complete_procedure_and_route(self):
        environment = {"device": {"device_id": "jetson"}, "reference_model": DEEPSEEK_MODEL,
                       "settings": {"YOLO_CONF": 0.25}}
        with TemporaryDirectory() as directory, patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-only"}), \
                patch.object(validation, "preflight", return_value=environment), \
                patch.object(validation, "check_datasets", return_value={
                    "calibration": [{"path": f"one{i}.png"} for i in range(3)],
                    "evaluation": [{"path": f"two{i}.png"} for i in range(3)]}), \
                patch.object(validation, "unload_candidates") as unload, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory) / "categories" / self.category
            root.mkdir(parents=True)
            unrelated = Path(directory) / "categories/text/model_profiles.json"
            unrelated.parent.mkdir(parents=True, exist_ok=True)
            unrelated.write_text('{"keep": true}')
            old = '{"pipeline_runs": [{"legacy": true}]}'
            (root / "model_profiles.json").write_text(old)
            jobs = []

            def worker(job, log):
                jobs.append(job)
                self.assertEqual(job["family"], "yolo")
                self.assertEqual(job["category"], self.category)
                path = Path(job["profile_dir"]) / "model_profiles.json"
                history = validation.read_json(path)
                if job["kind"] == "resource":
                    history["stage_profiles"].extend(resource_records(job["model"], job["question"], str(len(jobs))))
                    validation.write_json(path, history)
                    return
                output = Path(job["output_dir"])
                output.mkdir(parents=True)
                model = job.get("model", "YOLO11n")
                records = [crop_result(model, route, self.task_type) for route in ("DETECTIONS", "CROP", "CLOUD_ANSWER")]
                for index, record in enumerate(records):
                    record.update(image=f"one{index}.png", question=job["question"])
                if job["kind"] == "fixed":
                    for index, record in enumerate(records):
                        record["run_id"] = f"{len(jobs)}-{index}"
                        history["pipeline_runs"].append({
                            **record, "device_id": "jetson", "task_types": [self.task_type], "classification_reused": False,
                            "stages": record["runtime_metrics"], "summary": {"total_latency_ms": 10 + index},
                            "evaluation": {"accuracy_schema_version": 2, "accuracy_score": self.scores[model], "evaluation_valid": True,
                                           "accuracy_scoring_method": self.method,
                                           **({"accuracy_basis": "validated_f1", "included_in_validated_accuracy": True,
                                               "validated_accuracy_score": self.scores[model]} if self.task_type == "TEXT" else {}),
                                           "quality_profile_eligible": True, "reference_status": "SUCCESS",
                                           "reference_models": [DEEPSEEK_MODEL], "metric": "cloud_agreement",
                                           "agreement": 1}})
                    validation.write_json(path, history)
                elif job["kind"] == "negative":
                    records = [{"status": "FAILED", "error_message": "NO_FEASIBLE_ROUTE"}] * 3
                    decision = {"rejected_candidates": [{"route": "CROP",
                                "rejection_reasons": ["Latency budget exceeded"]} for _ in YOLO_MODELS]}
                    (output / "pipeline.log").write_text(("DEVICE ROUTING | " + json.dumps(decision) + "\n") * 3)
                validation.write_json(output / "results.json", records)

            with patch.object(validation, "run_worker", side_effect=worker):
                self.assertEqual(validation.main(["--category", self.category, "--stage", "calibrate",
                                                  "--profile-dir", directory]), 0)
                published = (root / "model_profiles.json").read_bytes()
                self.assertEqual(validation.main(["--category", self.category, "--stage", "validate",
                                                  "--profile-dir", directory]), 0)
                self.assertEqual((root / "model_profiles.json").read_bytes(), published)
            self.assertEqual(unrelated.read_text(), '{"keep": true}')
            unload.assert_not_called()
            self.assertEqual([j["model"] for j in jobs if j["kind"] == "fixed"], list(YOLO_MODELS))
            self.assertEqual((root / "legacy_model_profiles.json").read_text(), old)
            legacy, categories = load_calibration_profiles(directory)
            profile = categories[self.category]
            self.assertEqual(len(profile["routes"]), 3)
            for route in profile["routes"]:
                self.assertEqual(route["route"], "CROP")
                self.assertEqual(route["run_count"], 3)
                self.assertEqual(route["execution_route_counts"], {"DETECTIONS": 1, "CROP": 1, "CLOUD_ANSWER": 1})
                self.assertEqual(route["accuracy"][0]["accuracy_scoring_method"], self.method)
            raw = validation.read_json(root / "model_profiles.json")
            self.assertEqual({r["route"] for r in raw["pipeline_runs"]}, {"CROP", "DETECTIONS", "CLOUD_ANSWER"})
            question_root = validation.question_profile_dir(root, validation.CATEGORY_QUESTIONS[self.category])
            direct, _ = load_calibration_profiles(question_root)
            self.assertEqual(len(direct["routes"]), 3)
            self.assertEqual(direct["calibration"]["memory_scope"], "exact_question")
            missing_crops = {**raw, "pipeline_runs": [r for r in raw["pipeline_runs"] if r["route"] != "CROP"]}
            self.assertEqual(build_performance_profiles(missing_crops)["routes"], [])

            models = {m: {"model_id": m, "model_type": "detector", "inference_backend": "ncnn",
                          "execution_location": "edge", "local_files_available": True,
                          "supported_task_types": [], "localization_task_types": [self.task_type]} for m in YOLO_MODELS}
            models[DEEPSEEK_MODEL] = {"model_id": DEEPSEEK_MODEL, "model_type": "cloud",
                                      "execution_location": "cloud", "inference_backend": "http_api",
                                      "supported_task_types": [self.task_type]}
            device = {"device_id": "jetson", "shared_memory": True, "network": {},
                      "constraints": {"memory_budget_bytes": 1000, "cloud_allowed": True},
                      "backend_dependencies": {"ncnn": {"ncnn": True}, "http_api": {"openai": True}}}
            context = {"model_profiles": models, "performance_profiles": legacy,
                       "category_profiles": categories, "network_available": True}
            task = {"tasks": [{"task_type": self.semantic_type, "target": "bus", "attribute": self.attribute}]}
            with patch("toolbar.device_profiles.collect_device_profile", side_effect=lambda: copy.deepcopy(device)), \
                    patch("toolbar.profiler.save_stage_profile"), patch("toolbar.router.save_stage_profile"):
                _, selection, vlm, yolo, _ = plan_routes(task, self.question, context, None)
                self.assertIsNone(vlm)
                self.assertEqual(yolo.name, YOLO_MODELS[self.selected_model])
                self.assertEqual(selection["calibration"]["category"], self.category)
                self.assertIn("CLOUD_ANSWER", selection["selected_candidate"]["calibrated_execution_routes"])
                with self.assertRaisesRegex(RuntimeError, "NO_FEASIBLE_ROUTE"):
                    plan_routes(task, self.question, {**context, "network_available": False}, None)

    def test_fallback_requires_evidence_for_selected_detector(self):
        decision = {"route": "CROP", "requested_route": "CROP", "target_class": "car",
                    "task_type": self.task_type, "semantic_type": self.semantic_type, "target": "car", "attribute": self.attribute}
        selection = {"calibration": {"category": self.category}, "selected_candidate": {
            "models": [{"model_id": "YOLO11n", "inference_backend": "ncnn"},
                       {"model_id": DEEPSEEK_MODEL, "inference_backend": "http_api"}]}}
        with patch("pipeline_utils.task_execution.ask_deepseek", return_value=("red", 0.1, 100)) as cloud:
            question = "Read the text on the car." if self.task_type == "TEXT" else "What color is the car?"
            args = ([decision], question, Image.new("RGB", (4, 4)),
                    [{"class": "car"}], {}, {}, Path("one.jpg"), {}, selection, None)
            with self.assertRaisesRegex(RuntimeError, "unverified route change"):
                execute_tasks(*args)
            cloud.assert_not_called()
            selection["selected_candidate"]["calibrated_execution_routes"] = ["CROP", "CLOUD_ANSWER"]
            results = execute_tasks(*args)
            self.assertEqual(results[0][0]["route"], "CLOUD_ANSWER")
            cloud.assert_called_once()

    def test_result_checks_reject_missing_or_wrong_cloud_evidence(self):
        for route in ("CROP", "DETECTIONS", "CLOUD_ANSWER"):
            record = crop_result("YOLO11n", route, self.task_type)
            validation.check_results([record], 1, task_type=self.task_type, category=self.category)
        bad = crop_result("YOLO11n", "CROP", self.task_type)
        bad["runtime_metrics"][-1]["model"] = "other-cloud"
        with self.assertRaises(RuntimeError):
            validation.check_results([bad], 1, task_type=self.task_type, category=self.category)


if __name__ == "__main__":
    unittest.main()
