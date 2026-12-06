"""Exercise all three YOLO categories without loading models or calling cloud APIs."""

import contextlib
import copy
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jetson_validate as validation
from pipeline_utils.routing import DEEPSEEK_MODEL, load_calibration_profiles, plan_routes
from toolbar import config
from toolbar.calibration_categories import LOCAL_CATEGORIES, YOLO_MODELS


def resource_records(model, question, benchmark):
    base = {"device_id": "jetson", "model": model, "question": question,
            "inference_backend": "ncnn", "benchmark_id": benchmark,
            "system_memory_scope": "system_available_ram",
            "system_available_before_bytes": 1000, "system_available_min_bytes": 800,
            "system_memory_intermediate_sample_count": 3}
    return [{**base, "stage": "yolo_constructor"},
            {**base, "stage": "yolo_detection_resources", "phase": "first_prediction"},
            {**base, "stage": "yolo_detection_resources", "phase": "subsequent_prediction"}]


def result(model, task):
    return {"image": "one.png", "status": "SUCCESS", "task_type": task, "route": "DETECTIONS",
            "task_results": [{"vlm_calls": 0}], "payload_metrics": {"network_payload_bytes": 0},
            "runtime_metrics": [{"stage": "device_router_decision"},
                                {"stage": "yolo_detection", "model": YOLO_MODELS[model]}],
            "device_selection": {"selection_status": "SELECTED", "selected_candidate": {
                "status": "ELIGIBLE", "models": [{"model_id": model, "inference_backend": "ncnn"}]}}}


class YoloCalibrationTests(unittest.TestCase):
    def test_workers_select_yolo_resource_and_main_cli_models(self):
        import main
        from test import test_model_resources

        base = {"models": list(YOLO_MODELS), "family": "yolo", "question": "How many cars?",
                "profile_dir": "/tmp/yolo-worker-profiles", "image_dir": "/tmp/images",
                "output_dir": "/tmp/yolo-worker-results", "image": "/tmp/one.png", "model": "YOLO11s"}
        for kind in ("resource", "fixed", "normal", "negative"):
            with self.subTest(kind=kind), patch.dict(vars(config)), patch.object(sys, "argv", ["worker", json.dumps({**base, "kind": kind})]), \
                    patch.object(test_model_resources, "main") as resources, \
                    patch.object(main, "OUTPUT_DIR"), patch.object(main, "main") as runner:
                exec(validation.WORKER, {})
                if kind == "resource":
                    resources.assert_called_once()
                    self.assertEqual(sys.argv[1], "YOLO11s")
                    runner.assert_not_called()
                else:
                    args = main.parse_args(runner.call_args.args[0])
                    self.assertEqual(args.strategy, "fixed" if kind == "fixed" else "device-aware")
                    self.assertEqual(args.yolo_model, "YOLO11s" if kind == "fixed" else None)
                    self.assertEqual(config.ROUTING_LATENCY_BUDGET_MS, 1 if kind == "negative" else None)
                    resources.assert_not_called()

    def test_yolo_group_and_question_options(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            validation.parse_args(["--category", "yolo", "--question", "Is there a car?"])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(validation.main(["--category", "yolo", "--print-profile-dir"]), 0)
        self.assertEqual([Path(line).name for line in output.getvalue().splitlines()],
                         list(validation.YOLO_CATEGORIES))

    def test_resource_checks_require_complete_cold_and_warm_samples(self):
        data = {"stage_profiles": resource_records("YOLO11n", "Count cars", "one")}
        validation.check_resource(data, "YOLO11n", "jetson", 1, "Count cars")
        for modified in (data["stage_profiles"][:-1], data["stage_profiles"][1:],
                         [{**r, "system_memory_intermediate_sample_count": 0} for r in data["stage_profiles"]]):
            with self.subTest(modified=modified), self.assertRaises(RuntimeError):
                validation.check_resource({"stage_profiles": modified}, "YOLO11n", "jetson", 1, "Count cars")
        for device, question in (("other", "Count cars"), ("jetson", "Other question")):
            with self.assertRaises(RuntimeError):
                validation.check_resource(data, "YOLO11n", device, 1, question)

    def test_result_checks_match_yolo_names_and_reject_other_routes(self):
        for task in validation.YOLO_TASK_TYPES.values():
            record = result("YOLO11s", task)
            self.assertEqual(validation.check_results([record], 1, task_type=task), task)
            for changed in ({"route": "CROP"}, {"status": "FAILED"}, {"task_type": "TEXT"}):
                with self.assertRaises(RuntimeError):
                    validation.check_results([{**record, **changed}], 1, task_type=task)
            wrong = copy.deepcopy(record)
            wrong["runtime_metrics"][1]["model"] = YOLO_MODELS["YOLOv8n"]
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                validation.check_results([wrong], 1, task_type=task)

    def test_all_yolo_categories_calibrate_validate_publish_and_route(self):
        environment = {"device": {"device_id": "jetson"}, "reference_model": DEEPSEEK_MODEL,
                       "settings": {"YOLO_CONF": 0.25}}
        with TemporaryDirectory() as directory, patch.dict("os.environ"), \
                patch.object(validation, "preflight", return_value=environment), \
                patch.object(validation, "check_datasets", return_value={
                    "calibration": [{"path": "one.png"}], "evaluation": [{"path": "two.png"}]}), \
                patch.object(validation, "unload_candidates") as unload, \
                contextlib.redirect_stdout(io.StringIO()):
            jobs = []

            def worker(job, log):
                jobs.append(job)
                self.assertEqual(job["family"], "yolo")
                self.assertEqual(tuple(job["models"]), tuple(YOLO_MODELS))
                path = Path(job["profile_dir"]) / "model_profiles.json"
                history = validation.read_json(path)
                category = path.parent.parent.name
                task = LOCAL_CATEGORIES[category][0]
                if job["kind"] == "resource":
                    history["stage_profiles"].extend(resource_records(job["model"], job["question"], str(len(jobs))))
                    validation.write_json(path, history)
                    return
                output = Path(job["output_dir"])
                output.mkdir(parents=True)
                model = job.get("model", "YOLO11n")
                record = result(model, task)
                record["question"] = job["question"]
                if job["kind"] == "fixed":
                    record["run_id"] = str(len(jobs))
                    history["pipeline_runs"].append({
                        **record, "device_id": "jetson", "task_types": [task], "classification_reused": False,
                        "stages": record["runtime_metrics"], "summary": {"total_latency_ms": 10},
                        "evaluation": {"accuracy_schema_version": 2, "accuracy_score": 1.0, "evaluation_valid": True,
                                       "accuracy_scoring_method": "jaccard" if task == "LIST" else "exact_agreement",
                                       "quality_profile_eligible": True, "reference_status": "SUCCESS",
                                       "reference_models": [DEEPSEEK_MODEL], "metric": "cloud_agreement",
                                       "agreement": 1}})
                    validation.write_json(path, history)
                elif job["kind"] == "negative":
                    record = {"status": "FAILED", "error_message": "NO_FEASIBLE_ROUTE"}
                    decision = {"rejected_candidates": [
                        {"route": "DETECTIONS", "models": [{"model_id": m}],
                         "rejection_reasons": ["Latency budget exceeded"]} for m in YOLO_MODELS]}
                    (output / "pipeline.log").write_text("DEVICE ROUTING | " + json.dumps(decision))
                validation.write_json(output / "results.json", [record])

            with patch.object(validation, "run_worker", side_effect=worker):
                self.assertEqual(validation.main(["--category", "yolo", "--stage", "all",
                                                  "--profile-dir", directory]), 0)
            unload.assert_not_called()
            self.assertEqual([j["kind"] for j in jobs],
                             ((["resource"] * 3 + ["fixed"]) * 3 + ["normal", "negative"]) * 3)
            _, categories = load_calibration_profiles(directory)
            self.assertEqual(set(categories), set(validation.YOLO_CATEGORIES))
            models = {m: {"model_id": m, "model_type": "detector", "inference_backend": "ncnn",
                          "execution_location": "edge", "local_files_available": True,
                          "supported_task_types": ["EXISTENCE", "COUNT", "LIST"]} for m in YOLO_MODELS}
            device = {"device_id": "jetson", "shared_memory": True, "network": {},
                      "constraints": {"memory_budget_bytes": 1000},
                      "backend_dependencies": {"ncnn": {"ncnn": True}}}
            context = {"model_profiles": models, "performance_profiles": {"routes": [], "memory": []},
                       "category_profiles": categories, "network_available": False}
            for category in validation.YOLO_CATEGORIES:
                profile = categories[category]
                self.assertEqual(len(profile["routes"]), 3)
                self.assertEqual(len(profile["memory"]), 6)
                plan = {"tasks": [{"task_type": category, "target": "car" if category != "listing" else "image"}]}
                with patch("toolbar.device_profiles.collect_device_profile", return_value=copy.deepcopy(device)), \
                        patch("toolbar.profiler.save_stage_profile"), patch("toolbar.router.save_stage_profile"):
                    _, selection, vlm, yolo, _ = plan_routes(plan, "A different question", context, None)
                self.assertIsNone(vlm)
                self.assertEqual(selection["calibration"]["category"], category)
                self.assertEqual(selection["selected_candidate"]["estimated_memory_bytes"], 200)
                self.assertEqual(yolo.name, YOLO_MODELS["YOLO11n"])

    def test_yolo_preflight_does_not_need_ollama_or_vlm_weights(self):
        from toolbar import device_profiles, model_profiles

        device = {"device_type": "jetson", "shared_memory": True,
                  "backend_dependencies": {"llama.cpp": {"llama_cpp": True}, "ncnn": {"ncnn": True},
                                           "ollama": {"ollama": False}, "http_api": {"openai": False}}}
        profiles = {"models": {m: {"local_files_available": True} for m in ("Qwen", *YOLO_MODELS)}}
        with patch.dict(vars(config)), patch.object(device_profiles, "collect_device_profile", return_value=device), \
                patch.object(model_profiles, "collect_profiles", return_value=profiles), \
                patch.object(validation, "ollama_api") as ollama, patch.object(validation.subprocess, "run"):
            args = validation.parse_args(["--stage", "validate", "--category", "counting"])
            environment = validation.preflight(args)
            ollama.assert_not_called()
            self.assertEqual(set(environment["models"]), set(YOLO_MODELS))
            self.assertEqual(environment["settings"]["YOLO_CONF"], config.YOLO_CONF)


if __name__ == "__main__":
    unittest.main()
