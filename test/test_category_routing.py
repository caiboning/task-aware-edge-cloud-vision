"""Category calibration reuse without running classification or model inference."""

import copy
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import main
from pipeline_utils.routing import (
    DEEPSEEK_MODEL, create_routing_context, load_calibration_profiles, plan_routes,
)
from toolbar import config
from toolbar.device_router import estimate_memory


MODEL = "qwen3-vl:2b-instruct"
MODELS = {MODEL: {"model_id": MODEL, "inference_backend": "ollama", "model_type": "vlm",
                  "execution_location": "edge", "local_files_available": True,
                  "supported_task_types": ["TEXT", "ATTRIBUTE"]}}
DEVICE = {"device_id": "jetson", "shared_memory": True, "network": {},
          "constraints": {"memory_budget_bytes": 1000},
          "backend_dependencies": {"ollama": {"ollama": True}}}


def history(category, question, memory=100):
    task = {"text": "TEXT", "attribute_vlm": "ATTRIBUTE"}[category]
    return {
        "category": category, "task_type": task, "route": "FULL_IMAGE",
        "benchmark_questions": [question],
        "stage_profiles": [{
            "category": category, "stage": "smolvlm_resources", "model": MODEL,
            "device_id": "jetson", "inference_backend": "ollama", "question": question,
            "benchmark_id": question, "model_residency_before": "not_loaded",
            "system_memory_scope": "system_available_ram",
            "system_available_before_bytes": 1000, "system_available_min_bytes": 1000 - memory,
            "system_memory_intermediate_sample_count": 3}],
        "pipeline_runs": [{
            "category": category, "run_id": question, "device_id": "jetson",
            "task_type": task, "task_types": [task], "route": "FULL_IMAGE",
            "classification_reused": False, "status": "SUCCESS",
            "summary": {"total_latency_ms": 10},
            "stages": [{"stage": "smolvlm_inference", "model": MODEL, "latency_ms": 8}],
            "evaluation": {"metric": "task_accuracy", "accuracy_schema_version": 2,
                           "accuracy_score": 1.0, "evaluation_valid": True, "reference_status": "SUCCESS",
                           "accuracy_scoring_method": "word_f1" if task == "TEXT" else "exact_agreement",
                           **({"accuracy_basis": "validated_f1", "included_in_validated_accuracy": True,
                               "validated_accuracy_score": 1.0} if task == "TEXT" else {}),
                           "quality_profile_eligible": True,
                           "agreement": 1, "reference_models": [DEEPSEEK_MODEL]}}],
    }


class CategoryRoutingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for category, question, memory in (("text", "Read text", 100),
                                            ("attribute_vlm", "What color is the cloth?", 300)):
            path = self.root / "categories" / category / "model_profiles.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(history(category, question, memory)))

    def context(self, directory=None):
        with patch("toolbar.model_profiles.refresh_profiles", return_value=MODELS):
            return create_routing_context(profile_dir=directory or self.root, network_available=False)

    def route(self, task, question, context=None, device=None):
        with patch("toolbar.device_profiles.collect_device_profile", return_value=copy.deepcopy(device or DEVICE)), \
                patch("toolbar.profiler.save_stage_profile"), patch("toolbar.router.save_stage_profile"):
            return plan_routes({"tasks": [task]}, question, context or self.context(), None)

    def test_new_questions_select_matching_category(self):
        for task, question, category, memory in (
            ({"task_type": "ocr", "target": "image", "attribute": "text"},
             "Read all visible words", "text", 100),
            ({"task_type": "attribute", "target": "cloth", "attribute": "color"},
             "Which color is this cloth?", "attribute_vlm", 300),
        ):
            with self.subTest(category=category):
                decisions, selection, model, _, _ = self.route(task, question)
                self.assertEqual(model, MODEL)
                self.assertEqual(decisions[0]["route"], "FULL_IMAGE")
                self.assertEqual(selection["calibration"]["category"], category)
                self.assertEqual(selection["selected_candidate"]["estimated_memory_bytes"], memory)

    def test_root_categories_and_direct_category_paths(self):
        for directory in (self.root, self.root / "categories", self.root / "categories/text"):
            with self.subTest(directory=directory):
                legacy, categories = load_calibration_profiles(directory)
                self.assertEqual(legacy, {"routes": [], "memory": []})
                self.assertEqual(len(categories["text"]["routes"]), 1)
                self.assertEqual(len(categories["text"]["memory"]), 1)

    def test_category_memory_uses_maximum_and_still_filters_device_model_and_state(self):
        _, categories = load_calibration_profiles(self.root)
        profile = categories["text"]
        sample = profile["memory"][0]
        profile["memory"].append({**sample, "benchmark_question": "Another OCR question",
                                  "observed_additional_memory_bytes": {"max": 250, "count": 3}})
        for changed in ({"device_id": "other"}, {"model_id": "other"},
                        {"model_state": "warm"}, {"inference_backend": "ncnn"}):
            profile["memory"].append({**sample, **changed,
                                      "observed_additional_memory_bytes": {"max": 999, "count": 3}})
        model = {"model_id": MODEL, "inference_backend": "ollama"}
        self.assertEqual(estimate_memory(model, "jetson", "Unseen question", profile, "cold"), 250)

    def test_legacy_history_keeps_exact_question_lookup(self):
        direct = self.root / "legacy"
        direct.mkdir()
        data = history("text", "Read text")
        del data["category"]
        (direct / "model_profiles.json").write_text(json.dumps(data))
        legacy, categories = load_calibration_profiles(direct)
        self.assertEqual(categories, {})
        model = {"model_id": MODEL, "inference_backend": "ollama"}
        self.assertEqual(estimate_memory(model, "jetson", "Read text", legacy, "cold"), 100)
        self.assertIsNone(estimate_memory(model, "jetson", "New question", legacy, "cold"))

    def test_missing_category_cannot_borrow_from_other_category(self):
        (self.root / "categories/text/model_profiles.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "NO_FEASIBLE_ROUTE"):
            self.route({"task_type": "ocr", "target": "image"}, "Read text")

    def test_crop_route_cannot_use_full_image_attribute_history(self):
        with self.assertRaisesRegex(RuntimeError, "NO_FEASIBLE_ROUTE"):
            self.route({"task_type": "attribute", "target": "car", "attribute": "color"},
                       "What color is the car?")

    def test_device_and_memory_constraints_are_still_enforced(self):
        for device in ({**DEVICE, "device_id": "another-device"},
                       {**DEVICE, "constraints": {"memory_budget_bytes": 50}}):
            with self.subTest(device=device), self.assertRaisesRegex(RuntimeError, "NO_FEASIBLE_ROUTE"):
                self.route({"task_type": "ocr", "target": "image"}, "Read words", device=device)

    def test_snapshot_loading_does_not_modify_calibration(self):
        before = {path: path.read_bytes() for path in self.root.rglob("*.json")}
        self.context()
        self.assertEqual({path: path.read_bytes() for path in self.root.rglob("*.json")}, before)

    def test_main_defaults_to_category_root_and_keeps_output_separate(self):
        with patch.dict(vars(config)), patch.object(config, "ROOT", self.root), \
                patch.object(main, "OUTPUT_DIR", self.root / "results"), \
                patch("baseline.find_images", return_value=[self.root / "one.jpg"]), \
                patch("pipeline.create_routing_context", return_value={"model_profiles": MODELS}) as create, \
                patch("pipeline.run_batch") as run, patch("toolbar.payload_totals.update_results", return_value=[]), \
                patch("toolbar.payload_totals.payload_run_totals", return_value={}), \
                contextlib.redirect_stdout(io.StringIO()):
            main.main(["--strategy", "device-aware", "--mode", "normal", "--question", "Read words"])
            self.assertEqual(create.call_args.kwargs["profile_dir"], self.root / "outputs/jetson_calibration")
            self.assertEqual(config.OUTPUT_DIR, config.PIPELINE_OUTPUT_DIR)
            self.assertEqual(run.call_args.kwargs["question"], "Read words")


if __name__ == "__main__":
    unittest.main()
