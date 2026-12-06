"""Report scores and decision accuracy survive calibration and routing."""

import contextlib
import copy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from migrate_accuracy import apply_changes, plan_migration
from test.test_category_routing import DEVICE, MODEL, MODELS, history
from toolbar.accuracy import evaluate_accuracy_record, evaluate_answer, run_accuracy
from toolbar.device_router import estimate_accuracy
from toolbar.model_selection import select_model
from toolbar.performance_profiles import associate_performance_results, performance_evaluation
from toolbar.performance_summary import build_performance_profiles
from pipeline_utils.routing import DEEPSEEK_MODEL
from jetson_validate import checked_history


def pair(task="TEXT", prediction="Apple Banana Pear", reference="Apple Banana Orange"):
    semantic = {"TEXT": "ocr", "LIST": "listing", "ATTRIBUTE": "attribute",
                "COUNT": "counting", "EXISTENCE": "existence", "COMPLEX": "complex"}[task]
    question = {"TEXT": "Read text", "LIST": "What objects are in the image?",
                "ATTRIBUTE": "What color is the car?", "COUNT": "How many cars?",
                "EXISTENCE": "Is there a car?", "COMPLEX": "What will happen?"}[task]
    run = {"run_id": "run-1", "device_id": "jetson", "image": "one.jpg", "question": question,
           "status": "SUCCESS", "task_type": task, "route": "FULL_IMAGE", "answer": prediction,
           "task_plan": {"tasks": [{"attribute": "color"}]},
           "task_results": [{"semantic_type": semantic, "answer": prediction, "route": "FULL_IMAGE"}]}
    if task == "TEXT":
        run["task_results"][0].update(ocr_validation_applied=True, ocr_metadata={
            "accuracy_eligible": True, "manual_review_required": False, "status": "REGION_SUPPORTED_TEXT"})
    baseline = {"image": run["image"], "question": question, "status": "SUCCESS", "answer": reference,
                "runtime_metrics": [{"stage": "deepseek_cloud_inference", "model": DEEPSEEK_MODEL}]}
    return run, baseline


def recorded(run):
    data = history("text", run["question"])
    row = data["pipeline_runs"][0]
    row.update({k: run[k] for k in ("run_id", "device_id", "image", "question", "status", "task_type", "route")})
    row["task_types"] = [run["task_type"]]
    row["evaluation"] = {"metric": "cloud_agreement", "agreement": 1,
                         "quality_profile_eligible": True, "reference_models": [DEEPSEEK_MODEL]}
    return data


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


class UnifiedAccuracyTests(unittest.TestCase):
    def test_partial_scores_flow_from_report_through_association_summary_and_router(self):
        for task, prediction, reference, expected, method in (
                ("TEXT", "Apple Banana Pear", "Apple Banana Orange", 2 / 3, "word_f1"),
                ("LIST", "person, car, cat", "person, car, dog", 0.5, "jaccard")):
            with self.subTest(task=task), TemporaryDirectory() as directory:
                root = Path(directory)
                run, baseline = pair(task, prediction, reference)
                data = recorded(run)
                write(root / "results.json", [run])
                write(root / "baseline_results.json", [baseline])
                with contextlib.redirect_stdout(io.StringIO()):
                    _, rows = run_accuracy(root)
                with patch("toolbar.performance_profiles.update_model_profiles", side_effect=lambda fn: fn(data)):
                    stats = associate_performance_results(root)
                self.assertEqual(stats["quality_evaluated"], 1)
                self.assertAlmostEqual(rows[0]["accuracy_score"], expected)
                evaluation = data["pipeline_runs"][0]["evaluation"]
                self.assertAlmostEqual(evaluation["accuracy_score"], expected)
                self.assertEqual(evaluation["accuracy_scoring_method"], method)
                profiles = build_performance_profiles(data)
                self.assertEqual(estimate_accuracy(profiles["routes"][0], DEEPSEEK_MODEL, method), (expected, 1))
                models = copy.deepcopy(MODELS)
                models[MODEL]["supported_task_types"].append("LIST")
                choice = select_model({"task_type": task, "route": "FULL_IMAGE"}, models, DEVICE,
                                      profiles, run["question"], reference_model=DEEPSEEK_MODEL)
                self.assertEqual(choice["selection_status"], "SELECTED")
                self.assertAlmostEqual(choice["selected_candidate"]["estimated_accuracy"], expected)

    def test_continuous_mean_valid_zero_and_invalid_samples(self):
        run, baseline = pair()
        data = recorded(run)
        template = data["pipeline_runs"][0]
        data["pipeline_runs"] = []
        for value in (0.6, 0.8, 1.0):
            row = copy.deepcopy(template)
            row["evaluation"] = {**performance_evaluation(run, baseline), "accuracy_score": value,
                                 "validated_accuracy_score": value}
            row["run_id"] = str(len(data["pipeline_runs"]))
            data["pipeline_runs"].append(row)
        route = build_performance_profiles(data)["routes"][0]
        self.assertAlmostEqual(estimate_accuracy(route, DEEPSEEK_MODEL, "word_f1")[0], 0.8)
        for value in (0, None, True, float("nan"), -0.1, 1.1):
            row = copy.deepcopy(template)
            row["evaluation"] = {**performance_evaluation(run, baseline), "accuracy_score": value,
                                 "validated_accuracy_score": value}
            row["run_id"] = str(len(data["pipeline_runs"]))
            data["pipeline_runs"].append(row)
        route = build_performance_profiles(data)["routes"][0]
        mean, count = estimate_accuracy(route, DEEPSEEK_MODEL, "word_f1")
        self.assertAlmostEqual(mean, 0.6)
        self.assertEqual(count, 4)

    def test_methods_and_reference_models_are_not_mixed(self):
        run, baseline = pair()
        data = recorded(run)
        template = data["pipeline_runs"][0]
        template["evaluation"] = performance_evaluation(run, baseline)
        for update in ({"accuracy_scoring_method": "jaccard", "accuracy_score": 0},
                       {"reference_models": ["another-reference"], "accuracy_score": 0}):
            row = copy.deepcopy(template)
            row["evaluation"].update(update)
            row["run_id"] = str(len(data["pipeline_runs"]))
            data["pipeline_runs"].append(row)
        route = build_performance_profiles(data)["routes"][0]
        self.assertEqual(len(route["accuracy"]), 3)
        self.assertEqual(estimate_accuracy(route, DEEPSEEK_MODEL, "word_f1"), (2 / 3, 1))

    def test_exact_task_behavior_is_preserved(self):
        for task, prediction, reference in (("ATTRIBUTE", "red", "blue"), ("ATTRIBUTE", "red", "red"),
                                            ("COUNT", "2", "3"), ("COUNT", "2", "two"),
                                            ("EXISTENCE", "yes", "no"), ("EXISTENCE", "yes", "yes")):
            with self.subTest(task=task, prediction=prediction, reference=reference):
                run, baseline = pair(task, prediction, reference)
                score = performance_evaluation(run, baseline)
                self.assertEqual(score["accuracy_score"], evaluate_answer(run, baseline)[0])
                self.assertEqual(score["accuracy_scoring_method"], "exact_agreement")
                self.assertTrue(score["evaluation_valid"])

    def test_failed_missing_and_unparseable_references_are_not_zero(self):
        run, baseline = pair()
        for reference in (None, {**baseline, "status": "FAILED"}):
            result = performance_evaluation(run, reference)
            self.assertIsNone(result["accuracy_score"])
            self.assertFalse(result["quality_profile_eligible"])
            self.assertTrue(result["accuracy_recalculation_required"])
        run, baseline = pair("COUNT", "unknown", "two")
        self.assertFalse(performance_evaluation(run, baseline)["evaluation_valid"])
        run, baseline = pair("LIST", "person", "car")
        result = performance_evaluation(run, baseline)
        self.assertEqual(result["accuracy_score"], 0)
        self.assertTrue(result["evaluation_valid"])

    def test_complex_automatic_agreement_is_excluded_from_quality(self):
        run, baseline = pair("COMPLEX", "maybe", "another answer")
        run["route"] = run["task_results"][0]["route"] = "CLOUD_ANSWER"
        self.assertEqual(evaluate_accuracy_record(run, baseline)["accuracy_score"], 1)
        score = performance_evaluation(run, baseline)
        self.assertTrue(score["automatic_agreement"])
        self.assertFalse(score["quality_profile_eligible"])

    def test_jetson_accepts_zero_and_fractional_accuracy_but_rejects_legacy(self):
        run, baseline = pair()
        data = recorded(run)
        resource = data["stage_profiles"][0]
        data["stage_profiles"] = [{**resource, "benchmark_id": str(i)} for i in range(3)]
        for value in (0, 2 / 3):
            data["pipeline_runs"][0]["evaluation"] = {**performance_evaluation(run, baseline), "accuracy_score": value,
                                                     "validated_accuracy_score": value}
            profiles = checked_history(data, "jetson", DEEPSEEK_MODEL, models=[MODEL], question=run["question"])
            self.assertEqual(estimate_accuracy(profiles["routes"][0], DEEPSEEK_MODEL, "word_f1"), (value, 1))
        data["pipeline_runs"][0]["evaluation"] = recorded(run)["pipeline_runs"][0]["evaluation"]
        with self.assertRaisesRegex(RuntimeError, "Missing compatible task accuracy"):
            checked_history(data, "jetson", DEEPSEEK_MODEL, models=[MODEL], question=run["question"])

    def test_legacy_binary_cannot_be_used_as_primary_accuracy(self):
        for task, method in (("TEXT", "word_f1"), ("LIST", "jaccard")):
            run, _ = pair(task)
            profiles = build_performance_profiles(recorded(run))
            route = profiles["routes"][0]
            self.assertEqual(estimate_accuracy(route, DEEPSEEK_MODEL, method), (None, 0))
            self.assertEqual(route["accuracy_recalculation_required_count"], 1)
            models = copy.deepcopy(MODELS)
            models[MODEL]["supported_task_types"].append("LIST")
            result = select_model({"task_type": task, "route": "FULL_IMAGE"}, models, DEVICE,
                                  profiles, run["question"], reference_model=DEEPSEEK_MODEL)
            self.assertEqual(result["selection_status"], "NO_FEASIBLE_ROUTE")
            self.assertTrue(any("Historical accuracy unavailable" in r
                                for r in result["pending_candidates"][0]["unknown_reasons"]))

    def test_ranking_and_minimum_constraint_use_decision_accuracy(self):
        run, baseline = pair()
        data = recorded(run)
        data["pipeline_runs"][0]["evaluation"] = performance_evaluation(run, baseline)
        profiles = build_performance_profiles(data)
        alternate = "qwen3-vl:4b-instruct"
        models = copy.deepcopy(MODELS)
        models[alternate] = {**models[MODEL], "model_id": alternate}
        route = profiles["routes"][0]
        route["accuracy"][0]["mean"] = 0.6
        route["cloud_agreement"][0]["rate"] = 1
        other = copy.deepcopy(route)
        other["models"][0]["model_id"] = alternate
        other["accuracy"][0]["mean"] = 0.8
        other["cloud_agreement"][0]["rate"] = 0
        other["end_to_end_latency_ms"]["p95"] = 20
        profiles["routes"].append(other)
        profiles["memory"].append({**profiles["memory"][0], "model_id": alternate})
        for device_id in ("jetson", "raspberry-pi", "pc"):
            with self.subTest(device=device_id):
                device = copy.deepcopy(DEVICE)
                device["device_id"] = device_id
                for profile in profiles["routes"] + profiles["memory"]:
                    profile["device_id"] = device_id
                # Keep shared memory verified; discrete PC VRAM is outside this change.
                device["constraints"]["minimum_agreement"] = 0.7
                selected = select_model({"task_type": "TEXT", "route": "FULL_IMAGE"}, models, device,
                                        profiles, run["question"], reference_model=DEEPSEEK_MODEL)
                self.assertEqual(selected["selected_candidate"]["models"][0]["model_id"], alternate)
                self.assertIn("Minimum accuracy not satisfied", selected["rejected_candidates"][0]["rejection_reasons"])
                device["constraints"]["minimum_agreement"] = None
                selected = select_model({"task_type": "TEXT", "route": "FULL_IMAGE"}, models, device,
                                        profiles, run["question"], reference_model=DEEPSEEK_MODEL)
                self.assertEqual(selected["selected_candidate"]["models"][0]["model_id"], alternate)


class AccuracyMigrationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run, self.baseline = pair()
        self.data = recorded(self.run)
        self.manifest = {"status": "IN_PROGRESS", "question": self.run["question"]}
        self.source = self.root / "categories/text/question"
        write(self.source / "model_profiles.json", self.data)
        write(self.source / "calibration_manifest.json", self.manifest)
        write(self.source / "sessions/calibrate/results.json", [self.run])
        write(self.source / "sessions/calibrate/baseline_results.json", [self.baseline])
        write(self.source / "sessions/calibrate/performance_profiles.json", build_performance_profiles(self.data))
        self.aggregate = self.source.parent / "model_profiles.json"
        write(self.aggregate, {**self.data, "question_calibrations": {
            "question": {"manifest": self.manifest, "history": self.data}}})

    def test_migration_is_backed_up_idempotent_and_preserves_measurements(self):
        originals = {p: p.read_bytes() for p in self.root.rglob("*.json")}
        changes, report = plan_migration(self.root)
        self.assertGreater(len(changes), 0)
        self.assertEqual({p: p.read_bytes() for p in originals}, originals)
        backup = apply_changes(self.root, changes, report)
        for p, (before, _) in changes.items():
            self.assertEqual((backup / p.relative_to(self.root)).read_bytes(), before)
        for p in (self.source / "model_profiles.json", self.aggregate):
            updated = json.loads(p.read_text())
            self.assertEqual(updated["stage_profiles"], self.data["stage_profiles"])
            old_run = self.data["pipeline_runs"][0]
            new_run = updated["pipeline_runs"][0]
            self.assertEqual({k: v for k, v in old_run.items() if k != "evaluation"},
                             {k: v for k, v in new_run.items() if k != "evaluation"})
            self.assertEqual(new_run["evaluation"]["accuracy_score"], 2 / 3)
            self.assertEqual(new_run["evaluation"]["validated_accuracy_score"], 2 / 3)
            for embedded in updated.get("question_calibrations", {}).values():
                self.assertEqual(embedded["history"]["pipeline_runs"], updated["pipeline_runs"])
        for p in originals:
            if p.name == "performance_profiles.json":
                old, new = json.loads(originals[p]), json.loads(p.read_bytes())
                self.assertEqual(new["routes"][0]["accuracy"][0]["accuracy_basis"], "validated_f1")
                self.assertEqual(new["routes"][0]["evaluation_coverage"][0]["valid"], 1)
                new.pop("accuracy_schema_version")
                for route in old["routes"] + new["routes"]:
                    route.pop("accuracy", None)
                    route.pop("accuracy_recalculation_required_count", None)
                    route.pop("evaluation_coverage", None)
                self.assertEqual(old, new)
        self.assertEqual(json.loads((self.source / "calibration_manifest.json").read_text())["status"], "IN_PROGRESS")
        self.assertEqual(plan_migration(self.root)[0], {})

    def test_missing_ambiguous_and_mismatched_results_cannot_fabricate_scores(self):
        results = self.source / "sessions/calibrate/results.json"
        baseline = results.with_name("baseline_results.json")
        for reason in ("missing", "ambiguous", "mismatch"):
            with self.subTest(reason=reason):
                write(results, [self.run])
                write(baseline, [self.baseline])
                if reason == "missing":
                    baseline.unlink()
                elif reason == "ambiguous":
                    write(baseline, [self.baseline, self.baseline])
                else:
                    write(results, [{**self.run, "device_id": "another-device"}])
                changes, report = plan_migration(self.root)
                data = json.loads(changes[self.source / "model_profiles.json"][1])
                evaluation = data["pipeline_runs"][0]["evaluation"]
                self.assertIsNone(evaluation["accuracy_score"])
                self.assertTrue(data["accuracy_recalculation_required"])
                self.assertFalse(evaluation["quality_profile_eligible"])
                self.assertTrue(any(p.get("unresolved") for p in report["profiles"]))

    def test_concurrent_update_aborts_before_writing(self):
        changes, report = plan_migration(self.root)
        write(self.aggregate, {"another_run": True})
        before = (self.source / "model_profiles.json").read_bytes()
        with self.assertRaisesRegex(RuntimeError, "File changed"):
            apply_changes(self.root, changes, report)
        self.assertEqual((self.source / "model_profiles.json").read_bytes(), before)

    def test_missing_artifacts_directory_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "Artifacts directory"):
            plan_migration(self.root, self.root / "typo")


if __name__ == "__main__":
    unittest.main()
