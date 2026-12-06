"""Validated OCR decisions stay separate from report F1 and scoring coverage."""

import copy
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jetson_validate as validation
from jetson_validate import checked_history
from pipeline_utils.routing import DEEPSEEK_MODEL as REFERENCE, load_calibration_profiles
from test.test_category_routing import DEVICE, MODEL, MODELS
from test.test_unified_accuracy import pair, recorded
from toolbar.accuracy import evaluate_accuracy_record
from toolbar.calibration_quality import atomic_json, coverage_report, rescore_records
from toolbar.device_router import estimate_accuracy
from toolbar.model_selection import select_model
from toolbar.performance_profiles import performance_evaluation
from toolbar.performance_summary import build_performance_profiles
from toolbar.validated_accuracy import validation_details, summarize_validated_accuracy


def ocr_pair(state="REGION_SUPPORTED_TEXT", prediction="apple", reference="apple", index=0):
    run, baseline = pair(prediction=prediction, reference=reference)
    run.update(run_id=f"run-{index}", image=f"{index}.jpg")
    baseline.update(image=run["image"])
    baseline["runtime_metrics"][0]["model"] = REFERENCE
    task = run["task_results"][0]
    if state == "NOT_APPLIED":
        task.pop("ocr_validation_applied")
        task.pop("ocr_metadata")
    else:
        eligible = state in {"REGION_SUPPORTED_TEXT", "NO_READABLE_TEXT"}
        task["ocr_metadata"].update(status=state, accuracy_eligible=eligible,
                                    manual_review_required=not eligible)
    return run, baseline


def history_for(pairs, model=MODEL):
    data = recorded(pairs[0][0])
    data["pipeline_runs"] = []
    resource = data["stage_profiles"][0]
    data["stage_profiles"] = [{**resource, "model": model, "benchmark_id": str(i)} for i in range(3)]
    for run, baseline in pairs:
        row = recorded(run)["pipeline_runs"][0]
        row["evaluation"] = performance_evaluation(run, baseline)
        row["stages"][0]["model"] = model
        data["pipeline_runs"].append(row)
    return data


class OcrDecisionAccuracyTests(unittest.TestCase):
    def test_exact_existing_inclusion_rule_including_zero_and_no_text(self):
        cases = [
            ("REGION_SUPPORTED_TEXT", "apple", "apple", 1.0),
            ("REGION_SUPPORTED_TEXT", "apple", "pear", 0.0),
            ("NO_READABLE_TEXT", "No readable text.", "No readable text.", 1.0),
            ("NO_READABLE_TEXT", "No readable text.", "apple", 0.0),
            ("UNVERIFIED_TEXT", "apple", "apple", None),
            ("OCR_RECOGNITION_FAILED", "apple", "apple", None),
            ("NOT_APPLIED", "apple", "apple", None),
        ]
        for state, prediction, reference, expected in cases:
            with self.subTest(state=state, prediction=prediction, reference=reference):
                run, baseline = ocr_pair(state, prediction, reference)
                primary = evaluate_accuracy_record(run, baseline)
                details = validation_details(run, primary)
                evaluation = performance_evaluation(run, baseline)
                for key, value in details.items():
                    self.assertEqual(evaluation[key], value)
                self.assertEqual(evaluation["accuracy_score"], primary["accuracy_score"])
                self.assertEqual(evaluation["validated_accuracy_score"], expected)
                self.assertEqual(evaluation["included_in_validated_accuracy"], expected is not None)

    def test_manual_review_missing_metadata_and_top_level_metadata_match_report(self):
        for mutation in ("manual", "missing", "top_level"):
            run, baseline = ocr_pair()
            task = run["task_results"][0]
            if mutation == "manual":
                task["ocr_metadata"]["manual_review_required"] = True
            elif mutation == "missing":
                task.pop("ocr_metadata")
            else:
                run["ocr_metadata"] = task.pop("ocr_metadata")
            primary = evaluate_accuracy_record(run, baseline)
            expected = validation_details(run, primary)["included_in_validated_accuracy"]
            self.assertEqual(performance_evaluation(run, baseline)["included_in_validated_accuracy"], expected)

    def test_decision_mean_matches_validated_report_and_main_profile_loading(self):
        pairs = [ocr_pair("REGION_SUPPORTED_TEXT", "apple", "pear", 0),
                 ocr_pair("NO_READABLE_TEXT", "No readable text.", "No readable text.", 1),
                 ocr_pair("UNVERIFIED_TEXT", index=2), ocr_pair("OCR_RECOGNITION_FAILED", index=3),
                 ocr_pair("NOT_APPLIED", index=4)]
        data = history_for(pairs)
        rows = []
        for run, baseline in pairs:
            score = evaluate_accuracy_record(run, baseline)
            rows.append({**score, **validation_details(run, score)})
        report = summarize_validated_accuracy(rows)
        self.assertEqual(report["overall_ocr"]["accuracy_percent"], 80.0)
        self.assertEqual(report["accuracy_percent"], 50.0)
        with TemporaryDirectory() as directory:
            root = Path(directory) / "categories/text"
            root.mkdir(parents=True)
            (root / "model_profiles.json").write_text(json.dumps(data))
            route = load_calibration_profiles(directory)[1]["text"]["routes"][0]
        self.assertEqual(estimate_accuracy(route, REFERENCE, "word_f1"), (0.5, 2))
        self.assertEqual(route["evaluation_coverage"][0]["valid"], 5)
        self.assertEqual(route["end_to_end_latency_ms"]["count"], 5)
        self.assertEqual(route["run_count"], 5)

    def test_95_percent_scoring_coverage_does_not_require_95_percent_dual_validation(self):
        pairs = [ocr_pair("REGION_SUPPORTED_TEXT" if i == 0 else "UNVERIFIED_TEXT",
                          "apple", "pear", i) for i in range(20)]
        pairs[-1][1]["status"] = "FAILED"
        data = history_for(pairs)
        coverage = coverage_report(data["pipeline_runs"], REFERENCE, "word_f1")
        self.assertEqual(coverage["coverage"], 0.95)
        profiles = checked_history(data, "jetson", REFERENCE, [MODEL], question="Read text")
        self.assertEqual(estimate_accuracy(profiles["routes"][0], REFERENCE, "word_f1"), (0.0, 1))
        pairs[-2][1]["status"] = "FAILED"
        with self.assertRaisesRegex(RuntimeError, "18/20.*95"):
            checked_history(history_for(pairs), "jetson", REFERENCE, [MODEL], question="Read text")
        pairs[0][0]["task_results"][0]["ocr_metadata"].update(accuracy_eligible=False)
        with self.assertRaisesRegex(RuntimeError, "Missing compatible task accuracy"):
            checked_history(history_for(pairs), "jetson", REFERENCE, [MODEL], question="Read text")

    def test_ranking_and_constraint_ignore_higher_primary_f1(self):
        # A has primary mean .9 and validated 0; B has primary .05 and validated .5.
        a = [ocr_pair("REGION_SUPPORTED_TEXT" if i == 0 else "UNVERIFIED_TEXT",
                      "apple", "pear" if i == 0 else "apple", i) for i in range(10)]
        b = [ocr_pair("REGION_SUPPORTED_TEXT" if i == 0 else "UNVERIFIED_TEXT",
                      "apple pear", "apple plum" if i == 0 else "banana", i + 10) for i in range(10)]
        alternate = "qwen3-vl:4b-instruct"
        data, other = history_for(a), history_for(b, alternate)
        data["pipeline_runs"].extend(other["pipeline_runs"])
        data["stage_profiles"].extend(other["stage_profiles"])
        profiles = build_performance_profiles(data)
        models = {**MODELS, alternate: {**MODELS[MODEL], "model_id": alternate}}
        for minimum in (None, 0.25):
            device = copy.deepcopy(DEVICE)
            device["constraints"]["minimum_agreement"] = minimum
            choice = select_model({"task_type": "TEXT", "route": "FULL_IMAGE"}, models, device,
                                  profiles, "Read text", reference_model=REFERENCE)
            self.assertEqual(choice["selected_candidate"]["models"][0]["model_id"], alternate)
            self.assertEqual(choice["selected_candidate"]["estimated_accuracy"], 0.5)
            if minimum is not None:
                self.assertIn("Minimum accuracy not satisfied", choice["rejected_candidates"][0]["rejection_reasons"])

    def test_no_primary_or_legacy_summary_fallback(self):
        for state in ("UNVERIFIED_TEXT", "OCR_RECOGNITION_FAILED", "NOT_APPLIED", "legacy"):
            data = history_for([ocr_pair(state if state != "legacy" else "REGION_SUPPORTED_TEXT")])
            if state == "legacy":
                evaluation = data["pipeline_runs"][0]["evaluation"]
                for key in ("accuracy_basis", "included_in_validated_accuracy", "validated_accuracy_score"):
                    evaluation.pop(key)
            profiles = build_performance_profiles(data)
            self.assertEqual(estimate_accuracy(profiles["routes"][0], REFERENCE, "word_f1"), (None, 0))
            choice = select_model({"task_type": "TEXT", "route": "FULL_IMAGE"}, MODELS, DEVICE,
                                  profiles, "Read text", reference_model=REFERENCE)
            self.assertEqual(choice["selection_status"], "NO_FEASIBLE_ROUTE")
        # Serialized primary summaries from before this change are also rejected.
        old = {"accuracy": [{"reference_models": [REFERENCE], "accuracy_schema_version": 2,
                             "accuracy_scoring_method": "word_f1", "mean": 1.0, "count": 128}]}
        self.assertEqual(estimate_accuracy(old, REFERENCE, "word_f1"), (None, 0))

    def test_offline_rescore_recovers_validation_without_inference(self):
        pairs = [ocr_pair(index=0), ocr_pair("UNVERIFIED_TEXT", index=1)]
        data = history_for(pairs)
        for row in data["pipeline_runs"]:
            for key in ("accuracy_basis", "included_in_validated_accuracy", "validated_accuracy_score"):
                row["evaluation"].pop(key)
        original = copy.deepcopy(data)
        results, baselines = zip(*pairs)
        rescore_records(data, results, baselines, REFERENCE, "word_f1", invalid_only=True)
        for before, after in zip(original["pipeline_runs"], data["pipeline_runs"]):
            self.assertEqual({k: v for k, v in before.items() if k != "evaluation"},
                             {k: v for k, v in after.items() if k != "evaluation"})
        self.assertEqual(data["pipeline_runs"][1]["evaluation"]["accuracy_score"], 1)
        self.assertIsNone(data["pipeline_runs"][1]["evaluation"]["validated_accuracy_score"])
        route = build_performance_profiles(data)["routes"][0]
        self.assertEqual(estimate_accuracy(route, REFERENCE, "word_f1"), (1.0, 1))

    def test_publish_existing_ocr_uses_validated_subset_and_keeps_95_percent_scoring_gate(self):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), \
                patch.object(validation, "run_worker", side_effect=AssertionError("No local inference")), \
                patch.object(validation, "preflight", side_effect=AssertionError("Offline publish")), \
                patch("baseline.ask_deepseek", side_effect=AssertionError("No cloud requests")):
            root = Path(directory)
            question_dir = validation.question_profile_dir(root / "categories/text", "Read text")
            session = question_dir / "sessions/calibrate"
            history = {"accuracy_schema_version": 2, "models": {}, "stage_profiles": [], "pipeline_runs": []}
            for model in validation.MODELS:
                pairs = [ocr_pair("REGION_SUPPORTED_TEXT" if i == 0 else "UNVERIFIED_TEXT",
                                  "apple", "pear" if i == 0 else "apple", i) for i in range(20)]
                pairs[-1][1]["status"] = "FAILED"
                for run, _ in pairs:
                    run.update(run_id=f"{model}-{run['image']}", payload_metrics={"network_payload_bytes": 0},
                               runtime_metrics=[{"stage": "smolvlm_inference", "model": model}])
                data = history_for(pairs, model)
                for resource in data["stage_profiles"]:
                    resource["peak_additional_system_memory_bytes"] = 100
                for row in data["pipeline_runs"]:
                    for key in ("accuracy_basis", "included_in_validated_accuracy", "validated_accuracy_score"):
                        row["evaluation"].pop(key)
                history["stage_profiles"].extend(data["stage_profiles"])
                history["pipeline_runs"].extend(data["pipeline_runs"])
                batch = session / f"{model.split(':')[1]}_benchmark"
                atomic_json(batch / "results.json", [p[0] for p in pairs])
                atomic_json(batch / "baseline_results.json", [p[1] for p in pairs])
            atomic_json(question_dir / "model_profiles.json", history)
            atomic_json(question_dir / "calibration_manifest.json", {
                "status": "FAILED", "category": "text", "task_type": "TEXT", "question": "Read text",
                "accuracy_schema_version": 2, "calibration_session": str(session),
                "environment": {"device": {"device_id": "jetson"}, "reference_model": REFERENCE, "settings": {}},
                "datasets": {"calibration": [{"path": str(root / f"images/{i}.jpg")} for i in range(20)]}})
            self.assertEqual(validation.main(["--stage", "publish", "--category", "text",
                                              "--profile-dir", str(root)]), 0)
            routes = load_calibration_profiles(root)[1]["text"]["routes"]
            self.assertEqual(len(routes), len(validation.MODELS))
            for route in routes:
                self.assertEqual(estimate_accuracy(route, REFERENCE, "word_f1"), (0.0, 1))
                self.assertEqual(route["evaluation_coverage"][0]["coverage"], 0.95)
                self.assertEqual(route["end_to_end_latency_ms"]["count"], 20)
            published = json.loads((root / "categories/text/model_profiles.json").read_text())
            self.assertEqual(published["accuracy_schema_version"], 2)
            self.assertEqual(len(published["pipeline_runs"]), len(validation.MODELS) * 20)
            self.assertEqual(published["calibration_status"], "COMPLETE")


if __name__ == "__main__":
    unittest.main()
