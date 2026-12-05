"""Acceptance checks must not report failed inference as passing calibration."""

import copy
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from PIL import Image

import jetson_validate as validation


class JetsonValidationTests(unittest.TestCase):
    def setUp(self):
        # These are unit tests, not Jetson integration tests. Mock only config
        # when the repository is absent; real performance aggregation is not mocked here.
        try:
            from toolbar import config
        except ModuleNotFoundError:
            toolbar = ModuleType("toolbar")
            toolbar.config = SimpleNamespace(OLLAMA_HOST="http://localhost:11434")
            patcher = patch.dict(sys.modules, {"toolbar": toolbar})
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_category_history_accumulates_and_replaces(self):
        with TemporaryDirectory() as directory:
            profile = Path(directory) / "attribute_vlm"
            def publish(q, run, device="jetson", status="COMPLETE"):
                source = validation.question_profile_dir(profile, q)
                source.mkdir(parents=True, exist_ok=True)
                validation.write_json(source / "calibration_manifest.json", {
                    "question": q, "status": status, "task_type": "ATTRIBUTE",
                    "environment": {"device": {"device_id": device},
                                    "reference_model": "ref", "settings": {}}})
                validation.write_json(source / "model_profiles.json", {
                    "models": {}, "stage_profiles": [{"question": q}],
                    "pipeline_runs": [{"run_id": run}]})
                return validation.publish_category_history(profile, "attribute_vlm", source)
            target = publish("sky?", "a")
            publish("weather?", "b")
            data = validation.read_json(target)
            self.assertEqual(data["benchmark_questions"], ["sky?", "weather?"])
            self.assertEqual(len(data["stage_profiles"]), 2)
            publish("sky?", "c")
            self.assertEqual({r["run_id"] for r in validation.read_json(target)["pipeline_runs"]}, {"b", "c"})
            before = target.read_bytes()
            for kwargs in ({"device": "other"}, {"status": "IN_PROGRESS"}):
                with self.assertRaises(RuntimeError):
                    publish("new?", "d", **kwargs)
                self.assertEqual(target.read_bytes(), before)

    def test_category_defaults(self):
        for category, question in validation.CATEGORY_QUESTIONS.items():
            args = validation.parse_args(["--category", category])
            self.assertEqual(args.question, question)
        self.assertEqual(validation.parse_args([]).question, validation.QUESTION)

    def test_vlm_group_and_ocr_alias(self):
        self.assertEqual(len(validation.CATEGORY_QUESTIONS), 7)
        self.assertEqual(validation.parse_args(["--category", "ocr"]).category, "text")
        for category in validation.CATEGORY_QUESTIONS:
            self.assertEqual(validation.parse_args(["--category", category, "--question", "custom"]).question, "custom")
        with TemporaryDirectory() as directory, patch.object(validation, "main", return_value=0) as runner, patch.object(validation, "publish_category_history", return_value=Path(directory) / "model_profiles.json"):
            args = validation.parse_args(["--category", "vlm", "--stage", "all", "--profile-dir", directory])
            self.assertEqual(validation.run_categories(args), 0)
            calls = [call.args[0] for call in runner.call_args_list]
            self.assertEqual(len(calls), 2)
            self.assertEqual([c[c.index("--expected-task") + 1] for c in calls], ["ATTRIBUTE", "TEXT"])
            self.assertTrue(all(c[c.index("--stage") + 1] == "all" for c in calls))

    def test_category_route_checks(self):
        for category, routes in validation.CATEGORY_ROUTES.items():
            stage = ("smolvlm_inference" if category in validation.VLM_CATEGORIES else
                     "deepseek_cloud_inference" if category == "cloud" else "yolo_detection")
            record = {"status": "SUCCESS", "route": sorted(routes)[0],
                      "runtime_metrics": [{"stage": stage}],
                      "payload_metrics": {"network_payload_bytes": 0}}
            self.assertEqual(validation.category_result_summary([record], category, 1)["status"], "PASS")
            record["status"] = "FAILED"
            self.assertEqual(validation.category_result_summary([record], category, 1)["status"], "FAILED")

    def result(self):
        model = validation.MODELS[0]
        return {
            "image": "image.png", "status": "SUCCESS", "route": "FULL_IMAGE",
            "task_type": "TEXT", "payload_metrics": {"network_payload_bytes": 0},
            "runtime_metrics": [
                {"stage": "device_router_decision"},
                {"stage": "smolvlm_inference", "model": model}],
            "device_selection": {"selection_status": "SELECTED", "selected_candidate": {
                "status": "ELIGIBLE", "models": [{"model_id": model}]}}
        }

    def test_rejects_failed_images_even_when_command_succeeds(self):
        with self.assertRaises(RuntimeError):
            validation.check_results([{"status": "FAILED"}], 1, model=validation.MODELS[0])

    def test_actual_inference_must_match_selected_model(self):
        record = self.result()
        validation.check_results([record], 1)
        record["runtime_metrics"][1]["model"] = validation.MODELS[1]
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            validation.check_results([record], 1)

    def test_rejects_extra_cloud_call_or_missing_payload(self):
        record = self.result()
        extra = copy.deepcopy(record)
        extra["runtime_metrics"].append({"stage": "deepseek_cloud_inference"})
        with self.assertRaises(RuntimeError):
            validation.check_results([extra], 1)
        record["payload_metrics"] = {}
        with self.assertRaises(RuntimeError):
            validation.check_results([record], 1)

    def test_negative_control_requires_specific_failure(self):
        validation.check_results([{"status": "FAILED", "error_message": "NO_FEASIBLE_ROUTE"}],
                                 1, negative=True)
        with self.assertRaises(RuntimeError):
            validation.check_results([{"status": "FAILED", "error_message": "Connection refused"}],
                                     1, negative=True)

    def test_negative_control_requires_latency_rejection_evidence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.log"
            decision = {"rejected_candidates": [
                {"route": "FULL_IMAGE", "rejection_reasons": ["Latency budget exceeded"]}
                for _ in validation.MODELS]}
            path.write_text("WARNING | DEVICE ROUTING | " + json.dumps(decision) + "\n")
            validation.check_negative_log(path, 1)
            decision["rejected_candidates"][0]["rejection_reasons"] = ["Memory budget exceeded"]
            path.write_text("WARNING | DEVICE ROUTING | " + json.dumps(decision) + "\n")
            with self.assertRaises(RuntimeError):
                validation.check_negative_log(path, 1)

    def test_overlap_is_allowed_and_images_are_not_filtered_out(self):
        with TemporaryDirectory() as directory:
            cal, evaluation = Path(directory) / "cal", Path(directory) / "eval"
            cal.mkdir()
            evaluation.mkdir()
            Image.new("RGB", (4, 4), "red").save(cal / "one.png")
            Image.new("RGB", (4, 4), "red").save(evaluation / "renamed.bmp")
            datasets = validation.check_datasets(cal, evaluation)
            self.assertEqual(len(datasets["calibration"]), 1)
            self.assertEqual(len(datasets["evaluation"]), 1)
            self.assertEqual(datasets["calibration"][0]["pixel_sha256"],
                             datasets["evaluation"][0]["pixel_sha256"])

    def test_calibration_does_not_require_evaluation_images(self):
        with TemporaryDirectory() as directory:
            cal = Path(directory)
            Image.new("RGB", (4, 4), "red").save(cal / "one.png")
            datasets = validation.check_datasets(cal, cal / "missing", stage="calibrate")
            self.assertEqual(set(datasets), {"calibration"})
            self.assertEqual(len(datasets["calibration"]), 1)

    def test_validation_does_not_require_calibration_images(self):
        with TemporaryDirectory() as directory:
            evaluation = Path(directory)
            Image.new("RGB", (4, 4), "red").save(evaluation / "one.png")
            datasets = validation.check_datasets(evaluation / "missing", evaluation, stage="validate")
            self.assertEqual(set(datasets), {"evaluation"})
            self.assertEqual(len(datasets["evaluation"]), 1)

    def test_default_directories_use_existing_image_sets(self):
        args = validation.parse_args([])
        self.assertEqual(args.cal_dir, validation.ROOT / "data/images_test")
        self.assertEqual(args.eval_dir, validation.ROOT / "data/images_test_all")

    def test_empty_image_folder_is_actionable_error(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "Add OCR images"):
                validation.image_inventory(Path(directory))

    def test_cold_measurement_requires_intermediate_samples(self):
        record = {"stage": "smolvlm_resources", "model": validation.MODELS[0],
                  "device_id": "jetson", "question": validation.QUESTION,
                  "model_residency_before": "not_loaded",
                  "system_memory_intermediate_sample_count": 4,
                  "peak_additional_system_memory_bytes": 123}
        validation.check_resource({"stage_profiles": [record]}, validation.MODELS[0], "jetson", 1)
        for field, value in (("model_residency_before", "loaded"),
                             ("system_memory_intermediate_sample_count", 0),
                             ("device_id", "another-device")):
            broken = {**record, field: value}
            with self.assertRaises(RuntimeError):
                validation.check_resource({"stage_profiles": [broken]}, validation.MODELS[0], "jetson", 1)

    def test_missing_calibration_cannot_be_used(self):
        with self.assertRaisesRegex(RuntimeError, "Missing calibration"):
            validation.checked_history({}, "jetson", "reference")

    def test_recalibration_replaces_only_same_question_and_same_stage(self):
        for stage in ("calibrate", "all"):
            with self.subTest(stage=stage), TemporaryDirectory() as directory, \
                    patch.object(validation, "preflight", return_value={"device": {"device_id": "test"}}), \
                    patch.object(validation, "check_datasets", return_value={
                        "calibration": [{"path": "new.png"}]}), \
                    patch.object(validation, "unload_candidates"), \
                    patch.dict("os.environ"):
                root = validation.question_profile_dir(Path(directory), validation.QUESTION)
                root.mkdir(parents=True)
                validation.write_json(root / "model_profiles.json", {
                    "models": {"old": {}}, "stage_profiles": [{"old": True}],
                    "pipeline_runs": [{"old": True}]})
                validation.write_json(root / "calibration_manifest.json", {
                    "question": validation.QUESTION, "old": True})
                old_session = root / "sessions" / stage
                old_session.mkdir(parents=True)
                artifact = old_session / "summary.json"
                artifact.write_text('{"status": "PASS"}')
                stale_result = old_session / "old_results.json"
                stale_result.write_text('[]')
                other = validation.question_profile_dir(Path(directory), "Read the words")
                other.mkdir()
                (other / "model_profiles.json").write_text('{"keep": true}')

                def inspect_reset(job, log):
                    self.assertEqual(validation.read_json(root / "model_profiles.json"), {
                        "models": {}, "stage_profiles": [], "pipeline_runs": []})
                    manifest = validation.read_json(root / "calibration_manifest.json")
                    self.assertEqual(manifest["datasets"]["calibration"][0]["path"], "new.png")
                    self.assertNotIn("old", manifest)
                    self.assertEqual(job["question"], validation.QUESTION)
                    self.assertEqual(Path(job["profile_dir"]), root)
                    self.assertFalse(stale_result.exists())
                    self.assertEqual((other / "model_profiles.json").read_text(), '{"keep": true}')
                    raise RuntimeError("Stop test before real inference")

                with patch.object(validation, "run_worker", side_effect=inspect_reset) as worker:
                    self.assertEqual(validation.main(["--stage", stage, "--profile-dir", directory]), 1)
                    worker.assert_called_once()
                self.assertEqual(validation.read_json(artifact)["status"], "FAILED")
                self.assertEqual(list((root / "sessions").iterdir()), [old_session])

    def test_failed_preflight_preserves_existing_calibration(self):
        for failure in ("preflight", "check_datasets"):
            with self.subTest(failure=failure), TemporaryDirectory() as directory, \
                    patch.object(validation, "preflight", return_value={"device": {"device_id": "test"}}), \
                    patch.object(validation, failure, side_effect=RuntimeError("Preflight failed")), \
                    patch.dict("os.environ"):
                root = validation.question_profile_dir(Path(directory), validation.QUESTION)
                root.mkdir()
                previous = json.dumps({"old": True, "question": validation.QUESTION})
                for name in ("model_profiles.json", "calibration_manifest.json"):
                    (root / name).write_text(previous)
                self.assertEqual(validation.main(["--stage", "calibrate", "--profile-dir", directory]), 1)
                for name in ("model_profiles.json", "calibration_manifest.json"):
                    self.assertEqual((root / name).read_text(), previous)

    def test_check_stage_does_not_launch_workers_or_unload_models(self):
        with TemporaryDirectory() as directory, \
                patch.object(validation, "preflight", return_value={"device": {"device_id": "test"}}), \
                patch.object(validation, "check_datasets", return_value={}), \
                patch.object(validation, "run_worker") as worker, \
                patch.object(validation, "unload_candidates") as unload, \
                patch.dict("os.environ"):
            root = validation.question_profile_dir(Path(directory), validation.QUESTION)
            root.mkdir()
            history = root / "model_profiles.json"
            history.write_text('{"old": true}')
            self.assertEqual(validation.main(["--profile-dir", directory]), 0)
            self.assertEqual(history.read_text(), '{"old": true}')
            worker.assert_not_called()
            unload.assert_not_called()

    def test_question_paths_are_stable_distinct_and_cannot_escape_root(self):
        root = Path('/tmp/calibration-test')
        first = validation.question_profile_dir(root, 'Read text')
        self.assertEqual(first, validation.question_profile_dir(root, ' Read text '))
        for question in ['read text', 'Read text?', 'Read  text', '读取文字', '../../escape']:
            path = validation.question_profile_dir(root, question)
            self.assertNotEqual(first, path)
            self.assertEqual(path.parent, root)

    def test_print_profile_dir_has_no_side_effects(self):
        with TemporaryDirectory() as directory, patch.object(validation, 'preflight') as preflight:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(validation.main(['--question', 'Read the sign', '--profile-dir', directory,
                                                  '--print-profile-dir']), 0)
            self.assertEqual(output.getvalue().strip(),
                             str(validation.question_profile_dir(Path(directory), 'Read the sign')))
            self.assertEqual(list(Path(directory).iterdir()), [])
            preflight.assert_not_called()

    def test_repeated_check_replaces_its_session_without_erasing_other_stages(self):
        with TemporaryDirectory() as directory, \
                patch.object(validation, 'preflight', return_value={'device': {'device_id': 'test'}}), \
                patch.object(validation, 'check_datasets', return_value={}), patch.dict('os.environ'):
            question = 'Read all visible words'
            args = ['--question', question, '--profile-dir', directory]
            self.assertEqual(validation.main(args), 0)
            root = validation.question_profile_dir(Path(directory), question)
            session = root / 'sessions/check'
            (session / 'obsolete.log').write_text('old')
            keep = root / 'sessions/calibrate'
            keep.mkdir()
            (keep / 'benchmark.log').write_text('keep')
            self.assertEqual(validation.main(args), 0)
            self.assertFalse((session / 'obsolete.log').exists())
            self.assertEqual((keep / 'benchmark.log').read_text(), 'keep')
            self.assertEqual(validation.read_json(session / 'summary.json')['question'], question)

    def test_resource_check_uses_custom_question(self):
        question = 'What words are visible?'
        record = {'stage': 'smolvlm_resources', 'model': validation.MODELS[0],
                  'device_id': 'jetson', 'question': question, 'model_residency_before': 'not_loaded',
                  'system_memory_intermediate_sample_count': 3,
                  'peak_additional_system_memory_bytes': 123}
        validation.check_resource({'stage_profiles': [record]}, validation.MODELS[0], 'jetson', 1, question)
        with self.assertRaises(RuntimeError):
            validation.check_resource({'stage_profiles': [record]}, validation.MODELS[0], 'jetson', 1)

    def test_attribute_task_can_use_two_calls_to_same_vlm(self):
        record = self.result()
        record['task_type'] = 'ATTRIBUTE'
        record['task_results'] = [{'vlm_calls': 2}]
        record['runtime_metrics'].append(copy.deepcopy(record['runtime_metrics'][1]))
        self.assertEqual(validation.check_results([record], 1), 'ATTRIBUTE')
        with self.assertRaises(RuntimeError):
            validation.check_results([record], 1, task_type='TEXT')

    def test_custom_question_reaches_calibration_and_validation_workers(self):
        question = 'What text is visible in the image?'
        environment = {'device': {'device_id': 'jetson'}, 'reference_model': 'reference',
                       'settings': {}}
        profiles = {'routes': [{'device_id': 'jetson', 'task_type': 'TEXT',
                               'route': 'FULL_IMAGE', 'end_to_end_latency_ms': {'p95': 100}}]}
        with TemporaryDirectory() as directory, \
                patch.object(validation, 'preflight', return_value=environment), \
                patch.object(validation, 'check_datasets', return_value={
                    'calibration': [{'path': 'one.png'}], 'evaluation': [{'path': 'two.png'}]}), \
                patch.object(validation, 'unload_candidates'), \
                patch.object(validation, 'checked_history', return_value=profiles) as history_check, \
                patch.dict('os.environ'), contextlib.redirect_stdout(io.StringIO()):
            root = validation.question_profile_dir(Path(directory), question)
            profile_path = root / 'model_profiles.json'
            jobs = []

            def worker(job, log):
                jobs.append(job)
                self.assertEqual(job['question'], question)
                self.assertEqual(Path(job['profile_dir']), root)
                history = validation.read_json(profile_path)
                if job['kind'] == 'resource':
                    history['stage_profiles'].append({
                        'stage': 'smolvlm_resources', 'model': job['model'],
                        'device_id': 'jetson', 'question': question,
                        'model_residency_before': 'not_loaded',
                        'system_memory_intermediate_sample_count': 3,
                        'peak_additional_system_memory_bytes': 123})
                    validation.write_json(profile_path, history)
                    return
                output = Path(job['output_dir'])
                output.mkdir(parents=True)
                record = self.result()
                if job['kind'] == 'fixed':
                    record['run_id'] = job['model']
                    record['runtime_metrics'][1]['model'] = job['model']
                    history['pipeline_runs'].append({
                        'run_id': job['model'], 'evaluation': {
                            'quality_profile_eligible': True, 'reference_status': 'SUCCESS',
                            'reference_models': ['reference']}})
                    validation.write_json(profile_path, history)
                elif job['kind'] == 'negative':
                    record = {'status': 'FAILED', 'error_message': 'NO_FEASIBLE_ROUTE'}
                    decision = {'rejected_candidates': [
                        {'route': 'FULL_IMAGE', 'rejection_reasons': ['Latency budget exceeded']}
                        for _ in validation.MODELS]}
                    (output / 'pipeline.log').write_text('DEVICE ROUTING | ' + json.dumps(decision))
                validation.write_json(output / 'results.json', [record])

            with patch.object(validation, 'run_worker', side_effect=worker):
                args = ['--question', question, '--profile-dir', directory]
                self.assertEqual(validation.main(args + ['--stage', 'calibrate']), 0)
                manifest = validation.read_json(root / 'calibration_manifest.json')
                self.assertEqual(manifest['status'], 'COMPLETE')
                self.assertEqual(manifest['question'], question)
                self.assertEqual(manifest['task_type'], 'TEXT')
                before_validation = profile_path.read_bytes()
                self.assertEqual(validation.main(args + ['--stage', 'validate']), 0)
                self.assertEqual(profile_path.read_bytes(), before_validation)
            self.assertEqual([j['kind'] for j in jobs],
                             ['resource', 'resource', 'resource', 'fixed'] * len(validation.MODELS)
                             + ['normal', 'negative'])
            for call in history_check.call_args_list:
                self.assertEqual(call.kwargs['question'], question)
                self.assertEqual(call.kwargs['task_type'], 'TEXT')


if __name__ == "__main__":
    unittest.main()
