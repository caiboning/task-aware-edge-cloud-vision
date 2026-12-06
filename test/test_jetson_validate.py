"""Acceptance checks must not report failed inference as passing calibration."""

import copy
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

import jetson_validate as validation


class JetsonValidationTests(unittest.TestCase):
    def saved_calibration(self, profile, question, count, *, timestamp="2026-12-05T12:00:00Z",
                          status="COMPLETE", device="jetson", invalid=0, missing=False):
        category = "existence"
        source = validation.question_profile_dir(profile, question)
        source.mkdir(parents=True, exist_ok=True)
        images = [f"{i:04d}.jpg" for i in range(count)]
        schema = validation.ACCURACY_SCHEMA_VERSION
        runs = []
        for model in validation.YOLO_MODELS:
            for i, name in enumerate(images):
                if missing and i == count - 1 and model == next(iter(validation.YOLO_MODELS)):
                    continue
                valid = i >= invalid
                runs.append({"run_id": f"{question}:{timestamp}:{model}:{name}",
                             "image": name, "question": question, "device_id": device,
                             "task_type": "EXISTENCE", "route": "DETECTIONS",
                             "requested_route": "DETECTIONS", "status": "SUCCESS",
                             "recorded_at": timestamp, "summary": {"total_latency_ms": 100},
                             "stages": [{"stage": "yolo_detection", "model": model,
                                         "inference_backend": "ncnn"}],
                             "evaluation": {"accuracy_schema_version": schema,
                                            "accuracy_scoring_method": "exact_agreement",
                                            "accuracy_score": 1 if valid else None,
                                            "evaluation_valid": valid,
                                            "quality_profile_eligible": valid,
                                            "reference_status": "SUCCESS",
                                            "reference_models": ["ref"]}})
        validation.write_json(source / "calibration_manifest.json", {
            "question": question, "status": status, "task_type": "EXISTENCE",
            "category": category, "accuracy_schema_version": schema,
            "datasets": {"calibration": [{"path": name} for name in images]},
            "environment": {"device": {"device_id": device},
                            "reference_model": "ref", "settings": {}}})
        validation.write_json(source / "model_profiles.json", {
            "accuracy_schema_version": schema, "models": {},
            "stage_profiles": [{"question": question}], "pipeline_runs": runs})
        return source

    @patch.object(validation, "checked_history")
    @patch.object(validation, "check_resource")
    def test_category_history_prefers_largest_then_coverage(self, resource, history):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            profile = Path(directory) / "existence"
            small = self.saved_calibration(profile, "person?", 2)
            target = validation.publish_category_history(profile, "existence", small)
            original = target.read_bytes()
            big = self.saved_calibration(profile, "car?", 4)
            validation.publish_category_history(profile, "existence", big)
            data = validation.read_json(target)
            self.assertEqual(data["benchmark_questions"], ["car?"])
            self.assertEqual(data["calibration_image_count"], 4)
            self.assertEqual(len(data["pipeline_runs"]), 4 * len(validation.YOLO_MODELS))
            self.assertTrue(any(p.read_bytes() == original for p in
                                (profile / "category_profile_backups").glob("*.json")))
            # A smaller rerun of the same question must not overwrite the large snapshot.
            self.saved_calibration(profile, "car?", 1, timestamp="2026-12-05T13:00:00Z")
            validation.publish_category_history(profile, "existence", big)
            self.assertEqual(validation.read_json(target)["calibration_image_count"], 4)
            newer = self.saved_calibration(profile, "dog?", 4, timestamp="2026-12-05T14:00:00Z")
            validation.publish_category_history(profile, "existence", newer)
            self.assertEqual(validation.read_json(target)["benchmark_questions"], ["car?"])
            self.assertTrue((small / "model_profiles.json").exists())

    @patch.object(validation, "checked_history")
    @patch.object(validation, "check_resource")
    def test_same_size_replaces_only_for_strictly_higher_coverage(self, resource, history):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            profile = Path(directory) / "existence"
            source = self.saved_calibration(profile, "person?", 20, invalid=1)
            target = validation.publish_category_history(profile, "existence", source)
            old = target.read_bytes()
            for invalid, timestamp in ((2, "2026-12-05T13:00:00Z"),
                                       (1, "2026-12-05T14:00:00Z")):
                # Includes a newer rerun of the same question.
                self.saved_calibration(profile, "person?", 20, invalid=invalid, timestamp=timestamp)
                validation.publish_category_history(profile, "existence", source)
                self.assertEqual(target.read_bytes(), old)
            better = self.saved_calibration(profile, "dog?", 20, invalid=0,
                                            timestamp="2026-12-05T15:00:00Z")
            validation.publish_category_history(profile, "existence", better)
            self.assertEqual(validation.read_json(target)["benchmark_questions"], ["dog?"])
            improved = target.read_bytes()
            smaller = self.saved_calibration(profile, "cat?", 19)
            validation.publish_category_history(profile, "existence", smaller)
            self.assertEqual(target.read_bytes(), improved)
            larger = self.saved_calibration(profile, "car?", 30, invalid=1)
            validation.publish_category_history(profile, "existence", larger)
            self.assertEqual(validation.read_json(target)["calibration_image_count"], 30)

    @patch.object(validation, "checked_history")
    @patch.object(validation, "check_resource")
    def test_publish_skips_incomplete_incompatible_and_low_coverage(self, resource, history):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            profile = Path(directory) / "existence"
            good = self.saved_calibration(profile, "person?", 2)
            target = validation.publish_category_history(profile, "existence", good)
            for question, kwargs in (("running?", {"status": "IN_PROGRESS"}),
                                     ("other device?", {"device": "other"}),
                                     ("missing?", {"missing": True}),
                                     ("low coverage?", {"invalid": 2})):
                self.saved_calibration(profile, question, 5, **kwargs)
                validation.publish_category_history(profile, "existence", min_coverage=0.90)
                self.assertEqual(validation.read_json(target)["benchmark_questions"], ["person?"])

    @patch.object(validation, "checked_history")
    @patch.object(validation, "check_resource")
    def test_publish_rechecks_failed_history_without_inference(self, resource, history):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), \
                patch.object(validation, "run_worker") as worker, \
                patch.object(validation, "preflight") as preflight, \
                patch.object(validation, "unload_candidates") as unload:
            profile = Path(directory) / "categories" / "existence"
            source = self.saved_calibration(profile, "person?", 10, status="FAILED", invalid=1)
            raw = (source / "model_profiles.json").read_bytes()
            args = ["--stage", "publish", "--category", "existence", "--profile-dir", directory]
            self.assertEqual(validation.main(args), 1)
            self.assertFalse((profile / "model_profiles.json").exists())
            self.assertEqual(validation.main(args + ["--min-coverage", "0.90"]), 0)
            published = validation.read_json(profile / "model_profiles.json")
            self.assertEqual(published["calibration_image_count"], 10)
            self.assertEqual(len(published["pipeline_runs"]), 10 * len(validation.YOLO_MODELS))
            self.assertEqual(sum(not r["evaluation"]["evaluation_valid"]
                                 for r in published["pipeline_runs"]), len(validation.YOLO_MODELS))
            self.assertEqual((source / "model_profiles.json").read_bytes(), raw)
            self.assertEqual(validation.read_json(source / "calibration_manifest.json")["status"], "COMPLETE")
            worker.assert_not_called()
            preflight.assert_not_called()
            unload.assert_not_called()

    def test_coverage_defaults_to_95_percent_and_both_flags_override_it(self):
        self.assertEqual(validation.parse_args([]).minimum_valid_coverage, 0.95)
        self.assertEqual(validation.parse_args([]).min_coverage, 0.95)
        for flag in ("--minimum-valid-coverage", "--min-coverage"):
            args = validation.parse_args([flag, "0.98"])
            self.assertEqual(args.minimum_valid_coverage, 0.98)
            self.assertEqual(args.min_coverage, 0.98)
        with patch("toolbar.config.CALIBRATION_MIN_VALID_COVERAGE", 0.99):
            self.assertEqual(validation.parse_args([]).min_coverage, 0.99)

    @patch.object(validation, "checked_history")
    @patch.object(validation, "check_resource")
    def test_each_model_must_meet_coverage_even_when_overall_coverage_passes(self, resource, history):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            profile = Path(directory) / "existence"
            source = self.saved_calibration(profile, "person?", 20)
            target = validation.publish_category_history(profile, "existence", source)
            original = target.read_bytes()
            candidate = self.saved_calibration(profile, "car?", 40)
            raw_path = candidate / "model_profiles.json"
            raw = validation.read_json(raw_path)
            # 117/120 overall passes 95%, but the first model's 37/40 does not.
            for record in raw["pipeline_runs"][:3]:
                record["evaluation"].update(evaluation_valid=False, accuracy_score=None)
            validation.write_json(raw_path, raw)
            validation.publish_category_history(profile, "existence", candidate)
            self.assertEqual(target.read_bytes(), original)
            self.assertEqual(validation.read_json(candidate / "calibration_manifest.json")["status"], "COMPLETE")
            # A staged offline rescore must not silently accept a new environment.
            manifest = validation.read_json(candidate / "calibration_manifest.json")
            manifest["environment"]["settings"] = {"changed": True}
            with self.assertRaisesRegex(RuntimeError, "incompatible device/model settings"):
                validation.publish_category_history(profile, "existence", candidate,
                                                    history_data=raw, manifest_data=manifest)
            self.assertEqual(target.read_bytes(), original)

    def test_category_defaults(self):
        for category, question in validation.CATEGORY_QUESTIONS.items():
            args = validation.parse_args(["--category", category])
            self.assertEqual(args.question, question)
        self.assertEqual(validation.parse_args([]).question, validation.QUESTION)

    def test_vlm_group_and_ocr_alias(self):
        self.assertEqual(len(validation.CATEGORY_QUESTIONS), 8)
        self.assertEqual(validation.parse_args(["--category", "ocr"]).category, "text")
        for category in validation.CATEGORY_QUESTIONS:
            self.assertEqual(validation.parse_args(["--category", category, "--question", "custom"]).question, "custom")
        with TemporaryDirectory() as directory, patch.object(validation, "run_question", return_value=0) as runner, patch.object(validation, "publish_category_history", return_value=Path(directory) / "model_profiles.json"):
            args = validation.parse_args(["--category", "vlm", "--stage", "all", "--profile-dir", directory])
            self.assertEqual(validation.run_categories(args), 0)
            calls = [call.args[0] for call in runner.call_args_list]
            self.assertEqual(len(calls), 2)
            self.assertEqual([c.expected_task for c in calls], ["ATTRIBUTE", "TEXT"])
            self.assertTrue(all(c.stage == "all" for c in calls))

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
                    self.assertEqual(worker.call_count, len(validation.MODELS))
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
                        'run_id': job['model'], 'status': 'SUCCESS', 'task_type': 'TEXT',
                        'image': record['image'], 'evaluation': {
                            'accuracy_schema_version': 2, 'accuracy_score': 1.0, 'evaluation_valid': True,
                            'accuracy_scoring_method': 'word_f1',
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
