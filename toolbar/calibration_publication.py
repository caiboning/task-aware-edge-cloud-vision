"""Audit and publish saved question experiments without local inference."""

import copy
from datetime import datetime, timezone
from pathlib import Path

from toolbar.accuracy import ACCURACY_SCHEMA_VERSION, accuracy_method_for_task
from toolbar.calibration_categories import LOCAL_CATEGORIES, YOLO_MODELS
from toolbar.calibration_quality import (
    read_json, atomic_json, backup_files, unique_index, rescore_records,
    coverage_report, shared_references, reference_context,
)


def publish_existing(args, validator):
    category = args.calibration_category
    task, _, backend = LOCAL_CATEGORIES[category]
    models = tuple(YOLO_MODELS) if backend == "ncnn" else validator.MODELS
    question_dir = validator.question_profile_dir(args.profile_dir, args.question)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    session = question_dir / "sessions/publish" / stamp
    session.mkdir(parents=True, exist_ok=False)
    report = {"stage": "publish", "status": "FAILED", "category": category, "question": args.question,
              "accuracy_schema_version": ACCURACY_SCHEMA_VERSION,
              "minimum_valid_coverage": args.minimum_valid_coverage, "models": {}}
    try:
        manifest_path = question_dir / "calibration_manifest.json"
        history_path = question_dir / "model_profiles.json"
        originals = {p: p.read_bytes() for p in (manifest_path, history_path)}
        manifest, history = read_json(manifest_path), read_json(history_path)
        if manifest.get("question") != args.question or manifest.get("category") != category:
            raise ValueError("Question/category mismatch in saved calibration")
        expected = len(manifest["datasets"]["calibration"])
        if expected == 0:
            raise ValueError("Missing calibration dataset inventory")
        env = manifest["environment"]
        reference = env["reference_model"]
        method = accuracy_method_for_task(task)
        calibrated = Path(manifest.get("calibration_session", question_dir / "sessions/calibrate")).resolve()
        if not calibrated.is_relative_to(question_dir.resolve()):
            raise ValueError("Calibration session is outside the question directory")
        batches = {}
        failures = []
        for model in models:
            try:
                label = model if backend == "ncnn" else model.split(":")[1]
                path = validator.result_file(calibrated / f"{label}_benchmark")
                results = read_json(path)
                references = read_json(path.with_name("baseline_results.json"))
                originals[path] = path.read_bytes()
                originals[path.with_name("baseline_results.json")] = path.with_name("baseline_results.json").read_bytes()
                validator.check_results(results, expected, model=model, task_type=task, category=category)
                unique_index(results, "image")
                if any(len([d for d in manifest["datasets"]["calibration"]
                            if Path(d["path"]).as_posix().endswith("/" + r["image"])]) != 1 for r in results):
                    raise ValueError("Benchmark images differ from the manifest inventory")
                validator.check_resource(history, model, env["device"]["device_id"], 3, args.question)
                batches[model] = {"results": results, "references": references, "path": path}
            except Exception as error:
                report["models"][model] = {"status": "FAILED", "error": str(error)}
                failures.append(f"{model}: {error}")
        if failures:
            raise ValueError("; ".join(failures))
        run_ids = {r["run_id"] for b in batches.values() for r in b["results"]}
        if len(run_ids) != expected * len(models) or set(unique_index(history["pipeline_runs"], "run_id")) != run_ids:
            raise ValueError("Question history contains missing, duplicate, or unrelated experiment runs")

        share = category in validator.YOLO_CATEGORIES and not args.independent_references
        shared_path = calibrated / "shared_references.json"
        bank = None
        if share:
            existing = read_json(shared_path) if shared_path.exists() else None
            if existing is not None:
                previous_context = existing.get("context", {})
                current_context = reference_context(manifest)

                # Rebuild references when only the calibration dataset changes.
                if (
                    previous_context.get("dataset") != current_context["dataset"]
                    and {k: v for k, v in previous_context.items() if k != "dataset"}
                    == {k: v for k, v in current_context.items() if k != "dataset"}
                ):
                    existing = None

            bank = shared_references(batches, manifest, existing)
            if args.retry_invalid_references:
                from toolbar.calibration_references import retry_saved_references
                primary = next(iter(batches.values()))
                retried = retry_saved_references([bank["entries"][r["image"]]["reference"] for r in primary["results"]],
                                                primary["results"], manifest, session, args.reference_retries)
                for row in retried:
                    entry = bank["entries"][row["image"]]
                    if row != entry["reference"]:
                        entry.update(reference=row, source=str(session), source_model="reference_retry")
        updated = copy.deepcopy(history)
        for model, batch in batches.items():
            references = batch["references"]
            if share:
                references = [bank["entries"][r["image"]]["reference"] for r in batch["results"]]
            elif args.retry_invalid_references:
                from toolbar.calibration_references import retry_saved_references
                references = retry_saved_references(references, batch["results"], manifest, session, args.reference_retries)
                atomic_json(session / f"{model.replace(':', '_')}_references.json", references)
            # A new shared reference changes the pair even if the old evaluation was valid.
            records = rescore_records(updated, batch["results"], references, reference, method,
                                      invalid_only=args.rescore == "invalid" and not share
                                      and not args.retry_invalid_references)
            if share:
                for record in records:
                    record["evaluation"]["reference_source"] = {
                        "path": str(shared_path), "image": record["image"],
                        "source_model": bank["entries"][record["image"]]["source_model"]}
            quality = coverage_report(records, reference, method, expected)
            report["models"][model] = quality
            quality["status"] = "PASS" if quality["coverage"] >= args.minimum_valid_coverage else "FAILED"
            if quality["status"] == "FAILED":
                failures.append(f"{model}: valid coverage {quality['valid']}/{expected} below {args.minimum_valid_coverage:.1%}")
            try:
                validator.checked_history(updated, env["device"]["device_id"], reference, (model,),
                                          question=args.question, task_type=task, category=category,
                                          minimum_valid_coverage=args.minimum_valid_coverage)
            except Exception as error:
                quality.update(status="FAILED", error=str(error))
                failures.append(f"{model}: {error}")
            print(f"{model}: valid={quality['valid']}, invalid={quality['invalid']}, "
                  f"coverage={quality['coverage']:.2%}, failures={quality['failure_counts']}")
        report["shared_references"] = share
        if bank is not None:
            atomic_json(session / "shared_references.json", bank)
        if failures:
            raise ValueError("; ".join(failures))
        for path, original in originals.items():
            if path.read_bytes() != original:
                raise ValueError(f"Calibration changed during publication: {path}")
        updated["accuracy_schema_version"] = ACCURACY_SCHEMA_VERSION
        candidate_manifest = {**manifest, "status": "COMPLETE", "task_type": task,
                              "accuracy_schema_version": ACCURACY_SCHEMA_VERSION,
                              "minimum_valid_coverage": args.minimum_valid_coverage,
                              "evaluation_coverage": report["models"],
                              "model_status": {m: {"status": "PASS"} for m in models},
                              "publication_report": str(session / "summary.json")}
        if bank is not None:
            candidate_manifest["shared_reference_file"] = str(shared_path)
        backup = backup_files(args.profile_dir, [history_path, manifest_path, shared_path])
        target = validator.publish_category_history(args.profile_dir, category, question_dir,
                                                    history_data=updated, manifest_data=candidate_manifest)
        atomic_json(history_path, updated)
        atomic_json(manifest_path, candidate_manifest)
        if bank is not None:
            atomic_json(shared_path, bank)
        report.update(status="PASS", category_history=str(target), backup_dir=str(backup))
        return 0
    except Exception as error:
        report["error"] = str(error)
        print(f"Publication failed; previous category profile preserved: {error}")
        return 1
    finally:
        atomic_json(session / "summary.json", report)
        print(f"Publication audit: {session / 'summary.json'}")
