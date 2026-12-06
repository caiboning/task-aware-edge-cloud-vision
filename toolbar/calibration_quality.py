"""Coverage checks and answer reuse for calibration; no model inference."""

from collections import Counter
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from toolbar.accuracy import ACCURACY_SCHEMA_VERSION, valid_accuracy_score
from toolbar.performance_profiles import performance_evaluation, has_ocr_decision_metadata


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def backup_files(root, paths):
    """Keep exact original bytes before replacing calibration artifacts."""
    root = Path(root).resolve()
    directory = root / ".publication_backups" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    for path in paths:
        path = Path(path).resolve()
        if path.is_file():
            destination = directory / path.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(path.read_bytes())
    return directory


def valid_evaluation(evaluation, reference_model, method):
    """Scoring coverage only: OCR validation eligibility is not this denominator."""
    return (evaluation.get("accuracy_schema_version") == ACCURACY_SCHEMA_VERSION
            and evaluation.get("evaluation_valid") is True
            and evaluation.get("quality_profile_eligible") is True
            and evaluation.get("reference_status") == "SUCCESS"
            and evaluation.get("reference_models") == [reference_model]
            and evaluation.get("accuracy_scoring_method") == method
            and evaluation.get("accuracy_recalculation_required") is not True
            and valid_accuracy_score(evaluation.get("accuracy_score")))


def coverage_report(records, reference_model, method, expected_count=None):
    issues, valid, wrong = [], 0, 0
    for record in records:
        evaluation = record.get("evaluation", {})
        if record.get("status") == "SUCCESS" and valid_evaluation(evaluation, reference_model, method):
            valid += 1
            wrong += evaluation["accuracy_score"] == 0
        else:
            issues.append({"run_id": record.get("run_id"), "image": record.get("image"),
                           "reasons": evaluation.get("failure_reasons") or ["invalid_or_missing_evaluation"],
                           "reference_error": evaluation.get("reference_error")})
    total = expected_count if expected_count is not None else len(records)
    return {"total": total, "record_count": len(records), "valid": valid, "invalid": total - valid,
            "coverage": valid / total if total else 0, "valid_zero_scores": wrong,
            "failure_counts": dict(Counter(reason for issue in issues for reason in issue["reasons"])),
            "issues": issues}


def unique_index(records, field):
    indexed = {}
    for record in records:
        key = record.get(field)
        if not key or key in indexed:
            raise ValueError(f"Missing or duplicate {field}: {key}")
        indexed[key] = record
    return indexed


def rescore_records(history, results, references, reference_model, method, *, invalid_only=True):
    """Update only evaluations; require exact saved run identity."""
    saved = unique_index(history["pipeline_runs"], "run_id")
    unique_index(results, "run_id")
    paired = unique_index(references, "image")
    selected = []
    for run in results:
        record = saved.get(run["run_id"])
        if record is None or not run.get("device_id") or any(record.get(k) != run.get(k) for k in (
                "device_id", "question", "image", "task_type", "route", "status")):
            raise ValueError(f"Saved run identity mismatch: {run['run_id']}")
        reference = paired.get(run["image"])
        if reference is not None and reference.get("question") != run.get("question"):
            raise ValueError(f"Reference question mismatch: {run['image']}")
        evaluation = record.get("evaluation", {})
        if (not invalid_only or not valid_evaluation(evaluation, reference_model, method)
                or (method == "word_f1" and not has_ocr_decision_metadata(evaluation))):
            record["evaluation"] = performance_evaluation(run, reference)
        selected.append(record)
    return selected


def reference_context(manifest):
    env = manifest["environment"]
    dataset = manifest["datasets"]["calibration"]
    # Recorded pixel hashes bind reference reuse to the actual calibration images.
    if any(not r.get("pixel_sha256") for r in dataset):
        raise ValueError("Image hashes are required to share cloud references")
    return {
        "question": manifest["question"],
        "reference_model": env["reference_model"],
        "settings": env["settings"],
        "dataset": sorted(
            [
                [str(Path(r["path"]).resolve()), r["pixel_sha256"]]
                for r in dataset
            ]
        ),
    }

def reference_valid(reference, run, model):
    """Test reference parsing independently of the detector's prediction/score."""
    probe = copy.deepcopy(run)
    if probe.get("task_results"):
        probe["task_results"][0]["answer"] = reference.get("answer")
    probe["answer"] = reference.get("answer")
    evaluation = performance_evaluation(probe, reference)
    return evaluation["evaluation_valid"] and evaluation["reference_models"] == [model]


def shared_references(batches, manifest, existing=None):
    """Choose the first parseable reference in fixed model order, never by agreement.

    This is restricted to direct existence/count/list questions. Targeted crop
    baselines may depend on a model's task plan and must not share this cache.
    """
    context = reference_context(manifest)
    if existing is not None and existing.get("context") != context:
        raise ValueError("Shared reference context changed; refusing incompatible reuse")
    entries = copy.deepcopy((existing or {}).get("entries", {}))
    first_images = None
    for model, batch in batches.items():
        runs = unique_index(batch["results"], "image")
        refs = unique_index(batch["references"], "image")
        if first_images is None:
            first_images = set(runs)
        if set(runs) != first_images or set(refs) != first_images:
            raise ValueError("Candidate benchmarks use different image sets")
        for image, run in runs.items():
            if run.get("task_type") not in {"EXISTENCE", "COUNT", "LIST"} or run.get("route") != "DETECTIONS":
                raise ValueError("Shared references require direct detector tasks")
            reference = refs[image]
            if run.get("question") != context["question"] or reference.get("question") != context["question"]:
                raise ValueError("Cannot share references from different questions")
            previous = entries.get(image)
            if previous and reference_valid(previous["reference"], run, context["reference_model"]):
                continue
            if previous is None or reference_valid(reference, run, context["reference_model"]):
                entries[image] = {"reference": copy.deepcopy(reference), "source_model": model,
                                  "source": str(batch["path"])}
    return {"accuracy_schema_version": ACCURACY_SCHEMA_VERSION, "context": context, "entries": entries,
            "selection_policy": "first_parseable_reference_in_configured_model_order"}
