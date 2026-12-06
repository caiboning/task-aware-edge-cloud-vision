"""Associate paired evaluation and payload results with recorded runs."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from toolbar.accuracy import ACCURACY_SCHEMA_VERSION, evaluate_accuracy_record, accuracy_failure_reasons
from toolbar.profiler import update_model_profiles
from toolbar.validated_accuracy import validation_details


def has_ocr_decision_metadata(evaluation):
    """Distinguish saved validation decisions from legacy primary-only scores."""
    return (evaluation.get("accuracy_basis") == "validated_f1"
            and type(evaluation.get("included_in_validated_accuracy")) is bool
            and "validated_accuracy_score" in evaluation)


def decision_accuracy_score(evaluation):
    """OCR has no fallback to primary F1, including when validation is absent."""
    if evaluation.get("accuracy_scoring_method") == "word_f1":
        if has_ocr_decision_metadata(evaluation) and evaluation["included_in_validated_accuracy"]:
            return evaluation["validated_accuracy_score"]
        return None
    return evaluation.get("accuracy_score")


# ==============================
# Performance Record Association
# ==============================

def performance_evaluation(run, baseline):
    """Keep report scores and persist OCR's existing validated-subset decision."""
    score = evaluate_accuracy_record(run, baseline)
    tasks = run.get("task_results", [])
    automatic = (len(tasks) == 1
                 and str(tasks[0].get("semantic_type") or tasks[0].get("task_type") or "").lower() == "complex"
                 and tasks[0].get("route") == "CLOUD_ANSWER")
    reference_models = sorted({s["model"] for s in (baseline or {}).get("runtime_metrics", [])
                               if s.get("stage") == "deepseek_cloud_inference" and s.get("model")})
    reasons = accuracy_failure_reasons(run, baseline, score)
    if not reference_models and "cloud_api_failure" not in reasons and "missing_reference" not in reasons:
        reasons.append("missing_reference_model")
    evaluation = {
        "metric": "task_accuracy",
        "accuracy_schema_version": score["accuracy_schema_version"],
        "accuracy_score": score["accuracy_score"],
        "accuracy_scoring_method": score["accuracy_scoring_method"],
        "evaluation_valid": score["evaluation_valid"],
        "agreement": score["agreement"],
        # This measures scoring/reference validity for the 95% coverage check.
        # OCR decision eligibility is a separate, stricter validated subset.
        "quality_profile_eligible": (score["evaluation_valid"] and not automatic
                                     and bool(reference_models) and (baseline or {}).get("status") == "SUCCESS"),
        "automatic_agreement": automatic,
        "reference_models": reference_models,
        "reference_status": (baseline or {}).get("status"),
        "accuracy_recalculation_required": not reference_models or (baseline or {}).get("status") != "SUCCESS",
        "failure_reasons": reasons,
        "reference_error": (baseline or {}).get("error_message"),
    }
    if score["accuracy_scoring_method"] == "word_f1":
        details = validation_details(run, score)
        evaluation.update(details)
        evaluation.update(accuracy_basis="validated_f1", validated_accuracy_score=(
            score["accuracy_score"] if details["included_in_validated_accuracy"] else None))
    return evaluation


def associate_performance_results(output_dir):
    output_dir = Path(output_dir)

    pipeline_results = json.loads(
        (output_dir / "results.json").read_text(encoding="utf-8")
    )

    baseline_results = json.loads(
        (output_dir / "baseline_results.json").read_text(encoding="utf-8")
    )

    baselines = defaultdict(list)

    for baseline in baseline_results:
        baselines[
            (baseline.get("image"), baseline.get("question"))
        ].append(baseline)

    candidates = []

    for result in pipeline_results:
        candidates.append((result, False))

        candidates.extend(
            (run, True)
            for run in result.get("yolo_comparisons", [])
        )

    run_counts = Counter(
        run.get("run_id") for run, _ in candidates
    )

    stats = {
        "updated": 0,
        "skipped": 0,
        "quality_evaluated": 0,
    }

    def update(data):
        data["accuracy_schema_version"] = ACCURACY_SCHEMA_VERSION
        records = defaultdict(list)

        for record in data.get("pipeline_runs", []):
            records[record.get("run_id")].append(record)

        for run, is_comparison in candidates:

            run_id = run.get("run_id")
            matches = records.get(run_id, [])

            key = (
                run.get("image"),
                run.get("question"),
            )

            references = baselines.get(key, [])

            # Never guess the identity of legacy or ambiguous runs.
            if (
                not run_id
                or run_counts[run_id] != 1
                or len(matches) != 1
                or len(references) != 1
                or not all(key)
            ):
                stats["skipped"] += 1
                continue

            record = matches[0]

            if (
                not run.get("device_id")
                or any(
                    record.get(field) != run.get(field)
                    for field in (
                        "device_id",
                        "image",
                        "question",
                        "route",
                        "task_type",
                        "status",
                    )
                )
            ):
                stats["skipped"] += 1
                continue

            baseline = references[0]

            record["evaluation"] = performance_evaluation(run, baseline)

            record["comparison_run"] = is_comparison

            # YOLO comparisons reuse the primary classification.
            record["classification_reused"] = is_comparison

            # Preserve the finalized payload measurements.
            if isinstance(run.get("payload_metrics"), dict):
                record["payload_metrics"] = run["payload_metrics"]

            stats["updated"] += 1

            stats["quality_evaluated"] += int(
                record["evaluation"]["quality_profile_eligible"]
            )

    update_model_profiles(update)

    return stats
