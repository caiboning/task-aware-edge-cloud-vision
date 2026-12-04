"""Associate paired evaluation and payload results with recorded runs."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from toolbar.accuracy import evaluate_answer
from toolbar.profiler import update_model_profiles


# ==============================
# Performance Record Association
# ==============================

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

            # Reuse the existing evaluation logic.
            score, _, _ = evaluate_answer(run, baseline)

            agreement = (
                None if score is None
                else int(score == 1)
            )

            tasks = run.get("task_results", [])

            # Exclude agreement assigned automatically by the evaluator
            # from historical quality estimation.
            automatic_agreement = (
                len(tasks) == 1
                and str(
                    tasks[0].get("semantic_type")
                    or tasks[0].get("task_type")
                    or ""
                ).lower() == "complex"
                and tasks[0].get("route") == "CLOUD_ANSWER"
            )

            reference_models = sorted({
                stage["model"]
                for stage in baseline.get("runtime_metrics", [])
                if (
                    stage.get("stage") == "deepseek_cloud_inference"
                    and stage.get("model")
                )
            })

            record["evaluation"] = {
                "metric": "cloud_agreement",

                "agreement": agreement,

                "quality_profile_eligible": (
                    agreement is not None
                    and not automatic_agreement
                ),

                "automatic_agreement": automatic_agreement,

                "reference_models": reference_models,

                "reference_status": baseline.get("status"),
            }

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