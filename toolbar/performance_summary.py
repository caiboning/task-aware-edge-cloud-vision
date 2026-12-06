"""Aggregate observed performance without mixing devices or execution paths."""

import json
import math
from collections import Counter, defaultdict
from statistics import mean

from toolbar import config
from toolbar.accuracy import ACCURACY_SCHEMA_VERSION, valid_accuracy_score
from toolbar.calibration_categories import CROP_CATEGORIES, LOCAL_CATEGORIES
from toolbar.payload_totals import model_key
from toolbar.performance_profiles import decision_accuracy_score, has_ocr_decision_metadata


MODEL_BACKENDS = {
    "qwen_classification": "llama.cpp",
    "yolo_detection": "ncnn",
    "smolvlm_inference": "ollama",
    "deepseek_cloud_inference": "http_api",
}

PAYLOAD_FIELDS = (
    "static_payload_bytes",
    "runtime_payload_bytes",
    "network_payload_bytes",
    "total_payload_bytes",
)


# ==============================
# Numeric Utilities
# ==============================

def valid_number(value):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and value >= 0
    )


def summarize(values):
    values = sorted(
        value for value in values
        if valid_number(value)
    )

    if not values:
        return {
            "count": 0,
            "mean": None,
            "p95": None,
            "max": None,
        }

    return {
        "count": len(values),
        "mean": mean(values),
        "p95": values[math.ceil(0.95 * len(values)) - 1],
        "max": values[-1],
    }


# ==============================
# Model Identification
# ==============================

def stage_identity(stage):
    name = stage.get("stage")

    if name not in MODEL_BACKENDS:
        return None

    model = (
        stage.get("model")
        if name == "deepseek_cloud_inference"
        else model_key(stage)
    )

    backend = (
        stage.get("inference_backend")
        or MODEL_BACKENDS[name]
    )

    if not model or model in {"UNKNOWN_VLM", "SmolVLM"}:
        return None

    return model, backend


# ==============================
# Route Performance
# ==============================

def aggregate_routes(runs, *, crop_reference_model=None, crop_task_type="ATTRIBUTE"):
    groups = defaultdict(list)

    counts = Counter(
        run.get("run_id") for run in runs
    )

    for run in runs:
        task = run.get("task_type")

        # Exclude ambiguous, legacy, and multi-task records.
        if (
            not run.get("run_id")
            or counts[run["run_id"]] != 1
            or not run.get("device_id")
            or not task
            or run.get("task_types") != [task]
            or not run.get("route")
            or type(run.get("classification_reused")) is not bool
        ):
            continue

        stages = [
            s for s in run.get("stages", [])
            if s.get("stage") in MODEL_BACKENDS
            and s.get("stage") != "qwen_classification"
        ]

        models = [
            stage_identity(s) for s in stages
        ]

        if not models or any(m is None for m in models):
            continue

        route = run["route"]
        if crop_reference_model is not None:
            # Group the calibrated detect/crop/answer procedure by its planned
            # route. Keep actual stages and outcomes for reporting and timing.
            detectors = [m for m in models if m[1] == "ncnn"]
            clouds = [m for m in models if m[1] == "http_api"]
            if (task != crop_task_type or run.get("requested_route") != "CROP"
                    or route not in {"CROP", "DETECTIONS", "CLOUD_ANSWER"}
                    or len(detectors) != 1
                    or any(m[1] not in {"ncnn", "http_api"} for m in models)
                    or (route == "DETECTIONS" and clouds)
                    or (route != "DETECTIONS" and clouds != [(crop_reference_model, "http_api")])):
                continue
            route = "CROP"
            models = [*detectors, (crop_reference_model, "http_api")]

        key = (
            run["device_id"],
            task,
            route,
            tuple(sorted(set(models))),
        )

        groups[key].append(run)

    profiles = []

    for (device, task, route, models), records in groups.items():

        successful = [
            r for r in records
            if r.get("status") == "SUCCESS"
        ]
        if crop_reference_model is not None and not any(r["route"] == "CROP" for r in successful):
            # Target-absent or full-image-only samples cannot establish crop performance.
            continue

        full = [
            r for r in successful
            if not r["classification_reused"]
        ]

        comparisons = [
            r for r in successful
            if r["classification_reused"]
        ]

        # Keep agreement with different reference models separate.
        agreements = defaultdict(list)
        accuracies = defaultdict(list)
        evaluation_counts = Counter()
        recalculation_required = 0
        is_crop_ocr = task == "TEXT" and route == "CROP"

        for run in successful:
            evaluation = run.get("evaluation") or {}

            references = tuple(sorted(set(
                evaluation.get("reference_models") or []
            )))

            score = evaluation.get("agreement")

            if (
                references
                and evaluation.get("metric") in {"cloud_agreement", "task_accuracy"}
                and evaluation.get("quality_profile_eligible") is True
                and score in (0, 1)
                and score is not None
            ):
                agreements[references].append(int(score))

            method = evaluation.get("accuracy_scoring_method")
            current_schema = evaluation.get("accuracy_schema_version") == ACCURACY_SCHEMA_VERSION
            recalculation_required += int(not current_schema or evaluation.get("accuracy_recalculation_required") is True
                                          or (method == "word_f1" and not is_crop_ocr
                                              and not has_ocr_decision_metadata(evaluation)))
            if (current_schema and references and evaluation.get("reference_status") == "SUCCESS"
                    and evaluation.get("quality_profile_eligible") is True
                    and evaluation.get("evaluation_valid") is True
                    and evaluation.get("accuracy_recalculation_required") is not True
                    and method in {"word_f1", "jaccard", "exact_agreement"}
                    and valid_accuracy_score(evaluation.get("accuracy_score"))):
                # Coverage is about evaluable paired answers, not OCR validation pass rate.
                evaluation_counts[(references, method)] += 1
                if is_crop_ocr and method == "word_f1":
                    decision_score = evaluation["accuracy_score"]
                else:
                    decision_score = decision_accuracy_score(evaluation)
                if valid_accuracy_score(decision_score):
                    accuracies[(references, method)].append(decision_score)

        # Aggregate model-stage latency once per request.
        stage_latencies = defaultdict(list)

        for run in successful:
            per_run = defaultdict(list)

            for stage in run.get("stages", []):
                identity = stage_identity(stage)

                if identity:
                    per_run[
                        (stage["stage"], *identity)
                    ].append(stage.get("latency_ms"))

            for key, values in per_run.items():
                if all(valid_number(v) for v in values):
                    stage_latencies[key].append(sum(values))

        profiles.append({
            "device_id": device,
            "task_type": task,
            "route": route,

            "models": [
                {
                    "model_id": m,
                    "inference_backend": b,
                }
                for m, b in models
            ],

            "run_count": len(records),
            "success_count": len(successful),
            **({"observed_execution_routes": sorted({r["route"] for r in successful}),
                "execution_route_counts": dict(Counter(r["route"] for r in successful)),
                "route_basis": "requested_route"} if crop_reference_model is not None else {}),

            "end_to_end_latency_ms": summarize(
                r.get("summary", {}).get("total_latency_ms")
                for r in full
            ),

            # Comparison runs reuse classification results.
            # Their latency is not full end-to-end latency.
            "comparison_latency_ms": summarize(
                r.get("summary", {}).get("total_latency_ms")
                for r in comparisons
            ),

            "stage_latency_ms": [
                {
                    "stage": stage,
                    "model_id": model,
                    "inference_backend": backend,
                    **summarize(values),
                }
                for (stage, model, backend), values
                in stage_latencies.items()
            ],

            "cloud_agreement": [
                {
                    "reference_models": list(ref),
                    "count": len(scores),
                    "rate": mean(scores),
                }
                for ref, scores in agreements.items()
            ],
            "accuracy": [
                {"reference_models": list(ref), "accuracy_scoring_method": method,
                 "accuracy_schema_version": ACCURACY_SCHEMA_VERSION,
                 **({"accuracy_basis": "validated_f1"}
                    if method == "word_f1" and not is_crop_ocr else {}),
                 "count": len(scores), "mean": mean(scores)}
                for (ref, method), scores in accuracies.items()
            ],
            "accuracy_recalculation_required_count": recalculation_required,
            **({"evaluation_coverage": [
                {"reference_models": list(ref), "accuracy_scoring_method": method,
                 "accuracy_schema_version": ACCURACY_SCHEMA_VERSION,
                 "valid": count, "total": len(records), "coverage": count / len(records)}
                for (ref, method), count in evaluation_counts.items() if method == "word_f1"
            ]} if task == "TEXT" or any(method == "word_f1" for _, method in evaluation_counts) else {}),

            "payload": {
                field: summarize(
                    (r.get("payload_metrics") or {}).get(field)
                    for r in successful
                )
                for field in PAYLOAD_FIELDS
            },
        })

    return profiles


# ==============================
# Memory Performance
# ==============================

def memory_observation(records):
    before = records[0].get(
        "system_available_before_bytes"
    )

    minima = [
        r.get("system_available_min_bytes")
        for r in records
    ]

    if not all(
        valid_number(v)
        for v in [before, *minima]
    ):
        return None

    # Endpoint-only measurements are insufficient for peak estimation.
    if not any(
        (r.get("system_memory_intermediate_sample_count") or 0) > 0
        for r in records
    ):
        return None

    # Do not add peaks from multiple stages.
    return max(0, before - min(minima))


def aggregate_memory(stages):
    benchmarks = defaultdict(list)

    for stage in stages:
        key = tuple(
            stage.get(k)
            for k in (
                "device_id",
                "model",
                "inference_backend",
                "benchmark_id",
                "question",
            )
        )

        if (
            all(key)
            and stage.get("system_memory_scope") == "system_available_ram"
        ):
            benchmarks[key].append(stage)

    groups = defaultdict(list)

    for (
        device,
        model,
        backend,
        _,
        question,
    ), records in benchmarks.items():

        phases = defaultdict(list)

        for record in records:
            phases[
                (record.get("stage"), record.get("phase"))
            ].append(record)

        def one(stage, phase=None):
            matches = phases[(stage, phase)]

            return (
                matches[0]
                if len(matches) == 1
                else None
            )

        def add(state, *window):
            if all(r is not None for r in window):
                groups[
                    (device, model, backend, question, state)
                ].append(memory_observation(window))

        if backend == "ollama":
            record = one("smolvlm_resources")

            if record:
                state = {
                    "loaded": "warm",
                    "not_loaded": "cold",
                }.get(record.get("model_residency_before"))

                if state:
                    add(state, record)

        elif backend == "ncnn":
            add(
                "cold",
                one("yolo_constructor"),
                one("yolo_detection_resources", "first_prediction"),
            )

            add(
                "warm",
                one("yolo_detection_resources", "subsequent_prediction"),
            )

        elif backend == "llama.cpp":
            add(
                "cold",
                one("qwen_model_loading"),
                one("qwen_classification_resources"),
            )

            add(
                "warm",
                one("qwen_classification_resources"),
            )

    return [
        {
            "device_id": d,
            "model_id": m,
            "inference_backend": b,
            "benchmark_question": q,
            "model_state": state,
            "memory_scope": "system_available_ram",
            "observed_additional_memory_bytes": summarize(values),
            "benchmark_count": len(values),
        }
        for (d, m, b, q, state), values in groups.items()
    ]


# ==============================
# Performance Profile
# ==============================

def build_performance_profiles(data=None, *, category=None, reference_model=None):
    if data is None:
        path = config.OUTPUT_DIR / "model_profiles.json"

        if not path.is_file():
            return {
                "routes": [],
                "memory": [],
            }

        data = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

    category = category or data.get("category")
    reference_model = reference_model or data.get("compatibility", {}).get("reference_model")
    if category in CROP_CATEGORIES and not reference_model:
        raise ValueError("Crop YOLO calibration requires its cloud reference model.")
    return {
        "routes": aggregate_routes(
            data.get("pipeline_runs", []),
            crop_reference_model=reference_model if category in CROP_CATEGORIES else None,
            crop_task_type=CROP_CATEGORIES.get(category),
        ),

        "memory": aggregate_memory(
            data.get("stage_profiles", [])
        ),
    }


# ==============================
# Router Query Interface
# ==============================

def query_routes(profiles, device_id, task_type):
    return [
        p for p in profiles["routes"]
        if p["device_id"] == device_id
        and p["task_type"] == task_type
    ]


def query_memory(
    profiles,
    device_id,
    model_id,
    backend,
    question,
    model_state,
):
    # Published local categories share memory evidence across question wordings.
    # The caller takes the maximum; device, backend, model and residency still match.
    specification = LOCAL_CATEGORIES.get(profiles.get("calibration_category"))
    category_memory = specification is not None and backend == specification[2]
    return [
        p for p in profiles["memory"]
        if (
            p["device_id"],
            p["model_id"],
            p["inference_backend"],
            p["model_state"],
        ) == (
            device_id,
            model_id,
            backend,
            model_state,
        )
        and (category_memory or p["benchmark_question"] == question)
    ]


# ==============================
# Standalone Test
# ==============================

if __name__ == "__main__":
    print(
        json.dumps(
            build_performance_profiles(),
            indent=4
        )
    )
