"""
Per-image composite payload measurement.

Measurement unit:
    One image + one question + one routing decision.

Total payload:
    Static model payload
    + Runtime data payload
    + Network communication payload

This metric represents logical resource data volume,
not physical network traffic or peak memory usage.
"""

import json
from datetime import datetime
from pathlib import Path
from toolbar import config
from toolbar.accuracy import evaluate_answer, summarize_ocr_metrics, summarize_accuracy_scores


# ==============================
# Runtime Payload Configuration
# ==============================

LOCAL_FIELDS = {
    "qwen_classification": (
        "input_payload_bytes",
        "output_payload_bytes",
        "parsed_output_payload_bytes",
    ),

    "router_decision": (
        "input_payload_bytes",
        "output_payload_bytes",
    ),

    "device_router_decision": (
        "input_payload_bytes",
        "output_payload_bytes",
    ),

    "yolo_detection": (
        "input_payload_bytes",
        "input_tensor_bytes",
        "raw_output_tensor_bytes",
        "postprocessed_boxes_tensor_bytes",
        "output_payload_bytes",
    ),

    "local_detection_answer": (
        "input_payload_bytes",
        "output_payload_bytes",
    ),

    "smolvlm_inference": (
        "local_api_request_bytes",
        "local_api_response_bytes",
    ),

    "ocr_text_detection": (
        "image_input_payload_bytes",
        "model_input_tensor_payload_bytes",
        "detection_output_payload_bytes",
        "region_output_payload_bytes",
    ),

    "ocr_region_assessment": (
        "input_payload_bytes",
        "output_payload_bytes",
    ),

    "ocr_dual_validation": (
        "input_payload_bytes",
        "output_payload_bytes",
    ),
}

OCR_STAGES = (
    "ocr_text_detection",
    "ocr_region_assessment",
    "ocr_dual_validation",
)

MODEL_KEYS = {
    "qwen_classification": "Qwen",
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

def valid_bytes(value):
    return type(value) is int and value >= 0


def sum_known(values):
    values = list(values)

    if not all(valid_bytes(value) for value in values):
        return None

    return sum(values)


def average_known(values):
    values = list(values)

    if not values:
        return None

    total = sum_known(values)

    if total is None:
        return None

    return round(total / len(values), 2)


# ==============================
# Model Identification
# ==============================

def model_key(stage):
    stage_name = stage.get("stage")

    if stage_name == "yolo_detection":

        model_name = Path(
            str(stage.get("model", ""))
        ).stem

        model_name = model_name.removesuffix(
            "_ncnn_model"
        )

        return model_name.replace(
            "yolo", "YOLO", 1
        )

    # Identify the actual VLM used during inference.
    if stage_name == "smolvlm_inference":

        model = stage.get("model")

        if (
            isinstance(model, str)
            and model.strip()
            and model.strip() != "SmolVLM"
        ):
            return model.strip()

        # Do not use the active model for unidentified records.
        return "UNKNOWN_VLM"

    if stage_name == "ocr_text_detection":
        model = stage.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
        return "UNKNOWN_OCR_DETECTOR"

    return MODEL_KEYS.get(stage_name)


# ==============================
# Static Model Payload
# ==============================

def deployed_model_size(key, stage, profiles):

    if stage.get("stage") == "ocr_text_detection":
        size = stage.get("model_static_payload_bytes")
        if key == "UNKNOWN_OCR_DETECTOR" or not valid_bytes(size) or size == 0:
            return None
        return size

    if key == "Qwen":

        path = Path(
            stage.get("model_path")
            or (
                config.ROOT
                / "models"
                / "Qwen"
                / "Qwen3-0.6B-Q4_0.gguf"
            )
        )

        files = [path]

    elif stage.get("stage") == "yolo_detection":

        path = stage.get("model_path")

        if not path and model_key({
            "stage": "yolo_detection",
            "model": config.YOLO_MODEL,
        }) != key:
            return None

        path = Path(path or config.YOLO_MODEL)

        if path.is_dir():

            files = [
                path / "model.ncnn.bin",
                path / "model.ncnn.param",
            ]

            if (path / "metadata.yaml").is_file():
                files.append(path / "metadata.yaml")

        else:

            files = (
                [path]
                if path.suffix.lower() in {".pt", ".onnx"}
                else []
            )

    else:

        return (profiles.get(key) or {}).get(
            "total_model_size_bytes"
        )

    try:

        if files and all(path.is_file() for path in files):
            return sum(
                path.stat().st_size
                for path in files
            )

    except OSError:
        pass

    return None


def measure_static_payload(stages, profiles):

    used_models = {}

    for stage in stages:

        stage_name = stage.get("stage")

        if stage_name == "deepseek_cloud_inference":
            continue

        key = model_key(stage)

        if key is None:
            continue

        # Count each model once within this request.
        # Do not deduplicate across different images.
        if key not in used_models:

            used_models[key] = deployed_model_size(
                key,
                stage,
                profiles,
            )

    static_bytes = sum_known(
        used_models.values()
    )

    return static_bytes, used_models


# ==============================
# Runtime Data Payload
# ==============================

def measure_runtime_payload(stages):

    runtime_stages = []

    for stage in stages:

        stage_name = stage.get("stage")

        # Cloud communication is measured separately.
        if stage_name == "deepseek_cloud_inference":
            continue

        fields = LOCAL_FIELDS.get(stage_name)

        if fields is None:
            continue

        components = {
            field: stage.get(field)
            for field in fields
        }

        stage_bytes = sum_known(
            components.values()
        )

        runtime_stages.append({
            "stage": stage_name,
            "model": stage.get("model"),
            "payload_bytes": stage_bytes,
            "components": components,
        })

    runtime_bytes = sum_known(
        stage["payload_bytes"]
        for stage in runtime_stages
    )

    return runtime_bytes, runtime_stages


# ==============================
# Network Communication Payload
# ==============================

def measure_network_payload(result):

    communication = result.get(
        "communication_metrics"
    ) or {}

    metrics = result.get("metrics") or {}

    request_bytes = metrics.get(
        "edge_cloud_request_bytes",
        result.get(
            "edge_cloud_request_bytes",
            communication.get("request_bytes"),
        ),
    )

    response_bytes = metrics.get(
        "edge_cloud_response_bytes",
        result.get(
            "edge_cloud_response_bytes",
            communication.get("response_bytes"),
        ),
    )

    tasks = result.get("task_results") or []

    if (
        result.get("status") == "SUCCESS"
        and tasks
        and metrics.get("edge_cloud_total_bytes") == 0
        and metrics.get("edge_to_cloud_bytes") == 0
        and all(
            task.get("route") in {"DETECTIONS", "FULL_IMAGE"}
            for task in tasks
        )
    ):

        request_bytes = 0
        response_bytes = 0

    total_bytes = sum_known([
        request_bytes,
        response_bytes,
    ])

    return total_bytes, {
        "request_bytes": request_bytes,
        "response_bytes": response_bytes,
        "total_bytes": total_bytes,
        "estimated_request_bytes": metrics.get(
            "edge_to_cloud_bytes",
            result.get("request_bytes"),
        ),
    }


# ==============================
# Per-image Total Payload
# ==============================

def measure(result, profiles, label="pipeline"):

    stages = result.get("runtime_metrics")

    missing_fields = []

    if (
        label == "baseline"
        and result.get("status") == "SUCCESS"
    ):

        static_bytes = 0
        used_models = {}

        runtime_bytes = 0
        runtime_stages = []

    elif isinstance(stages, list) and stages:

        static_bytes, used_models = measure_static_payload(
            stages,
            profiles,
        )

        runtime_bytes, runtime_stages = measure_runtime_payload(
            stages
        )

        tasks = result.get("task_results") or []

        expected = {
            "qwen_classification": 1,

            "router_decision": len(tasks),

            "device_router_decision": int(
                result.get("routing_strategy") == "device_aware"
            ),

            "yolo_detection": int(
                any(
                    task.get(
                        "execution_route",
                        task.get("requested_route", task.get("route")),
                    ) in {"DETECTIONS", "CROP"}
                    for task in tasks
                )
            ),

            "local_detection_answer": sum(
                task.get("route") == "DETECTIONS"
                for task in tasks
            ),

            "smolvlm_inference": sum(
                task.get("vlm_calls", task.get("route") == "FULL_IMAGE")
                for task in tasks
            ),
        }

        ocr_calls = sum(
            task.get("ocr_validation_applied") is True
            for task in tasks
        )
        expected.update({stage_name: ocr_calls for stage_name in OCR_STAGES})

        if not tasks:
            missing_fields.append("task_results")

        for stage_name, count in expected.items():

            actual_count = sum(
                stage.get("stage") == stage_name
                for stage in stages
            )

            if actual_count != count:

                missing_fields.append(
                    f"runtime_metrics.{stage_name} "
                    f"(expected {count} stages)"
                )

        if missing_fields:

            static_bytes = None
            runtime_bytes = None

    else:

        static_bytes = None
        used_models = {}

        runtime_bytes = None
        runtime_stages = []

        missing_fields.append("runtime_metrics")

    network_bytes, network_components = measure_network_payload(
        result
    )

    missing_fields.extend(
        f"static_models.{key}"
        for key, size in used_models.items()
        if not valid_bytes(size)
    )

    for stage in runtime_stages:

        missing_fields.extend(
            f"runtime_metrics.{stage['stage']}.{field}"
            for field, size in stage["components"].items()
            if not valid_bytes(size)
        )

    missing_fields.extend(
        f"network_components.{field}"
        for field in ("request_bytes", "response_bytes")
        if not valid_bytes(network_components[field])
    )

    total_bytes = sum_known([
        static_bytes,
        runtime_bytes,
        network_bytes,
    ])

    return {
        "static_models": used_models,

        "runtime_stages": runtime_stages,

        "network_components": network_components,

        "static_payload_bytes": static_bytes,

        "runtime_payload_bytes": runtime_bytes,

        "network_payload_bytes": network_bytes,

        "total_payload_bytes": total_bytes,

        "missing_fields": missing_fields,

        "measurement_complete": (
            not missing_fields
            and total_bytes is not None
            and result.get("status") == "SUCCESS"
        ),
    }


# ==============================
# Per-image Summary
# ==============================

def summarize(rows):

    complete_rows = [
        row for row in rows
        if row.get("measurement_complete")
    ]

    totals = [
        row["total_payload_bytes"]
        for row in complete_rows
    ]

    summary = {
        "total_images": len(rows),

        "evaluated_images": len(complete_rows),

        "not_evaluated_images": (
            len(rows) - len(complete_rows)
        ),

        "average_static_payload_bytes": (
            average_known(
                row["static_payload_bytes"]
                for row in complete_rows
            )
        ),

        "average_runtime_payload_bytes": (
            average_known(
                row["runtime_payload_bytes"]
                for row in complete_rows
            )
        ),

        "average_network_payload_bytes": (
            average_known(
                row["network_payload_bytes"]
                for row in complete_rows
            )
        ),

        "average_total_payload_bytes": (
            average_known(totals)
        ),

        "min_total_payload_bytes": (
            min(totals) if totals else None
        ),

        "max_total_payload_bytes": (
            max(totals) if totals else None
        ),
    }

    return summary


# ==============================
# JSON Utilities
# ==============================

def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def write_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=4,
        ) + "\n",
        encoding="utf-8",
    )


# ==============================
# Latency Utilities
# ==============================

def get_latency(result, label):

    if label == "pipeline":

        return result.get(
            "metrics", {}
        ).get("total_latency_ms")

    return result.get(
        "end_to_end_latency_ms"
    )


def average_latency(results, label):

    values = [
        get_latency(result, label)
        for result in results
    ]

    if not values:
        return None

    if any(
        type(value) not in (int, float)
        or value < 0
        for value in values
    ):
        return None

    return round(
        sum(values) / len(values),
        3,
    )


# ==============================
# Result Integration
# ==============================

def update_results(
    output_dir,
    profiles,
    label,
    results_name,
):

    results_path = output_dir / results_name

    results = read_json(results_path)

    for image_result in results:
        runs = [image_result, *image_result.get("yolo_comparisons", [])]
        for result in runs:
            payload = measure(result, profiles, label)
            result["payload_metrics"] = payload
            result["total_payload_bytes"] = payload["total_payload_bytes"]

    write_json(results_path, results)

    return results


def yolo_run_groups(results):
    groups = {}
    for image_result in results:
        for run in (image_result, *image_result.get("yolo_comparisons", [])):
            model = run.get("yolo_model")
            if model:
                groups.setdefault(model, []).append(run)
    return groups


PAYLOAD_BREAKDOWN = {
    "static_payload_bytes": "Static model",
    "runtime_payload_bytes": "Runtime",
    "network_payload_bytes": "Network",
    "total_payload_bytes": "Total",
}


def payload_run_totals(runs):
    payloads = [
        run["payload_metrics"] for run in runs
        if run.get("payload_metrics", {}).get("measurement_complete")
    ]
    return {
        "runs": len(runs),
        "measured_runs": len(payloads),
        "total_bytes": {
            key: sum(row[key] for row in payloads) if payloads else None
            for key in PAYLOAD_BREAKDOWN
        },
        "average_bytes": {
            key: average_known(row[key] for row in payloads)
            for key in PAYLOAD_BREAKDOWN
        },
    }


def format_payload_breakdown(payload):
    return ", ".join(
        f"{label} {payload[key]} bytes" if payload.get(key) is not None else f"{label} N/A"
        for key, label in PAYLOAD_BREAKDOWN.items()
    )


def ocr_payload_breakdown(result):
    payload = result.get("payload_metrics") or {}
    if not payload.get("measurement_complete"):
        return None

    keys = {
        model_key(stage)
        for stage in result.get("runtime_metrics", [])
        if stage.get("stage") == "ocr_text_detection"
    }
    static_bytes = sum_known(
        payload.get("static_models", {}).get(key)
        for key in keys
    )
    runtime_bytes = sum_known(
        stage["payload_bytes"]
        for stage in payload.get("runtime_stages", [])
        if stage["stage"] in OCR_STAGES
    )
    return {
        "static_payload_bytes": static_bytes,
        "runtime_payload_bytes": runtime_bytes,
        "total_payload_bytes": sum_known([static_bytes, runtime_bytes]),
    }


def summarize_ocr_validation(results):
    applied = [
        result for result in results
        if any(
            task.get("ocr_validation_applied") is True
            for task in result.get("task_results", [])
        )
    ]
    payloads = [
        payload for result in applied
        if (payload := ocr_payload_breakdown(result)) is not None
    ]
    latencies = [
        result.get("metrics", {}).get("ocr_total_latency_ms")
        for result in applied
    ]
    return {
        "applied_images": len(applied),
        "payload_evaluated_images": len(payloads),
        "average_static_payload_bytes": average_known(
            row["static_payload_bytes"] for row in payloads
        ),
        "average_runtime_payload_bytes": average_known(
            row["runtime_payload_bytes"] for row in payloads
        ),
        "average_total_payload_bytes": average_known(
            row["total_payload_bytes"] for row in payloads
        ),
        "average_latency_ms": (
            round(sum(latencies) / len(latencies), 3)
            if latencies and all(
                type(value) in (int, float) and value >= 0
                for value in latencies
            ) else None
        ),
    }


def yolo_payload_summary(results, baseline_results):
    groups = yolo_run_groups(results)
    if not groups:
        return {}

    baselines = {(run["image"], run["question"]): run for run in baseline_results}
    models = {}
    for model, runs in groups.items():
        scores = [
            evaluate_answer(run, baselines.get((run.get("image"), run.get("question"))))[0]
            for run in runs
        ]
        evaluated = [score for score in scores if score is not None]
        models[model] = {
            **payload_run_totals(runs),
            "agreement_evaluated": len(evaluated),
            "agreement_matches": sum(score == 1 for score in evaluated),
        }

    return {
        "models": models,
    }


# ==============================
# Per-image Paired Comparison
# ==============================

def compare_images(
    pipeline_results,
    baseline_results,
    accuracy_results,
):

    baseline_index = {
        (result["image"], result["question"]): result
        for result in baseline_results
    }

    accuracy_index = {
        result["image"]: result
        for result in accuracy_results
    }

    comparisons = []

    for pipeline_result in pipeline_results:

        key = (
            pipeline_result["image"],
            pipeline_result["question"],
        )

        baseline_result = baseline_index.get(key)

        pipeline_payload = pipeline_result[
            "payload_metrics"
        ]

        baseline_payload = (
            baseline_result["payload_metrics"]
            if baseline_result else {}
        )

        diagnostics = []

        for side, result, payload in (
            ("pipeline", pipeline_result, pipeline_payload),
            ("baseline", baseline_result, baseline_payload),
        ):

            if (
                result is None
                or not payload.get("measurement_complete")
            ):

                if result is None:

                    reason = "missing image/question match"

                elif result.get("status") != "SUCCESS":

                    reason = "run failed"

                else:

                    reason = "payload measurement incomplete"

                diagnostics.append({
                    "side": side,

                    "reason": reason,

                    "missing_fields": (
                        list(payload.get("missing_fields", []))
                        + [
                            field
                            for field in PAYLOAD_FIELDS
                            if payload.get(field) is None
                        ]
                    ),
                })

        accuracy_result = accuracy_index.get(
            pipeline_result["image"], {}
        )

        pipeline_total = pipeline_payload[
            "total_payload_bytes"
        ]

        baseline_total = baseline_payload.get(
            "total_payload_bytes"
        )

        complete = (
            pipeline_payload["measurement_complete"]
            and baseline_payload.get(
                "measurement_complete", False
            )
        )

        payload_difference = None
        payload_reduction_percent = None

        if complete:

            payload_difference = (
                baseline_total - pipeline_total
            )

            if baseline_total > 0:

                payload_reduction_percent = round(
                    payload_difference
                    / baseline_total
                    * 100,
                    3,
                )

        agreement = accuracy_result.get("agreement")
        if agreement is None:
            agreement = accuracy_result.get("accuracy")
        if (
            agreement is None
            and accuracy_result.get("similarity") is not None
        ):
            agreement = int(accuracy_result["similarity"] == 1.0)

        comparisons.append({
            "image": pipeline_result["image"],

            "question": pipeline_result["question"],

            "task_type": pipeline_result.get(
                "task_type"
            ),

            "route": pipeline_result.get(
                "route"
            ),

            "pipeline": {
                "status": pipeline_result.get(
                    "status"
                ),

                "payload": pipeline_payload,

                "total_latency_ms": get_latency(
                    pipeline_result,
                    "pipeline",
                ),
            },

            "baseline": {
                "status": (baseline_result or {}).get(
                    "status"
                ),

                "payload": baseline_payload,

                "total_latency_ms": get_latency(
                    baseline_result or {},
                    "baseline",
                ),
            },

            "accuracy": accuracy_result.get(
                "accuracy"
            ),

            "agreement": agreement,
            "accuracy_score": accuracy_result.get("accuracy_score"),
            "accuracy_scoring_method": accuracy_result.get("accuracy_scoring_method"),

            "similarity": accuracy_result.get(
                "similarity"
            ),

            "similarity_metric": accuracy_result.get(
                "similarity_metric"
            ),

            # Preserve additional OCR metrics from the accuracy evaluation.
            "ocr_metrics": accuracy_result.get(
                "ocr_metrics"
            ),

            "payload_difference_bytes": (
                payload_difference
            ),

            "payload_reduction_percent": (
                payload_reduction_percent
            ),

            "measurement_complete": complete,

            "diagnostics": diagnostics,
        })

    return comparisons


# ==============================
# Final Evaluation
# ==============================

def write_evaluation_report(
    report_path,
    pipeline_results,
    baseline_results,
    comparisons,
    summary,
):
    baseline_index = {
        (result["image"], result["question"]): result
        for result in baseline_results
    }
    comparison_index = {
        (result["image"], result["question"]): result
        for result in comparisons
    }

    paired_accuracy = summary["paired_accuracy"]
    pipeline_summary = summary["pipeline"]
    baseline_summary = summary["baseline"]
    exact_agreement = paired_accuracy["agreement_accuracy_percent"]
    payload_reduction = summary["average_payload_reduction_percent"]

    def format_percent(value):
        return f"{value}%" if value is not None else "N/A"

    def format_bytes(value):
        return f"{value} bytes" if value is not None else "N/A"

    # Per-image OCR metrics are stored as ratios rather than percentages.
    def format_ocr_ratio(value):
        return f"{value * 100:.2f}%" if value is not None else "N/A"

    def format_match(value):
        if value is None:
            return "N/A"

        return "MATCH" if value else "MISMATCH"

    lines = [
        "Task-Aware vs DeepSeek Baseline",
        "=" * 34,
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "Batch Summary",
        "-" * 13,
        f"Images: {summary['total_paired_images']}",
        f"Payload-evaluated image pairs: {summary['evaluated_paired_images']}",
        f"Pipeline successful images: {sum(result.get('status') == 'SUCCESS' for result in pipeline_results)}",
        f"Baseline successful images: {sum(result.get('status') == 'SUCCESS' for result in baseline_results)}",
        f"Pipeline average end-to-end latency: {pipeline_summary['average_latency_ms']} ms",
        f"Baseline average end-to-end latency: {baseline_summary['average_latency_ms']} ms",
        f"Pipeline average total payload: {format_bytes(pipeline_summary['average_total_payload_bytes'])}",
        f"Baseline average total payload: {format_bytes(baseline_summary['average_total_payload_bytes'])}",
        f"Average payload reduction: {format_percent(payload_reduction)}",
        f"Overall accuracy: {format_percent(paired_accuracy.get('accuracy_percent'))}",
        "Primary accuracy: OCR Word F1; LIST Jaccard similarity; other tasks use legacy exact agreement.",
        f"Exact agreement: {format_percent(exact_agreement)} "
        f"({paired_accuracy['evaluated_images']} evaluated; "
        f"{paired_accuracy['matched_images']} MATCH, "
        f"{paired_accuracy['mismatched_images']} MISMATCH)",
        "Agreement/similarity compares task-aware answers with DeepSeek, "
        "not with human ground truth.",
    ]

    # Additional OCR summary uses structure-preserving normalization.
    # Legacy exact agreement remains unchanged.
    ocr_summary = paired_accuracy.get("ocr_metrics") or {}

    if ocr_summary.get("evaluated_images", 0) > 0:

        lines.extend([
            "",
            "OCR Evaluation Summary",
            "-" * 22,
            "OCR metrics use structure-preserving text normalization.",
            "Existing exact agreement uses legacy normalization.",
            "OCR scores are macro averages across evaluated images.",
            f"OCR evaluated images: {ocr_summary['evaluated_images']}",
            f"Structure-preserving exact match: {format_percent(ocr_summary.get('exact_match_percent'))}",
            f"Average word precision: {format_percent(ocr_summary.get('average_word_precision_percent'))}",
            f"Average word recall: {format_percent(ocr_summary.get('average_word_recall_percent'))}",
            f"Average word F1: {format_percent(ocr_summary.get('average_word_f1_percent'))}",
            f"Average character error rate: {format_percent(ocr_summary.get('average_character_error_rate_percent'))}",
            f"Text presence agreement: {format_percent(ocr_summary.get('text_presence_agreement_percent'))}",
            f"CER evaluated images: {ocr_summary.get('cer_evaluated_images', 0)}",
            f"CER not evaluated images: {ocr_summary.get('cer_not_evaluated_images', 0)}",
            "Both-no-text pairs receive word F1 = 100% and CER = 0%.",
            "CER is undefined when only the pipeline returns text.",
            "",
            "Text-only Evaluation",
            "-" * 20,
            "Pairs where both answers contain no readable text are excluded.",
            f"Text-only evaluated images: {ocr_summary.get('text_only_evaluated_images', 0)}",
            f"Text-only word precision: {format_percent(ocr_summary.get('text_only_word_precision_percent'))}",
            f"Text-only word recall: {format_percent(ocr_summary.get('text_only_word_recall_percent'))}",
            f"Text-only word F1: {format_percent(ocr_summary.get('text_only_word_f1_percent'))}",
            f"Text-only character error rate: {format_percent(ocr_summary.get('text_only_character_error_rate_percent'))}",
            f"Text-only CER evaluated images: {ocr_summary.get('text_only_cer_evaluated_images', 0)}",
            "",
            "Text Presence Breakdown",
            "-" * 23,
            f"Both no readable text: {ocr_summary.get('both_no_text_images', 0)}",
            f"Both have readable text: {ocr_summary.get('both_have_text_images', 0)}",
            f"Pipeline only text: {ocr_summary.get('pipeline_only_text_images', 0)}",
            f"Baseline only text: {ocr_summary.get('baseline_only_text_images', 0)}",
        ])

    ocr_validation = summary.get("ocr_validation")
    if ocr_validation is not None:
        lines.extend([
            "",
            "OCR Validation Resource Summary",
            "Successful paired pipeline runs with OCR validation applied.",
            f"OCR validated images: {ocr_validation['applied_images']}",
            f"OCR payload-evaluated images: {ocr_validation['payload_evaluated_images']}",
            f"Average OCR static payload: {format_bytes(ocr_validation['average_static_payload_bytes'])}",
            f"Average OCR runtime payload: {format_bytes(ocr_validation['average_runtime_payload_bytes'])}",
            f"Average OCR total payload: {format_bytes(ocr_validation['average_total_payload_bytes'])}",
            f"Average OCR validation latency: {ocr_validation['average_latency_ms'] if ocr_validation['average_latency_ms'] is not None else 'N/A'} ms",
            "OCR resource payload is included in the pipeline total, not added again.",
        ])

    yolo_payloads = summary.get("yolo_payloads", {})
    if yolo_payloads:
        lines.extend([
            "",
            "YOLO Payload by Model",
            "Totals use complete measurements for each model.",
            "Shared Qwen classification and model storage are counted in each logical model run.",
        ])
        entries = list(yolo_payloads["models"].items())
        entries.append(("DeepSeek baseline (full batch)", summary["baseline_payload_totals"]))
        for name, totals in entries:
            lines.extend([
                f"{name} ({totals['measured_runs']}/{totals['runs']} measured)",
                f"  Batch sum: {format_payload_breakdown(totals['total_bytes'])}",
                f"  Per-run average: {format_payload_breakdown(totals['average_bytes'])}",
            ])
            if "agreement_evaluated" in totals:
                count = totals["agreement_evaluated"]
                matches = totals["agreement_matches"]
                agreement = f"{100 * matches / count:.2f}%" if count else "N/A"
                lines.append(f"  Exact agreement vs DeepSeek: {agreement} ({matches}/{count})")

    lines.extend(["", "Per-Image Comparison", "-" * 20])

    for index, pipeline_result in enumerate(pipeline_results, start=1):
        key = (pipeline_result["image"], pipeline_result["question"])
        baseline_result = baseline_index.get(key)
        comparison = comparison_index.get(key, {})
        pipeline_payload = pipeline_result.get(
            "payload_metrics", {}
        ).get("total_payload_bytes")
        baseline_payload = (
            baseline_result.get("payload_metrics", {}).get(
                "total_payload_bytes"
            )
            if baseline_result else None
        )

        if comparison.get("agreement") is not None:
            label = "MATCH" if comparison["agreement"] else "MISMATCH"
            comparison_text = f"Exact agreement: {label}"
            if comparison.get("similarity") is not None:
                if comparison.get("similarity_metric") == "normalized_edit":
                    similarity_label = "OCR normalized edit similarity"
                else:
                    similarity_label = "Object-list Jaccard similarity"
                comparison_text += (
                    f" ({similarity_label}: "
                    f"{comparison['similarity'] * 100:.2f}%)"
                )
        elif comparison.get("similarity") is not None:
            if comparison.get("similarity_metric") == "normalized_edit":
                label = "OCR normalized edit similarity"
            else:
                label = "Object-list Jaccard similarity"
            comparison_text = f"{label}: {comparison['similarity'] * 100:.2f}%"
        elif comparison.get("accuracy") is not None:
            label = "MATCH" if comparison["accuracy"] else "MISMATCH"
            comparison_text = f"Exact agreement: {label}"
        else:
            comparison_text = "Agreement/similarity: N/A (unsupported or unparseable)"

        lines.extend([
            "",
            f"[{index}/{len(pipeline_results)}] {pipeline_result['image']}",
            f"Task: {pipeline_result.get('task_type', 'N/A')}",
            f"Route: {pipeline_result.get('route', 'N/A')}",
            f"Pipeline status: {pipeline_result.get('status', 'N/A')}",
            f"Baseline status: {(baseline_result or {}).get('status', 'N/A')}",
            f"Task-aware answer: {pipeline_result.get('answer', 'N/A')}",
            f"DeepSeek baseline answer: {(baseline_result or {}).get('answer', 'N/A')}",
            f"Accuracy score: {format_ocr_ratio(comparison.get('accuracy_score'))}",
            comparison_text,
        ])

        # Report additional OCR metrics only when they are available.
        ocr_metrics = comparison.get("ocr_metrics")

        if ocr_metrics is not None:

            lines.extend([
                f"OCR structure-preserving exact match: {format_match(ocr_metrics.get('exact_match'))}",
                f"OCR word precision: {format_ocr_ratio(ocr_metrics.get('word_precision'))}",
                f"OCR word recall: {format_ocr_ratio(ocr_metrics.get('word_recall'))}",
                f"OCR word F1: {format_ocr_ratio(ocr_metrics.get('word_f1'))}",
                f"OCR character error rate: {format_ocr_ratio(ocr_metrics.get('character_error_rate'))}",
                f"OCR text presence agreement: {format_match(ocr_metrics.get('text_presence_match'))}",
                f"OCR pipeline normalized text: {ocr_metrics.get('pipeline_normalized', 'N/A')}",
                f"OCR baseline normalized text: {ocr_metrics.get('baseline_normalized', 'N/A')}",
                f"OCR matched words: {ocr_metrics.get('matched_word_count', 'N/A')}",
                f"OCR pipeline word count: {ocr_metrics.get('pipeline_word_count', 'N/A')}",
                f"OCR baseline word count: {ocr_metrics.get('baseline_word_count', 'N/A')}",
                f"OCR character edit distance: {ocr_metrics.get('character_edit_distance', 'N/A')}",
                f"OCR pipeline character count: {ocr_metrics.get('pipeline_character_count', 'N/A')}",
                f"OCR baseline character count: {ocr_metrics.get('baseline_character_count', 'N/A')}",
            ])

        lines.extend([
            f"Pipeline total payload: {pipeline_payload if pipeline_payload is not None else 'N/A'} bytes",
            f"Baseline total payload: {baseline_payload if baseline_payload is not None else 'N/A'} bytes",
        ])

        if any(
            task.get("ocr_validation_applied") is True
            for task in pipeline_result.get("task_results", [])
        ):
            ocr_payload = ocr_payload_breakdown(pipeline_result) or {}
            lines.extend([
                f"OCR static payload: {format_bytes(ocr_payload.get('static_payload_bytes'))}",
                f"OCR runtime payload: {format_bytes(ocr_payload.get('runtime_payload_bytes'))}",
                f"OCR total payload: {format_bytes(ocr_payload.get('total_payload_bytes'))}",
                f"OCR validation latency: {pipeline_result.get('metrics', {}).get('ocr_total_latency_ms', 'N/A')} ms",
            ])

        groups = yolo_run_groups([pipeline_result])
        if groups:
            runs = [run for entries in groups.values() for run in entries]
            for run in runs:
                score, _, _ = evaluate_answer(run, baseline_result)
                agreement = "N/A" if score is None else ("MATCH" if score == 1 else "MISMATCH")
                lines.extend([
                    f"  {run['yolo_model']} | {run.get('status', 'N/A')} | {agreement}",
                    f"    Answer: {run.get('answer', run.get('error_message', 'N/A'))}",
                    f"    End-to-end latency: {get_latency(run, 'pipeline')} ms",
                    f"    Payload: {format_payload_breakdown(run.get('payload_metrics', {}))}",
                ])
            if baseline_result:
                lines.append(
                    f"  Baseline payload: {format_payload_breakdown(baseline_result.get('payload_metrics', {}))}"
                )

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def get_evaluation_report_path(output_dir):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(output_dir) / f"evaluation_report_{timestamp}.txt"

    suffix = 1
    while report_path.exists():
        report_path = (
            Path(output_dir)
            / f"evaluation_report_{timestamp}_{suffix}.txt"
        )
        suffix += 1

    return report_path


def finalize_payload(
    output_dir,
    profiles,
    accuracy,
    accuracy_results,
):

    output_dir = Path(output_dir)

    profiles = (
        profiles.get("models", profiles)
        if profiles else {}
    )

    pipeline_results = update_results(
        output_dir=output_dir,
        profiles=profiles,
        label="pipeline",
        results_name="results.json",
    )

    baseline_results = update_results(
        output_dir=output_dir,
        profiles=profiles,
        label="baseline",
        results_name="baseline_results.json",
    )

    comparisons = compare_images(
        pipeline_results,
        baseline_results,
        accuracy_results,
    )

    valid_pairs = [
        result for result in comparisons
        if result["measurement_complete"]
    ]

    pipeline_summary = summarize([
        result["pipeline"]["payload"]
        for result in valid_pairs
    ])

    baseline_summary = summarize([
        result["baseline"]["payload"]
        for result in valid_pairs
    ])

    pipeline_average = pipeline_summary[
        "average_total_payload_bytes"
    ]

    baseline_average = baseline_summary[
        "average_total_payload_bytes"
    ]

    reduction_percent = None

    if (
        pipeline_average is not None
        and baseline_average is not None
        and baseline_average > 0
    ):

        reduction_percent = round(
            (
                baseline_average
                - pipeline_average
            )
            / baseline_average
            * 100,
            3,
        )

    successful_pairs = [
        result for result in comparisons
        if (
            result["pipeline"]["status"] == "SUCCESS"
            and result["baseline"]["status"] == "SUCCESS"
        )
    ]

    valid_keys = {
        (result["image"], result["question"])
        for result in successful_pairs
    }

    paired_pipeline = [
        result for result in pipeline_results
        if (
            result["image"],
            result["question"],
        ) in valid_keys
    ]

    paired_baseline = [
        result for result in baseline_results
        if (
            result["image"],
            result["question"],
        ) in valid_keys
    ]

    pipeline_summary["latency_evaluated_images"] = len(
        paired_pipeline
    )

    baseline_summary["latency_evaluated_images"] = len(
        paired_baseline
    )

    pipeline_summary["average_latency_ms"] = (
        average_latency(
            paired_pipeline,
            "pipeline",
        )
    )

    baseline_summary["average_latency_ms"] = (
        average_latency(
            paired_baseline,
            "baseline",
        )
    )

    paired_accuracy = [
        result["agreement"]
        for result in successful_pairs
        if result["agreement"] is not None
    ]

    paired_similarity = [
        result["similarity"]
        for result in successful_pairs
        if result["similarity"] is not None
    ]
    paired_list_similarity = [
        result["similarity"]
        for result in successful_pairs
        if (
            result.get("similarity_metric") == "jaccard"
            and result["similarity"] is not None
        )
    ]
    paired_ocr_similarity = [
        result["similarity"]
        for result in successful_pairs
        if (
            result.get("similarity_metric") == "normalized_edit"
            and result["similarity"] is not None
        )
    ]

    # OCR evaluation requires successful paired answers, but does not
    # require complete payload measurements.
    paired_ocr_metrics = summarize_ocr_metrics(
        successful_pairs
    )

    summary = {
        "measurement_unit": (
            "one_image_one_question_one_request"
        ),

        "payload_definition": (
            "static_model_payload + "
            "runtime_data_payload + "
            "network_communication_payload"
        ),

        "static_accounting": (
            "count each used model once per request; "
            "no deduplication across images"
        ),

        "payload_scope": (
            "edge model storage, selected observable "
            "runtime representations, and cloud body bytes"
        ),

        "total_paired_images": sum(
            result["baseline"]["status"] is not None
            for result in comparisons
        ),

        "unmatched_pipeline_images": sum(
            result["baseline"]["status"] is None
            for result in comparisons
        ),

        "evaluated_paired_images": len(valid_pairs),

        "not_evaluated_paired_images": (
            sum(
                result["baseline"]["status"] is not None
                for result in comparisons
            ) - len(valid_pairs)
        ),

        "pipeline": pipeline_summary,

        "baseline": baseline_summary,

        "average_payload_reduction_percent": (
            reduction_percent
        ),

        "paired_accuracy": {
            **summarize_accuracy_scores(successful_pairs),
            "evaluated_images": len(
                paired_accuracy
            ),

            "matched_images": sum(paired_accuracy),

            "mismatched_images": (
                len(paired_accuracy) - sum(paired_accuracy)
            ),

            "similarity_evaluated_images": len(
                paired_similarity
            ),

            "list_similarity_evaluated_images": len(
                paired_list_similarity
            ),

            "ocr_similarity_evaluated_images": len(
                paired_ocr_similarity
            ),

            "agreement_accuracy_percent": (
                round(
                    sum(paired_accuracy)
                    / len(paired_accuracy)
                    * 100,
                    2,
                )
                if paired_accuracy else None
            ),

            "average_similarity_percent": (
                round(
                    sum(paired_list_similarity)
                    / len(paired_list_similarity)
                    * 100,
                    2,
                )
                if paired_list_similarity else None
            ),

            "average_ocr_similarity_percent": (
                round(
                    sum(paired_ocr_similarity)
                    / len(paired_ocr_similarity)
                    * 100,
                    2,
                )
                if paired_ocr_similarity else None
            ),

            # Additional OCR metrics preserve the original agreement fields.
            "ocr_metrics": paired_ocr_metrics,
        },

        "overall_accuracy": accuracy,

        "payload_diagnostics": [
            {
                "image": result["image"],
                "question": result["question"],
                **diagnostic,
            }
            for result in comparisons
            for diagnostic in result["diagnostics"]
        ],
    }

    if any("ocr_validation_enabled" in result for result in pipeline_results):
        summary["ocr_validation"] = summarize_ocr_validation(paired_pipeline)

    summary["yolo_payloads"] = yolo_payload_summary(pipeline_results, baseline_results)
    summary["baseline_payload_totals"] = payload_run_totals(baseline_results)

    report_path = get_evaluation_report_path(output_dir)
    write_evaluation_report(
        report_path,
        pipeline_results,
        baseline_results,
        comparisons,
        summary,
    )

    print(
        "\n========== Final Evaluation =========="
    )

    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=4,
        )
    )

    print("Evaluation report:", report_path)