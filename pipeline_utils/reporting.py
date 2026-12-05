import json
from pathlib import Path
from datetime import datetime

from toolbar import config
from toolbar.logger import get_logger
from toolbar.model_profiles import ncnn_profile
from toolbar.payload_totals import model_key, yolo_run_groups
from models.DEEPSEEK.deepseek import DEEPSEEK_MODEL
from pipeline_utils.metrics import yolo_latency_summary

logger = get_logger()

def get_report_path(report_name):
    """Create a unique report path for this pipeline run."""

    report_name = Path(report_name)
    if (
        report_name.name != str(report_name)
        or report_name.stem in {"", ".", ".."}
    ):
        raise ValueError(
            "Report name must be a filename or filename stem, "
            "not a path."
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_stem = report_name.stem
    report_path = (
        config.PIPELINE_TEXT.parent
        / f"{report_stem}_{timestamp}.txt"
    )

    suffix = 1
    while report_path.exists():
        report_path = (
            config.PIPELINE_TEXT.parent
            / f"{report_stem}_{timestamp}_{suffix}.txt"
        )
        suffix += 1

    return report_path

def format_route(route, models, requested_route=None):
    """Format a route with its model names and any fallback information."""

    formatted = route
    if models:
        formatted += f" -> {' + '.join(models)}"
    if requested_route and requested_route != route:
        formatted += f" [fallback from {requested_route}]"
    return formatted


def format_total_payload(metrics):
    total_bytes = metrics.get("edge_cloud_total_bytes")
    size = f"{total_bytes} bytes" if total_bytes is not None else "N/A"
    return f"Edge-to-cloud payload (actual request + response bodies): {size}"


def write_text_report(results, summary, report_path):
    """Write a readable batch report alongside the JSON outputs."""

    lines = [
        "Task-Aware Vision Pipeline Report",
        "=" * 34,
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Question: {summary['question']}",
        "",
        "Batch Summary",
        "-" * 13,
        f"Images: {summary['total_images']}",
        f"Successful: {summary['successful_images']}",
        f"Failed: {summary['failed_images']}",
        f"Success rate: {summary['success_rate_percent']}%",
        f"Routes: {json.dumps(summary['route_counts'], ensure_ascii=False)}",
        f"Task types: {json.dumps(summary['task_counts'], ensure_ascii=False)}",
        f"OCR validation enabled: {summary.get('ocr_validation_enabled', False)}",
        f"OCR validated tasks: {summary.get('ocr_validation_applied_tasks', 0)}",
        f"OCR statuses: {json.dumps(summary.get('ocr_validation_status_counts', {}))}",
        f"OCR manual review tasks: {summary.get('ocr_manual_review_tasks', 0)}",
        f"Average end-to-end latency: {summary['average_latency_ms']} ms",
        f"Average estimated Edge-to-Cloud request bytes: "
        f"{summary['average_edge_to_cloud_bytes']} bytes",
        "Local Qwen/YOLO/SmolVLM processing contributes 0 bytes. "
        "Crop routes upload the detected crop to DeepSeek; payload is an "
        "estimated serialized request body, excluding HTTP headers, TLS "
        "overhead, and response traffic.",
        "",
        "Models",
        "-" * 6,
        f"Qwen: {summary['qwen_model']}",
        f"YOLO: {Path(summary['yolo_model']).name}",
        f"SmolVLM: {summary['vlm_model']}",
        f"DeepSeek: {summary['deepseek_model']}",
    ]
    lines.extend(
        f"  {stage}: {latency} ms"
        for stage, latency in summary[
            "average_component_latency_ms"
        ].items()
    )
    groups = yolo_run_groups(results)
    if groups:
        lines.extend(["", "YOLO Model Parameters and Batch Latency"])
        for model_path in (config.YOLO_MODEL, *config.YOLO_COMPARISON_MODELS):
            model = model_path.name
            if model not in groups:
                continue
            key = model_key({"stage": "yolo_detection", "model": model})
            profile = ncnn_profile(key, model_path)
            runs = groups[model]
            lines.extend([
                f"{model}",
                f"  Parameters: {profile.get('parameter_count') or 'N/A'}",
                f"  Parameter basis: {profile.get('parameter_count_basis', 'N/A')}",
                f"  Format: {profile.get('model_format', 'N/A')}",
                f"  Input resolution: {profile.get('input_resolution') or 'N/A'}",
                f"  Weights: {profile.get('weight_size_bytes') or 'N/A'} bytes",
                f"  Deployment size: {profile.get('total_model_size_bytes') or 'N/A'} bytes",
                f"  Device: {config.YOLO_DEVICE}, confidence threshold: {config.YOLO_CONF}",
                f"  {yolo_latency_summary(runs)}",
            ])

    lines.extend([
        "",
        "Per-Image Results",
        "-" * 17,
    ])

    for index, result in enumerate(results, start=1):
        lines.extend([
            "",
            f"[{index}/{len(results)}] {result['image']}",
            f"Status: {result.get('status', 'UNKNOWN')}",
        ])

        if result.get("status") == "FAILED":
            lines.extend([
                f"Error: {result.get('error_type', 'Error')}",
                f"Details: {result.get('error_message', 'No details')}",
            ])
            continue

        metrics = result["metrics"]
        lines.extend([
            f"Task: {result['task_type']}",
            f"Route: {format_route(result['route'], result.get('models', []), result.get('requested_route'))}",
            f"Target: {result.get('target_class') or 'N/A'}",
            f"Answer: {result['answer']}",
        ])
        if result.get("used_image") != "NONE":
            lines.append(f"Image used: {result['used_image']}")
        if result.get("used_crop_path"):
            lines.append(f"Crop output: {result['used_crop_path']}")

        task_results = result.get("task_results", [])
        if len(task_results) > 1:
            lines.append("Task answers:")
            for task_index, task in enumerate(task_results, start=1):
                lines.append(
                    f"  {task_index}. {task['task_type']} "
                    f"({format_route(task['route'], task.get('models', []), task.get('requested_route'))}): "
                    f"{task['answer']}"
                )
                if task.get("used_image") != "NONE":
                    lines.append(
                        f"     Image used: {task['used_image']}"
                    )
                if task.get("used_crop_path"):
                    lines.append(
                        f"     Crop output: {task['used_crop_path']}"
                    )

        lines.extend([
            f"Latency: {metrics['total_latency_ms']} ms "
            f"(image load {metrics['image_load_latency_ms']} ms, "
            f"Qwen load {metrics['llm_model_load_latency_ms']} ms, "
            f"Qwen inference {metrics['llm_latency_ms']} ms, "
            f"router {metrics['router_latency_ms']} ms, "
            f"YOLO load {metrics['yolo_model_load_latency_ms']} ms, "
            f"YOLO inference {metrics['yolo_latency_ms']} ms, "
            f"crop {metrics['crop_latency_ms']} ms, "
            f"SmolVLM setup {metrics['vlm_preparation_latency_ms']} ms, "
            f"SmolVLM call {metrics['vlm_latency_ms']} ms, "
            f"DeepSeek setup {metrics['cloud_preparation_latency_ms']} ms, "
            f"DeepSeek API {metrics['cloud_latency_ms']} ms, "
            f"OCR validation {metrics.get('ocr_total_latency_ms', 0)} ms, "
            f"other {metrics['other_latency_ms']} ms)",
            "Edge-to-cloud payload (estimated request body): "
            f"{metrics['edge_to_cloud_bytes']} bytes",
            format_total_payload(metrics),
        ])
        lines.extend(ocr_result_lines(result))
        if result.get("yolo_model"):
            for model_result in (result, *result.get("yolo_comparisons", [])):
                lines.extend(yolo_result_lines(model_result))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

def ocr_result_lines(result):
    for index, task in enumerate(result.get("task_results", []), start=1):
        metadata = task.get("ocr_metadata")
        if not task.get("ocr_validation_applied") or metadata is None:
            continue
        yield f"OCR validation (task {index}): {metadata['status']}"
        yield f"  Reason: {metadata['reason']}"
        yield f"  Detected regions: {metadata['detected_region_count']}"
        yield f"  Valid regions: {metadata['valid_region_count']}"
        yield f"  Rejected regions: {metadata['rejected_region_count']}"
        yield f"  Manual review required: {metadata['manual_review_required']}"
        yield f"  Accuracy eligible: {metadata['accuracy_eligible']}"
        for field, value in task["ocr_latency_metrics"].items():
            yield f"  {field}: {value:.2f} ms"

def yolo_result_lines(result):
    yield f"YOLO model: {result['yolo_model']}"
    if "error_message" in result:
        yield f"  Failed: {result['error_message']}"
        return

    yield f"  Route: {result['route']}"
    yield f"  Answer: {result['answer']}"
    yield f"  Detected objects: {len(result['detections'])}"
    yield f"  YOLO model load: {result['metrics']['yolo_model_load_latency_ms']} ms"
    yield f"  YOLO inference: {result['metrics']['yolo_latency_ms']} ms"
    yield f"  End-to-end latency: {result['metrics']['total_latency_ms']} ms"
    yield f"  Detection image: {result['yolo_image_path']}"
    if result.get("used_crop_path"):
        yield f"  Crop output: {result['used_crop_path']}"

def print_batch_header(image_paths, routing_context, compare_models):
    print(f"\nFound {len(image_paths)} images.")
    print("Routing strategy:", "device_aware" if routing_context is not None else "fixed")
    print("YOLO comparisons:", compare_models)
    print("Configured YOLO candidates:", ", ".join(
        path.name for path in (config.YOLO_MODEL, *config.YOLO_COMPARISON_MODELS)
    ))
    print("VLM Model:", config.VLM_MODEL)
    print("DeepSeek Model:", DEEPSEEK_MODEL)

def log_batch_result(image_name, result):
    logger.info(
        "SUCCESS | Image: %s | "
        "Task: %s | Route: %s | "
        "Latency: %.2f ms",
        image_name,
        result["task_type"],
        format_route(
            result["route"],
            result["models"],
            result["requested_route"]
        ),
        result["metrics"]["total_latency_ms"]
    )

    print("Answer:", result["answer"])
    print("Task Type:", result["task_type"])
    print(
        "Route:",
        format_route(
            result["route"],
            result["models"],
            result["requested_route"]
        )
    )
    print("Used Image:", result["used_image"])
    print("Target Class:", result["target_class"])
    print(
        "Generated Crops:",
        len(result["crop_paths"])
    )
    print(
        "Latency:",
        result["metrics"]["total_latency_ms"],
        "ms"
    )
    print(
        "Edge-to-cloud payload (estimated request body):",
        result["metrics"]["edge_to_cloud_bytes"],
        "bytes"
    )
    print(format_total_payload(result["metrics"]))
    for line in ocr_result_lines(result):
        print(line)
    if result["yolo_model"]:
        for model_result in (result, *result.get("yolo_comparisons", [])):
            print("\n".join(yolo_result_lines(model_result)))

def save_results(all_results):
    with open(
        config.PIPELINE_RESULTS,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            all_results,
            f,
            indent=4,
            ensure_ascii=False
        )

def print_batch_summary(summary, report_path):
    print("\n========== Pipeline Summary ==========")

    display_summary = {
        key: value
        for key, value in summary.items()
        if key not in {"total_generated_crops", "crop_fallbacks"}
    }
    print(
        json.dumps(
            display_summary,
            indent=4,
            ensure_ascii=False
        )
    )

    print("\nResults saved to:")
    print(config.PIPELINE_OUTPUT_DIR)
    print("Readable report:", report_path)