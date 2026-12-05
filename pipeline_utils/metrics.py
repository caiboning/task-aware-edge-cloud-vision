from collections import Counter

from toolbar import config
from models.DEEPSEEK.deepseek import DEEPSEEK_MODEL

def yolo_latency_summary(runs):
    successful = [run for run in runs if run.get("status") == "SUCCESS"]
    if not successful:
        return f"0/{len(runs)} successful; latency N/A"
    yolo_ms = sum(run["metrics"]["yolo_latency_ms"] for run in successful)
    end_to_end_ms = sum(run["metrics"]["total_latency_ms"] for run in successful)
    count = len(successful)
    return (
        f"{count}/{len(runs)} successful; YOLO total {yolo_ms:.2f} ms, "
        f"average {yolo_ms / count:.2f} ms; end-to-end total {end_to_end_ms:.2f} ms, "
        f"average {end_to_end_ms / count:.2f} ms"
    )

OCR_LATENCY_FIELDS = (
    "ocr_model_load_latency_ms",
    "ocr_text_detection_latency_ms",
    "ocr_region_assessment_latency_ms",
    "ocr_dual_validation_latency_ms",
    "ocr_total_latency_ms",
)

def build_metrics(
    total_latency, image_load_latency, llm_model_load_latency,
    llm_latency, router_latency, yolo_model_load_latency, yolo_latency,
    crop_latency, vlm_preparation_latency, vlm_latency,
    cloud_preparation_latency, cloud_latency, edge_to_cloud_bytes,
    task_results=()
):
    ocr_latency = {
        field: sum(
            task.get("ocr_latency_metrics", {}).get(field, 0.0)
            for task in task_results
        )
        for field in OCR_LATENCY_FIELDS
    }
    measured_stage_latency = sum((
        image_load_latency,
        llm_model_load_latency,
        llm_latency,
        router_latency,
        yolo_model_load_latency,
        yolo_latency,
        crop_latency,
        vlm_preparation_latency,
        vlm_latency,
        cloud_preparation_latency,
        cloud_latency,
        ocr_latency["ocr_total_latency_ms"] / 1000
    ))

    metrics = {
        "image_load_latency_ms": round(
            image_load_latency * 1000, 2
        ),
        "llm_model_load_latency_ms": round(
            llm_model_load_latency * 1000, 2
        ),
        "llm_latency_ms": round(
            llm_latency * 1000, 2
        ),
        "yolo_model_load_latency_ms": round(
            yolo_model_load_latency * 1000, 2
        ),
        "yolo_latency_ms": round(
            yolo_latency * 1000, 2
        ),
        "crop_latency_ms": round(
            crop_latency * 1000, 2
        ),
        "router_latency_ms": round(
            router_latency * 1000, 2
        ),
        "vlm_latency_ms": round(
            vlm_latency * 1000, 2
        ),
        "vlm_preparation_latency_ms": round(
            vlm_preparation_latency * 1000, 2
        ),
        "cloud_latency_ms": round(
            cloud_latency * 1000, 2
        ),
        "cloud_preparation_latency_ms": round(
            cloud_preparation_latency * 1000, 2
        ),
        **{field: round(value, 2) for field, value in ocr_latency.items()},
        "total_latency_ms": round(
            total_latency * 1000, 2
        ),
        "other_latency_ms": round(
            max(0.0, total_latency - measured_stage_latency) * 1000,
            2
        ),
        "edge_to_cloud_bytes": edge_to_cloud_bytes
    }
    return metrics

def build_batch_summary(question, image_paths, all_results):
    successful_results = [
        r for r in all_results
        if r.get("status") == "SUCCESS"
    ]

    total_success = len(successful_results)
    total_failed = len(image_paths) - total_success

    route_counts = dict(
        Counter(
            r["route"]
            for r in successful_results
        )
    )

    task_counts = dict(
        Counter(
            r["task_type"]
            for r in successful_results
        )
    )

    crop_counts = dict(
        Counter(
            info["method"]
            for r in successful_results
            for info in r["crop_info"].values()
            if info["status"] == "SUCCESS"
        )
    )

    crop_fallbacks = sum(
        1
        for r in successful_results
        for info in r["crop_info"].values()
        if info["status"] == "FALLBACK"
    )

    total_generated_crops = sum(
        len(r["crop_paths"])
        for r in successful_results
    )

    average_latency = (
        sum(
            r["metrics"]["total_latency_ms"]
            for r in successful_results
        ) / total_success
        if total_success else 0
    )
    latency_components = {
        "image_load": "image_load_latency_ms",
        "qwen_model_load": "llm_model_load_latency_ms",
        "qwen_inference": "llm_latency_ms",
        "router": "router_latency_ms",
        "yolo_model_load": "yolo_model_load_latency_ms",
        "yolo_inference": "yolo_latency_ms",
        "crop_generation": "crop_latency_ms",
        "smolvlm_preparation": "vlm_preparation_latency_ms",
        "smolvlm_call": "vlm_latency_ms",
        "deepseek_preparation": "cloud_preparation_latency_ms",
        "deepseek_api": "cloud_latency_ms",
        "ocr_validation": "ocr_total_latency_ms",
        "other_pipeline": "other_latency_ms",
        "total": "total_latency_ms"
    }
    average_component_latency = {
        stage: round(
            sum(
                result["metrics"].get(metric, 0) if metric in OCR_LATENCY_FIELDS
                else result["metrics"][metric]
                for result in successful_results
            ) / total_success,
            2
        ) if total_success else 0
        for stage, metric in latency_components.items()
    }

    ocr_tasks = [
        task
        for result in successful_results
        for task in result.get("task_results", [])
        if task.get("ocr_validation_applied")
    ]
    ocr_status_counts = dict(Counter(
        task["ocr_metadata"]["status"] for task in ocr_tasks
    ))
    total_edge_to_cloud_bytes = sum(
        result["metrics"]["edge_to_cloud_bytes"]
        for result in successful_results
    )
    average_edge_to_cloud_bytes = (
        total_edge_to_cloud_bytes / total_success
        if total_success else 0
    )
    # --------------------------
    # Step 5: Build Summary
    # --------------------------

    summary = {
        "question": question,
        "total_images": len(image_paths),
        "successful_images": total_success,
        "failed_images": total_failed,
        "success_rate_percent": round(
            total_success / len(image_paths) * 100, 2
        ),
        "route_counts": route_counts,
        "task_counts": task_counts,
        "crop_counts": crop_counts,
        "ocr_validation_enabled": config.OCR_VALIDATION_ENABLED,
        "ocr_validation_applied_tasks": len(ocr_tasks),
        "ocr_validation_status_counts": ocr_status_counts,
        "ocr_manual_review_tasks": sum(
            task["ocr_metadata"]["manual_review_required"] for task in ocr_tasks
        ),
        "total_generated_crops": total_generated_crops,
        "crop_fallbacks": crop_fallbacks,
        "average_latency_ms": round(
            average_latency, 2
        ),
        "average_component_latency_ms": average_component_latency,
        "total_edge_to_cloud_bytes": total_edge_to_cloud_bytes,
        "average_edge_to_cloud_bytes": round(
            average_edge_to_cloud_bytes, 2
        ),
        "qwen_model": "Qwen3-0.6B",
        "yolo_model": str(config.YOLO_MODEL),
        "vlm_model": config.VLM_MODEL,
        "deepseek_model": DEEPSEEK_MODEL,
        "crop_iou_threshold": config.CROP_IOU_THRESHOLD
    }
    return summary