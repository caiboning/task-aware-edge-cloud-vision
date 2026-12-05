import time
from pathlib import Path
from datetime import datetime

from PIL import Image

from toolbar import config
from toolbar.logger import get_logger
from toolbar.profiler import profile_pipeline
from toolbar.crop import generate_crops
from pipeline_utils import model_manager
from pipeline_utils.model_manager import get_llm, get_detector
from pipeline_utils.routing import create_routing_context, choose_device_route, route_models, plan_routes
from pipeline_utils.reporting import (
    get_report_path, format_route, format_total_payload, write_text_report,
    yolo_result_lines, print_batch_header, log_batch_result, save_results,
    print_batch_summary
)
from pipeline_utils.image_outputs import save_yolo_visualization, save_crops
from pipeline_utils.metrics import build_metrics, build_batch_summary, yolo_latency_summary
from pipeline_utils.task_execution import execute_tasks
from pipeline_utils.yolo_comparison import compare_yolo_models as run_yolo_comparisons


# ==============================
# Initialization
# ==============================

logger = get_logger()


# ==============================
# Main Pipeline
# ==============================
@profile_pipeline
def run_pipeline(image_path, question, *, yolo_model=None, task_plan=None, routing_context=None):
    """
    Pipeline:

        1. Load Image
        2. Qwen Semantic Classification
        3. Task Router
        4. YOLO Detection and Crops when needed
        5. Answer with YOLO, SmolVLM, or DeepSeek
        6. Metrics
    """

    if routing_context is not None and (yolo_model is not None or task_plan is not None):
        raise ValueError("Device-aware routing cannot reuse a task plan or force a YOLO model.")

    image_path = Path(image_path).resolve()
    total_start = time.perf_counter()

    # --------------------------
    # Step 1: Load Image
    # --------------------------

    image_load_start = time.perf_counter()
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    image_load_latency = time.perf_counter() - image_load_start

    relative_path = image_path.relative_to(
        config.IMAGE_DIR.resolve()
    )

    # --------------------------
    # Step 2: Qwen Classification
    # --------------------------

    llm_model_load_latency = 0.0
    llm_latency = 0.0
    if task_plan is None:
        if model_manager.llm is None:
            llm_model_load_start = time.perf_counter()
            llm_model = get_llm()
            llm_model_load_latency = time.perf_counter() - llm_model_load_start
        else:
            llm_model = model_manager.llm

        llm_start = time.perf_counter()
        task_plan = llm_model.understand_task(question)
        llm_latency = time.perf_counter() - llm_start

    # --------------------------
    # Step 3: Task Router
    # --------------------------

    decisions, selection, vlm_model_id, yolo_model, router_latency = plan_routes(
        task_plan, question, routing_context, yolo_model
    )

    detections = []
    yolo_latency = 0.0
    yolo_model_load_latency = 0.0
    yolo_image_path = None
    crops = {}
    crop_info = {}
    crop_paths = {}
    crop_latency = 0.0

    needs_yolo = any(
        decision["route"] in ("DETECTIONS", "CROP")
        for decision in decisions
    )

    if needs_yolo:
        yolo_model = yolo_model or config.YOLO_MODEL
        artifact_path = relative_path
        if yolo_model != config.YOLO_MODEL:
            artifact_path = Path(yolo_model.name) / relative_path

        if yolo_model not in model_manager.detectors:
            yolo_model_load_start = time.perf_counter()
            yolo_detector = get_detector(yolo_model)
            yolo_model_load_latency = time.perf_counter() - yolo_model_load_start
        else:
            yolo_detector = model_manager.detectors[yolo_model]

        detections, yolo_latency, raw_result = (
            yolo_detector.detect(
                image,
                return_result=True
            )
        )

        yolo_image_path = save_yolo_visualization(
            raw_result,
            artifact_path
        )

        logger.info(
            "YOLO DETECTION | Image: %s | Objects: %d",
            relative_path,
            len(detections)
        )

        if any(decision["route"] == "CROP" for decision in decisions):
            # --------------------------
            # Step 5: Generate Crops
            # --------------------------

            crop_start = time.perf_counter()

            crops, crop_info = generate_crops(
                image,
                detections
            )

            crop_paths = save_crops(
                crops,
                artifact_path
            )

            crop_latency = (
                time.perf_counter() - crop_start
            )

            for class_name, info in crop_info.items():

                if info["status"] == "SUCCESS":

                    logger.info(
                        "CROP SUCCESS | Image: %s | "
                        "Class: %s | Method: %s",
                        relative_path,
                        class_name,
                        info["method"]
                    )

                else:

                    logger.warning(
                        "CROP FALLBACK | Image: %s | "
                        "Class: %s | Reason: %s",
                        relative_path,
                        class_name,
                        info["reason"]
                    )

    # --------------------------
    # Step 6: Answer
    # --------------------------

    (
        task_results, used_image, used_crop_path, vlm_latency,
        vlm_preparation_latency, cloud_latency, cloud_preparation_latency,
        edge_to_cloud_bytes
    ) = execute_tasks(
        decisions, question, image, detections, crops, crop_paths,
        relative_path, routing_context, selection, vlm_model_id
    )

    # --------------------------
    # Combine Task Answers
    # --------------------------

    if len(task_results) == 1:

        answer = task_results[0]["answer"]

    else:

        answer = "\n".join(
            f"{i}. {item['answer']}"
            for i, item in enumerate(
                task_results,
                start=1
            )
        )

    if len(task_results) == 1:

        requested_route = (
            task_results[0]["requested_route"]
        )

        route = task_results[0]["route"]
        task_type = task_results[0]["task_type"]

        target_class = (
            task_results[0]["target_class"]
        )

    else:

        requested_route = "MULTI_TASK"
        route = "MULTI_TASK"
        task_type = "MULTI_TASK"
        target_class = None

    models = list(dict.fromkeys(
        model
        for task in task_results
        for model in task["models"]
    ))

    # --------------------------
    # Step 7: Validate Answer
    # --------------------------

    if not str(answer).strip():
        raise ValueError(
            "Model returned an empty answer"
        )

    # --------------------------
    # Step 8: Metrics
    # --------------------------

    total_latency = (
        time.perf_counter() - total_start
    )

    metrics = build_metrics(
        total_latency, image_load_latency, llm_model_load_latency,
        llm_latency, router_latency, yolo_model_load_latency, yolo_latency,
        crop_latency, vlm_preparation_latency, vlm_latency,
        cloud_preparation_latency, cloud_latency, edge_to_cloud_bytes,
        task_results=task_results
    )

    # --------------------------
    # Step 9: Output
    # --------------------------

    statuses = [
        task["status"]
        for task in task_results
    ]

    if all(s == "SUCCESS" for s in statuses):
        status = "SUCCESS"

    elif any(s == "SUCCESS" for s in statuses):
        status = "PARTIAL_SUCCESS"

    else:
        status = "FAILED"

    return {
        "image": str(relative_path),
        "question": question,
        "task_plan": task_plan,
        "decisions": decisions,
        "routing_strategy": "device_aware" if routing_context is not None else "fixed",
        "device_selection": selection,
        "task_results": task_results,
        "ocr_validation_enabled": config.OCR_VALIDATION_ENABLED,
        **({"ocr_metadata": task_results[0]["ocr_metadata"]}
           if len(task_results) == 1 and "ocr_metadata" in task_results[0]
           else {}),
        "answer": answer,
        "requested_route": requested_route,
        "route": route,
        "models": models,
        "task_type": task_type,
        "target_class": target_class,
        "used_image": used_image,
        "used_crop_path": used_crop_path,
        "detections": detections,
        "yolo_model": yolo_model.name if needs_yolo else None,
        "yolo_image_path": yolo_image_path,
        "crop_info": crop_info,
        "crop_paths": crop_paths,
        "metrics": metrics,
        "status": status
    }

# ==============================
# Batch Pipeline Runner
# ==============================

def compare_yolo_models(image_path, question, result):
    return run_yolo_comparisons(image_path, question, result, run_pipeline)


def run_batch(question, image_paths, report_name="results", *, routing_context=None, compare_models=True):
    if routing_context is not None and compare_models:
        raise ValueError("Device-aware routing cannot run YOLO comparisons.")
    image_paths = list(image_paths)
    report_path = get_report_path(report_name)
    question = question.strip() if question else ""

    if not image_paths:
        logger.warning(
            "No supported images found in %s",
            config.IMAGE_DIR
        )
        return

    print_batch_header(image_paths, routing_context, compare_models)

    if not question:
        logger.warning("No question entered")
        return

    # --------------------------
    # Step 1: Output Directories
    # --------------------------

    for directory in [
        config.PIPELINE_OUTPUT_DIR,
        config.PIPELINE_CROP_DIR,
        config.PIPELINE_YOLO_DIR
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    all_results = []

    logger.info("=" * 50)
    logger.info("Pipeline batch started")
    logger.info("Question: %s", question)
    logger.info("Total images: %d", len(image_paths))

    # --------------------------
    # Step 2: Batch Processing
    # --------------------------

    for index, image_path in enumerate(
        image_paths,
        start=1
    ):

        image_name = str(
            image_path.relative_to(
                config.IMAGE_DIR
            )
        )

        print(
            f"\n[{index}/{len(image_paths)}] "
            f"Processing: {image_name}"
        )

        try:

            result = run_pipeline(
                image_path,
                question,
                **({"routing_context": routing_context} if routing_context is not None else {})
            )

            if compare_models and result["yolo_model"]:
                result["yolo_comparisons"] = compare_yolo_models(
                    image_path, question, result
                )

            all_results.append(result)

            log_batch_result(image_name, result)

        except Exception as e:

            error_record = {
                "image": image_name,
                "question": question,
                "timestamp": datetime.now().isoformat(),
                "error_type": type(e).__name__,
                "error_message": str(e)
            }

            all_results.append({
                **error_record,
                "status": "FAILED"
            })

            logger.exception(
                "FAILED | Image: %s",
                image_name
            )

            continue

    # --------------------------
    # Step 3: Save Results
    # --------------------------

    save_results(all_results)

    # --------------------------
    # Step 4: Summary
    # --------------------------

    summary = build_batch_summary(question, image_paths, all_results)

    write_text_report(
        all_results,
        summary,
        report_path
    )

    logger.info(
        "Batch completed | Success: %d | "
        "Failed: %d | Generated Crops: %d",
        summary["successful_images"],
        summary["failed_images"],
        summary["total_generated_crops"]
    )

    # --------------------------
    # Step 7: Print Summary
    # --------------------------

    print_batch_summary(summary, report_path)
    return summary