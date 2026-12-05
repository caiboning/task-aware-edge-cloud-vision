from toolbar import config
from toolbar.logger import get_logger

logger = get_logger()

def compare_yolo_models(image_path, question, result, run_pipeline):
    comparisons = []
    for model_path in config.YOLO_COMPARISON_MODELS:
        if model_path == config.YOLO_MODEL:
            continue
        try:
            comparison = run_pipeline(
                image_path, question, yolo_model=model_path,
                task_plan=result["task_plan"],
            )
        except Exception as error:
            logger.exception("YOLO comparison failed | Model: %s", model_path.name)
            comparison = {
                "yolo_model": model_path.name,
                "status": "FAILED",
                "error_message": str(error),
            }
        if "runtime_metrics" in comparison:
            # Attribute the shared classification to each logical model variant.
            shared = [
                stage for stage in result["runtime_metrics"]
                if stage["stage"] == "qwen_classification"
            ]
            comparison["runtime_metrics"] = shared + comparison["runtime_metrics"]
        comparisons.append(comparison)
    return comparisons