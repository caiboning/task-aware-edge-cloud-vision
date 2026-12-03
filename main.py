import json
from pathlib import Path

from toolbar import config


# Edit these values before running the paired comparison.
IMAGE_DIR = config.DATA_DIR / "images_test_all"
OUTPUT_DIR = config.OUTPUT_DIR / "images_test_result"
PIPELINE_REPORT_NAME = "results"
BASELINE_REPORT_NAME = "baseline"


def configure_paths():
    image_dir = Path(IMAGE_DIR).expanduser()
    output_dir = Path(OUTPUT_DIR).expanduser()

    if not image_dir.is_absolute():
        image_dir = config.ROOT / image_dir
    if not output_dir.is_absolute():
        output_dir = config.ROOT / output_dir

    config.IMAGE_DIR = image_dir
    config.PIPELINE_OUTPUT_DIR = output_dir
    config.PIPELINE_CROP_DIR = output_dir / "crops"
    config.PIPELINE_YOLO_DIR = output_dir / "yolo_detections"
    config.PIPELINE_RESULTS = output_dir / "results.json"
    config.PIPELINE_TEXT = output_dir / "results.txt"
    config.PIPELINE_LOG = output_dir / "pipeline.log"


def main():
    configure_paths()

    from baseline import find_images, run_baseline
    from pipeline import run_batch as run_task_aware_pipeline
    from toolbar.accuracy import run_accuracy
    from toolbar.logger import get_logger
    from toolbar.model_profiles import refresh_profiles
    from toolbar.payload_totals import finalize_payload

    logger = get_logger()

    question = input("Question: ").strip()

    if not question:
        logger.warning("Question cannot be empty")
        return

    image_paths = find_images()
    if not image_paths:
        logger.warning("No supported images found in %s", config.IMAGE_DIR)
        return

    print(f"Question: {question}")
    print(f"Image directory: {config.IMAGE_DIR}")
    print(f"Output directory: {config.PIPELINE_OUTPUT_DIR}")
    print(f"Found {len(image_paths)} images.")

    profiles = refresh_profiles()

    print("\n========== Task-aware pipeline ==========")
    run_task_aware_pipeline(
        question=question,
        image_paths=image_paths,
        report_name=PIPELINE_REPORT_NAME
    )

    pipeline_results = json.loads(
        config.PIPELINE_RESULTS.read_text(encoding="utf-8")
    )

    print("\n========== Full-image DeepSeek baseline ==========")
    run_baseline(
        question=question,
        image_paths=image_paths,
        report_name=BASELINE_REPORT_NAME,
        pipeline_results=pipeline_results
    )

    accuracy, accuracy_results = run_accuracy(
        config.PIPELINE_OUTPUT_DIR
    )

    finalize_payload(
        config.PIPELINE_OUTPUT_DIR,
        profiles,
        accuracy,
        accuracy_results,
    )

if __name__ == "__main__":
    main()