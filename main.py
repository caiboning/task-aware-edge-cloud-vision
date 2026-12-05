import argparse
import json
from datetime import datetime
from pathlib import Path

from toolbar import config


# Edit these values before running the paired comparison.
IMAGE_DIR = config.DATA_DIR / "images_test"
OUTPUT_DIR = config.OUTPUT_DIR / "images_test_result"
PIPELINE_REPORT_NAME = "results"
BASELINE_REPORT_NAME = "baseline"


def configure_paths(image_dir=None, output_dir=None):
    image_dir = Path(image_dir or IMAGE_DIR).expanduser()
    output_dir = Path(output_dir or OUTPUT_DIR).expanduser()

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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the task-aware edge-cloud vision pipeline."
    )

    parser.add_argument("--strategy", choices=["cloud-only", "fixed", "device-aware"], default="fixed")
    parser.add_argument("--mode", choices=["normal", "benchmark"], default="benchmark")
    parser.add_argument("--question")
    parser.add_argument("--image-dir", type=Path, default=IMAGE_DIR)
    parser.add_argument("--profile-dir", type=Path,
                        help="Calibration root, categories directory, or a direct profile directory. "
                             "Default: outputs/jetson_calibration for device-aware; outputs otherwise.")
    parser.add_argument("--vlm-model", choices=config.VLM_COMPARISON_MODELS)
    parser.add_argument("--yolo-model", choices=["YOLO11n", "YOLO11s", "YOLOv8n"])
    parser.add_argument("--compare-yolo", action="store_true",
                        help="Run additional YOLO models in fixed benchmark mode.")
    parser.add_argument("--network", choices=["unknown", "available", "unavailable"], default="unknown")
    parser.add_argument("--allow-unverified-cloud", action="store_true")
    parser.add_argument("--ocr-validation", action=argparse.BooleanOptionalAction,
                        default=config.OCR_VALIDATION_ENABLED,
                        help="Enable or disable local OCR dual validation.")

    args = parser.parse_args(argv)

    if args.compare_yolo and (args.strategy != "fixed" or args.mode != "benchmark"):
        parser.error("--compare-yolo requires fixed benchmark mode.")

    if (args.vlm_model is not None or args.yolo_model is not None) and args.strategy != "fixed":
        parser.error("Model overrides require the fixed strategy.")

    if (args.allow_unverified_cloud or args.network != "unknown") and args.strategy != "device-aware":
        parser.error("Network routing options require device-aware routing.")

    return args


def configure_models(args):
    if args.vlm_model is not None:
        config.VLM_MODEL = args.vlm_model

    if args.yolo_model is not None:
        names = {
            "YOLO11n": "yolo11n_ncnn_model",
            "YOLO11s": "yolo11s_ncnn_model",
            "YOLOv8n": "yolov8n_ncnn_model",
        }

        root = config.YOLO_MODEL.parent

        config.YOLO_MODEL = root / names[args.yolo_model]

        config.YOLO_COMPARISON_MODELS = tuple(
            root / folder for name, folder in names.items()
            if name != args.yolo_model
        )


def main(argv=None):
    args = parse_args(argv)
    configure_models(args)
    config.OCR_VALIDATION_ENABLED = args.ocr_validation

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    configure_paths(args.image_dir, Path(OUTPUT_DIR) / args.strategy / args.mode / timestamp)

    from baseline import find_images, run_baseline
    from toolbar.validated_accuracy import run_validated_accuracy
    from toolbar.logger import get_logger
    from toolbar.model_profiles import refresh_profiles
    from toolbar.payload_totals import finalize_payload, update_results, payload_run_totals
    from toolbar.performance_profiles import associate_performance_results

    logger = get_logger()

    question = (args.question if args.question is not None else input("Question: ")).strip()

    if not question:
        logger.warning("Question cannot be empty")
        return

    image_paths = find_images()
    if not image_paths:
        logger.warning("No supported images found in %s", config.IMAGE_DIR)
        return

    print(f"Question: {question}")
    print(f"Strategy: {args.strategy}")
    print(f"Mode: {args.mode}")
    print(f"OCR validation: {'Enabled' if config.OCR_VALIDATION_ENABLED and args.strategy != 'cloud-only' else 'Disabled'}")
    print(f"Image directory: {config.IMAGE_DIR}")
    print(f"Output directory: {config.PIPELINE_OUTPUT_DIR}")
    print(f"Found {len(image_paths)} images.")

    # Cloud-only inference.
    if args.strategy == "cloud-only":
        print("\n========== Full-image DeepSeek ==========")

        run_baseline(
            question=question,
            image_paths=image_paths,
            report_name=BASELINE_REPORT_NAME
        )

        results = update_results(
            config.PIPELINE_OUTPUT_DIR, {}, "baseline", "baseline_results.json"
        )

        print("\n========== Payload Summary ==========")
        print(json.dumps(payload_run_totals(results), indent=4))
        return

    from pipeline import run_batch as run_task_aware_pipeline
    from pipeline import create_routing_context

    profile_dir = (args.profile_dir or (
        config.ROOT / "outputs/jetson_calibration"
        if args.strategy == "device-aware" else config.OUTPUT_DIR
    )).expanduser()

    if not profile_dir.is_absolute():
        profile_dir = config.ROOT / profile_dir

    profile_dir = profile_dir.resolve()

    routing_context = None

    if args.strategy == "device-aware":
        # Read calibration separately; runtime records belong to this run.
        config.OUTPUT_DIR = config.PIPELINE_OUTPUT_DIR

        routing_context = create_routing_context(
            profile_dir=profile_dir,
            network_available={"unknown": None, "available": True, "unavailable": False}[args.network],
            allow_unverified_cloud=args.allow_unverified_cloud
        )

        profiles = routing_context["model_profiles"]

        print(f"Calibration profile directory: {profile_dir}")

    else:
        config.OUTPUT_DIR = (
            profile_dir if args.mode == "benchmark"
            else config.PIPELINE_OUTPUT_DIR
        )

        profiles = refresh_profiles()

    print("\n========== Task-aware pipeline ==========")
    run_task_aware_pipeline(
        question=question,
        image_paths=image_paths,
        report_name=PIPELINE_REPORT_NAME,
        routing_context=routing_context,
        compare_models=args.compare_yolo
    )

    # Normal inference does not run additional evaluation models.
    if args.mode == "normal":
        results = update_results(
            config.PIPELINE_OUTPUT_DIR, profiles, "pipeline", "results.json"
        )

        print("\n========== Payload Summary ==========")
        print(json.dumps(payload_run_totals(results), indent=4))
        return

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

    accuracy, accuracy_results = run_validated_accuracy(
        config.PIPELINE_OUTPUT_DIR
    )

    finalize_payload(
        config.PIPELINE_OUTPUT_DIR,
        profiles,
        accuracy,
        accuracy_results,
    )

    performance_stats = associate_performance_results(
        config.PIPELINE_OUTPUT_DIR
    )

    print("\n========== Performance Profile Association ==========")
    print(json.dumps(performance_stats, indent=4))


if __name__ == "__main__":
    main()
